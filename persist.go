package main

// Сохранение кэша контекста llama на диск и восстановление после выгрузки модели.
//
// Зачем: когда GPU уходит ComfyUI, модель выгружается и кэш диалога (KV) пропадает; после
// возврата модели длинный контекст приходится обрабатывать заново. Здесь кэш слота
// сохраняется в файл перед выгрузкой и подхватывается перед первым запросом того же диалога.
//
// Как диалоги различаются: клиент кладёт в тело запроса параметр persist.param (по умолчанию
// gpu_cache), например «agent-main» или «agent-sub1». Прокси читает его и УБИРАЕТ перед
// отправкой в llama. Нет параметра — ничего не сохраняем и не восстанавливаем.
//
// Первая версия работает только с моделями parallel = 1 (слот 0).
//
// Слоты вызываются НАПРЯМУЮ у дочернего процесса модели (router теряет строку запроса при
// пересылке POST): его порт, --slot-save-path и прочее берутся из status.args в GET /models.
//
// Когда сохраняем: при выгрузке модели (gracefulRelease), при смене модели и при смене ключа
// диалога (запрос с другим ключом или без ключа затирает слот). Когда восстанавливаем: перед
// первым запросом после загрузки модели или смены ключа, только если совпали отпечаток
// начала диалога, настройки модели и размер файла модели.
// Не получится сохранить, если llama убита (MemGuard / evict): кэша уже нет.

import (
	"bytes"
	"crypto/sha1"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"log"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
)

// PersistCfg — секция persist: в config.yaml.
type PersistCfg struct {
	Enabled bool `yaml:"enabled"`
	// Param — имя параметра в теле запроса (по умолчанию gpu_cache).
	Param string `yaml:"param"`
	// KeyHeader — заголовок запроса с id диалога (Open WebUI присылает X-OpenWebUI-Chat-Id, если у него
	// включено ENABLE_FORWARD_USER_INFO_HEADERS). Параметр Param при этом работает как выключатель
	// («1», «true» или любое имя), а ключом становится id чата. "off" — не читать заголовок.
	KeyHeader string `yaml:"key_header"`
	// Models — необязательный белый список моделей (имена как в models.ini). Пусто или "*" = любые модели,
	// у которых parallel = 1 и задан --slot-save-path (это проверяется само, остальные пропускаются).
	Models []string `yaml:"models"`
	// Restore: восстанавливать кэш (по умолчанию да). false = только сохранять.
	Restore *bool `yaml:"restore"`
	// MinTokens — короче этого контекст не сохраняем (по умолчанию 8000).
	MinTokens int `yaml:"min_tokens"`
	// MinGrowthTokens — не переписываем снимок, если диалог вырос меньше (по умолчанию 2000).
	MinGrowthTokens int `yaml:"min_growth_tokens"`
	// MaxDirGB — лимит суммарного размера снимков; сверх него удаляются самые старые (по умолчанию 20).
	MaxDirGB float64 `yaml:"max_dir_gb"`
	// LoadTimeout — сколько секунд ждать загрузки модели и восстановления (по умолчанию 180).
	LoadTimeout int `yaml:"load_timeout"`
	// SaveTimeout — сколько секунд ждать сохранения (по умолчанию 120).
	SaveTimeout int `yaml:"save_timeout"`
}

func (c *PersistCfg) restoreOn() bool { return c.Restore == nil || *c.Restore }

func applyPersistDefaults(c *PersistCfg) {
	if c.Param == "" {
		c.Param = "gpu_cache"
	}
	if c.KeyHeader == "" {
		c.KeyHeader = "X-OpenWebUI-Chat-Id"
	}
	if c.MinTokens <= 0 {
		c.MinTokens = 8000
	}
	if c.MinGrowthTokens <= 0 {
		c.MinGrowthTokens = 2000
	}
	if c.MaxDirGB <= 0 {
		c.MaxDirGB = 20
	}
	if c.LoadTimeout <= 0 {
		c.LoadTimeout = 180
	}
	if c.SaveTimeout <= 0 {
		c.SaveTimeout = 120
	}
}

const (
	snapPrefix = "gpuproxy-"
	snapVer    = 1
	maxEvents  = 20
)

// snapMeta — метаданные снимка (лежат рядом с .bin, файл .json).
type snapMeta struct {
	Version  int    `json:"version"`
	Model    string `json:"model"`
	Key      string `json:"key"`
	FP       string `json:"fp"`        // отпечаток начала диалога
	Settings string `json:"settings"`  // хэш настроек модели
	FileSize int64  `json:"file_size"` // размер файла модели (0 = не удалось узнать)
	Tokens   int    `json:"tokens"`
	Bytes    int64  `json:"bytes"`
	File     string `json:"file"` // имя .bin
	Created  int64  `json:"created_ns"`
}

// slotState — что, по нашим сведениям, лежит в слоте 0 загруженной модели.
type slotState struct {
	Known  bool // содержимое слота нам известно (иначе после рестарта прокси / убийства llama)
	Model  string
	Key    string // "" = диалог без ключа
	FP     string
	Tokens int // 0 = число неизвестно (запрос оборвался до timings)
}

type persistEvent struct {
	At   time.Time
	Kind string // save | restore | skip | error
	Text string
}

type persistMgr struct {
	opMu sync.Mutex // сериализует операции (сохранение/восстановление/загрузка)

	mu     sync.Mutex // состояние ниже
	slot   slotState
	dirs   map[string]bool // каталоги снимков, которые мы видели
	events []persistEvent
	warned map[string]bool
}

func (p *persistMgr) getSlot() slotState {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.slot
}

func (p *persistMgr) setSlot(st slotState) {
	p.mu.Lock()
	p.slot = st
	p.mu.Unlock()
}

// resetSlot: модель выгружена/убита/перезапущена — слот пуст, и мы это знаем.
func (p *persistMgr) resetSlot() {
	p.mu.Lock()
	p.slot = slotState{}
	p.mu.Unlock()
}

func (p *persistMgr) warnOnce(key string) bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.warned == nil {
		p.warned = map[string]bool{}
	}
	if p.warned[key] {
		return false
	}
	p.warned[key] = true
	return true
}

func (p *persistMgr) addEvent(kind, format string, args ...interface{}) {
	txt := fmt.Sprintf(format, args...)
	log.Printf("[Persist] %s", txt)
	p.mu.Lock()
	p.events = append(p.events, persistEvent{At: time.Now(), Kind: kind, Text: txt})
	if len(p.events) > maxEvents {
		p.events = p.events[len(p.events)-maxEvents:]
	}
	p.mu.Unlock()
}

func (p *persistMgr) rememberDir(dir string) {
	p.mu.Lock()
	if p.dirs == nil {
		p.dirs = map[string]bool{}
	}
	p.dirs[dir] = true
	p.mu.Unlock()
}

// ==================== ПАРАМЕТР В ТЕЛЕ ЗАПРОСА ====================

var unsafeKeyChars = regexp.MustCompile(`[^A-Za-z0-9_-]`)

// cleanName делает из произвольной строки безопасный идентификатор для имени файла.
// Если что-то пришлось заменить или обрезать, добавляется короткий хэш оригинала,
// чтобы разные значения не слились в один.
func cleanName(raw string) string {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return ""
	}
	out := unsafeKeyChars.ReplaceAllString(raw, "_")
	changed := out != raw
	if len(out) > 64 {
		out, changed = out[:64], true
	}
	if changed {
		h := sha1.Sum([]byte(raw))
		out += "-" + hex.EncodeToString(h[:])[:8]
	}
	return out
}

// isGenPath — запрос, после которого в слоте остаётся контекст диалога.
func isGenPath(p string) bool {
	return strings.Contains(p, "completion") || strings.HasSuffix(p, "/messages")
}

// extractCacheParam достаёт параметр param верхнего уровня из JSON-тела. Возвращает его значение
// строкой, признак «параметр был» и тело без него. Нет параметра / не JSON — тело как есть.
func extractCacheParam(body []byte, param string) (string, bool, []byte) {
	if param == "" || !bytes.Contains(body, []byte(`"`+param+`"`)) {
		return "", false, body
	}
	var top map[string]json.RawMessage
	if json.Unmarshal(body, &top) != nil {
		return "", false, body
	}
	raw, ok := top[param]
	if !ok {
		return "", false, body
	}
	delete(top, param)
	nb, err := json.Marshal(top)
	if err != nil {
		return "", false, body
	}
	var val string
	var v interface{}
	if json.Unmarshal(raw, &v) == nil {
		switch x := v.(type) {
		case string:
			val = x
		case float64:
			val = strconv.FormatFloat(x, 'f', -1, 64)
		case bool:
			val = strconv.FormatBool(x)
		}
	}
	return val, true, nb
}

func isOffValue(v string) bool {
	switch strings.ToLower(strings.TrimSpace(v)) {
	case "", "0", "false", "no", "off", "null":
		return true
	}
	return false
}

func isFlagValue(v string) bool {
	switch strings.ToLower(strings.TrimSpace(v)) {
	case "1", "true", "yes", "on":
		return true
	}
	return false
}

// resolveCacheKey решает, под каким ключом хранить диалог.
//   - параметра нет или он «выключен» (пусто, 0, false, no, off) — ключа нет, кэш не трогаем;
//   - есть заголовок с id чата — ключ это id чата, значение параметра роли не играет;
//   - заголовка нет, а значение — имя (например agent-main) — ключ это имя (так работает агент);
//   - заголовка нет, а значение «1/true» — ключа нет (noHeader = true, чтобы предупредить в логе).
func resolveCacheKey(val string, present bool, hdr string) (key string, noHeader bool) {
	if !present || isOffValue(val) {
		return "", false
	}
	if h := strings.TrimSpace(hdr); h != "" {
		return cleanName(h), false
	}
	if isFlagValue(val) {
		return "", true
	}
	return cleanName(val), false
}

// extractCacheKey — разбор тела без заголовка: параметр с именем диалога.
func extractCacheKey(body []byte, param string) (string, []byte) {
	val, ok, nb := extractCacheParam(body, param)
	key, _ := resolveCacheKey(val, ok, "")
	return key, nb
}

var digitsRe = regexp.MustCompile(`[0-9]+`)
var spacesRe = regexp.MustCompile(`\s+`)

func normFP(s string) string {
	return strings.TrimSpace(spacesRe.ReplaceAllString(digitsRe.ReplaceAllString(s, ""), " "))
}

// contentText достаёт текст из content сообщения: строка или массив частей {type:text}.
func contentText(raw json.RawMessage) string {
	var s string
	if json.Unmarshal(raw, &s) == nil {
		return s
	}
	var parts []struct {
		Type string `json:"type"`
		Text string `json:"text"`
	}
	if json.Unmarshal(raw, &parts) == nil {
		var sb strings.Builder
		for _, p := range parts {
			if p.Type == "text" || p.Type == "" {
				sb.WriteString(p.Text)
				sb.WriteByte('\n')
			}
		}
		return sb.String()
	}
	return ""
}

// requestFingerprint — отпечаток начала диалога: системный промпт (без цифр: в нём бывают
// дата и время) плюс первое сообщение пользователя. Пусто, если в теле нет messages.
func requestFingerprint(body []byte) string {
	var doc struct {
		Messages []struct {
			Role    string          `json:"role"`
			Content json.RawMessage `json:"content"`
		} `json:"messages"`
	}
	if json.Unmarshal(body, &doc) != nil || len(doc.Messages) == 0 {
		return ""
	}
	var sys, first string
	haveUser := false
	for _, m := range doc.Messages {
		switch m.Role {
		case "system", "developer":
			if !haveUser {
				sys += contentText(m.Content) + "\n"
			}
		case "user":
			if !haveUser {
				first = contentText(m.Content)
				haveUser = true
			}
		}
	}
	if !haveUser {
		return ""
	}
	h := sha256.Sum256([]byte(normFP(sys) + "\x00" + normFP(first)))
	return hex.EncodeToString(h[:16])
}

// ==================== СВЕДЕНИЯ О МОДЕЛИ ИЗ router ====================

type modelInfo struct {
	ID     string
	Status string
	Args   []string
}

func (m modelInfo) loaded() bool { return m.Status == "loaded" }

// llamaModelInfo ищет модель в GET /models (status.value и status.args).
func (s *Server) llamaModelInfo(model string) (modelInfo, error) {
	code, data, err := s.call("GET", s.Config.llamaURL("/models"), nil, 5*time.Second)
	if err != nil {
		return modelInfo{}, err
	}
	if code != 200 {
		return modelInfo{}, fmt.Errorf("/models: HTTP %d", code)
	}
	var doc struct {
		Data []struct {
			ID     string `json:"id"`
			Status struct {
				Value string          `json:"value"`
				Args  json.RawMessage `json:"args"`
			} `json:"status"`
		} `json:"data"`
	}
	if err := json.Unmarshal(data, &doc); err != nil {
		return modelInfo{}, err
	}
	for _, m := range doc.Data {
		if m.ID == model || strings.EqualFold(m.ID, model) {
			mi := modelInfo{ID: m.ID, Status: m.Status.Value}
			var arr []string
			if json.Unmarshal(m.Status.Args, &arr) == nil {
				mi.Args = arr
			} else {
				var one string
				if json.Unmarshal(m.Status.Args, &one) == nil {
					mi.Args = strings.Fields(one)
				}
			}
			return mi, nil
		}
	}
	return modelInfo{}, fmt.Errorf("модели %q нет в /models", model)
}

// slotTarget — куда стучаться за слотом и по каким настройкам запущена модель.
type slotTarget struct {
	Host, Port string
	SaveDir    string
	ModelFile  string
	Parallel   int // 0 = в аргументах не указан
	Ctx        string
	CTK, CTV   string
	// Влияют на содержимое кэша у моделей с мультимодальностью и спекулятивным декодированием:
	// при смене файла проекции, черновой модели или режима старый снимок не подходит.
	MMProj, Draft, Spec string
}

// argValue ищет значение флага в аргументах: «--flag value» и «--flag=value».
func argValue(args []string, names ...string) (string, bool) {
	for i, a := range args {
		for _, n := range names {
			if a == n && i+1 < len(args) {
				return args[i+1], true
			}
			if strings.HasPrefix(a, n+"=") {
				return a[len(n)+1:], true
			}
		}
	}
	return "", false
}

func parseModelArgs(args []string) slotTarget {
	var t slotTarget
	t.Host, _ = argValue(args, "--host")
	t.Port, _ = argValue(args, "--port")
	t.SaveDir, _ = argValue(args, "--slot-save-path")
	t.ModelFile, _ = argValue(args, "-m", "--model")
	t.Ctx, _ = argValue(args, "-c", "--ctx-size")
	t.CTK, _ = argValue(args, "-ctk", "--cache-type-k")
	t.CTV, _ = argValue(args, "-ctv", "--cache-type-v")
	t.MMProj, _ = argValue(args, "-mm", "--mmproj")
	t.Draft, _ = argValue(args, "-md", "--model-draft")
	t.Spec, _ = argValue(args, "--spec-type")
	if v, ok := argValue(args, "-np", "--parallel"); ok {
		t.Parallel, _ = strconv.Atoi(v)
	}
	if t.Host == "" || t.Host == "0.0.0.0" || t.Host == "::" {
		t.Host = "127.0.0.1"
	}
	return t
}

// settingsHash — хэш настроек, от которых зависит формат кэша: файл модели, размер контекста,
// типы кэша, parallel, проекция mmproj, черновая модель и spec-type. Порт и ключ API в него не входят
// (меняются при каждом запуске).
func (t slotTarget) settingsHash() string {
	h := sha256.Sum256([]byte(strings.Join([]string{
		t.ModelFile, t.Ctx, t.CTK, t.CTV, strconv.Itoa(t.Parallel), t.MMProj, t.Draft, t.Spec}, "\x00")))
	return hex.EncodeToString(h[:12])
}

func (t slotTarget) fileSize() int64 {
	if t.ModelFile == "" {
		return 0
	}
	if st, err := os.Stat(t.ModelFile); err == nil {
		return st.Size()
	}
	return 0
}

func (t slotTarget) slotURL(action string) string {
	return "http://" + t.Host + ":" + t.Port + "/slots/0?action=" + url.QueryEscape(action)
}

// ==================== ОБЩИЕ ПРОВЕРКИ ====================

func (s *Server) persistOn() bool { return s.Config.Persist.Enabled }

func (s *Server) persistModelAllowed(model string) bool {
	if model == "" {
		return false
	}
	if len(s.Config.Persist.Models) == 0 {
		return true // списка нет: подходят все модели, прошедшие проверки в persistTarget
	}
	for _, m := range s.Config.Persist.Models {
		m = strings.TrimSpace(m)
		if m == "*" || strings.EqualFold(m, model) {
			return true
		}
	}
	return false
}

// persistTarget возвращает цель для слота модели и проверяет, что модель подходит
// (parallel = 1, каталог снимков известен).
func (s *Server) persistTarget(model string, info modelInfo) (slotTarget, bool) {
	tg := parseModelArgs(info.Args)
	if tg.Port == "" {
		if s.persist.warnOnce("noport:" + model) {
			log.Printf("[Persist] %s: в status.args нет --port — не знаю, куда обращаться за слотом", model)
		}
		return tg, false
	}
	if tg.SaveDir == "" {
		if s.persist.warnOnce("nodir:" + model) {
			log.Printf("[Persist] %s: нет --slot-save-path в аргументах модели — сохранение недоступно", model)
		}
		return tg, false
	}
	par := s.ini.parallelFor(model)
	if tg.Parallel > 0 {
		par = tg.Parallel
	}
	if par != 1 || s.ini.parallelFor(model) != 1 {
		if s.persist.warnOnce("par:" + model) {
			log.Printf("[Persist] %s: parallel = %d — первая версия работает только с parallel = 1, пропускаю", model, par)
		}
		return tg, false
	}
	s.persist.rememberDir(tg.SaveDir)
	return tg, true
}

func (s *Server) slotCall(tg slotTarget, action, filename string, timeout time.Duration) (map[string]interface{}, error) {
	hdr := map[string][]string{}
	if h := s.llamaAuthHeader(); h != "" {
		hdr["Authorization"] = []string{h}
	}
	code, data, err := httpDoH("POST", tg.slotURL(action), map[string]string{"filename": filename}, timeout, hdr)
	if err != nil {
		return nil, err
	}
	var out map[string]interface{}
	_ = json.Unmarshal(data, &out)
	if code != 200 {
		msg := strings.TrimSpace(string(data))
		if len(msg) > 200 {
			msg = msg[:200]
		}
		return out, fmt.Errorf("HTTP %d %s", code, msg)
	}
	if e, ok := out["error"]; ok && e != nil {
		return out, fmt.Errorf("%v", e)
	}
	return out, nil
}

func numField(m map[string]interface{}, k string) int {
	if f, ok := m[k].(float64); ok {
		return int(f)
	}
	return 0
}

// ==================== СПИСОК СНИМКОВ ====================

func snapBase(model, key string) string {
	return snapPrefix + cleanName(model) + "__" + key + "."
}

// listSnaps читает метаданные снимков из каталога (новые первыми). Снимок без парного .bin
// не считается.
func listSnaps(dir string) []snapMeta {
	ents, err := os.ReadDir(dir)
	if err != nil {
		return nil
	}
	var out []snapMeta
	for _, e := range ents {
		n := e.Name()
		if !strings.HasPrefix(n, snapPrefix) || !strings.HasSuffix(n, ".json") {
			continue
		}
		b, err := os.ReadFile(filepath.Join(dir, n))
		if err != nil {
			continue
		}
		var m snapMeta
		if json.Unmarshal(b, &m) != nil || m.Version != snapVer || m.File == "" {
			continue
		}
		if st, err := os.Stat(filepath.Join(dir, m.File)); err != nil {
			continue
		} else {
			m.Bytes = st.Size()
		}
		out = append(out, m)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Created > out[j].Created })
	return out
}

func findSnap(dir, model, key string) (snapMeta, bool) {
	for _, m := range listSnaps(dir) {
		if strings.EqualFold(m.Model, model) && m.Key == key {
			return m, true
		}
	}
	return snapMeta{}, false
}

func removeSnap(dir string, m snapMeta) {
	_ = os.Remove(filepath.Join(dir, m.File))
	_ = os.Remove(filepath.Join(dir, strings.TrimSuffix(m.File, ".bin")+".json"))
}

// enforceDirLimit удаляет самые старые снимки, пока каталог не уложится в лимит; снимок keep
// (только что записанный) не трогается. Заодно убирает осиротевшие .bin старше часа.
func (s *Server) enforceDirLimit(dir, keep string) {
	limit := int64(s.Config.Persist.MaxDirGB * (1 << 30))
	snaps := listSnaps(dir)
	known := map[string]bool{}
	var total int64
	for _, m := range snaps {
		known[m.File] = true
		total += m.Bytes
	}
	if ents, err := os.ReadDir(dir); err == nil {
		for _, e := range ents {
			n := e.Name()
			if strings.HasPrefix(n, snapPrefix) && strings.HasSuffix(n, ".bin") && !known[n] {
				if info, err := e.Info(); err == nil && time.Since(info.ModTime()) > time.Hour {
					_ = os.Remove(filepath.Join(dir, n))
				}
			}
		}
	}
	for i := len(snaps) - 1; i >= 0 && total > limit; i-- { // с самых старых
		if snaps[i].File == keep {
			continue
		}
		removeSnap(dir, snaps[i])
		total -= snaps[i].Bytes
		s.persist.addEvent("skip", "удалён старый снимок %s/%s (%d МБ): каталог больше %.0f ГБ",
			snaps[i].Model, snaps[i].Key, snaps[i].Bytes>>20, s.Config.Persist.MaxDirGB)
	}
}

// ==================== СОХРАНЕНИЕ ====================

// persistSave сохраняет слот 0 модели slot.Model под ключом slot.Key. Вызывать под persist.opMu.
func (s *Server) persistSave(slot slotState, why string) {
	cfg := &s.Config.Persist
	if !slot.Known || slot.Key == "" || !s.persistModelAllowed(slot.Model) {
		return
	}
	if slot.Tokens > 0 && slot.Tokens < cfg.MinTokens {
		return
	}
	info, err := s.llamaModelInfo(slot.Model)
	if err != nil || !info.loaded() {
		return
	}
	tg, ok := s.persistTarget(slot.Model, info)
	if !ok {
		return
	}
	// Тот же диалог и почти не вырос: прежний снимок ещё годится.
	if old, ok := findSnap(tg.SaveDir, slot.Model, slot.Key); ok && slot.Tokens > 0 &&
		old.FP == slot.FP && old.Settings == tg.settingsHash() && slot.Tokens-old.Tokens < cfg.MinGrowthTokens {
		s.persist.addEvent("skip", "%s/%s: не сохраняю (%s): контекст вырос на %d токенов, меньше %d",
			slot.Model, slot.Key, why, slot.Tokens-old.Tokens, cfg.MinGrowthTokens)
		return
	}

	ns := time.Now().UnixNano()
	file := snapBase(slot.Model, slot.Key) + strconv.FormatInt(ns, 10) + ".bin"
	start := time.Now()
	res, err := s.slotCall(tg, "save", file, time.Duration(cfg.SaveTimeout)*time.Second)
	if err != nil {
		s.persist.addEvent("error", "%s/%s: сохранение не удалось: %v", slot.Model, slot.Key, err)
		_ = os.Remove(filepath.Join(tg.SaveDir, file))
		return
	}
	n := numField(res, "n_saved")
	if n == 0 {
		n = slot.Tokens
	}
	if n < cfg.MinTokens {
		_ = os.Remove(filepath.Join(tg.SaveDir, file)) // в слоте оказалось мало
		s.persist.addEvent("skip", "%s/%s: в слоте %d токенов, меньше %d — не сохраняю", slot.Model, slot.Key, n, cfg.MinTokens)
		return
	}
	full := filepath.Join(tg.SaveDir, file)
	st, err := os.Stat(full)
	if err != nil {
		s.persist.addEvent("error", "%s/%s: llama ответила успехом, но файла %s нет: другой --slot-save-path?", slot.Model, slot.Key, full)
		return
	}
	_ = os.Chmod(full, 0o600)

	meta := snapMeta{Version: snapVer, Model: slot.Model, Key: slot.Key, FP: slot.FP,
		Settings: tg.settingsHash(), FileSize: tg.fileSize(), Tokens: n, Bytes: st.Size(), File: file, Created: ns}
	mb, _ := json.Marshal(meta)
	metaPath := filepath.Join(tg.SaveDir, strings.TrimSuffix(file, ".bin")+".json")
	if err := os.WriteFile(metaPath+".tmp", mb, 0o600); err == nil {
		err = os.Rename(metaPath+".tmp", metaPath)
	}
	if err != nil {
		s.persist.addEvent("error", "%s/%s: не могу записать метаданные %s: %v", slot.Model, slot.Key, metaPath, err)
		_ = os.Remove(full)
		return
	}
	// Новое поколение записано — старые того же диалога убираем.
	for _, m := range listSnaps(tg.SaveDir) {
		if strings.EqualFold(m.Model, slot.Model) && m.Key == slot.Key && m.File != file {
			removeSnap(tg.SaveDir, m)
		}
	}
	s.enforceDirLimit(tg.SaveDir, file)
	s.persist.addEvent("save", "%s/%s: сохранено %d токенов, %d МБ за %v (%s)",
		slot.Model, slot.Key, n, st.Size()>>20, time.Since(start).Round(time.Millisecond), why)
}

// ==================== ВОССТАНОВЛЕНИЕ ====================

// persistEnsureLoaded загружает модель (POST /models/load), если она ещё не загружена, и ждёт.
// Запасной вариант, если router не знает /models/load, — прогревочный запрос на 1 токен.
func (s *Server) persistEnsureLoaded(model string) (modelInfo, error) {
	info, err := s.llamaModelInfo(model)
	if err != nil {
		return info, err
	}
	if info.loaded() {
		return info, nil
	}
	wait := time.Duration(s.Config.Persist.LoadTimeout) * time.Second
	s.persist.addEvent("skip", "%s: загружаю модель заранее, чтобы восстановить кэш", model)
	code, _, err := s.call("POST", s.Config.llamaURL("/models/load"), map[string]string{"model": info.ID}, 10*time.Second)
	if err != nil || code >= 300 {
		log.Printf("[Persist] /models/load недоступен (%v, HTTP %d) — прогреваю запросом на 1 токен", err, code)
		_, _, _ = s.call("POST", s.Config.llamaURL("/v1/chat/completions"), map[string]interface{}{
			"model": info.ID, "max_tokens": 1,
			"messages": []map[string]string{{"role": "user", "content": "."}}}, wait)
	}
	deadline := time.Now().Add(wait)
	for {
		mi, err := s.llamaModelInfo(model)
		if err == nil && mi.loaded() {
			return mi, nil
		}
		if time.Now().After(deadline) {
			return mi, fmt.Errorf("модель не загрузилась за %v", wait)
		}
		time.Sleep(500 * time.Millisecond)
	}
}

// persistRestore ищет снимок диалога и возвращает его в слот. Возвращает число токенов (0 = не
// восстановлено). Вызывать под persist.opMu.
func (s *Server) persistRestore(t *Task, tg slotTarget) int {
	snap, ok := findSnap(tg.SaveDir, t.Model, t.CacheKey)
	if !ok {
		return 0
	}
	switch {
	case snap.FP != t.FP:
		s.persist.addEvent("skip", "%s/%s: снимок не подходит: начало диалога другое", t.Model, t.CacheKey)
		return 0
	case snap.Settings != tg.settingsHash():
		s.persist.addEvent("skip", "%s/%s: снимок не подходит: изменились настройки модели (ctx-size, типы кэша, parallel, файл)", t.Model, t.CacheKey)
		return 0
	case snap.FileSize != 0 && tg.fileSize() != 0 && snap.FileSize != tg.fileSize():
		s.persist.addEvent("skip", "%s/%s: снимок не подходит: файл модели изменился", t.Model, t.CacheKey)
		return 0
	}
	if t.Ctx.Err() != nil {
		return 0
	}
	start := time.Now()
	res, err := s.slotCall(tg, "restore", snap.File, time.Duration(s.Config.Persist.LoadTimeout)*time.Second)
	if err != nil {
		s.persist.addEvent("error", "%s/%s: восстановление не удалось: %v", t.Model, t.CacheKey, err)
		return 0
	}
	n := numField(res, "n_restored")
	if n == 0 {
		n = snap.Tokens
	}
	s.persist.addEvent("restore", "%s/%s: восстановлено %d токенов за %v", t.Model, t.CacheKey, n, time.Since(start).Round(time.Millisecond))
	return n
}

// ==================== ХУКИ ====================

// persistBefore вызывается перед отправкой запроса в llama (GPU уже выдан).
func (s *Server) persistBefore(t *Task) {
	if !s.persistOn() || t.Service != "llama" || !isGenPath(t.Path) || t.Model == "" {
		return
	}
	p := &s.persist
	p.opMu.Lock()
	defer p.opMu.Unlock()

	slot := p.getSlot()
	// 1. Уходящее: слот сейчас затрут запросом другой модели / другого диалога / без ключа.
	if slot.Known && slot.Key != "" &&
		(slot.Model != t.Model || slot.Key != t.CacheKey || (t.CacheKey != "" && slot.FP != t.FP)) {
		s.persistSave(slot, "смена диалога или модели")
	}
	if slot.Model != t.Model {
		p.resetSlot() // router выгрузит прежнюю модель
		slot = slotState{}
	}

	// 2. Приходящее: вернуть кэш диалога, если он есть на диске.
	if t.CacheKey == "" || t.FP == "" || !s.Config.Persist.restoreOn() || !s.persistModelAllowed(t.Model) {
		return
	}
	if slot.Known && slot.Model == t.Model && slot.Key == t.CacheKey && slot.FP == t.FP {
		return // этот диалог уже в слоте
	}
	info, err := s.persistEnsureLoaded(t.Model)
	if err != nil {
		p.addEvent("error", "%s: %v", t.Model, err)
		return
	}
	tg, ok := s.persistTarget(t.Model, info)
	if !ok {
		return
	}
	if !slot.Known || slot.Model != t.Model {
		p.resetSlot()
	}
	if n := s.persistRestore(t, tg); n > 0 {
		p.setSlot(slotState{Known: true, Model: t.Model, Key: t.CacheKey, FP: t.FP, Tokens: n})
	}
}

// persistAfter вызывается после запроса: tokens — число токенов в слоте по timings
// (0, если ответ оборвался раньше).
func (s *Server) persistAfter(t *Task, tokens int) {
	if !s.persistOn() || t.Service != "llama" || !isGenPath(t.Path) || t.Model == "" {
		return
	}
	p := &s.persist
	prev := p.getSlot()
	st := slotState{Known: true, Model: t.Model, Key: t.CacheKey, FP: t.FP, Tokens: tokens}
	if tokens == 0 && prev.Known && prev.Model == t.Model && prev.Key == t.CacheKey && prev.FP == t.FP {
		st.Tokens = prev.Tokens
	}
	p.setSlot(st)
}

// persistBeforeUnload вызывается из gracefulRelease("llama"), пока модели ещё загружены.
func (s *Server) persistBeforeUnload() {
	if !s.persistOn() {
		return
	}
	p := &s.persist
	p.opMu.Lock()
	defer p.opMu.Unlock()
	slot := p.getSlot()
	if slot.Known && slot.Key != "" {
		s.persistSave(slot, "выгрузка модели")
	}
	p.resetSlot()
}

// persistKilled: llama убита или перезапущена — кэша в памяти нет, сохранить уже нечего.
func (s *Server) persistKilled(why string) {
	if !s.persistOn() {
		return
	}
	if sl := s.persist.getSlot(); sl.Known && sl.Key != "" {
		s.persist.addEvent("error", "%s/%s: llama остановлена принудительно (%s) — кэш не сохранён", sl.Model, sl.Key, why)
	}
	s.persist.resetSlot()
}

// ==================== СТРАНИЦА СОСТОЯНИЯ ====================

type dashSnap struct {
	Model  string `json:"model"`
	Key    string `json:"key"`
	Tokens int    `json:"tokens"`
	SizeMB int    `json:"size_mb"`
	AgeSec int    `json:"age_sec"`
}

type dashPersistEvent struct {
	AgeSec int    `json:"age_sec"`
	Kind   string `json:"kind"`
	Text   string `json:"text"`
}

type dashPersist struct {
	Param     string             `json:"param"`
	Snapshots []dashSnap         `json:"snapshots"`
	Events    []dashPersistEvent `json:"events"`
}

func (s *Server) persistDash() *dashPersist {
	if !s.persistOn() {
		return nil
	}
	p := &s.persist
	out := &dashPersist{Param: s.Config.Persist.Param, Snapshots: []dashSnap{}, Events: []dashPersistEvent{}}
	p.mu.Lock()
	dirs := make([]string, 0, len(p.dirs))
	for d := range p.dirs {
		dirs = append(dirs, d)
	}
	evs := append([]persistEvent(nil), p.events...)
	p.mu.Unlock()
	for _, d := range dirs {
		for _, m := range listSnaps(d) {
			out.Snapshots = append(out.Snapshots, dashSnap{Model: m.Model, Key: m.Key, Tokens: m.Tokens,
				SizeMB: int(m.Bytes >> 20), AgeSec: int(time.Since(time.Unix(0, m.Created)).Seconds())})
		}
	}
	sort.Slice(out.Snapshots, func(i, j int) bool { return out.Snapshots[i].AgeSec < out.Snapshots[j].AgeSec })
	for i := len(evs) - 1; i >= 0; i-- { // свежие первыми
		out.Events = append(out.Events, dashPersistEvent{AgeSec: int(time.Since(evs[i].At).Seconds()),
			Kind: evs[i].Kind, Text: evs[i].Text})
	}
	return out
}

// persistStartupLog пишет в лог, что включено.
func (s *Server) persistStartupLog() {
	c := &s.Config.Persist
	if !c.Enabled {
		return
	}
	models := "любые с parallel = 1 и slot-save-path"
	if len(c.Models) > 0 {
		models = strings.Join(c.Models, ", ")
	}
	log.Printf("[Persist] сохранение кэша на диск: ВКЛЮЧЕНО (параметр %q, модели: %s; не короче %d токенов; лимит %.0f ГБ; восстановление: %v)",
		c.Param, models, c.MinTokens, c.MaxDirGB, c.restoreOn())
}
