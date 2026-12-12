package main

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"
)

func TestExtractCacheKey(t *testing.T) {
	key, body := extractCacheKey([]byte(`{"model":"m","gpu_cache":"agent main","messages":[]}`), "gpu_cache")
	if !strings.HasPrefix(key, "agent_main-") || len(key) != len("agent_main-")+8 {
		t.Fatalf("ключ с пробелом должен получить хэш: %q", key)
	}
	if strings.Contains(string(body), "gpu_cache") || !strings.Contains(string(body), `"model":"m"`) {
		t.Fatalf("параметр должен быть убран, остальное сохранено: %s", body)
	}
	if k, _ := extractCacheKey([]byte(`{"gpu_cache":"agent-1"}`), "gpu_cache"); k != "agent-1" {
		t.Fatalf("чистый ключ не меняется: %q", k)
	}
	if k, _ := extractCacheKey([]byte(`{"gpu_cache":7}`), "gpu_cache"); k != "7" {
		t.Fatalf("число: %q", k)
	}
	// разные «грязные» значения не сливаются
	a, _ := extractCacheKey([]byte(`{"gpu_cache":"a/b"}`), "gpu_cache")
	b, _ := extractCacheKey([]byte(`{"gpu_cache":"a?b"}`), "gpu_cache")
	if a == b {
		t.Fatalf("a/b и a?b слились: %q", a)
	}
	orig := []byte(`{"model":"m"}`)
	if k, nb := extractCacheKey(orig, "gpu_cache"); k != "" || string(nb) != string(orig) {
		t.Fatal("нет параметра: тело не трогаем")
	}
	nested := []byte(`{"a":{"gpu_cache":"x"}}`)
	if k, nb := extractCacheKey(nested, "gpu_cache"); k != "" || string(nb) != string(nested) {
		t.Fatalf("вложенный параметр не наш: %q", k)
	}
	if k, _ := extractCacheKey([]byte(`not json gpu_cache`), "gpu_cache"); k != "" {
		t.Fatal("не JSON")
	}
	if k, _ := extractCacheKey([]byte(`{"gpu_cache":""}`), "gpu_cache"); k != "" {
		t.Fatal("пустой ключ = нет ключа")
	}
}

func TestFingerprint(t *testing.T) {
	mk := func(sys, user string) []byte {
		b, _ := json.Marshal(map[string]interface{}{"messages": []map[string]interface{}{
			{"role": "system", "content": sys}, {"role": "user", "content": user},
			{"role": "assistant", "content": "ok 123"}, {"role": "user", "content": "второй"}}})
		return b
	}
	a := requestFingerprint(mk("Сегодня 2026-12-04 12:30. Ты агент.", "сделай игру"))
	b := requestFingerprint(mk("Сегодня 2026-12-05 09:01. Ты агент.", "сделай игру"))
	if a == "" || a != b {
		t.Fatalf("дата в системном промпте не должна менять отпечаток: %q %q", a, b)
	}
	if c := requestFingerprint(mk("Сегодня 2026-12-04. Ты агент.", "другая задача")); c == a {
		t.Fatal("другое первое сообщение — другой отпечаток")
	}
	if d := requestFingerprint(mk("Ты другой агент.", "сделай игру")); d == a {
		t.Fatal("другой системный промпт — другой отпечаток")
	}
	// content массивом частей
	arr := []byte(`{"messages":[{"role":"user","content":[{"type":"text","text":"сделай игру"},{"type":"image_url","image_url":{"url":"data:..."}}]}]}`)
	plain := []byte(`{"messages":[{"role":"user","content":"сделай игру"}]}`)
	if requestFingerprint(arr) != requestFingerprint(plain) {
		t.Fatal("текст частей и обычная строка должны давать один отпечаток")
	}
	if requestFingerprint([]byte(`{"prompt":"x"}`)) != "" || requestFingerprint([]byte(`{"messages":[{"role":"system","content":"s"}]}`)) != "" {
		t.Fatal("без messages/пользователя отпечатка нет")
	}
}

func TestParseModelArgs(t *testing.T) {
	tg := parseModelArgs([]string{"llama-server", "--port", "50123", "--host", "0.0.0.0", "-m", "/m/a.gguf",
		"--ctx-size=131072", "-ctk", "q8_0", "--cache-type-v", "q8_0", "--parallel", "1", "--slot-save-path", "/var/slots"})
	if tg.Port != "50123" || tg.Host != "127.0.0.1" || tg.ModelFile != "/m/a.gguf" || tg.Ctx != "131072" ||
		tg.CTK != "q8_0" || tg.CTV != "q8_0" || tg.Parallel != 1 || tg.SaveDir != "/var/slots" {
		t.Fatalf("%+v", tg)
	}
	tg2 := tg
	tg2.Port = "1" // порт в хэш не входит
	if tg.settingsHash() != tg2.settingsHash() {
		t.Fatal("порт не должен менять хэш настроек")
	}
	tg2.Ctx = "65536"
	if tg.settingsHash() == tg2.settingsHash() {
		t.Fatal("ctx-size должен менять хэш настроек")
	}
	tg3 := parseModelArgs([]string{"-mm", "/m/proj.gguf", "--model-draft=/m/mtp.gguf", "--spec-type", "draft-mtp", "-m", "/m/a.gguf"})
	if tg3.MMProj != "/m/proj.gguf" || tg3.Draft != "/m/mtp.gguf" || tg3.Spec != "draft-mtp" {
		t.Fatalf("mmproj/draft/spec: %+v", tg3)
	}
	tg4 := tg3
	tg4.MMProj = "/m/other.gguf"
	if tg3.settingsHash() == tg4.settingsHash() {
		t.Fatal("другой mmproj должен менять хэш настроек")
	}
	tg4 = tg3
	tg4.Spec = ""
	if tg3.settingsHash() == tg4.settingsHash() {
		t.Fatal("spec-type должен менять хэш настроек")
	}
}

// ---- подставные router и дочерний процесс ----

type fakeLlama struct {
	t       *testing.T
	dir     string
	model   string // имя модели в router
	file    string // файл модели
	mu      sync.Mutex
	loaded  bool
	slotTok int
	saves   int
	restore int
	loads   int
	slotHit int // обращений к слоту вообще
	router  *httptest.Server
	child   *httptest.Server
	par     string
}

func newFakeLlama(t *testing.T, model string) *fakeLlama {
	f := &fakeLlama{t: t, dir: t.TempDir(), model: model, loaded: true, par: "1"}
	f.file = filepath.Join(t.TempDir(), "m.gguf")
	os.WriteFile(f.file, []byte("0123456789"), 0o600)
	f.child = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		f.mu.Lock()
		defer f.mu.Unlock()
		f.slotHit++
		if r.URL.Path != "/slots/0" || r.Method != "POST" {
			http.Error(w, "bad", 404)
			return
		}
		var req struct{ Filename string }
		json.NewDecoder(r.Body).Decode(&req)
		p := filepath.Join(f.dir, req.Filename)
		switch r.URL.Query().Get("action") {
		case "save":
			f.saves++
			os.WriteFile(p, []byte(fmt.Sprintf("tokens=%d", f.slotTok)), 0o644)
			fmt.Fprintf(w, `{"id_slot":0,"filename":%q,"n_saved":%d}`, req.Filename, f.slotTok)
		case "restore":
			b, err := os.ReadFile(p)
			if err != nil {
				w.WriteHeader(400)
				w.Write([]byte(`{"error":"no file"}`))
				return
			}
			f.restore++
			f.slotTok, _ = strconv.Atoi(strings.TrimPrefix(string(b), "tokens="))
			fmt.Fprintf(w, `{"id_slot":0,"filename":%q,"n_restored":%d}`, req.Filename, f.slotTok)
		}
	}))
	cu, _ := url.Parse(f.child.URL)
	f.router = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		f.mu.Lock()
		defer f.mu.Unlock()
		switch {
		case r.URL.Path == "/models" && r.Method == "GET":
			st := "unloaded"
			if f.loaded {
				st = "loaded"
			}
			args, _ := json.Marshal([]string{"llama-server", "--port", cu.Port(), "-m", f.file, "-c", "32768",
				"-ctk", "q8_0", "-ctv", "q8_0", "-np", f.par, "--slot-save-path", f.dir})
			fmt.Fprintf(w, `{"data":[{"id":%q,"status":{"value":%q,"args":%s}}]}`, f.model, st, args)
		case r.URL.Path == "/models/load":
			f.loads++
			f.loaded = true
			f.slotTok = 0
			w.Write([]byte(`{"success":true}`))
		case r.URL.Path == "/models/unload":
			f.loaded = false
			f.slotTok = 0
			w.Write([]byte(`{"success":true}`))
		default:
			http.Error(w, "nope", 404)
		}
	}))
	t.Cleanup(func() { f.router.Close(); f.child.Close() })
	return f
}

func (f *fakeLlama) setTokens(n int) { f.mu.Lock(); f.slotTok = n; f.mu.Unlock() }
func (f *fakeLlama) tokens() int     { f.mu.Lock(); defer f.mu.Unlock(); return f.slotTok }
func (f *fakeLlama) counts() (saves, restores, loads, hits int) {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.saves, f.restore, f.loads, f.slotHit
}

func (f *fakeLlama) server(t *testing.T, models ...string) *Server {
	u, _ := url.Parse(f.router.URL)
	cfg := &Config{}
	cfg.LLAMA.Host, cfg.LLAMA.Port = u.Hostname(), u.Port()
	cfg.LLAMA.ModelsINI = "testdata/models.ini"
	cfg.Persist.Enabled = true
	cfg.Persist.Models = models
	cfg.Persist.LoadTimeout = 5
	applyDefaults(cfg)
	return NewServer(cfg)
}

func ptask(model, key, fp string) *Task {
	t := newTask("llama", model)
	t.Path, t.CacheKey, t.FP = "/v1/chat/completions", key, fp
	return t
}

func snapCount(dir string) int { return len(listSnaps(dir)) }

func TestPersistSwitchSaveRestore(t *testing.T) {
	f := newFakeLlama(t, "small-model")
	s := f.server(t, "small-model")
	const m = "small-model"

	// Диалог «agent» вырос до 20000 токенов.
	a := ptask(m, "agent", "fpA")
	s.persistBefore(a)
	s.persistAfter(a, 20000)
	f.setTokens(20000)
	if sv, rs, _, _ := f.counts(); sv != 0 || rs != 0 {
		t.Fatalf("первый запрос: ничего не сохраняем и не восстанавливаем (save=%d restore=%d)", sv, rs)
	}

	// Пришёл другой диалог: «agent» сохраняется.
	b := ptask(m, "sub", "fpB")
	s.persistBefore(b)
	if snapCount(f.dir) != 1 {
		t.Fatalf("после смены ключа должен быть 1 снимок, есть %d", snapCount(f.dir))
	}
	f.setTokens(9000) // sub растёт в слоте
	s.persistAfter(b, 9000)

	// Вернулся «agent»: sub (9000 ≥ 8000) сохраняется, agent восстанавливается.
	a2 := ptask(m, "agent", "fpA")
	s.persistBefore(a2)
	if f.tokens() != 20000 {
		t.Fatalf("в слоте после восстановления %d токенов, ждали 20000", f.tokens())
	}
	if snapCount(f.dir) != 2 {
		t.Fatalf("снимков должно быть 2 (agent, sub), есть %d", snapCount(f.dir))
	}
	s.persistAfter(a2, 20000)

	// Выгрузка без роста — не пересохраняем; с ростом — переписываем, поколение одно.
	_, _, _, _ = f.counts()
	before, _, _, _ := f.counts()
	s.persistBeforeUnload()
	if after, _, _, _ := f.counts(); after != before {
		t.Fatalf("диалог не вырос — повторное сохранение не нужно (было %d, стало %d)", before, after)
	}
	if sl := s.persist.getSlot(); sl.Known {
		t.Fatal("после выгрузки слот должен считаться пустым")
	}
	s.persist.setSlot(slotState{Known: true, Model: m, Key: "agent", FP: "fpA", Tokens: 25000})
	f.setTokens(25000)
	s.persistBeforeUnload()
	var agent []snapMeta
	for _, sn := range listSnaps(f.dir) {
		if sn.Key == "agent" {
			agent = append(agent, sn)
		}
	}
	if len(agent) != 1 || agent[0].Tokens != 25000 {
		t.Fatalf("у agent должно быть одно поколение на 25000 токенов: %+v", agent)
	}
	bins, _ := filepath.Glob(filepath.Join(f.dir, snapPrefix+"*agent*.bin"))
	if len(bins) != 1 {
		t.Fatalf("старый .bin должен быть удалён: %v", bins)
	}
	if st, _ := os.Stat(bins[0]); st.Mode().Perm() != 0o600 {
		t.Fatalf("права файла %v, ждали 600", st.Mode().Perm())
	}
}

func TestPersistRestoreAfterUnload(t *testing.T) {
	f := newFakeLlama(t, "small-model")
	s := f.server(t, "small-model")
	const m = "small-model"
	s.persist.setSlot(slotState{Known: true, Model: m, Key: "agent", FP: "fpA", Tokens: 17343})
	f.setTokens(17343)
	s.persistBeforeUnload() // выгрузка → сохранили
	if snapCount(f.dir) != 1 {
		t.Fatal("снимок не создан")
	}
	f.mu.Lock()
	f.loaded, f.slotTok = false, 0 // router выгрузил модель
	f.mu.Unlock()

	a := ptask(m, "agent", "fpA")
	s.persistBefore(a)
	if _, rs, loads, _ := f.counts(); rs != 1 || loads != 1 {
		t.Fatalf("ждали загрузку модели и восстановление (restore=%d loads=%d)", rs, loads)
	}
	if f.tokens() != 17343 {
		t.Fatalf("слот: %d", f.tokens())
	}
	if sl := s.persist.getSlot(); !sl.Known || sl.Key != "agent" || sl.Tokens != 17343 {
		t.Fatalf("состояние слота: %+v", sl)
	}

	// Тот же диалог продолжается: второе восстановление не нужно.
	s.persistBefore(ptask(m, "agent", "fpA"))
	if _, rs, _, _ := f.counts(); rs != 1 {
		t.Fatalf("диалог уже в слоте, restore=%d", rs)
	}
}

func TestPersistMismatchesAreNotRestored(t *testing.T) {
	f := newFakeLlama(t, "small-model")
	s := f.server(t, "small-model")
	const m = "small-model"
	s.persist.setSlot(slotState{Known: true, Model: m, Key: "agent", FP: "fpA", Tokens: 20000})
	f.setTokens(20000)
	s.persistBeforeUnload()
	unload := func() { f.mu.Lock(); f.loaded, f.slotTok = false, 0; f.mu.Unlock(); s.persist.resetSlot() }

	// другое начало диалога под тем же ключом
	unload()
	s.persistBefore(ptask(m, "agent", "OTHER"))
	if _, rs, _, _ := f.counts(); rs != 0 {
		t.Fatal("отпечаток другой — восстанавливать нельзя")
	}

	// изменились настройки модели (контекст)
	s2 := f.server(t, "small-model")
	sn := listSnaps(f.dir)[0]
	sn.Settings = "stale"
	b, _ := json.Marshal(sn)
	os.WriteFile(filepath.Join(f.dir, strings.TrimSuffix(sn.File, ".bin")+".json"), b, 0o600)
	unload()
	s2.persistBefore(ptask(m, "agent", "fpA"))
	if _, rs, _, _ := f.counts(); rs != 0 {
		t.Fatal("настройки другие — восстанавливать нельзя")
	}

	// файл модели изменился
	sn.Settings = parseModelArgs([]string{"-m", f.file, "-c", "32768", "-ctk", "q8_0", "-ctv", "q8_0", "-np", "1"}).settingsHash()
	sn.FileSize = 999
	b, _ = json.Marshal(sn)
	os.WriteFile(filepath.Join(f.dir, strings.TrimSuffix(sn.File, ".bin")+".json"), b, 0o600)
	unload()
	s2.persistBefore(ptask(m, "agent", "fpA"))
	if _, rs, _, _ := f.counts(); rs != 0 {
		t.Fatal("размер файла другой — восстанавливать нельзя")
	}

	// всё совпало — восстановили
	sn.FileSize = 10
	b, _ = json.Marshal(sn)
	os.WriteFile(filepath.Join(f.dir, strings.TrimSuffix(sn.File, ".bin")+".json"), b, 0o600)
	unload()
	s2.persistBefore(ptask(m, "agent", "fpA"))
	if _, rs, _, _ := f.counts(); rs != 1 {
		t.Fatalf("всё совпало, ждали восстановление, restore=%d", rs)
	}
}

func TestPersistRules(t *testing.T) {
	f := newFakeLlama(t, "small-model")
	s := f.server(t, "small-model")
	const m = "small-model"

	// короче min_tokens — не сохраняем
	s.persist.setSlot(slotState{Known: true, Model: m, Key: "short", FP: "x", Tokens: 3000})
	f.setTokens(3000)
	s.persistBeforeUnload()
	if _, _, _, hits := f.counts(); hits != 0 || snapCount(f.dir) != 0 {
		t.Fatal("короткий контекст не сохраняется")
	}

	// число токенов неизвестно (оборванный запрос), в слоте мало: файл создан и тут же удалён
	s.persist.setSlot(slotState{Known: true, Model: m, Key: "cut", FP: "x", Tokens: 0})
	f.setTokens(500)
	s.persistBeforeUnload()
	if snapCount(f.dir) != 0 {
		t.Fatal("по n_saved мало — снимок не остаётся")
	}
	if bins, _ := filepath.Glob(filepath.Join(f.dir, "*.bin")); len(bins) != 0 {
		t.Fatalf("остался файл: %v", bins)
	}

	// запрос БЕЗ ключа затирает слот — диалог с ключом сохраняется до него
	s.persist.setSlot(slotState{Known: true, Model: m, Key: "agent", FP: "fpA", Tokens: 12000})
	f.setTokens(12000)
	s.persistBefore(ptask(m, "", ""))
	if snapCount(f.dir) != 1 {
		t.Fatal("запрос без ключа должен сохранить уходящий диалог")
	}
	s.persistAfter(ptask(m, "", ""), 4000)
	if sl := s.persist.getSlot(); sl.Key != "" || !sl.Known {
		t.Fatalf("после запроса без ключа слот без ключа: %+v", sl)
	}

	// модель не из белого списка и parallel>1: к слоту не обращаемся
	g := newFakeLlama(t, "big-model")
	s3 := g.server(t, "big-model") // у big-model parallel=2
	s3.persist.setSlot(slotState{Known: true, Model: "big-model", Key: "agent", FP: "x", Tokens: 20000})
	s3.persistBeforeUnload()
	s3.persistBefore(ptask("big-model", "agent", "x"))
	if _, _, _, hits := g.counts(); hits != 0 {
		t.Fatal("parallel>1: первая версия слот не трогает")
	}
	h := newFakeLlama(t, "small-model")
	s4 := h.server(t, "другая-модель")
	s4.persist.setSlot(slotState{Known: true, Model: "small-model", Key: "agent", FP: "x", Tokens: 20000})
	s4.persistBeforeUnload()
	if _, _, _, hits := h.counts(); hits != 0 {
		t.Fatal("модель вне белого списка не сохраняется")
	}

	// выключено — ни одного обращения
	f2 := newFakeLlama(t, "small-model")
	s5 := f2.server(t, "small-model")
	s5.Config.Persist.Enabled = false
	s5.persist.setSlot(slotState{Known: true, Model: m, Key: "agent", FP: "x", Tokens: 20000})
	s5.persistBefore(ptask(m, "agent", "x"))
	s5.persistBeforeUnload()
	if _, _, ld, hits := f2.counts(); hits != 0 || ld != 0 {
		t.Fatal("persist.enabled=false: прокси ничего не делает")
	}
}

func TestPersistGrowthThreshold(t *testing.T) {
	f := newFakeLlama(t, "small-model")
	s := f.server(t, "small-model")
	const m = "small-model"
	s.persist.setSlot(slotState{Known: true, Model: m, Key: "agent", FP: "fpA", Tokens: 20000})
	f.setTokens(20000)
	s.persistBeforeUnload()
	// +1000 (< 2000): не переписываем
	s.persist.setSlot(slotState{Known: true, Model: m, Key: "agent", FP: "fpA", Tokens: 21000})
	f.setTokens(21000)
	s.persistBeforeUnload()
	if sn := listSnaps(f.dir); len(sn) != 1 || sn[0].Tokens != 20000 {
		t.Fatalf("малый рост не должен переписывать снимок: %+v", sn)
	}
	// другой FP под тем же ключом — переписываем при любом росте
	s.persist.setSlot(slotState{Known: true, Model: m, Key: "agent", FP: "fpNEW", Tokens: 20500})
	f.setTokens(20500)
	s.persistBeforeUnload()
	if sn := listSnaps(f.dir); len(sn) != 1 || sn[0].FP != "fpNEW" {
		t.Fatalf("новый диалог под тем же ключом должен заменить снимок: %+v", sn)
	}
}

func TestPersistDirLimit(t *testing.T) {
	f := newFakeLlama(t, "small-model")
	s := f.server(t, "small-model")
	s.Config.Persist.MaxDirGB = 2500.0 / (1 << 30) // ~2.5 КБ
	mk := func(key string, ns int64, size int) string {
		file := snapBase("small-model", key) + strconv.FormatInt(ns, 10) + ".bin"
		os.WriteFile(filepath.Join(f.dir, file), make([]byte, size), 0o600)
		mb, _ := json.Marshal(snapMeta{Version: snapVer, Model: "small-model", Key: key, File: file, Created: ns, Tokens: 9000})
		os.WriteFile(filepath.Join(f.dir, strings.TrimSuffix(file, ".bin")+".json"), mb, 0o600)
		return file
	}
	mk("old", 1, 1000)
	mk("mid", 2, 1000)
	keep := mk("new", 3, 1000)
	s.enforceDirLimit(f.dir, keep)
	var keys []string
	for _, sn := range listSnaps(f.dir) {
		keys = append(keys, sn.Key)
	}
	if strings.Join(keys, ",") != "new,mid" {
		t.Fatalf("должны остаться new и mid (старейший удалён): %v", keys)
	}
	// осиротевший .bin старше часа удаляется, свежий нет
	orph := filepath.Join(f.dir, snapPrefix+"x__y.9.bin")
	os.WriteFile(orph, []byte("x"), 0o600)
	os.Chtimes(orph, time.Now().Add(-2*time.Hour), time.Now().Add(-2*time.Hour))
	fresh := filepath.Join(f.dir, snapPrefix+"x__z.9.bin")
	os.WriteFile(fresh, []byte("x"), 0o600)
	s.enforceDirLimit(f.dir, keep)
	if _, err := os.Stat(orph); err == nil {
		t.Fatal("старый сирота должен быть удалён")
	}
	if _, err := os.Stat(fresh); err != nil {
		t.Fatal("свежий .bin мог быть записью в процессе — не трогаем")
	}
	// чужие файлы каталога не трогаем
	other := filepath.Join(f.dir, "mine.bin")
	os.WriteFile(other, make([]byte, 5000), 0o600)
	s.enforceDirLimit(f.dir, keep)
	if _, err := os.Stat(other); err != nil {
		t.Fatal("файлы без префикса gpuproxy- принадлежат не нам")
	}
}

func TestPersistKilledAndDash(t *testing.T) {
	f := newFakeLlama(t, "small-model")
	s := f.server(t, "small-model")
	s.persist.setSlot(slotState{Known: true, Model: "small-model", Key: "agent", FP: "x", Tokens: 20000})
	f.setTokens(20000)
	s.persistBeforeUnload()
	s.persist.setSlot(slotState{Known: true, Model: "small-model", Key: "agent", FP: "x", Tokens: 30000})
	s.persistKilled("test")
	if s.persist.getSlot().Known {
		t.Fatal("после убийства слот пуст")
	}
	d := s.persistDash()
	if d == nil || len(d.Snapshots) != 1 || d.Snapshots[0].Key != "agent" || d.Snapshots[0].Tokens != 20000 {
		t.Fatalf("страница: %+v", d)
	}
	if len(d.Events) < 2 || d.Events[0].Kind != "error" {
		t.Fatalf("первым событием должна быть ошибка о неудачном сохранении: %+v", d.Events)
	}
	s.Config.Persist.Enabled = false
	if s.persistDash() != nil {
		t.Fatal("выключено — блока на странице нет")
	}
}

// Сквозной путь: ключ убирается из тела до llama, а в задаче остаётся.
func TestGpuTaskStripsCacheKey(t *testing.T) {
	var mu sync.Mutex
	var got []byte
	back := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b := make([]byte, 1<<20)
		n, _ := r.Body.Read(b)
		mu.Lock()
		got = append([]byte(nil), b[:n]...)
		mu.Unlock()
		w.Write([]byte(`{"timings":{"cache_n":0,"prompt_n":10,"predicted_n":5}}`))
	}))
	defer back.Close()
	u, _ := url.Parse(back.URL)
	cfg := &Config{}
	cfg.LLAMA.Host, cfg.LLAMA.Port = u.Hostname(), u.Port()
	cfg.Persist.Enabled = true // модели не заданы: сохранять нечего, но ключ всё равно убираем
	applyDefaults(cfg)
	s := NewServer(cfg)
	go s.worker()

	rec := httptest.NewRecorder()
	body := `{"model":"m","gpu_cache":"agent","messages":[{"role":"user","content":"hi"}]}`
	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(body))
	s.gpuTask("llama")(rec, req)
	mu.Lock()
	defer mu.Unlock()
	if rec.Code != 200 {
		t.Fatalf("код %d: %s", rec.Code, rec.Body.String())
	}
	if strings.Contains(string(got), "gpu_cache") || !strings.Contains(string(got), `"messages"`) {
		t.Fatalf("в llama ушло: %s", got)
	}
	if sl := s.persist.getSlot(); !sl.Known || sl.Key != "agent" || sl.Tokens != 15 || sl.FP == "" {
		t.Fatalf("состояние слота после запроса: %+v", sl)
	}
}

func TestExampleConfigsHavePersist(t *testing.T) {
	for _, f := range []string{"config.example.yaml", "config.example.ru.yaml"} {
		cfg, err := loadConfig(f)
		if err != nil {
			t.Fatalf("%s: %v", f, err)
		}
		p := cfg.Persist
		if p.Enabled || p.Param != "gpu_cache" || p.MinTokens != 8000 || p.MinGrowthTokens != 2000 || p.MaxDirGB != 20 ||
			p.LoadTimeout != 180 || p.SaveTimeout != 120 || !p.restoreOn() {
			t.Fatalf("%s: persist разобран неверно: %+v", f, p)
		}
	}
}

func TestResolveCacheKey(t *testing.T) {
	const chat = "5f0c1a52-1111-4222-8333-944455556666"
	cases := []struct {
		val     string
		present bool
		hdr     string
		want    string
		noHdr   bool
	}{
		{"", false, chat, "", false},                  // параметра нет — игнорируем, даже если заголовок есть
		{"1", true, chat, chat, false},                // 1 + заголовок = id чата
		{"true", true, chat, chat, false},             // true + заголовок
		{"anything", true, chat, chat, false},         // любое значение + заголовок = id чата
		{"0", true, chat, "", false},                  // выключено
		{"false", true, chat, "", false},              // выключено
		{"", true, chat, "", false},                   // пусто = выключено
		{"1", true, "", "", true},                     // флаг, но заголовка нет — ключа нет, предупредить
		{"agent-main", true, "", "agent-main", false}, // агент без заголовка: именованный ключ
	}
	for _, c := range cases {
		got, noHdr := resolveCacheKey(c.val, c.present, c.hdr)
		if got != c.want || noHdr != c.noHdr {
			t.Errorf("%+v: ключ %q noHeader=%v", c, got, noHdr)
		}
	}
	// id чата остаётся читаемым uuid, а "local:xyz" (временный чат) получает безопасное имя с хэшем
	if k, _ := resolveCacheKey("1", true, "local:abc"); !strings.HasPrefix(k, "local_abc-") {
		t.Fatalf("временный чат: %q", k)
	}
}

// Через gpuTask: параметр убирается, ключ берётся из заголовка чата.
func TestGpuTaskChatIDFromHeader(t *testing.T) {
	var mu sync.Mutex
	var got []byte
	back := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b := make([]byte, 1<<20)
		n, _ := r.Body.Read(b)
		mu.Lock()
		got = append([]byte(nil), b[:n]...)
		mu.Unlock()
		w.Write([]byte(`{"timings":{"cache_n":0,"prompt_n":10,"predicted_n":5}}`))
	}))
	defer back.Close()
	u, _ := url.Parse(back.URL)
	cfg := &Config{}
	cfg.LLAMA.Host, cfg.LLAMA.Port = u.Hostname(), u.Port()
	cfg.Persist.Enabled = true
	applyDefaults(cfg)
	if cfg.Persist.KeyHeader != "X-OpenWebUI-Chat-Id" {
		t.Fatalf("заголовок по умолчанию: %q", cfg.Persist.KeyHeader)
	}
	s := NewServer(cfg)
	go s.worker()
	do := func(body, chat string) {
		rec := httptest.NewRecorder()
		req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(body))
		if chat != "" {
			req.Header.Set("X-OpenWebUI-Chat-Id", chat)
		}
		s.gpuTask("llama")(rec, req)
		if rec.Code != 200 {
			t.Fatalf("код %d", rec.Code)
		}
	}
	msg := `"model":"m","messages":[{"role":"user","content":"hi"}]`
	do(`{"gpu_cache":true,`+msg+`}`, "chat-1")
	mu.Lock()
	if strings.Contains(string(got), "gpu_cache") {
		t.Fatalf("параметр ушёл в llama: %s", got)
	}
	mu.Unlock()
	if sl := s.persist.getSlot(); sl.Key != "chat-1" {
		t.Fatalf("ключ должен быть id чата: %+v", sl)
	}
	do(`{`+msg+`}`, "chat-2") // без параметра: игнорируем, хотя заголовок есть
	if sl := s.persist.getSlot(); sl.Key != "" {
		t.Fatalf("без gpu_cache ключа быть не должно: %+v", sl)
	}
	do(`{"gpu_cache":"agent-main",`+msg+`}`, "") // агент без заголовка
	if sl := s.persist.getSlot(); sl.Key != "agent-main" {
		t.Fatalf("именованный ключ агента: %+v", sl)
	}
}

func TestPersistModelListOptional(t *testing.T) {
	f := newFakeLlama(t, "small-model")
	s := f.server(t) // список не задан: любые подходящие модели
	if !s.persistModelAllowed("small-model") || !s.persistModelAllowed("whatever") || s.persistModelAllowed("") {
		t.Fatal("пустой список = любая непустая модель")
	}
	s.persist.setSlot(slotState{Known: true, Model: "small-model", Key: "chat", FP: "x", Tokens: 20000})
	f.setTokens(20000)
	s.persistBeforeUnload()
	if snapCount(f.dir) != 1 {
		t.Fatal("без списка модель с parallel=1 и slot-save-path сохраняется")
	}
	// модель с parallel = 2 пропускается сама, без списка
	g := newFakeLlama(t, "big-model")
	s2 := g.server(t)
	s2.persist.setSlot(slotState{Known: true, Model: "big-model", Key: "chat", FP: "x", Tokens: 20000})
	s2.persistBeforeUnload()
	if _, _, _, hits := g.counts(); hits != 0 {
		t.Fatal("parallel>1 пропускается автоматически")
	}
	s3 := f.server(t, "*")
	if !s3.persistModelAllowed("anything") {
		t.Fatal(`"*" = любые модели`)
	}
	s4 := f.server(t, "other")
	if s4.persistModelAllowed("small-model") {
		t.Fatal("заданный список по-прежнему ограничивает")
	}
}
