package main

import (
	"net/http/httptest"
	"testing"
	"time"
)

func TestTimingsGiveContextTokens(t *testing.T) {
	var m tokenMeter
	// потоковый ответ: timings в последнем чанке
	f := m.newFeed()
	f.feed([]byte(`data: {"choices":[{"delta":{"content":"hi"}}]}` + "\n\n"))
	f.feed([]byte(`data: {"choices":[],"timings":{"cache_n":19000,"prompt_n":4,"predicted_n":191,"predicted_per_second":15.5,"prompt_per_second":25}}` + "\n\n"))
	if f.ctxTokens != 19195 {
		t.Fatalf("контекст: %d, ждали 19195", f.ctxTokens)
	}
	// не-потоковый: один JSON без перевода строки
	f2 := m.newFeed()
	f2.feed([]byte(`{"content":"x","timings":{"cache_n":10,"prompt_n":5,"predicted_n":3}}`))
	f2.end()
	if f2.ctxTokens != 18 {
		t.Fatalf("не-потоковый: %d, ждали 18", f2.ctxTokens)
	}
	// без timings — 0 (ничего не записываем)
	f3 := m.newFeed()
	f3.feed([]byte(`data: {"choices":[{"delta":{"content":"hi"}}]}` + "\n"))
	if f3.ctxTokens != 0 {
		t.Fatal("без timings контекст неизвестен")
	}
}

func TestCtxTracker(t *testing.T) {
	var c ctxTracker
	c.record("A", "10.0.0.1", 1000)
	c.record("A", "10.0.0.2", 2000)
	c.record("B", "10.0.0.1", 3000)
	c.record("A", "10.0.0.1", 1500) // обновление той же пары
	c.record("A", "10.0.0.9", 0)    // нулевой контекст не записываем
	if l := c.list(); len(l) != 3 || l[0].Model != "A" || l[0].Tokens != 1500 {
		t.Fatalf("список: %+v", l)
	}
	c.dropOtherModels("A")
	if l := c.list(); len(l) != 2 {
		t.Fatalf("после смены модели должны остаться только записи A: %+v", l)
	}
	c.clear()
	if len(c.list()) != 0 {
		t.Fatal("clear")
	}
	// старые записи не показываем
	c.record("A", "x", 1)
	c.m["A\x00x"].At = time.Now().Add(-13 * time.Hour)
	if len(c.list()) != 0 {
		t.Fatal("записи старше 12 часов должны скрываться")
	}
	// таблица не растёт без предела
	for i := 0; i < 500; i++ {
		c.record("M", string(rune('a'+i%26))+string(rune('a'+i/26%26)), i+1)
	}
	if len(c.m) > 4*ctxMaxEntries+1 || len(c.list()) > ctxMaxEntries {
		t.Fatalf("размер таблицы: %d", len(c.m))
	}
}

func TestKVSizeEstimate(t *testing.T) {
	cfg := &Config{}
	cfg.LLAMA.KVKBPerToken = map[string]float64{"*": 17, "big": 40}
	applyDefaults(cfg)
	s := NewServer(cfg)
	s.ctxTrack.record("big", "10.0.0.1", 20000) // 20000 * 40 КБ = 781 МБ
	s.ctxTrack.record("small", "10.0.0.2", 10000)
	by := map[string]dashCtx{}
	for _, d := range s.ctxList() {
		by[d.Model] = d
	}
	if d := by["big"]; d.SizeMB == nil || *d.SizeMB != 781 {
		t.Fatalf("big: %+v", d)
	}
	if d := by["small"]; d.SizeMB == nil || *d.SizeMB != 166 { // 10000*17/1024 = 166
		t.Fatalf("small: %+v", d)
	}
	// постоянная часть (рекуррентное состояние / окно SWA) прибавляется к каждому диалогу
	s.Config.LLAMA.KVFixedMB = map[string]float64{"big": 150}
	for _, d := range s.ctxList() {
		if d.Model == "big" && (d.SizeMB == nil || *d.SizeMB != 931) { // 781 + 150
			t.Fatalf("big с постоянной частью: %+v", d)
		}
		if d.Model == "small" && *d.SizeMB != 166 {
			t.Fatalf("small не должна меняться: %+v", d)
		}
	}
	// только постоянная часть, без КБ на токен (например, модель с одним лишь состоянием)
	s.Config.LLAMA.KVKBPerToken = nil
	for _, d := range s.ctxList() {
		if d.Model == "big" && (d.SizeMB == nil || *d.SizeMB != 150) {
			t.Fatalf("только постоянная часть: %+v", d)
		}
	}
	// без коэффициента показываем только токены
	s2 := NewServer(func() *Config { c := &Config{}; applyDefaults(c); return c }())
	s2.ctxTrack.record("big", "10.0.0.1", 20000)
	if d := s2.ctxList()[0]; d.SizeMB != nil || d.Tokens != 20000 {
		t.Fatalf("без kv_kb_per_token размера быть не должно: %+v", d)
	}
}

func TestModelLookupIgnoresCase(t *testing.T) {
	cfg := &Config{}
	cfg.LLAMA.KVKBPerToken = map[string]float64{"estragon-9b-Q5_K_M": 26.2, "*": 5}
	cfg.LLAMA.KVFixedMB = map[string]float64{"estragon-9b-Q5_K_M": 247}
	applyDefaults(cfg)
	s := NewServer(cfg)
	// имя секции models.ini отличается регистром от имени файла, которое печатает kvcalc.py
	if kb, ok := s.kvKBPerToken("Estragon-9B-Q5_K_M"); !ok || kb != 26.2 {
		t.Fatalf("без учёта регистра: %v %v", kb, ok)
	}
	if s.kvFixedMB("Estragon-9B-Q5_K_M") != 247 {
		t.Fatal("постоянная часть без учёта регистра")
	}
	if kb, _ := s.kvKBPerToken("Other"); kb != 5 {
		t.Fatalf("запасное значение \"*\": %v", kb)
	}
}

func TestContextRecordedAfterRequest(t *testing.T) {
	sse := "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\n" +
		"data: {\"choices\":[],\"timings\":{\"cache_n\":57000,\"prompt_n\":120,\"predicted_n\":80,\"predicted_per_second\":12}}\n\n" +
		"data: [DONE]\n\n"
	lh, lp, _ := fakeBackend(t, 200, sse)
	s := authServer(t, func(c *Config) {
		c.LLAMA.Host, c.LLAMA.Port = lh, lp
		c.LLAMA.KVKBPerToken = map[string]float64{"*": 20}
	})
	task := newTask("llama", "big-model")
	task.Client = "172.20.0.5"
	task.Path, task.Body, task.W = "/v1/chat/completions", []byte(`{}`), httptest.NewRecorder()
	s.execBackend(task)

	l := s.ctxList()
	if len(l) != 1 || l[0].Tokens != 57200 || l[0].Client != "172.20.0.5" || l[0].Model != "big-model" {
		t.Fatalf("после запроса: %+v", l)
	}
	if l[0].SizeMB == nil || *l[0].SizeMB != 1117 { // 57200*20/1024
		t.Fatalf("оценка веса: %+v", l[0])
	}
	// выгрузка модели сбрасывает записи
	s.markClean("llama")
	if len(s.ctxList()) != 0 {
		t.Fatal("после выгрузки llama кэша нет")
	}
	// и попадает в JSON страницы
	s.ctxTrack.record("big-model", "10.0.0.1", 100)
	if st := s.buildDashStatus(); len(st.LLAMA.Contexts) != 1 {
		t.Fatalf("contexts на странице: %+v", st.LLAMA.Contexts)
	}
}
