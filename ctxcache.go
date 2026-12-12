package main

// Сколько контекста лежит в кэше llama и сколько он «весит».
//
// Длину контекста после запроса прокси знает точно, без запросов к llama: llama-server в
// поле timings отдаёт cache_n (токены, взятые из кэша), prompt_n (дообработанный хвост) и
// predicted_n (сгенерировано), их сумма и есть число токенов в слоте после ответа. Вес в байтах
// из них получается умножением на размер одного токена для модели (llama.kv_kb_per_token):
// прокси не может измерить его сам, а он зависит от модели и типа кэша.
//
// Значения «по последним запросам»: llama не говорит, какой слот чей, поэтому запись ведётся
// на пару модель + клиент. При выгрузке модели записи сбрасываются.

import (
	"sort"
	"strings"
	"sync"
	"time"
)

type ctxEntry struct {
	Model  string
	Client string
	Tokens int
	At     time.Time
}

type ctxTracker struct {
	mu sync.Mutex
	m  map[string]*ctxEntry
}

const (
	ctxMaxEntries = 8
	ctxMaxAge     = 12 * time.Hour
)

func (c *ctxTracker) record(model, client string, tokens int) {
	if tokens <= 0 {
		return
	}
	if model == "" {
		model = "?"
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.m == nil {
		c.m = map[string]*ctxEntry{}
	}
	c.m[model+"\x00"+client] = &ctxEntry{Model: model, Client: client, Tokens: tokens, At: time.Now()}
	// не даём таблице расти: оставляем самые свежие
	if len(c.m) > 4*ctxMaxEntries {
		c.trimLocked()
	}
}

func (c *ctxTracker) trimLocked() {
	es := make([]*ctxEntry, 0, len(c.m))
	for _, e := range c.m {
		es = append(es, e)
	}
	sort.Slice(es, func(i, j int) bool { return es[i].At.After(es[j].At) })
	c.m = map[string]*ctxEntry{}
	for i, e := range es {
		if i >= ctxMaxEntries || time.Since(e.At) > ctxMaxAge {
			break
		}
		c.m[e.Model+"\x00"+e.Client] = e
	}
}

// clear — модель выгружена или убита: кэш пропал.
func (c *ctxTracker) clear() {
	c.mu.Lock()
	c.m = nil
	c.mu.Unlock()
}

// dropOtherModels — запустилась другая модель: router (при --models-max 1) выгрузил прежнюю.
func (c *ctxTracker) dropOtherModels(model string) {
	if model == "" {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	for k, e := range c.m {
		if e.Model != model {
			delete(c.m, k)
		}
	}
}

// list — записи от свежих к старым (не старше 12 часов, не больше 8).
func (c *ctxTracker) list() []ctxEntry {
	c.mu.Lock()
	defer c.mu.Unlock()
	out := make([]ctxEntry, 0, len(c.m))
	for _, e := range c.m {
		if time.Since(e.At) <= ctxMaxAge {
			out = append(out, *e)
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].At.After(out[j].At) })
	if len(out) > ctxMaxEntries {
		out = out[:ctxMaxEntries]
	}
	return out
}

// lookupByModel ищет значение для модели: точное имя, затем без учёта регистра (имя из
// kvcalc.py берётся из файла и может отличаться регистром от секции models.ini), затем "*".
func lookupByModel(m map[string]float64, model string) (float64, bool) {
	if v, ok := m[model]; ok && v > 0 {
		return v, true
	}
	for k, v := range m {
		if v > 0 && k != "*" && strings.EqualFold(k, model) {
			return v, true
		}
	}
	if v, ok := m["*"]; ok && v > 0 {
		return v, true
	}
	return 0, false
}

// kvKBPerToken — размер одного токена контекста в КБ для модели: своя запись, затем "*".
func (s *Server) kvKBPerToken(model string) (float64, bool) {
	return lookupByModel(s.Config.LLAMA.KVKBPerToken, model)
}

// kvFixedMB — постоянная часть кэша одного диалога в МБ (0, если не задана).
func (s *Server) kvFixedMB(model string) float64 {
	v, _ := lookupByModel(s.Config.LLAMA.KVFixedMB, model)
	return v
}

type dashCtx struct {
	Model  string `json:"model"`
	Client string `json:"client,omitempty"`
	Name   string `json:"client_name,omitempty"`
	Tokens int    `json:"tokens"`
	SizeMB *int   `json:"size_mb,omitempty"` // оценка; только если задан llama.kv_kb_per_token
	AgeSec int    `json:"age_sec"`
}

func (s *Server) ctxList() []dashCtx {
	es := s.ctxTrack.list()
	out := make([]dashCtx, 0, len(es))
	for _, e := range es {
		d := dashCtx{Model: e.Model, Client: e.Client, Name: s.clientName(e.Client),
			Tokens: e.Tokens, AgeSec: int(time.Since(e.At).Seconds())}
		kb, okKB := s.kvKBPerToken(e.Model)
		fixed := s.kvFixedMB(e.Model)
		if okKB || fixed > 0 {
			mb := int(float64(e.Tokens)*kb/1024 + fixed + 0.5)
			d.SizeMB = &mb
		}
		out = append(out, d)
	}
	return out
}
