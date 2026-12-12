package main

import (
	"bytes"
	"context"
	"io"
	"log"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

func TestRequestModel(t *testing.T) {
	big := `{"messages":[{"role":"user","content":"` + strings.Repeat("x", 100000) + `"}],"stream":true,"model":"abc"}`
	cases := map[string]string{
		`{"model":"m1","a":1}`:    "m1",
		big:                       "abc",
		`{"a":{"model":"inner"}}`: "",
		`not json`:                "",
		`{"model":5}`:             "",
		`[{"model":"x"}]`:         "",
	}
	for in, want := range cases {
		if got := requestModel([]byte(in)); got != want {
			t.Errorf("%.40q -> %q, want %q", in, got, want)
		}
	}
}

func TestParseINI(t *testing.T) {
	def, m := parseParallelINI("testdata/models.ini")
	if def != 1 {
		t.Fatalf("defaults=%d", def)
	}
	if m["big-model"] != 2 {
		t.Fatalf("big: %v", m)
	}
	if m["small-model"] != 1 || m["embed-model"] != 1 {
		t.Fatalf("inherit: %v", m)
	}
	if stripINIComment("2 # много") != "2" || stripINIComment("a#b") != "a#b" {
		t.Fatal("comment")
	}
	ini := newModelsINI("testdata/models.ini")
	if ini.parallelFor("BIG-model") != 2 {
		t.Fatal("case-insensitive")
	}
	if ini.parallelFor("unknown") != 1 || ini.parallelFor("") != 1 {
		t.Fatal("unknown")
	}
	var nilIni *modelsINI
	if nilIni.parallelFor("x") != 1 {
		t.Fatal("nil")
	}
}

func newTask(service, model string) *Task {
	ctx, cancel := context.WithCancel(context.Background())
	return &Task{Service: service, Model: model, Ctx: ctx, Cancel: cancel,
		Turn: make(chan struct{}), Done: make(chan struct{})}
}

// regTask — задача, зарегистрированная в реестре (как в настоящем обработчике).
func regTask(s *Server, service, model, id string, state int32) *Task {
	t := newTask(service, model)
	t.ID, t.Client = id, "10.0.0.9"
	t.EnqueuedAt = time.Now()
	t.state.Store(state)
	s.register(t)
	return t
}

func isClosed(c chan struct{}) bool {
	select {
	case <-c:
		return true
	default:
		return false
	}
}

func waitFor(t *testing.T, what string, cond func() bool) {
	t.Helper()
	for i := 0; i < 200; i++ {
		if cond() {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatalf("не дождались: %s", what)
}

func TestAdmit(t *testing.T) {
	cfg := &Config{}
	cfg.LLAMA.ModelsINI = "testdata/models.ini"
	applyDefaults(cfg)
	s := NewServer(cfg)
	const big = "big-model"

	// Идёт один запрос к большой модели (parallel=2).
	s.activeService, s.activeReady, s.llamaInflight, s.llamaModel = "llama", true, 1, big

	// 1) второй запрос к той же модели присоединяется сразу
	b := newTask("llama", big)
	if !s.admit(b) || !isClosed(b.Turn) || s.llamaInflight != 2 {
		t.Fatalf("join failed: inflight=%d", s.llamaInflight)
	}

	// 2) третий — слотов нет, ждёт
	c := newTask("llama", big)
	res := make(chan bool, 1)
	go func() { res <- s.admit(c) }()
	time.Sleep(100 * time.Millisecond)
	if isClosed(c.Turn) {
		t.Fatal("третий не должен был стартовать")
	}
	// b закончился -> слот освободился -> c стартует
	close(b.Done)
	waitFor(t, "c joined", func() bool { return isClosed(c.Turn) })
	if !<-res {
		t.Fatal("admit(c) должен вернуть true")
	}

	// 3) запрос к другой модели и ComfyUI ждут полного освобождения
	d := newTask("llama", "small-model")
	resD := make(chan bool, 1)
	go func() { resD <- s.admit(d) }()
	time.Sleep(100 * time.Millisecond)
	if isClosed(d.Turn) {
		t.Fatal("другая модель не должна присоединяться")
	}
	// все идущие заканчиваются -> admit вернул false (можно готовить GPU обычным путём)
	close(c.Done)
	s.mu.Lock()
	// a (первый, "запущенный вручную") тоже завершается
	s.llamaInflight--
	s.cond.Broadcast()
	s.mu.Unlock()
	waitFor(t, "d released", func() bool {
		select {
		case v := <-resD:
			return !v
		default:
			return false
		}
	})
	if isClosed(d.Turn) {
		t.Fatal("для обычного пути Turn закрывает воркер, а не admit")
	}

	// 4) клиент ушёл во время ожидания
	s.mu.Lock()
	s.llamaInflight, s.llamaModel = 1, big
	s.mu.Unlock()
	e := newTask("comfyui", "")
	resE := make(chan bool, 1)
	go func() { resE <- s.admit(e) }()
	time.Sleep(50 * time.Millisecond)
	e.Cancel()
	select {
	case v := <-resE:
		if !v {
			t.Fatal("ушедший клиент: admit должен вернуть true (пропустить задачу)")
		}
	case <-time.After(2 * time.Second):
		t.Fatal("ожидание не прервалось после ухода клиента")
	}
}

func TestMemIdleProtect(t *testing.T) {
	// crit=512, порог простоя по умолчанию 256
	if !memIdleProtect(400, 512, 0) {
		t.Fatal("400 МБ при простое: модель щадим")
	}
	if memIdleProtect(200, 512, 0) {
		t.Fatal("200 МБ при простое: уже последний рубеж, выгружаем")
	}
	if !memIdleProtect(50, 512, -1) {
		t.Fatal("-1: при простое не трогаем никогда")
	}
	if memIdleProtect(900, 512, 1000) {
		t.Fatal("свой порог 1000: 900 МБ — выгружаем")
	}
}

func TestWaitDoneOrLimit(t *testing.T) {
	cfg := &Config{}
	applyDefaults(cfg)
	s := NewServer(cfg)

	// 1) предел истёк, но очередь пуста: задачу не трогаем
	a := newTask("llama", "m")
	got := make(chan bool, 1)
	go func() { got <- s.waitDoneOrLimit(a, 50*time.Millisecond) }()
	time.Sleep(400 * time.Millisecond)
	if a.Ctx.Err() != nil {
		t.Fatal("задачу прервали, хотя за ней никто не ждёт")
	}
	// 2) пришёл второй в очередь: теперь прерываем
	q1 := regTask(s, "llama", "m", "q1", stQueued)
	s.taskQueue <- q1
	waitFor(t, "cancel after contention", func() bool { return a.Ctx.Err() != nil })
	close(a.Done)
	if !<-got {
		t.Fatal("должно вернуться true (прервали принудительно)")
	}

	// 3) задача сама закончилась — без вмешательства
	b := newTask("llama", "m")
	go func() { time.Sleep(20 * time.Millisecond); close(b.Done) }()
	if s.waitDoneOrLimit(b, time.Hour) {
		t.Fatal("false ожидался")
	}

	// 4) воркер держит ждущего в admit() — это тоже «кто-то ждёт»
	for len(s.taskQueue) > 0 {
		<-s.taskQueue
	}
	s.unregister(q1)
	if s.someoneWaits() {
		t.Fatal("очередь пуста")
	}
	held := regTask(s, "llama", "m", "h1", stWaiting)
	if !s.someoneWaits() {
		t.Fatal("ждущий в admit должен считаться")
	}
	s.unregister(held)
}

func TestBackendErrorLogged(t *testing.T) {
	var buf bytes.Buffer
	log.SetOutput(&buf)
	defer log.SetOutput(os.Stderr)

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(500)
		w.Write([]byte(`{"error":{"code":500,"message":"Compute error.","type":"server_error"}}`))
	}))
	defer srv.Close()
	u, _ := url.Parse(srv.URL)
	host, port, _ := net.SplitHostPort(u.Host)

	cfg := &Config{}
	cfg.LLAMA.Host, cfg.LLAMA.Port = host, port
	applyDefaults(cfg)
	s := NewServer(cfg)
	task := newTask("llama", "big-model")
	task.Path, task.Body = "/v1/chat/completions", []byte(`{}`)
	rec := httptest.NewRecorder()
	task.W = rec
	if code := s.execBackend(task); code != 500 || rec.Code != 500 {
		t.Fatalf("status passthrough: %d / %d", code, rec.Code)
	}
	out := buf.String()
	if !strings.Contains(out, "HTTP 500") || !strings.Contains(out, "Compute error") {
		t.Fatalf("в логе нет причины ошибки:\n%s", out)
	}
}

func TestNoJoinWhenRAMLow(t *testing.T) {
	// контроль: с выключенной проверкой ОЗУ (-1) тот же запрос присоединяется сразу
	ctl := &Config{}
	ctl.LLAMA.ModelsINI = "testdata/models.ini"
	ctl.GPU.MinAvailableMB = -1
	applyDefaults(ctl)
	sc := NewServer(ctl)
	sc.activeService, sc.activeReady, sc.llamaInflight, sc.llamaModel = "llama", true, 1, "big-model"
	if !sc.admit(newTask("llama", "big-model")) {
		t.Fatal("контроль: без проверки ОЗУ запрос должен присоединиться")
	}

	cfg := &Config{}
	cfg.LLAMA.ModelsINI = "testdata/models.ini"
	cfg.GPU.MinAvailableMB = 1 << 30 // заведомо больше любой свободной ОЗУ
	applyDefaults(cfg)
	s := NewServer(cfg)
	const big = "big-model"
	s.activeService, s.activeReady, s.llamaInflight, s.llamaModel = "llama", true, 1, big

	b := newTask("llama", big)
	res := make(chan bool, 1)
	go func() { res <- s.admit(b) }()
	time.Sleep(300 * time.Millisecond)
	if isClosed(b.Turn) {
		t.Fatal("при нехватке ОЗУ запрос не должен был присоединиться к идущим")
	}
	// идущий запрос закончился -> ждущий получает обычный путь (false), без зависания
	s.mu.Lock()
	s.llamaInflight = 0
	s.cond.Broadcast()
	s.mu.Unlock()
	select {
	case v := <-res:
		if v {
			t.Fatal("ожидался false (обычная подготовка GPU)")
		}
	case <-time.After(3 * time.Second):
		t.Fatal("ожидание не завершилось")
	}
}

func TestLoggingMWDiagnostics(t *testing.T) {
	var buf bytes.Buffer
	log.SetOutput(&buf)
	defer log.SetOutput(os.Stderr)
	old := slowBypassThreshold
	slowBypassThreshold = 30 * time.Millisecond
	defer func() { slowBypassThreshold = old }()
	logRequests.Store(true)

	slow := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		time.Sleep(80 * time.Millisecond)
		w.Write([]byte("ok"))
	})
	h := loggingMW("LLAMA", slow)

	// GET мимо очереди, долгий -> попадает в лог
	req := httptest.NewRequest("GET", "/v1/models", nil)
	req.RemoteAddr = "172.17.0.3:5555"
	h.ServeHTTP(httptest.NewRecorder(), req)
	if !strings.Contains(buf.String(), "МИМО очереди") || !strings.Contains(buf.String(), "172.17.0.3") || !strings.Contains(buf.String(), "HTTP 200") {
		t.Fatalf("нет записи о медленном запросе мимо очереди:\n%s", buf.String())
	}
	buf.Reset()

	// долгоживущий поток событий — не считается зависшим
	h.ServeHTTP(httptest.NewRecorder(), httptest.NewRequest("GET", "/models/sse", nil))
	if strings.Contains(buf.String(), "МИМО") {
		t.Fatalf("SSE не должен попадать в лог зависших:\n%s", buf.String())
	}

	// POST в очередь: строка REQ содержит адрес клиента
	req = httptest.NewRequest("POST", "/v1/chat/completions", nil)
	req.RemoteAddr = "127.0.0.1:4444"
	h.ServeHTTP(httptest.NewRecorder(), req)
	if !strings.Contains(buf.String(), "[LLAMA REQ] POST /v1/chat/completions от 127.0.0.1:4444") {
		t.Fatalf("в REQ нет адреса клиента:\n%s", buf.String())
	}
}

func TestStreamResumeLogged(t *testing.T) {
	var buf bytes.Buffer
	log.SetOutput(&buf)
	defer log.SetOutput(os.Stderr)
	logRequests.Store(true)
	h := loggingMW("LLAMA", http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {}))
	for _, p := range []string{"/v1/stream/abc", "/v1/streams/lookup"} {
		req := httptest.NewRequest("GET", p, nil)
		req.RemoteAddr = "10.0.0.5:1"
		h.ServeHTTP(httptest.NewRecorder(), req)
		if !strings.Contains(buf.String(), "[LLAMA REQ] GET "+p+" от 10.0.0.5:1") {
			t.Fatalf("запрос %s не залогирован:\n%s", p, buf.String())
		}
	}
	buf.Reset()
	h.ServeHTTP(httptest.NewRecorder(), httptest.NewRequest("GET", "/props", nil))
	if buf.Len() != 0 {
		t.Fatalf("/props не должен логироваться:\n%s", buf.String())
	}
}

func TestQueueLenCountsWaiterHeldByWorker(t *testing.T) {
	cfg := &Config{}
	applyDefaults(cfg)
	s := NewServer(cfg)
	if s.queueLen() != 0 {
		t.Fatal("пусто")
	}
	regTask(s, "llama", "m", "a", stQueued)
	regTask(s, "llama", "m", "b", stWaiting) // воркер держит ещё одну в admit()
	regTask(s, "llama", "m", "c", stRunning) // идущая в очередь не считается
	if s.queueLen() != 2 {
		t.Fatalf("queueLen=%d, ждали 2", s.queueLen())
	}
	st := s.buildDashStatus()
	if st.QueueSize != 2 || len(st.Tasks) != 3 {
		t.Fatalf("на странице queue_size=%d, задач %d (ждали 2 и 3)", st.QueueSize, len(st.Tasks))
	}
	if st.Tasks[0].ID != "c" || st.Tasks[0].State != "running" {
		t.Fatalf("первой должна идти выполняющаяся: %+v", st.Tasks)
	}
}

func TestCancelTask(t *testing.T) {
	cfg := &Config{}
	applyDefaults(cfg)
	s := NewServer(cfg)

	w := regTask(s, "llama", "m", "w1", stWaiting)
	if code, _ := s.cancelTask("w1", "test"); code != 200 || w.Ctx.Err() == nil || !w.kicked.Load() {
		t.Fatalf("ждущую задачу llama надо снять: code=%d", code)
	}
	r := regTask(s, "llama", "m", "r1", stRunning)
	if code, _ := s.cancelTask("r1", "test"); code != 200 || r.Ctx.Err() == nil {
		t.Fatalf("идущий запрос llama можно остановить: code=%d", code)
	}
	cq := regTask(s, "comfyui", "", "c1", stQueued)
	if code, _ := s.cancelTask("c1", "test"); code != 200 || cq.Ctx.Err() == nil {
		t.Fatalf("ComfyUI из очереди снимается: code=%d", code)
	}
	cr := regTask(s, "comfyui", "", "c2", stRunning)
	// ComfyUI не запущен (в тесте порт никто не слушает): честная ошибка 502, задача не помечена снятой
	if code, _ := s.cancelTask("c2", "test"); code != 502 || cr.kicked.Load() {
		t.Fatalf("при недоступном ComfyUI остановка должна давать 502: code=%d", code)
	}
	if code, _ := s.cancelTask("nope", "test"); code != 404 {
		t.Fatalf("неизвестная задача: %d", code)
	}
	for _, d := range s.listTasks() {
		if d.ID == "c2" && !d.CanCancel {
			t.Fatal("у идущей задачи ComfyUI теперь есть кнопка «Остановить»")
		}
	}
}

// fakeComfy — подставной ComfyUI: /queue показывает идущую генерацию, пока ей не пришёл /interrupt.
type fakeComfy struct {
	mu        sync.Mutex
	running   bool
	obeyStop  bool // /interrupt реально останавливает генерацию
	calls     []string
	interrupt []string // тела /interrupt
	deleted   []string // тела POST /queue
}

func newFakeComfy(t *testing.T, obeyStop bool) (*fakeComfy, string, string) {
	t.Helper()
	f := &fakeComfy{running: true, obeyStop: obeyStop}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		f.mu.Lock()
		defer f.mu.Unlock()
		f.calls = append(f.calls, r.Method+" "+r.URL.Path)
		switch {
		case r.Method == "GET" && r.URL.Path == "/queue":
			run := "[]"
			if f.running {
				run = `[[1,"pid-1",{},{},[]]]`
			}
			w.Write([]byte(`{"queue_running":` + run + `,"queue_pending":[]}`))
		case r.Method == "POST" && r.URL.Path == "/interrupt":
			f.interrupt = append(f.interrupt, string(body))
			if f.obeyStop {
				f.running = false
			}
			w.Write([]byte(`{}`))
		case r.Method == "POST" && r.URL.Path == "/queue":
			f.deleted = append(f.deleted, string(body))
			w.Write([]byte(`{}`))
		default:
			w.Write([]byte(`{"prompt_id":"pid-1"}`))
		}
	}))
	t.Cleanup(srv.Close)
	h, p, _ := net.SplitHostPort(strings.TrimPrefix(srv.URL, "http://"))
	return f, h, p
}

func TestStopRunningComfyUI(t *testing.T) {
	f, host, port := newFakeComfy(t, true)
	cfg := &Config{}
	cfg.ComfyUI.Host, cfg.ComfyUI.Port = host, port
	cfg.Queue.PollInterval = 1
	applyDefaults(cfg)
	s := NewServer(cfg)

	// настоящая задача ComfyUI: runComfyTask отправляет prompt и ждёт, пока ComfyUI освободится
	task := newTask("comfyui", "")
	task.ID, task.PromptID, task.Path, task.Body = "c9", "pid-1", "/prompt", []byte(`{"prompt":{}}`)
	task.W = httptest.NewRecorder()
	task.EnqueuedAt = time.Now()
	s.register(task)
	close(task.Turn)
	task.state.Store(stRunning)
	go s.runComfyTask(task)
	waitFor(t, "ComfyUI видит идущую генерацию", func() bool {
		f.mu.Lock()
		defer f.mu.Unlock()
		for _, c := range f.calls {
			if c == "GET /queue" {
				return true
			}
		}
		return false
	})

	if code, msg := s.cancelTask("c9", "test"); code != 200 {
		t.Fatalf("остановка: %d %s", code, msg)
	}
	select {
	case <-task.Done:
	case <-time.After(5 * time.Second):
		t.Fatal("слот не освободился после остановки")
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	if len(f.interrupt) != 1 || !strings.Contains(f.interrupt[0], `"prompt_id":"pid-1"`) {
		t.Fatalf("/interrupt должен получить prompt_id: %v", f.interrupt)
	}
	if len(f.deleted) != 1 || !strings.Contains(f.deleted[0], "pid-1") {
		t.Fatalf("задача должна быть убрана и из очереди ComfyUI: %v", f.deleted)
	}
	for _, c := range f.calls {
		if c == "POST /free" {
			t.Fatal("при штатной остановке модели выгружать не нужно")
		}
	}
	if !task.kicked.Load() {
		t.Fatal("задача должна быть помечена снятой вручную")
	}
}

func TestStopComfyUIFallsBackToForce(t *testing.T) {
	// ComfyUI «не слушается» /interrupt: через comfyStopGrace задачу прерываем принудительно
	_, host, port := newFakeComfy(t, false)
	old := comfyStopGrace
	comfyStopGrace = 150 * time.Millisecond
	defer func() { comfyStopGrace = old }()

	cfg := &Config{}
	cfg.ComfyUI.Host, cfg.ComfyUI.Port = host, port
	applyDefaults(cfg)
	s := NewServer(cfg)
	task := regTask(s, "comfyui", "", "c8", stRunning)
	task.PromptID = "pid-1"
	if code, _ := s.cancelTask("c8", "test"); code != 200 {
		t.Fatalf("остановка: %d", code)
	}
	if task.Ctx.Err() != nil {
		t.Fatal("сразу после запроса принуждать рано: ждём, пока ComfyUI сам освободится")
	}
	waitFor(t, "принудительное прерывание", func() bool { return task.Ctx.Err() != nil })
}

func TestCancelEndpointGuards(t *testing.T) {
	cfg := &Config{}
	applyDefaults(cfg)
	s := NewServer(cfg)
	regTask(s, "llama", "m", "x1", stQueued)

	do := func(method, ctype, hdr, body string) int {
		req := httptest.NewRequest(method, "/api/queue/cancel", strings.NewReader(body))
		if ctype != "" {
			req.Header.Set("Content-Type", ctype)
		}
		if hdr != "" {
			req.Header.Set("X-GPU-Router", hdr)
		}
		rec := httptest.NewRecorder()
		s.handleCancel(rec, req)
		return rec.Code
	}
	if c := do("GET", "", "", ""); c != 405 {
		t.Fatalf("GET: %d", c)
	}
	// «простой» кросс-сайтовый POST (форма): нет ни JSON, ни своего заголовка
	if c := do("POST", "text/plain", "", `{"id":"x1"}`); c != 403 {
		t.Fatalf("без заголовков: %d", c)
	}
	if c := do("POST", "application/json", "", `{"id":"x1"}`); c != 403 {
		t.Fatalf("без X-GPU-Router: %d", c)
	}
	if c := do("POST", "application/json", "1", `{}`); c != 400 {
		t.Fatalf("без id: %d", c)
	}
	if c := do("POST", "application/json", "1", `{"id":"x1"}`); c != 200 {
		t.Fatalf("штатный вызов: %d", c)
	}
	no := false
	s.Config.Dashboard.AllowCancel = &no
	regTask(s, "llama", "m", "x2", stQueued)
	if c := do("POST", "application/json", "1", `{"id":"x2"}`); c != 403 {
		t.Fatalf("при allow_cancel=false: %d", c)
	}
}

func TestKickedClientGetsError(t *testing.T) {
	cfg := &Config{}
	applyDefaults(cfg)
	s := NewServer(cfg) // воркера нет: задача так и лежит в очереди
	h := loggingMW("LLAMA", s.gpuTask("llama"))

	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{"model":"m"}`))
	req.RemoteAddr = "192.168.1.5:1234"
	rec := httptest.NewRecorder()
	finished := make(chan struct{})
	go func() { h.ServeHTTP(rec, req); close(finished) }()

	waitFor(t, "task registered", func() bool { return len(s.listTasks()) == 1 })
	ts := s.listTasks()
	if ts[0].State != "queued" || ts[0].Client != "192.168.1.5" || ts[0].Model != "m" {
		t.Fatalf("карточка задачи: %+v", ts[0])
	}
	if code, _ := s.cancelTask(ts[0].ID, "test"); code != 200 {
		t.Fatalf("cancel: %d", code)
	}
	select {
	case <-finished:
	case <-time.After(2 * time.Second):
		t.Fatal("обработчик не завершился после снятия")
	}
	if rec.Code != 503 || !strings.Contains(rec.Body.String(), "снят") {
		t.Fatalf("клиент должен получить понятную ошибку: %d %s", rec.Code, rec.Body.String())
	}
	if len(s.listTasks()) != 0 || s.queueLen() != 0 {
		t.Fatal("после снятия задача должна пропасть из реестра")
	}
}

func TestAppFromUA(t *testing.T) {
	cases := map[string]string{
		"Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/120": "browser",
		"Python/3.11 aiohttp/3.9.5":                                     "aiohttp",
		"python-httpx/0.27.0":                                           "python-httpx",
		"curl/8.5.0":                                                    "curl",
		"OpenAI/Python 1.30.1":                                          "openai",
		"MyAgent/2.1 (linux)":                                           "MyAgent",
		"":                                                              "",
	}
	for ua, want := range cases {
		if got := appFromUA(ua); got != want {
			t.Errorf("%q -> %q, want %q", ua, got, want)
		}
	}
	if len(clipUA(strings.Repeat("x", 500))) != 160 || clipUA("a\x00b\nc") != "abc" {
		t.Error("clipUA")
	}
}

func TestClientNames(t *testing.T) {
	no := false
	cfg := &Config{}
	cfg.Dashboard.ResolveHostnames = &no
	cfg.Dashboard.Clients = map[string]string{
		"192.168.1.77":   "Desktop PC",
		"192.168.1.0/24": "LAN",
		"172.17.0.0/16":  "Docker",
		"172.17.0.3":     "Open WebUI",
		"bad-entry":      "ignored",
	}
	applyDefaults(cfg)
	s := NewServer(cfg)
	want := map[string]string{
		"192.168.1.77": "Desktop PC", // точный адрес важнее подсети
		"192.168.1.10": "LAN",        // подсеть
		"172.17.0.3":   "Open WebUI", // точный важнее /16
		"172.17.0.9":   "Docker",     // /16
		"10.1.2.3":     "",           // не знаем (DNS выключен)
		"not-an-ip":    "",
	}
	for ip, name := range want {
		if got := s.clientName(ip); got != name {
			t.Errorf("%s -> %q, want %q", ip, got, name)
		}
	}
	// карточка задачи содержит название, приложение и путь
	tk := regTask(s, "llama", "m", "n1", stQueued)
	tk.Client, tk.UA, tk.Path = "172.17.0.3", "Python/3.11 aiohttp/3.9", "/v1/chat/completions"
	for _, d := range s.listTasks() {
		if d.ID == "n1" && (d.Name != "Open WebUI" || d.App != "aiohttp" || d.Path != "/v1/chat/completions") {
			t.Fatalf("карточка: %+v", d)
		}
	}
}

func TestDockerNames(t *testing.T) {
	dir := t.TempDir()
	sock := filepath.Join(dir, "d.sock")
	ln, err := net.Listen("unix", sock)
	if err != nil {
		t.Skip("unix-сокеты недоступны:", err)
	}
	var mu sync.Mutex
	body := `[
	 {"Names":["/stack-open-webui-1"],"Labels":{"com.docker.compose.service":"open-webui"},"NetworkSettings":{"Networks":{"n":{"IPAddress":"172.20.0.5"}}}},
	 {"Names":["/plain"],"Labels":{},"NetworkSettings":{"Networks":{"n":{"IPAddress":"172.20.0.9"}}}},
	 {"Names":["/host-net"],"Labels":{},"NetworkSettings":{"Networks":{"host":{"IPAddress":""}}}}
	]`
	srv := &http.Server{Handler: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/containers/json" || r.Method != "GET" {
			http.NotFound(w, r)
			return
		}
		mu.Lock()
		defer mu.Unlock()
		w.Write([]byte(body))
	})}
	go srv.Serve(ln)
	defer srv.Close()

	oldMiss := dockerMissWait
	dockerMissWait = 30 * time.Millisecond
	defer func() { dockerMissWait = oldMiss }()

	no := false
	cfg := &Config{}
	cfg.Dashboard.DockerSocket = sock
	cfg.Dashboard.ResolveHostnames = &no
	cfg.Dashboard.Clients = map[string]string{"172.20.0.0/16": "Docker", "172.20.0.9": "Закреплённое"}
	applyDefaults(cfg)
	s := NewServer(cfg)

	// до первого ответа Docker — название подсети; затем имя сервиса из compose
	waitFor(t, "compose service name", func() bool { return s.clientName("172.20.0.5") == "open-webui" })
	// точный адрес из конфига важнее Docker
	if got := s.clientName("172.20.0.9"); got != "Закреплённое" {
		t.Fatalf("точный адрес из конфига должен побеждать: %q", got)
	}
	// неизвестный контейнер: подсеть
	if got := s.clientName("172.20.0.77"); got != "Docker" {
		t.Fatalf("неизвестный адрес: %q", got)
	}
	// контейнер пересоздали, адрес поменялся: новый адрес подхватывается сам
	mu.Lock()
	body = strings.ReplaceAll(body, "172.20.0.5", "172.20.0.44")
	mu.Unlock()
	waitFor(t, "new address picked up", func() bool { return s.clientName("172.20.0.44") == "open-webui" })

	// Docker недоступен: без паники, остаётся подсеть
	cfg2 := &Config{}
	cfg2.Dashboard.DockerSocket = filepath.Join(dir, "nope.sock")
	cfg2.Dashboard.ResolveHostnames = &no
	cfg2.Dashboard.Clients = map[string]string{"172.20.0.0/16": "Docker"}
	applyDefaults(cfg2)
	s2 := NewServer(cfg2)
	for i := 0; i < 3; i++ {
		if got := s2.clientName("172.20.0.5"); got != "Docker" {
			t.Fatalf("без Docker должна остаться подсеть: %q", got)
		}
		time.Sleep(60 * time.Millisecond)
	}
}

func hotServer(t *testing.T, hold, maxWait int) *Server {
	t.Helper()
	cfg := &Config{}
	cfg.Queue.LlamaHold, cfg.Queue.ComfyMaxWait = hold, maxWait
	cfg.LLAMA.ModelsINI = "testdata/models.ini"
	applyDefaults(cfg)
	s := NewServer(cfg)
	s.dirty["llama"] = true
	s.lastUsed["llama"] = time.Now() // llama только что работала: «горячая»
	// с llama недавно работал ДРУГОЙ клиент (задачи ComfyUI в тестах приходят с 10.0.0.9)
	s.touchLlamaClient("10.0.0.7")
	return s
}

func TestHoldLetsLlamaOvertakeComfy(t *testing.T) {
	s := hotServer(t, 60, 3600)

	c := regTask(s, "comfyui", "", "c1", stQueued)
	l := regTask(s, "llama", "big-model", "l1", stQueued)
	s.taskQueue <- c
	s.taskQueue <- l

	// ComfyUI стояла первой, но llama горячая: вперёд идёт запрос llama
	if got := s.nextTask(); got != l {
		t.Fatalf("первым должен идти запрос llama, а не %s", got.ID)
	}
	l.state.Store(stRunning) // воркер выдал ей GPU
	if !c.held.Load() || c.reason.Load() != reasonHold || c.state.Load() != stWaiting {
		t.Fatalf("ComfyUI должна быть отложена удержанием: held=%v reason=%d", c.held.Load(), c.reason.Load())
	}
	// отложенная ComfyUI не считается «ждущей» для таймаутов, но в очереди на странице видна
	if s.someoneWaits() {
		t.Fatal("удержанная ComfyUI не должна обрывать запросы llama по таймаутам")
	}
	if s.queueLen() != 1 {
		t.Fatalf("queueLen=%d: отложенная задача должна быть видна в очереди", s.queueLen())
	}
	if ts := s.listTasks(); len(ts) != 2 {
		t.Fatalf("задач на странице: %d", len(ts))
	} else {
		for _, d := range ts {
			if d.ID == "c1" && (d.Reason != "hold" || d.ReasonSec < 3590) {
				t.Fatalf("причина ожидания на странице: %+v", d)
			}
		}
	}

	// llama остыла (не работала дольше удержания): отложенная ComfyUI получает GPU
	s.mu.Lock()
	s.lastUsed["llama"] = time.Now().Add(-61 * time.Second)
	s.mu.Unlock()
	done := make(chan *Task, 1)
	go func() { done <- s.nextTask() }()
	select {
	case got := <-done:
		if got != c || c.held.Load() || c.reason.Load() != reasonNone {
			t.Fatalf("ожидалась ComfyUI c1 без метки удержания, получили %v", got.ID)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("отложенная ComfyUI не получила GPU после остывания llama")
	}
}

func TestHoldCapIsHardLimit(t *testing.T) {
	s := hotServer(t, 600, 3600)
	// ComfyUI ждёт уже больше предела: удержание её больше не задерживает, хоть llama и горячая
	c := regTask(s, "comfyui", "", "c1", stQueued)
	c.EnqueuedAt = time.Now().Add(-3700 * time.Second)
	s.taskQueue <- c
	done := make(chan *Task, 1)
	go func() { done <- s.nextTask() }()
	select {
	case got := <-done:
		if got != c || c.held.Load() {
			t.Fatal("после предела ожидания ComfyUI должна идти без удержания")
		}
	case <-time.After(2 * time.Second):
		t.Fatal("предел ожидания не сработал")
	}

	// у отложенной задачи остаток до предела уменьшается и не уходит в минус
	c2 := regTask(s, "comfyui", "", "c2", stQueued)
	c2.EnqueuedAt = time.Now().Add(-3000 * time.Second)
	if left, capped := s.capLeft(c2); !capped || left > 601*time.Second || left < 590*time.Second {
		t.Fatalf("capLeft=%v", left)
	}
	// comfy_max_wait: -1 = предела нет
	s.Config.Queue.ComfyMaxWait = -1
	if _, capped := s.capLeft(c2); capped {
		t.Fatal("при -1 предела быть не должно")
	}
}

func TestHoldDisabledByDefault(t *testing.T) {
	s := hotServer(t, 0, 3600) // llama_hold = 0 — как раньше
	c := regTask(s, "comfyui", "", "c1", stQueued)
	s.taskQueue <- c
	if got := s.nextTask(); got != c || c.held.Load() {
		t.Fatal("без llama_hold ComfyUI не должна откладываться")
	}
	if s.llamaHot() || s.holdLeft() != 0 {
		t.Fatal("llama не может быть «горячей» при выключенном удержании")
	}
}

func TestHoldIgnoresColdLlamaAndInflight(t *testing.T) {
	s := hotServer(t, 60, 3600)
	s.mu.Lock()
	s.lastUsed["llama"] = time.Now().Add(-120 * time.Second)
	s.mu.Unlock()
	if s.llamaHot() {
		t.Fatal("llama простаивает дольше удержания — не горячая")
	}
	s.mu.Lock()
	s.dirty["llama"] = false
	s.lastUsed["llama"] = time.Now()
	s.mu.Unlock()
	if s.llamaHot() {
		t.Fatal("в llama ничего не загружено — держать нечего")
	}
	s.mu.Lock()
	s.llamaInflight = 1
	s.mu.Unlock()
	if !s.llamaHot() {
		t.Fatal("идущий запрос — это всегда «горячая»")
	}
}

func TestDeferredAbandonedIsDropped(t *testing.T) {
	s := hotServer(t, 60, 3600)
	c := regTask(s, "comfyui", "", "c1", stQueued)
	l := regTask(s, "llama", "big-model", "l1", stQueued)
	s.taskQueue <- c
	s.taskQueue <- l
	if s.nextTask() != l {
		t.Fatal("llama должна обогнать")
	}
	c.Cancel() // клиент ComfyUI ушёл, пока она была отложена
	l2 := regTask(s, "llama", "big-model", "l2", stQueued)
	s.taskQueue <- l2
	if got := s.nextTask(); got != l2 || len(s.deferred) != 0 {
		t.Fatalf("ушедшая задача должна быть выброшена из отложенных: deferred=%d", len(s.deferred))
	}
}

func TestAdmitReasons(t *testing.T) {
	cfg := &Config{}
	cfg.LLAMA.ModelsINI = "testdata/models.ini"
	cfg.GPU.MinAvailableMB = -1
	applyDefaults(cfg)
	s := NewServer(cfg)
	const big = "big-model" // parallel=2
	s.activeService, s.activeReady, s.llamaInflight, s.llamaModel = "llama", true, 2, big

	slot := regTask(s, "llama", big, "s1", stQueued)
	go s.admit(slot)
	waitFor(t, "reason slot", func() bool { return slot.reason.Load() == reasonSlot })

	drain := regTask(s, "comfyui", "", "d1", stQueued)
	go s.admit(drain)
	waitFor(t, "reason drain", func() bool { return drain.reason.Load() == reasonDrain })
	if st := s.listTasks(); len(st) != 2 {
		t.Fatalf("задач: %d", len(st))
	}
	// освободилось — причины сняты
	s.mu.Lock()
	s.llamaInflight = 0
	s.cond.Broadcast()
	s.mu.Unlock()
	waitFor(t, "reasons cleared", func() bool { return slot.reason.Load() == reasonNone && drain.reason.Load() == reasonNone })
}

func TestHoldSkippedWhenRequesterIsTheOnlyLlamaClient(t *testing.T) {
	// ComfyUI просит тот же клиент, что работал с llama (агент): он ждёт картинку и новых
	// запросов к llama не пришлёт, поэтому держать GPU незачем
	s := hotServer(t, 300, 3600)
	s.llamaSeen = map[string]time.Time{"10.0.0.9": time.Now()}
	c := regTask(s, "comfyui", "", "c1", stQueued) // клиент 10.0.0.9
	s.taskQueue <- c
	if got := s.nextTask(); got != c || c.held.Load() {
		t.Fatal("запрос ComfyUI от единственного клиента llama не должен ждать удержания")
	}
}

func TestHoldAppliesWhenAnotherClientIsRunning(t *testing.T) {
	s := hotServer(t, 300, 3600)
	s.llamaSeen = map[string]time.Time{} // недавней активности нет, но у другого клиента идёт запрос
	running := regTask(s, "llama", "big-model", "r1", stRunning)
	running.Client = "10.0.0.7"
	s.mu.Lock()
	s.llamaInflight = 1
	s.mu.Unlock()
	c := regTask(s, "comfyui", "", "c1", stQueued)
	if !s.holdWorthwhile(c) {
		t.Fatal("у другого клиента идёт запрос к llama: удержание имеет смысл")
	}
	// тот же клиент: смысла нет
	running.Client = "10.0.0.9"
	if s.holdWorthwhile(c) {
		t.Fatal("идущий запрос от самого просителя удержания не оправдывает")
	}
}

func TestHoldSkipClientsList(t *testing.T) {
	cfg := &Config{}
	cfg.Queue.LlamaHold = 300
	cfg.Queue.HoldSkipClients = []string{"10.0.0.0/24", "192.168.5.5", "garbage"}
	applyDefaults(cfg)
	s := NewServer(cfg)
	s.dirty["llama"] = true
	s.lastUsed["llama"] = time.Now()
	s.touchLlamaClient("172.16.0.1") // другой клиент активен
	for _, c := range []struct {
		ip   string
		skip bool
	}{{"10.0.0.9", true}, {"192.168.5.5", true}, {"10.0.1.9", false}, {"192.168.5.6", false}, {"", false}} {
		if got := s.skipHold(c.ip); got != c.skip {
			t.Errorf("skipHold(%q)=%v, ждали %v", c.ip, got, c.skip)
		}
	}
	task := regTask(s, "comfyui", "", "c1", stQueued)
	task.Client = "10.0.0.9"
	if s.holdWorthwhile(task) {
		t.Fatal("клиент из hold_skip_clients не должен ждать удержания")
	}
	task.Client = "10.0.1.9"
	if !s.holdWorthwhile(task) {
		t.Fatal("клиент вне списка ждёт, пока активен другой клиент llama")
	}
}

func TestLlamaClientRememberedOnFinish(t *testing.T) {
	cfg := &Config{}
	applyDefaults(cfg)
	s := NewServer(cfg)
	s.llamaInflight = 1
	task := newTask("llama", "m")
	task.Client = "10.0.0.42"
	close(task.Done)
	s.watchLlama(task, time.Now(), 0)
	s.mu.Lock()
	_, ok := s.llamaSeen["10.0.0.42"]
	s.mu.Unlock()
	if !ok {
		t.Fatal("после завершения запроса клиент должен считаться недавно работавшим с llama")
	}
}
