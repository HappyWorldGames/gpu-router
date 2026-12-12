package main

// Параллельные запросы к llama.cpp.
//
// Раньше воркер отдавал GPU одной задаче и ждал её конца. Теперь для llama он не ждёт:
// пока у загруженной модели есть свободные слоты (parallel из models.ini), следующие
// запросы к той же модели запускаются рядом. Всё остальное по-прежнему строго по очереди:
//   - запрос к другой модели (router может выгрузить текущую) ждёт, пока все идущие закончат;
//   - ComfyUI ждёт, пока все идущие запросы llama закончат, и только потом получает GPU;
//   - порядок очереди сохраняется: пока первым в очереди стоит «чужой», новые запросы
//     к текущей модели к идущим не присоединяются.

import (
	"bytes"
	"encoding/json"
	"io"
	"log"
	"time"
)

// requestModel достаёт поле "model" верхнего уровня из JSON-тела, не разбирая остальное
// (в теле могут быть мегабайты base64-картинок). Нет поля / не JSON — пустая строка.
func requestModel(body []byte) string {
	dec := json.NewDecoder(bytes.NewReader(body))
	tok, err := dec.Token()
	if err != nil {
		return ""
	}
	if d, ok := tok.(json.Delim); !ok || d != '{' {
		return ""
	}
	for dec.More() {
		kt, err := dec.Token()
		if err != nil {
			return ""
		}
		key, _ := kt.(string)
		if key == "model" {
			var v interface{}
			if dec.Decode(&v) != nil {
				return ""
			}
			name, _ := v.(string)
			return name
		}
		var skip json.RawMessage
		if err := dec.Decode(&skip); err != nil && err != io.EOF {
			return ""
		}
	}
	return ""
}

// inflightNow — сколько запросов llama идёт прямо сейчас (для логов).
func (s *Server) inflightNow() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.llamaInflight
}

// memTooLowToJoin: свободной ОЗУ меньше порога gpu.min_available_mb, поэтому новый
// параллельный запрос к идущим не присоединяем (он будет ждать в очереди). Параллельные
// запросы растят расход памяти (кэш промптов между слотами и т.п.), и без этой проверки
// на пределе ОЗУ они ускоряют путь к аварийной остановке llama.
func (s *Server) memTooLowToJoin() (bool, int) {
	min := s.Config.GPU.MinAvailableMB
	if min <= 0 {
		return false, 0
	}
	avail, err := memAvailableMB()
	if err != nil {
		return false, 0
	}
	return avail < min, avail
}

// someoneWaits — за идущей задачей кто-то ждёт своей очереди: либо лежит в очереди,
// либо воркер уже взял его и держит в admit() (ждёт слот или конец идущих запросов).
func (s *Server) someoneWaits() bool {
	s.tasksMu.Lock()
	defer s.tasksMu.Unlock()
	for _, t := range s.tasks {
		// Задача, которую мы сами придержали ради кэша llama, из-за которой нельзя
		// обрывать чужие запросы по таймаутам: её ожидание добровольное.
		if st := t.state.Load(); (st == stQueued || st == stWaiting) && !t.held.Load() {
			return true
		}
	}
	return false
}

// waitDoneOrLimit ждёт конец задачи. Потолок task_timeout нужен, чтобы зависшая задача
// не вешала очередь, поэтому срабатывает только когда очередь действительно стоит:
// пока за задачей никто не ждёт, она может идти сколько угодно. Возвращает true, если
// задачу пришлось прервать.
func (s *Server) waitDoneOrLimit(t *Task, limit time.Duration) bool {
	timer := time.NewTimer(limit)
	defer timer.Stop()
	select {
	case <-t.Done:
		return false
	case <-timer.C:
	}
	poll := time.NewTicker(2 * time.Second)
	defer poll.Stop()
	for !s.someoneWaits() {
		select {
		case <-t.Done:
			return false
		case <-poll.C:
		}
	}
	log.Printf("[Worker] %s: задача идёт дольше %v, и за ней уже ждут другие — принудительно завершаю",
		s.name(t.Service), limit)
	t.Cancel()
	grace := time.NewTimer(20 * time.Second)
	defer grace.Stop()
	select {
	case <-t.Done:
	case <-grace.C:
		log.Printf("[Worker] %s: обработчик не завершился — иду дальше", s.name(t.Service))
	}
	return true
}

// admit вызывается воркером под управлением очереди для каждой взятой задачи.
// Возвращает true, если задача уже обработана здесь: запущена параллельно с идущими
// (Turn закрыт) или клиент ушёл, пока она ждала. false — llama свободна, можно
// проходить обычную подготовку GPU.
func (s *Server) admit(t *Task) bool {
	stop := make(chan struct{})
	defer close(stop)
	// Будим ожидание: сразу, если клиент ушёл, и раз в 2 с — перепроверить свободную ОЗУ.
	go func() {
		tick := time.NewTicker(2 * time.Second)
		defer tick.Stop()
		for {
			select {
			case <-stop:
				return
			case <-t.Ctx.Done():
			case <-t.Done:
			case <-tick.C:
			}
			s.mu.Lock()
			s.cond.Broadcast()
			s.mu.Unlock()
			if t.abandoned() {
				return
			}
		}
	}()

	s.mu.Lock()
	defer s.mu.Unlock()
	logged := false
	memLogged := false
	for {
		if t.abandoned() {
			t.reason.Store(reasonNone)
			log.Printf("[Queue] %s: клиент ушёл, пропускаем", s.name(t.Service))
			return true
		}
		if s.llamaInflight == 0 {
			t.reason.Store(reasonNone)
			return false
		}
		reason := reasonDrain // по умолчанию: ждёт конца идущих запросов llama
		if t.Service == "llama" && t.Model != "" && t.Model == s.llamaModel {
			limit := s.ini.parallelFor(t.Model)
			s.llamaLimit = limit
			lowRAM, avail := s.memTooLowToJoin()
			if lowRAM && !memLogged {
				memLogged = true
				log.Printf("[Parallel] не присоединяю запрос к идущим: ОЗУ свободно %d МБ < порога %d МБ — жду, пока память освободится",
					avail, s.Config.GPU.MinAvailableMB)
			}
			if s.llamaInflight < limit && !lowRAM {
				s.llamaInflight++
				n := s.llamaInflight
				start := time.Now()
				t.state.Store(stRunning)
				t.reason.Store(reasonNone)
				close(t.Turn)
				go s.watchLlama(t, start, 0)
				log.Printf("[Start] LLAMA — параллельно с идущими (%d из %d слотов), ждал %v, модель %s%s",
					n, limit, time.Since(t.EnqueuedAt).Round(time.Millisecond), t.Model, s.memSuffix())
				return true
			}
			if s.llamaInflight >= limit {
				reason = reasonSlot
			} else if lowRAM {
				reason = reasonMem
			}
		}
		t.reason.Store(reason)
		if !logged {
			logged = true
			t.state.Store(stWaiting)
			if t.Service == "llama" && t.Model == s.llamaModel && t.Model != "" {
				s.vlogf("[Queue] LLAMA ждёт свободный слот модели %s (занято %d из %d)", t.Model, s.llamaInflight, s.llamaLimit)
			} else {
				s.vlogf("[Queue] %s ждёт, пока завершатся запросы LLAMA (идёт %d, модель %q)", s.name(t.Service), s.llamaInflight, s.llamaModel)
			}
		}
		s.cond.Wait()
	}
}

// startLlamaGroup регистрирует первый запрос группы (GPU уже подготовлен).
func (s *Server) startLlamaGroup(t *Task, taskStart, prepDone time.Time) {
	limit := s.ini.parallelFor(t.Model)
	s.ctxTrack.dropOtherModels(t.Model) // другая модель = прежний кэш выгружен router'ом
	s.mu.Lock()
	s.llamaInflight = 1
	s.llamaModel = t.Model
	s.llamaLimit = limit
	s.mu.Unlock()
	if limit > 1 {
		log.Printf("[Parallel] модель %s принимает до %d запросов одновременно", t.Model, limit)
	}
	go s.watchLlama(t, taskStart, prepDone.Sub(taskStart))
}

// watchLlama ждёт конец одного запроса llama (с потолком по времени) и освобождает слот.
// Когда слотов занято 0 — GPU считается свободным.
func (s *Server) watchLlama(t *Task, taskStart time.Time, prep time.Duration) {
	s.waitDoneOrLimit(t, time.Duration(s.Config.Queue.TaskTimeout)*time.Second)

	s.mu.Lock()
	s.llamaInflight--
	left := s.llamaInflight
	if left <= 0 {
		s.llamaInflight = 0
		s.llamaModel = ""
		s.activeService = ""
		s.activeReady = false
	}
	s.lastUsed["llama"] = time.Now()
	if s.llamaSeen == nil {
		s.llamaSeen = map[string]time.Time{}
	}
	if t.Client != "" {
		s.llamaSeen[t.Client] = time.Now() // клиент закончил запрос: он мог просто уйти в паузу
	}
	s.dirty["llama"] = true
	s.cond.Broadcast()
	s.mu.Unlock()

	if prep > 0 {
		log.Printf("[Done] LLAMA завершил (всего %v, из них подготовка %v)%s",
			time.Since(taskStart).Round(time.Millisecond), prep.Round(time.Millisecond), s.memSuffix())
	} else {
		log.Printf("[Done] LLAMA завершил параллельный запрос (%v), осталось %d%s",
			time.Since(taskStart).Round(time.Millisecond), left, s.memSuffix())
	}
}
