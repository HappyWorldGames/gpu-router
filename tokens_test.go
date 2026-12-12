package main

import (
	"encoding/json"
	"strings"
	"testing"
	"time"
	"unicode/utf8"
)

func TestMeter(t *testing.T) {
	var m tokenMeter
	f := m.newFeed()
	chunk := "data: {\"choices\":[{\"delta\":{\"content\":\"Hi\"}}]}\n\n"
	for i := 0; i < 6; i++ {
		f.feed([]byte(chunk[:20])) // чанк, разрезанный посреди строки
		f.feed([]byte(chunk[20:]))
		time.Sleep(50 * time.Millisecond)
	}
	f.feed([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"\"}}]}\n"))
	if l := m.live(); l == nil || *l < 10 || *l > 40 {
		t.Fatalf("live=%v", l)
	}
	f.feed([]byte("data: {\"choices\":[],\"timings\":{\"predicted_n\":42,\"predicted_per_second\":17.5,\"prompt_per_second\":230.1}}\n"))
	if s := m.snap(); s.Last == nil || *s.Last != 17.5 || s.LastTokens != 42 {
		t.Fatalf("%+v", s)
	}
	var m2 tokenMeter
	f2 := m2.newFeed()
	f2.feed([]byte(`{"content":"x","timings":{"predicted_n":5,"predicted_per_second":9.0}}`))
	f2.end()
	if s2 := m2.snap(); s2.Last == nil || *s2.Last != 9.0 {
		t.Fatalf("%+v", s2)
	}
	if !hasText([]byte(`{"delta":{"reasoning_content":"a"}}`)) || hasText([]byte(`{"delta":{"content":""}}`)) {
		t.Fatal("hasText")
	}
}

func sse(content string) []byte {
	b, _ := json.Marshal(content)
	return []byte(`data: {"choices":[{"index":0,"delta":{"content":` + string(b) + `}}]}` + "\n\n")
}

func TestLiveText(t *testing.T) {
	var m tokenMeter
	lt := newLiveText(40)
	f := m.newFeed()
	f.sink = lt

	for _, w := range []string{"Привет", ", ", "мир", "! ", "Это ", "живой ", "текст."} {
		f.feed(sse(w))
	}
	got, thinking := lt.snapshot()
	if got != "Привет, мир! Это живой текст." || thinking {
		t.Fatalf("короткий текст целиком: %q thinking=%v", got, thinking)
	}

	// длинный: остаётся только хвост с «…», обрезка не ломает кириллицу
	for i := 0; i < 200; i++ {
		f.feed(sse("слово "))
	}
	got, _ = lt.snapshot()
	if !strings.HasPrefix(got, "…") || len([]rune(got)) > 41 || !utf8.ValidString(got) || !strings.HasSuffix(got, "слово ") && !strings.HasSuffix(got, "слово") {
		t.Fatalf("хвост: %q", got)
	}

	// рассуждение помечается; чанк, разрезанный посреди строки, разбирается
	rc := []byte(`data: {"choices":[{"delta":{"reasoning_content":"думаю"}}]}` + "\n")
	f.feed(rc[:25])
	f.feed(rc[25:])
	if _, th := lt.snapshot(); !th {
		t.Fatal("reasoning_content должен давать thinking=true")
	}
	// родной формат /completion
	f.feed([]byte(`data: {"content":"native"}` + "\n"))
	if got, th := lt.snapshot(); th || !strings.HasSuffix(got, "native") {
		t.Fatalf("родной формат: %q %v", got, th)
	}

	// без sink ничего не разбирается и не падает
	f2 := m.newFeed()
	f2.feed(sse("x"))
}

func benchFeed(b *testing.B, sink *liveText) {
	var m tokenMeter
	f := m.newFeed()
	f.sink = sink
	chunk := []byte(`data: {"choices":[{"index":0,"delta":{"content":" generated"}}],"created":1730000000,"id":"chatcmpl-AbC123","model":"some-model","system_fingerprint":"b1234-abcdef","object":"chat.completion.chunk"}` + "\n\n")
	b.ReportAllocs()
	b.SetBytes(int64(len(chunk)))
	for i := 0; i < b.N; i++ {
		f.feed(chunk)
	}
}

func BenchmarkFeedWithoutText(b *testing.B) { benchFeed(b, nil) }
func BenchmarkFeedWithText(b *testing.B)    { benchFeed(b, newLiveText(240)) }
