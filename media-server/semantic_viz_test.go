package main

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/stevecastle/shrike/media"
	"github.com/stevecastle/shrike/tasks"
)

func semanticFixture(t *testing.T) *semanticExplorer {
	t.Helper()
	db, err := sql.Open("sqlite", ":memory:")
	if err != nil {
		t.Fatal(err)
	}
	db.SetMaxOpenConns(1)
	t.Cleanup(func() { db.Close() })
	if err := media.InitializeSchema(db); err != nil {
		t.Fatal(err)
	}
	return &semanticExplorer{db: db, mu: &sync.Mutex{}, encode: func(ctx context.Context, prompts []string) ([][]float32, tasks.EmbedModel, error) {
		m := tasks.TextSearchModel()
		vectors := make([][]float32, len(prompts))
		for i, p := range prompts {
			v := make([]float32, m.Dim)
			if p == "sea spray" {
				v[1] = 1
			} else {
				v[0] = 1
			}
			vectors[i] = v
		}
		return vectors, m, nil
	}}
}

func semanticRequest(t *testing.T, h http.HandlerFunc, url, body string, status int, output any) {
	t.Helper()
	method := http.MethodGet
	if body != "" {
		method = http.MethodPost
	}
	r := httptest.NewRequest(method, url, strings.NewReader(body))
	r.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	h(w, r)
	if w.Code != status {
		t.Fatalf("%s %s: %d %s", url, body, w.Code, w.Body.String())
	}
	if output != nil {
		if err := json.Unmarshal(w.Body.Bytes(), output); err != nil {
			t.Fatal(err)
		}
	}
}

func TestSemanticExplorer(t *testing.T) {
	s := semanticFixture(t)
	m := tasks.TextSearchModel()
	seed := func(path, model string, a, b float32) {
		v := make([]float32, m.Dim)
		v[0], v[1] = a, b
		if err := media.UpsertEmbedding(s.db, path, model, v, 1); err != nil {
			t.Fatal(err)
		}
	}
	seed("source.jpg", m.ID, 3, 0)
	seed("up.jpg", m.ID, 1, 1)
	seed("down.jpg", m.ID, 1, -1)
	seed("other.jpg", "dinov2-base", 1, 1)
	var browse struct{ Paths []string }
	semanticRequest(t, s.browse, "/browse?q=UP", "", 200, &browse)
	if len(browse.Paths) != 1 || browse.Paths[0] != "up.jpg" {
		t.Fatalf("browse %+v", browse)
	}
	semanticRequest(t, s.analyze, "/analyze?path=other.jpg", "", 404, nil)
	semanticRequest(t, s.concepts, "/concepts", `{"action":"add","label":"  Sea  SPRAY "}`, 200, nil)
	semanticRequest(t, s.concepts, "/concepts", `{"action":"add","label":"shore"}`, 200, nil)
	// Simulate reopening the same library with the encoder offline.
	s.encode = func(context.Context, []string) ([][]float32, tasks.EmbedModel, error) {
		return nil, m, errors.New("offline")
	}
	semanticRequest(t, s.concepts, "/concepts", `{"action":"add","label":"sea spray"}`, 200, nil)
	semanticRequest(t, s.concepts, "/concepts", `{"action":"add","label":"new phrase"}`, 503, nil)
	var report semanticReport
	semanticRequest(t, s.analyze, "/analyze?path=source.jpg", "", 200, &report)
	if report.Neighbors != 2 || report.Sample != 3 || len(report.Words) != 2 || len(report.Hits) != 2 {
		t.Fatalf("unexpected report %+v", report)
	}
	best := report.Words[report.Clouds["score"][0].Index]
	if best.Label != "shore" || best.Score != 1 || best.Library < 0.19 || best.Library > 0.20 || best.Nearby < 0.29 || best.Nearby > 0.30 {
		t.Fatalf("scores %+v", best)
	}
	for _, tt := range []struct{ body, want string }{
		{`{"terms":{"sea spray":1}}`, "up.jpg"},
		{`{"path":"source.jpg","terms":{"sea spray":1}}`, "up.jpg"},
		{`{"path":"source.jpg","terms":{"sea spray":-1}}`, "down.jpg"},
	} {
		var hits []tasks.SimilarHit
		semanticRequest(t, s.search, "/search", tt.body, 200, &hits)
		if len(hits) == 0 || hits[0].Path != tt.want {
			t.Fatalf("%s: %+v", tt.body, hits)
		}
	}
	semanticRequest(t, s.concepts, "/concepts", `{"action":"remove","label":"sea spray"}`, 200, nil)
	semanticRequest(t, s.search, "/search", `{"terms":{"sea spray":1}}`, 400, nil)
	semanticRequest(t, s.search, "/search", `{"path":"source.jpg","terms":{"shore":-1}}`, 400, nil)
	semanticRequest(t, s.search, "/search", `{"terms":{"shore":100}}`, 400, nil)
	semanticRequest(t, s.concepts, "/concepts", `{"action":"add","label":"   "}`, 400, nil)
	semanticRequest(t, s.concepts, "/concepts", "", 405, nil)
}

func TestSemanticVocabularyPreparation(t *testing.T) {
	s := semanticFixture(t)
	var progress struct{ Ready, Total int }
	for n := 0; n < 20; n++ {
		semanticRequest(t, s.concepts, "/concepts", `{"action":"prepare"}`, 200, &progress)
		if n == 0 {
			first, err := s.vocabulary(context.Background(), tasks.TextSearchModel())
			if err != nil {
				t.Fatal(err)
			}
			labels := map[string]bool{}
			for _, c := range first {
				labels[c.Label] = true
			}
			for _, pair := range semanticAxes {
				if !labels[pair[0]] || !labels[pair[1]] {
					t.Fatalf("missing axis %v", pair)
				}
			}
		}
		if progress.Ready == progress.Total {
			break
		}
	}
	if progress.Total != len(starters) || progress.Ready != progress.Total || progress.Ready < 500 {
		t.Fatalf("vocabulary %+v", progress)
	}
	semanticRequest(t, s.concepts, "/concepts", `{"action":"remove","label":"photograph"}`, 200, nil)
	s.encode = func(context.Context, []string) ([][]float32, tasks.EmbedModel, error) {
		t.Fatal("re-encoded a saved concept")
		return nil, tasks.EmbedModel{}, nil
	}
	semanticRequest(t, s.concepts, "/concepts", `{"action":"prepare"}`, 200, nil)
}

func TestSemanticCustomAxes(t *testing.T) {
	s := semanticFixture(t)
	m := tasks.TextSearchModel()
	img := make([]float32, m.Dim)
	img[0] = 1
	if err := media.UpsertEmbedding(s.db, "source.jpg", m.ID, img, 1); err != nil {
		t.Fatal(err)
	}
	semanticRequest(t, s.axes, "/axes", "", 405, nil)
	semanticRequest(t, s.axes, "/axes", `{"action":"add","left":" ocean ","right":"OCEAN"}`, 400, nil)
	semanticRequest(t, s.axes, "/axes", `{"action":"add","left":"night","right":"daylight"}`, 409, nil)
	semanticRequest(t, s.axes, "/axes", `{"action":"add","left":"  SEA   spray ","right":"photograph"}`, 200, nil)
	semanticRequest(t, s.axes, "/axes", `{"action":"add","left":"photograph","right":"sea spray"}`, 409, nil)
	semanticRequest(t, s.concepts, "/concepts", `{"action":"remove","label":"sea spray"}`, 409, nil)
	var report semanticReport
	semanticRequest(t, s.analyze, "/analyze?path=source.jpg", "", 200, &report)
	if len(report.CustomAxes) != 1 || report.CustomAxes[0] != [2]string{"sea spray", "photograph"} || len(report.Axes) != len(semanticAxes) {
		t.Fatalf("wrong axes %v %v", report.CustomAxes, report.Axes)
	}
	if len(report.Words) != 2 || report.Words[0].Category == "Custom" || report.Words[1].Category != "Custom" || report.Words[1].Score != 0 {
		t.Fatalf("unexpected endpoint scores or categories: %+v", report.Words)
	}
	semanticRequest(t, s.axes, "/axes", `{"action":"remove","left":"sea spray","right":"photograph"}`, 200, nil)
	semanticRequest(t, s.analyze, "/analyze?path=source.jpg", "", 200, &report)
	if len(report.CustomAxes) != 0 || len(report.Words) != 2 {
		t.Fatal("removing an axis should keep both endpoints")
	}
	s.encode = func(context.Context, []string) ([][]float32, tasks.EmbedModel, error) {
		return nil, m, errors.New("offline")
	}
	semanticRequest(t, s.axes, "/axes", `{"action":"add","left":"photograph","right":"sea spray"}`, 200, nil)
	semanticRequest(t, s.axes, "/axes", `{"action":"add","left":"photograph","right":"unknown phrase"}`, 503, nil)
	semanticRequest(t, s.analyze, "/analyze?path=source.jpg", "", 200, &report)
	if len(report.CustomAxes) != 1 || len(report.Words) != 2 {
		t.Fatal("failed encoding should not create a partial axis")
	}
}

func TestSemanticDiversification(t *testing.T) {
	words := []concept{{vec: []float32{1, 0}}, {vec: []float32{1, 0}}, {vec: []float32{0, 1}}}
	cloud := selectCloud(words, []float32{0.75, 0.74, 0.65})
	if cloud[0].Index != 0 || cloud[1].Index != 2 || cloud[2].Near != 0 {
		t.Fatalf("cloud %+v", cloud)
	}
}
