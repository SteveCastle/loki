package main

import (
	"database/sql"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stevecastle/shrike/appconfig"
	"github.com/stevecastle/shrike/media"
	"github.com/stevecastle/shrike/tasks"
)

func TestConceptMatchExpansion(t *testing.T) {
	const path = "a.mp4"
	items := expandMoments([]mediaItemJSON{{Path: path}}, []tasks.MomentHit{
		{Path: path, Score: 1, TimeMS: 700, HasMatch: true, ConceptMode: "video", MatchModel: "model", MatchStartMS: 0, MatchEndMS: 4000, Concept: "wave", ConceptScore: .8, Temporal: true, LinearScore: .4},
		{Path: path, Score: .5, TimeMS: 5500, Supplemental: true, HasMatch: true, ConceptMode: "photo", MatchModel: "frame", MatchStartMS: 5000, MatchEndMS: 5000},
		{Path: path, Score: .2, TimeMS: 12000, Transcript: "only text"},
	}, nil)
	if len(items) != 3 {
		t.Fatal(items)
	}
	a, b, c := items[0], items[1], items[2]
	if *a.TimeStamp != .7 || !a.MomentTemporal || a.MomentLinearScore != .4 || a.ConceptMatch == nil || a.ConceptMatch.EndMS != 4000 || a.ConceptMatch.StartMS != 0 {
		t.Fatal(a)
	}
	if b.MomentTemporal || b.MomentConcept != "" || !b.Supplemental || b.ConceptMatch == nil || b.ConceptMatch.Mode != "photo" || b.ConceptMatch.StartMS != 5000 {
		t.Fatal(b)
	}
	if c.ConceptMatch != nil || c.Supplemental {
		t.Fatal(c)
	}
}

// Exercise the same endpoint as Electron without touching a real library.
// Use known scores to check the filter, order, and path-to-moments expansion.
func TestMomentQueryInstalled(t *testing.T) {
	if os.Getenv("LOWKEY_MOMENT_SMOKE") != "1" {
		t.Skip("requires installed text model")
	}
	prev := appconfig.Get()
	t.Cleanup(func() { appconfig.Set(prev) })
	appconfig.Set(appconfig.Config{OnnxFileTimeoutSeconds: 120})
	db, err := sql.Open("sqlite", ":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	db.SetMaxOpenConns(1)
	if err := media.InitializeSchema(db); err != nil {
		t.Fatal(err)
	}
	ctx := t.Context()
	v, m, err := tasks.TextQueryVector(ctx, "a red ball")
	if err != nil {
		t.Fatal(err)
	}
	bad := make([]float32, len(v))
	for i, x := range v {
		bad[i] = -x
	}
	for _, path := range []string{"wanted.mp4", "other.mp4"} {
		if _, err := db.Exec("INSERT INTO media(path) VALUES(?)", path); err != nil {
			t.Fatal(err)
		}
		id, _, _, err := media.BeginMomentIndex(ctx, db, path, m.ID, 1, 0, false)
		if err != nil {
			t.Fatal(err)
		}
		if err := media.SaveMoments(ctx, db, id, []media.Moment{
			{Vector: v},
			{StartMS: 1000, EndMS: 1000, Vector: bad},
			{StartMS: 3125, EndMS: 3125, Vector: v},
		}, true); err != nil {
			t.Fatal(err)
		}
	}
	req := httptest.NewRequest(http.MethodPost, "/api/media/query", strings.NewReader(`{"mode":"AND","predicates":[{"type":"path","value":"wanted"},{"type":"visual","value":"a red ball","scope":"frames","refine":false}]}`))
	rec := httptest.NewRecorder()
	lokiMediaQueryHandler(&Dependencies{DB: db})(rec, req)
	var items []mediaItemJSON
	if err := json.Unmarshal(rec.Body.Bytes(), &items); err != nil || len(items) != 2 || items[0].Path != "wanted.mp4" || items[1].Path != "wanted.mp4" || *items[0].TimeStamp != 0 || *items[1].TimeStamp != 3.125 {
		t.Fatal(rec.Body.String(), err)
	}

	enc, err := tasks.NewMomentEncoder(ctx, tasks.MomentMotionModel, false)
	if err != nil {
		t.Fatal(err)
	}
	defer enc.Close()
	speech, err := enc.Text("a red ball")
	if err != nil {
		t.Fatal(err)
	}
	for _, path := range []string{"wanted.mp4", "other.mp4"} {
		if err := media.SaveTranscriptMoments(ctx, db, path, "example", []media.TranscriptMoment{
			{StartMS: 2875, EndMS: 4321, Text: "a red ball", Vector: speech},
		}); err != nil {
			t.Fatal(err)
		}
	}
	if err := media.UpsertEmbedding(db, "wanted.mp4", m.ID, v, 0); err != nil {
		t.Fatal(err)
	}
	if _, err := db.Exec("INSERT INTO media(path) VALUES('wanted.jpg')"); err != nil {
		t.Fatal(err)
	}
	if err := media.UpsertEmbedding(db, "wanted.jpg", m.ID, v, 0); err != nil {
		t.Fatal(err)
	}
	for _, scope := range []string{"transcript", "all", "everything"} {
		body := `{"mode":"AND","predicates":[{"type":"path","value":"wanted"},{"type":"visual","value":"a red ball","scope":"` + scope + `","refine":false}]}`
		req := httptest.NewRequest(http.MethodPost, "/api/media/query", strings.NewReader(body))
		rec := httptest.NewRecorder()
		lokiMediaQueryHandler(&Dependencies{DB: db})(rec, req)
		var found []mediaItemJSON
		if err := json.Unmarshal(rec.Body.Bytes(), &found); err != nil || len(found) == 0 || found[0].Path != "wanted.mp4" || found[0].MomentTranscript != "a red ball" || *found[0].TimeStamp != 2.875 || *found[0].MomentEnd != 4.321 {
			t.Fatal(scope, rec.Body.String(), err)
		}
		if (scope == "transcript" && len(found) != 1) || (scope == "all" && len(found) != 2) {
			t.Fatal(scope, rec.Body.String())
		}
		if scope == "everything" && (len(found) != 3 || found[1].Path != "wanted.jpg" || found[1].TimeStamp != nil || found[2].Path != "wanted.mp4" || *found[2].TimeStamp != 0) {
			t.Fatal(scope, rec.Body.String())
		}
	}
}

// A real trainer artifact, a disposable server profile and synthetic index.
// Never read or write the user's library or include the concept name in logs.
func TestTrainedConceptAPI(t *testing.T) {
	path := os.Getenv("LOWKEY_TEST_TRAINED_MODEL")
	if path == "" {
		t.Skip("requires a trained video concept")
	}
	prev := appconfig.Get()
	t.Cleanup(func() { appconfig.Set(prev) })
	appconfig.Set(appconfig.Config{OnnxFileTimeoutSeconds: 120})
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var model struct {
		Concept string
		Models  struct {
			Linear struct {
				Weights []float32
				Method  string
			}
		}
	}
	if err := json.Unmarshal(raw, &model); err != nil {
		t.Fatal(err)
	}
	root := t.TempDir()
	t.Setenv("LOWKEY_CONFIG_PATH", filepath.Join(root, "config.json"))
	dir := filepath.Join(root, "video-concepts")
	if err := os.Mkdir(dir, 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "trained.json"), raw, 0600); err != nil {
		t.Fatal(err)
	}
	db, err := sql.Open("sqlite", ":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	db.SetMaxOpenConns(1)
	if err := media.InitializeSchema(db); err != nil {
		t.Fatal(err)
	}
	for i, p := range []string{"second.mp4", "first.mp4"} {
		if _, err := db.Exec("INSERT INTO media(path) VALUES(?)", p); err != nil {
			t.Fatal(err)
		}
		id, _, _, err := media.BeginMomentIndex(t.Context(), db, p, tasks.MomentMotionModel, 0, 4000, false)
		if err != nil {
			t.Fatal(err)
		}
		vec := append([]float32(nil), model.Models.Linear.Weights...)
		if i == 0 {
			for j := range vec {
				vec[j] *= -1
			}
		}
		if err := media.SaveMoments(t.Context(), db, id, []media.Moment{{StartMS: 8000, EndMS: 12000, Vector: vec}}, true); err != nil {
			t.Fatal(err)
		}
	}
	for i, query := range []string{model.Concept, model.Concept + " outdoors"} {
		body, _ := json.Marshal(map[string]any{"predicates": []map[string]any{{"type": "visual", "scope": "everything", "value": query, "refine": false}}})
		req := httptest.NewRequest(http.MethodPost, "/api/media/query", strings.NewReader(string(body)))
		rec := httptest.NewRecorder()
		lokiMediaQueryHandler(&Dependencies{DB: db})(rec, req)
		var found []mediaItemJSON
		want := 2
		if model.Models.Linear.Method == "logistic" {
			want = 1
		}
		if err := json.Unmarshal(rec.Body.Bytes(), &found); err != nil || len(found) != want || found[0].Path != "first.mp4" || found[0].MomentConcept != model.Concept || found[0].TimeStamp == nil || *found[0].TimeStamp != 10 || (want == 1 && found[0].MomentConceptScore < .5) {
			if rec.Code != 200 {
				t.Log(strings.ReplaceAll(rec.Body.String(), model.Concept, "[name]"))
			}
			t.Fatalf("concept query %d failed: status %d, %d hits", i, rec.Code, len(found))
		}
	}
}

func TestImageSimilarityReferenceTies(t *testing.T) {
	db := newFacesTestDB(t)
	model := tasks.ActiveEmbedModel()
	vector := make([]float32, model.Dim)
	vector[0] = 1
	for _, path := range []string{"a.jpg", "b.jpg", "z.jpg"} {
		if _, err := db.Exec("INSERT INTO media(path) VALUES(?)", path); err != nil {
			t.Fatal(err)
		}
		if err := media.UpsertEmbedding(db, path, model.ID, vector, 0); err != nil {
			t.Fatal(err)
		}
	}
	for _, scope := range []string{"", "everything"} {
		for _, limit := range []int{1, 3} {
			body, _ := json.Marshal(map[string]any{"predicates": []map[string]any{{"type": "similar", "value": "z.jpg", "scope": scope, "limit": limit}}})
			req := httptest.NewRequest(http.MethodPost, "/api/media/query", strings.NewReader(string(body)))
			rec := httptest.NewRecorder()
			lokiMediaQueryHandler(&Dependencies{DB: db})(rec, req)
			var items []mediaItemJSON
			if err := json.Unmarshal(rec.Body.Bytes(), &items); err != nil || len(items) != limit || items[0].Path != "z.jpg" || *items[0].Score != 1 {
				t.Fatalf("scope=%q limit=%d: %s", scope, limit, rec.Body.String())
			}
		}
	}
}

func TestMomentExpansionKeepsTimestampZeroAndDistinctHits(t *testing.T) {
	tag := 42.0
	fallback := expandMoments([]mediaItemJSON{{Path: "a.mp4", TimeStamp: &tag}}, []tasks.MomentHit{{Path: "a.mp4", Photo: true}}, nil)
	if len(fallback) != 1 || fallback[0].TimeStamp != nil || !fallback[0].PhotoFallback {
		t.Fatal(fallback)
	}
	items := []mediaItemJSON{{Path: "a", TimeStamp: &tag}, {Path: "a"}, {Path: "b"}}
	hits := []tasks.MomentHit{
		{Path: "a", Score: .91, TimeMS: 4250, StartMS: 3000, EndMS: 5000},
		{Path: "a", Score: .85},
		{Path: "filtered", Score: 1},
	}
	out := expandMoments(items, hits, map[string]float32{"b": .9})
	if len(out) != 3 || out[0].Path != "a" || *out[0].TimeStamp != 4.25 || *out[0].MomentEnd != 5 || out[1].Path != "b" || out[1].MomentStart != nil || *out[2].TimeStamp != 0 || *out[2].Score != .85 {
		t.Fatalf("unexpected results: %+v", out)
	}
	raw, _ := json.Marshal(out[2])
	if !strings.Contains(string(raw), `"timeStamp":0`) || !strings.Contains(string(raw), `"momentStart":0`) {
		t.Fatal(string(raw))
	}
}

func TestMomentPreviewCacheAndStats(t *testing.T) {
	db, err := sql.Open("sqlite", ":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	if err := media.InitializeSchema(db); err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	old := currentConfig.DBPath
	currentConfig.DBPath = filepath.Join(dir, "library.sqlite")
	defer func() { currentConfig.DBPath = old }()
	const cache = "thumbnail_path_600"
	const path = "test.mp4"
	if err := os.Mkdir(filepath.Join(dir, cache), 0755); err != nil {
		t.Fatal(err)
	}
	names := map[float64]string{}
	for _, ts := range []float64{0, -1, 4.25} {
		name := getThumbnailPath(path, dir, cache, ts)
		// Minimal mdat box for the completed-preview check.
		data := make([]byte, 4096)
		data[2] = 16
		copy(data[4:], "mdat")
		if err := os.WriteFile(name, data, 0600); err != nil {
			t.Fatal(err)
		}
		names[ts] = name
	}
	if names[0] == names[-1] || names[0] == names[4.25] {
		t.Fatal(names)
	}
	if _, err := db.Exec("INSERT INTO media(path,thumbnail_path_600) VALUES(?,?)", path, names[0]); err != nil {
		t.Fatal(err)
	}
	deps := &Dependencies{DB: db}
	for _, ts := range []float64{-1, 4.25, 0} {
		raw, _ := json.Marshal(map[string]any{"path": path, "cache": cache, "timeStamp": ts})
		rec := httptest.NewRecorder()
		lokiMediaPreviewHandler(deps)(rec, httptest.NewRequest(http.MethodPost, "/api/media/preview", strings.NewReader(string(raw))))
		var result string
		if err := json.Unmarshal(rec.Body.Bytes(), &result); err != nil || result != names[ts] {
			t.Fatalf("preview at %v: %v %s", ts, err, rec.Body.String())
		}
	}
	id, _, _, err := media.BeginMomentIndex(t.Context(), db, path, "f", 1, 0, false)
	if err != nil {
		t.Fatal(err)
	}
	if err := media.SaveMoments(t.Context(), db, id, []media.Moment{{Vector: []float32{1, 0}}}, true); err != nil {
		t.Fatal(err)
	}
	rec := httptest.NewRecorder()
	momentStatusHandler(deps)(rec, httptest.NewRequest(http.MethodGet, "/api/media/moments/status", nil))
	var stats struct{ Frames, Clips, Transcripts, Videos, Bytes int }
	if err := json.Unmarshal(rec.Body.Bytes(), &stats); err != nil || stats.Frames != 1 || stats.Clips != 0 || stats.Videos != 1 || stats.Bytes != 2 {
		t.Fatal(rec.Body.String(), err)
	}
	if err := media.SaveTranscriptMoments(t.Context(), db, path, "example", []media.TranscriptMoment{{EndMS: 1000, Text: "test", Vector: []float32{1, 0, 1}}}); err != nil {
		t.Fatal(err)
	}
	rec = httptest.NewRecorder()
	momentStatusHandler(deps)(rec, httptest.NewRequest(http.MethodGet, "/api/media/moments/status", nil))
	if err := json.Unmarshal(rec.Body.Bytes(), &stats); err != nil || stats.Frames != 1 || stats.Transcripts != 1 || stats.Videos != 1 || stats.Bytes != 5 {
		t.Fatal(rec.Body.String(), err)
	}
}
