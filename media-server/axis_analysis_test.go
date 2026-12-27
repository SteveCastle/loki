package main

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/stevecastle/shrike/media"
	"github.com/stevecastle/shrike/tasks"
)

func TestAxisAnalysisGeometry(t *testing.T) {
	// Opposite x endpoints and a much shorter chord both point along x.
	// The image coordinates are a centered 3:4 rectangle on the unit circle.
	words := []concept{
		{Label: "left", vec: []float32{-1, 0, 0}},
		{Label: "right", vec: []float32{1, 0, 0}},
		{Label: "near left", vec: []float32{-0.6, 0.8, 0}},
		{Label: "near right", vec: []float32{0.6, 0.8, 0}},
		{Label: "bottom", vec: []float32{0, -1, 0}},
		{Label: "top", vec: []float32{0, 1, 0}},
		{Label: "back", vec: []float32{0, 0, -1}},
		{Label: "front", vec: []float32{0, 0, 1}},
		{Label: "duplicate", vec: []float32{1, 0, 0}},
	}
	pairs := [][2]string{{"left", "right"}, {"near right", "near left"}, {"bottom", "top"}, {"back", "front"}, {"right", "duplicate"}, {"missing", "left"}}
	src := []float32{0.6, 0.8, 0}
	result := newAxisSummary(src, words, pairs)
	err := result.measure(context.Background(), src, func(visit func(string, []float32)) error {
		visit("a", []float32{3, 4, 0})
		visit("b", []float32{3, -4, 0})
		visit("c", []float32{-3, 4, 0})
		visit("d", []float32{-3, -4, 0})
		visit("bad", []float32{0, 0, 0})
		visit("wrong dimension", []float32{1})
		return nil
	}, words, pairs)
	if err != nil {
		t.Fatal(err)
	}
	if len(result.Skipped) != 2 || len(result.Axes) != 4 || result.Count != 4 {
		t.Fatalf("bad summary %d axes, %d rows, skipped %v", len(result.Axes), result.Count, result.Skipped)
	}
	near := func(got, want float64) {
		t.Helper()
		if math.IsNaN(got) || math.Abs(got-want) > 1e-6 {
			t.Errorf("got %g, want %g", got, want)
		}
	}
	x, y := result.Axes[0], result.Axes[2]
	near(result.TotalVariance, 1)
	near(x.Fraction, 0.36)
	near(result.Axes[1].Fraction, 0.36)
	near(y.Fraction, 0.64)
	near(x.Distance, 2)
	near(result.Axes[1].Distance, 0.72)
	near(x.Percentile, 0.75)
	near(*x.Correlations[1], -1)
	near(*x.Correlations[2], 0)
	near(result.PCA[0], 0.64)
	near(result.PCA[1], 0.36)
	if x.Correlations[3] != nil || x.Low[0].Path != "c" || y.High[0].Path != "a" {
		t.Fatal("constant axis or extremes incorrect")
	}
	if len(result.Suggestions) == 0 {
		t.Fatal("no suggestions")
	}
	for _, suggestion := range result.Suggestions {
		for _, p := range pairs {
			if suggestion.Pair == p || suggestion.Pair == [2]string{p[1], p[0]} {
				t.Fatalf("suggested existing pair %v", p)
			}
		}
	}
	if _, err := json.Marshal(result); err != nil {
		t.Fatal(err)
	}
}

func TestAxisAnalysisSampleAndFlatData(t *testing.T) {
	src := []float32{1, 0}
	words := []concept{{Label: "a", vec: src}, {Label: "b", vec: []float32{-1, 0}}}
	pairs := [][2]string{{"a", "b"}}
	run := func() *axisSummary {
		result := newAxisSummary(src, words, pairs)
		err := result.measure(context.Background(), src, func(visit func(string, []float32)) error {
			for i := 0; i < axisSampleSize+123; i++ {
				visit(fmt.Sprint(i), src)
			}
			return nil
		}, words, pairs)
		if err != nil {
			t.Fatal(err)
		}
		return result
	}
	a, b := run(), run()
	axis := a.Axes[0]
	if a.Count != axisSampleSize+123 || len(a.Paths) != axisSampleSize || len(axis.Points) != axisSampleSize || axis.Histogram[0] != a.Count {
		t.Fatal("sampling must not reduce histogram or count")
	}
	for i, p := range a.Paths {
		if p != b.Paths[i] {
			t.Fatal("inconsistent reservoir")
		}
	}
	if axis.Percentile != 0.5 || axis.Correlations[0] != nil || a.TotalVariance != 0 || len(a.Suggestions) != 0 {
		t.Fatal("flat data should have no direction or correlation")
	}
}

func TestAxisAnalysisScopes(t *testing.T) {
	s := semanticFixture(t)
	m := tasks.TextSearchModel()
	for i, p := range []string{"start.jpg", "b.mp4", "c.mpg", "d.gif"} {
		if _, err := s.db.Exec("INSERT INTO media(path) VALUES(?)", p); err != nil {
			t.Fatal(err)
		}
		v := make([]float32, m.Dim)
		v[i%2] = 1
		if err := media.UpsertEmbedding(s.db, p, m.ID, v, 1); err != nil {
			t.Fatal(err)
		}
	}
	semanticRequest(t, s.axes, "/axes", `{"action":"add","left":"sea spray","right":"shore"}`, 200, nil)
	for _, tc := range []struct {
		body  string
		count int
	}{
		{`{"path":"start.jpg","scope":"library"}`, 4},
		{`{"path":"start.jpg","scope":"filter","query":"filetype:video"}`, 2},
		{`{"path":"start.jpg","scope":"neighbors","neighbors":2}`, 2},
	} {
		var got axisSummary
		semanticRequest(t, s.axisAnalysis, "/axis-analysis", tc.body, 200, &got)
		if got.Count != tc.count || len(got.Axes) != 1 {
			t.Fatalf("%s: %d rows, %d axes", tc.body, got.Count, len(got.Axes))
		}
		if tc.count == 2 {
			for _, p := range got.Paths {
				if p == "start.jpg" {
					t.Fatal("included source outside group")
				}
			}
		}
	}
	semanticRequest(t, s.axisAnalysis, "/axis-analysis", `{"path":"start.jpg","scope":"filter","query":"path:missing"}`, 422, nil)
	semanticRequest(t, s.axisAnalysis, "/axis-analysis", `{"path":"start.jpg","scope":"filter"}`, 400, nil)
	semanticRequest(t, s.axisAnalysis, "/axis-analysis", `{"path":"start.jpg","scope":"neighbors","neighbors":1}`, 400, nil)
	mux := http.NewServeMux()
	RegisterVizRoutes(mux, &Dependencies{DB: s.db})
	w := httptest.NewRecorder()
	mux.ServeHTTP(w, httptest.NewRequest(http.MethodGet, "/viz/axis-analysis", nil))
	if w.Code != 200 || w.Body.String() != string(axisAnalysisHTML) {
		t.Fatal("missing analysis page")
	}
}
