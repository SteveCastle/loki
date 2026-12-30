package main

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"net/url"
	"reflect"
	"strings"
	"testing"

	"github.com/stevecastle/shrike/media"
	"github.com/stevecastle/shrike/tasks"
)

func TestEmbeddingsVideoTracks(t *testing.T) {
	ctx := context.Background()
	db := newFacesTestDB(t)
	db.SetMaxOpenConns(1)
	deps := &Dependencies{DB: db}
	const path = "movies/one & two.MP4"
	const caption = "private test caption"
	model := tasks.ActiveEmbedModel().ID
	exec := func(query string, args ...any) {
		t.Helper()
		if _, err := db.Exec(query, args...); err != nil {
			t.Fatal(err)
		}
	}
	exec("INSERT INTO media(path,mtime,size,transcript) VALUES(?,?,?,?)", path, 42, 999, " \t\n")
	seedEmbedding(t, deps, path, model, false)
	seedEmbedding(t, deps, path, otherEmbedModel(model), false)
	expectedPhotos := 1
	get := func(p string) ([]videoTrackInfo, bool) {
		t.Helper()
		req := httptest.NewRequest(http.MethodGet, "/api/embeddings?path="+url.QueryEscape(p)+"&model="+url.QueryEscape(model), nil)
		rr := httptest.NewRecorder()
		embeddingsHandler(deps).ServeHTTP(rr, req)
		if rr.Code != http.StatusOK || strings.Contains(rr.Body.String(), caption) || strings.Contains(rr.Body.String(), `"vector"`) {
			t.Fatalf("unexpected response %d %s", rr.Code, rr.Body.String())
		}
		var resp struct {
			Embeddings    []struct{ Model string } `json:"embeddings"`
			VideoTracks   []videoTrackInfo         `json:"videoTracks"`
			HasTranscript *bool                    `json:"hasTranscript"`
		}
		if err := json.Unmarshal(rr.Body.Bytes(), &resp); err != nil {
			t.Fatal(err)
		}
		if p != path {
			if resp.VideoTracks != nil || resp.HasTranscript != nil {
				t.Fatalf("unexpected video fields on image: %s", rr.Body)
			}
			return nil, false
		}
		if len(resp.Embeddings) != expectedPhotos || (expectedPhotos > 0 && resp.Embeddings[0].Model != model) || resp.VideoTracks == nil || resp.HasTranscript == nil {
			t.Fatalf("missing video fields or incorrect photo model filter: %s", rr.Body)
		}
		return resp.VideoTracks, *resp.HasTranscript
	}
	get("photo.jpg")
	if tracks, has := get(path); len(tracks) != 0 || has {
		t.Fatalf("unindexed video: tracks=%v transcript=%v", tracks, has)
	}
	save := func(id string, fps float64, window int64, complete bool, moments ...media.Moment) {
		t.Helper()
		source, _, _, err := media.BeginMomentIndex(ctx, db, path, id, fps, window, false)
		if err != nil {
			t.Fatal(err)
		}
		if err := media.SaveMoments(ctx, db, source, moments, complete); err != nil {
			t.Fatal(err)
		}
	}
	save(model, 0.5, 0, false, media.Moment{StartMS: 0, EndMS: 0, Vector: []float32{1, 0}})
	save("zzz-legacy", 1, 0, false)
	save(tasks.MomentMotionModel, 0, 4000, true,
		media.Moment{StartMS: 0, EndMS: 4000, Vector: []float32{1, 0}},
		media.Moment{StartMS: 2000, EndMS: 6000, Vector: []float32{0, 1}})
	exec("UPDATE media SET transcript=? WHERE path=?", caption, path)
	if err := media.SaveTranscriptMoments(ctx, db, path, caption, []media.TranscriptMoment{
		{StartMS: 120, EndMS: 1800, Text: caption, Vector: []float32{1, 1, 1}},
	}); err != nil {
		t.Fatal(err)
	}
	zero, end, cueEnd := int64(0), int64(6000), int64(1800)
	want := []videoTrackInfo{
		{VideoTrack: media.VideoTrack{Kind: "frames", Model: model, FPS: 0.5, Dim: 2, Samples: 1, LastEndMS: &zero, Bytes: 2}, Supported: true},
		{VideoTrack: media.VideoTrack{Kind: "frames", Model: "zzz-legacy", FPS: 1}},
		{VideoTrack: media.VideoTrack{Kind: "motion", Model: tasks.MomentMotionModel, Complete: true, WindowMS: 4000, Dim: 2, Samples: 2, LastEndMS: &end, Bytes: 4}, Supported: true},
		{VideoTrack: media.VideoTrack{Kind: "transcript", Model: media.TranscriptModel, Complete: true, Dim: 3, Samples: 1, LastEndMS: &cueEnd, Bytes: 3}, Supported: true},
	}
	if got, has := get(path); !has || !reflect.DeepEqual(got, want) {
		t.Fatalf("tracks=%+v transcript=%v want=%+v", got, has, want)
	}
	for i := range want {
		want[i].Stale = true
	}
	// The photo invalidation trigger deletes photos on source changes,
	// while timed tracks remain inspectable until rebuilt or removed.
	expectedPhotos = 0
	for _, source := range [][2]float64{{44, 999}, {42, 1000}, {42.25, 999}} {
		exec("UPDATE media SET mtime=?,size=? WHERE path=?", source[0], source[1], path)
		if got, has := get(path); !has || !reflect.DeepEqual(got, want) {
			t.Fatalf("stale source %v: tracks=%+v transcript=%v", source, got, has)
		}
	}
	exec("UPDATE media SET transcript='' WHERE path=?", path)
	if got, has := get(path); has || !reflect.DeepEqual(got, want[:3]) {
		t.Fatalf("cleared transcript: tracks=%+v transcript=%v", got, has)
	}
}
