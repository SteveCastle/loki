package tasks

import (
	"context"
	"database/sql"
	"errors"
	"math"
	"slices"
	"testing"
)

func candidateDB(t *testing.T) *sql.DB {
	t.Helper()
	db, err := sql.Open("sqlite", ":memory:")
	if err != nil {
		t.Fatal(err)
	}
	db.SetMaxOpenConns(1)
	t.Cleanup(func() { db.Close() })
	_, err = db.Exec(`
		CREATE TABLE media(path TEXT PRIMARY KEY);
		CREATE TABLE tag(label TEXT PRIMARY KEY,category_label TEXT);
		CREATE TABLE media_tag_by_category(
			media_path TEXT, tag_label TEXT, category_label TEXT, time_stamp REAL,
			PRIMARY KEY(media_path,tag_label,category_label,time_stamp));
		CREATE INDEX tag_assign ON media_tag_by_category(tag_label);
		CREATE TABLE media_embedding(media_path TEXT,model TEXT,dim INTEGER,vector BLOB,PRIMARY KEY(media_path,model));
		INSERT INTO tag VALUES ('p','pets'),('a','pets'),('b','pets'),('outside','travel');
		INSERT INTO media VALUES ('dog.MP4'),('cat.mkv'),('mouse.webm'),('bird.mov'),('cat.jfif'),('dog.jpg'),('bird.gif'),('fly.png');
		INSERT INTO media_tag_by_category VALUES
		('dog.MP4','p','pets',0),('dog.MP4','p','pets',NULL),
		('dog.MP4','p','pets',-1),('dog.MP4','p','pets',1.5),('dog.MP4','p','pets',-3),
		('dog.MP4','a','pets',55),('cat.mkv','b','pets',1),('cat.mkv','a','pets',1),
		('cat.mkv','b','pets',2),('mouse.webm','a','old',0),('mouse.webm','a','pets',NULL),
		('bird.mov','outside','pets',1),('missing.mp4','p','pets',3),('missing.mp4','b','pets',4),
		('dog.jpg','p','pets',0),('dog.jpg','b','pets',1),('dog.jpg','p','pets',2),
		('cat.jfif','a','pets',0),('bird.gif','b','pets',3),('fly.png','p','pets',0);
	`)
	if err != nil {
		t.Fatal(err)
	}
	model := TextSearchModel()
	for _, path := range []string{"dog.jpg", "cat.jfif", "bird.gif", "dog.MP4", "fly.png"} {
		id := model.ID
		if path == "fly.png" {
			id = "other-model"
		}
		if _, err := db.Exec("INSERT INTO media_embedding VALUES(?,?,?,zeroblob(?))", path, id, model.Dim, model.Dim*4); err != nil {
			t.Fatal(err)
		}
	}
	return db
}

func TestConceptCandidatesPages(t *testing.T) {
	db := candidateDB(t)
	list := func(positive bool, sibling string, offset, limit int, random bool) ConceptCandidates {
		t.Helper()
		page, err := ListConceptCandidates(t.Context(), db, "video", "p", positive, sibling, offset, limit, random)
		if err != nil {
			t.Fatal(err)
		}
		return page
	}
	page := list(true, "", 0, 2, false)
	if page.Category != "pets" || page.Total != 3 || len(page.Samples) != 2 || !slices.Equal(page.Tags, []string{"a", "b"}) ||
		page.Samples[0].TimeStamp != nil || !page.Samples[0].Positive ||
		page.Samples[1].TimeStamp == nil || *page.Samples[1].TimeStamp != 0 {
		t.Fatal(page)
	}
	page = list(true, "", 2, 2, false)
	if page.Total != 3 || len(page.Samples) != 1 || *page.Samples[0].TimeStamp != 1.5 {
		t.Fatal(page)
	}
	page = list(true, "", 5, 2, false)
	if page.Total != 3 || len(page.Samples) != 0 {
		t.Fatal(page)
	}
	page = list(false, "", 0, 100, false)
	if page.Total != 3 || len(page.Samples) != 3 || !slices.Equal(page.Tags, []string{"a", "b"}) ||
		page.Samples[0].Tag != "a" || page.Samples[0].Path != "cat.mkv" || page.Samples[2].Path != "mouse.webm" {
		t.Fatal(page)
	}
	page = list(false, "b", 0, 100, false)
	if page.Total != 2 || len(page.Tags) != 0 || page.Samples[0].Tag != "b" {
		t.Fatal(page)
	}
	for _, test := range []struct {
		positive bool
		sibling  string
		want     int
	}{{false, "", 3}, {false, "b", 2}, {true, "", 3}} {
		page = list(test.positive, test.sibling, 0, 5000, true)
		if page.Total != -1 || len(page.Samples) != test.want || len(page.Tags) != 0 {
			t.Fatal(page)
		}
		seen := map[sampleMoment]bool{}
		for _, s := range page.Samples {
			k, err := checkedMoment("video", s)
			if err != nil || seen[k] || (s.Path == "dog.MP4") != test.positive {
				t.Fatal(s)
			}
			seen[k] = true
		}
	}
	if len(list(false, "", 0, 1, true).Samples) != 1 {
		t.Fatal("random limit ignored")
	}
}

func TestConceptCandidatePhotoEligibility(t *testing.T) {
	db := candidateDB(t)
	ctx := t.Context()
	pos, err := ListConceptCandidates(ctx, db, "photo", "p", true, "", 0, 10, false)
	if err != nil || pos.Total != 1 || len(pos.Samples) != 1 || pos.Samples[0].TimeStamp != nil || pos.Samples[0].Path != "dog.jpg" {
		t.Fatalf("%+v %v", pos, err)
	}
	neg, err := ListConceptCandidates(ctx, db, "photo", "p", false, "", 0, 10, true)
	if err != nil || len(neg.Samples) != 2 || neg.Samples[0].TimeStamp != nil || neg.Samples[1].TimeStamp != nil {
		t.Fatalf("%+v %v", neg, err)
	}
	resolved, err := ResolveConceptSamples(ctx, db, "photo", "p", true, nil, neg.Samples)
	if err != nil || len(resolved) != 3 {
		t.Fatal(resolved, err)
	}
	zero := 0.0
	for _, s := range []ConceptSample{{Path: "fly.png"}, {Path: "dog.MP4"}, {Path: "dog.jpg", TimeStamp: &zero}} {
		if _, err := ResolveConceptSamples(ctx, db, "photo", "p", false, []ConceptSample{s}, neg.Samples); err == nil {
			t.Fatal(s)
		}
	}
	if _, err = db.Exec("DELETE FROM media_embedding WHERE media_path=?", neg.Samples[0].Path); err != nil {
		t.Fatal(err)
	}
	if _, err := ResolveConceptSamples(ctx, db, "photo", "p", false, pos.Samples, neg.Samples); err == nil {
		t.Fatal("stale embedding")
	}
}

func TestResolveConceptSamples(t *testing.T) {
	db := candidateDB(t)
	ctx := t.Context()
	zero, one, wrong, nan := 0.0, 1.0, 55.0, math.NaN()
	first := ConceptSample{Path: "dog.MP4", TimeStamp: &zero}
	other := ConceptSample{Path: "cat.mkv", TimeStamp: &one, Tag: "b"}
	neg := []ConceptSample{other, other}
	selected, err := ResolveConceptSamples(ctx, db, "video", "p", true, []ConceptSample{first}, neg)
	if err != nil || len(selected) != 3 || !selected[0].Positive || !selected[1].Positive || selected[2].Positive || selected[2].Tag != "b" {
		t.Fatal(selected, err)
	}
	for _, s := range selected[:2] {
		if s.TimeStamp != nil && *s.TimeStamp == 0 {
			t.Fatal("first frame not excluded")
		}
	}
	selected, err = ResolveConceptSamples(ctx, db, "video", "p", false, []ConceptSample{first, first}, neg)
	if err != nil || len(selected) != 2 || *selected[0].TimeStamp != 0 {
		t.Fatal(selected, err)
	}
	for _, bad := range []ConceptSample{
		{Path: "missing.mp4", TimeStamp: &one}, {Path: "/fake.mp4"}, {Path: "bird.mov", TimeStamp: &one},
		{Path: "dog.MP4", TimeStamp: &wrong}, {Path: "cat.mkv", TimeStamp: &wrong},
		{Path: "cat.mkv", TimeStamp: &one, Tag: "outside"}, {Path: "cat.mkv", TimeStamp: &nan},
	} {
		if _, err := ResolveConceptSamples(ctx, db, "video", "p", true, nil, []ConceptSample{bad}); err == nil {
			t.Fatal("accepted negative", bad)
		}
	}
	for _, all := range []bool{true, false} {
		if _, err := ResolveConceptSamples(ctx, db, "video", "p", all, []ConceptSample{other}, neg); err == nil {
			t.Fatal("accepted stale positive or exclusion")
		}
	}
	if _, err := db.Exec("INSERT INTO media_tag_by_category VALUES ('cat.mkv','p','pets',17)"); err != nil {
		t.Fatal(err)
	}
	if _, err := ResolveConceptSamples(ctx, db, "video", "p", true, nil, neg); err == nil {
		t.Fatal("target video included among negatives")
	}
}

func TestConceptCrossCategoryVideo(t *testing.T) {
	db := candidateDB(t)
	ctx := t.Context()
	if _, err := db.Exec(`INSERT INTO media_tag_by_category VALUES
		('dog.MP4','outside','travel',NULL),('dog.MP4','outside','travel',-1),
		('dog.MP4','outside','travel',1.5),('dog.MP4','outside','travel',7),
		('bird.mov','outside','travel',1)`); err != nil {
		t.Fatal(err)
	}
	page, err := ListConceptCandidates(ctx, db, "video", "p", true, "outside", 0, 1, false)
	if err != nil || page.Total != 2 || len(page.Samples) != 1 {
		t.Fatal(page, err)
	}
	extra := page.Samples[0]
	if !extra.Manual || !extra.Positive || extra.Tag != "outside" || extra.Path != "dog.MP4" || extra.TimeStamp == nil || *extra.TimeStamp != 7 {
		t.Fatal(extra)
	}
	for _, random := range []bool{false, true} {
		neg, err := ListConceptCandidates(ctx, db, "video", "p", false, "outside", 0, 10, random)
		if err != nil || len(neg.Samples) != 1 {
			t.Fatal(neg, err)
		}
		s := neg.Samples[0]
		if s.Manual || s.Positive || s.Tag != "outside" || s.Path != "bird.mov" || s.TimeStamp == nil || *s.TimeStamp != 1 {
			t.Fatal(s)
		}
		for _, all := range []bool{false, true} {
			got, err := ResolveConceptSamples(ctx, db, "video", "p", all, page.Samples, neg.Samples)
			want := 2
			if all {
				want += 3
			}
			if err != nil || len(got) != want || !slices.ContainsFunc(got, func(s ConceptSample) bool {
				return s.Manual && s.Positive && s.Path == extra.Path && s.TimeStamp != nil && *s.TimeStamp == 7
			}) {
				t.Fatal(got, err)
			}
		}
	}
	neg := []ConceptSample{conceptSample("bird.mov", "outside", 1, false)}
	if _, err := db.Exec("DELETE FROM tag WHERE label='outside'"); err != nil {
		t.Fatal(err)
	}
	if _, err := ResolveConceptSamples(ctx, db, "video", "p", true, nil, neg); err == nil {
		t.Fatal("accepted a deleted source tag")
	}
}

func TestConceptCrossCategoryPhoto(t *testing.T) {
	db := candidateDB(t)
	ctx := t.Context()
	if _, err := db.Exec(`INSERT INTO media_tag_by_category VALUES
		('dog.jpg','outside','travel',7),('cat.jfif','outside','travel',2),
		('cat.jfif','outside','travel',3),('fly.png','outside','travel',0)`); err != nil {
		t.Fatal(err)
	}
	for _, positive := range []bool{true, false} {
		page, err := ListConceptCandidates(ctx, db, "photo", "p", positive, "outside", 0, 10, false)
		if err != nil || page.Total != 1 || len(page.Samples) != 1 {
			t.Fatal(page, err)
		}
		s := page.Samples[0]
		if s.Path != "cat.jfif" || s.TimeStamp != nil || s.Tag != "outside" || s.Manual != positive || s.Positive != positive {
			t.Fatal(s)
		}
	}
}

func TestConceptCandidateInput(t *testing.T) {
	db := candidateDB(t)
	for _, source := range []string{"p", "unknown"} {
		for _, positive := range []bool{true, false} {
			if _, err := ListConceptCandidates(t.Context(), db, "video", "p", positive, source, 0, 10, false); err == nil {
				t.Fatal(source)
			}
		}
	}
	for _, random := range []bool{true, false} {
		if _, err := ListConceptCandidates(t.Context(), db, "video", "p", false, "", 0, 5001, random); err == nil {
			t.Fatal("oversize page")
		}
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := ListConceptCandidates(ctx, db, "video", "p", false, "", 0, 1, false); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
}
