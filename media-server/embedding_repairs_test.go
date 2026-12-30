package main

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/stevecastle/shrike/jobqueue"
	"github.com/stevecastle/shrike/media"
	"github.com/stevecastle/shrike/tasks"
)

func TestMergeEmbeddingRepairAfterDifferentContents(t *testing.T) {
	db := newFacesTestDB(t)
	dir := t.TempDir()
	target, src := filepath.Join(dir, "kept.jpg"), filepath.Join(dir, "src.jpg")
	m := tasks.ActiveEmbedModel()
	for i, path := range []string{target, src} {
		data := make([]byte, 3*1024*1024+1)
		data[len(data)-1] = byte(i)
		if err := os.WriteFile(path, data, 0600); err != nil {
			t.Fatal(err)
		}
		if _, err := db.Exec("INSERT INTO media(path,hash) VALUES(?,'same partial hash')", path); err != nil {
			t.Fatal(err)
		}
	}
	v := make([]float32, m.Dim)
	v[0] = 1
	if err := media.UpsertEmbedding(db, src, m.ID, v, 0); err != nil {
		t.Fatal(err)
	}
	got, err := media.MergeInto(t.Context(), db, target, []string{src})
	if err != nil || got.Embeddings != 0 {
		t.Fatal(got, err)
	}
	q := jobqueue.NewQueueWithDB(db)
	defer q.Close()
	queueEmbeddingRepairs(q)
	queueEmbeddingRepairs(q)
	jobs := q.GetJobs()
	if len(jobs) != 1 {
		t.Fatal("expected one repair task", len(jobs))
	}
	for _, j := range jobs {
		if j.Command != "embed" || j.Input != target || len(j.Arguments) != 1 || j.Arguments[0] != "--model="+m.ID {
			t.Fatal(j)
		}
	}
}

func TestImportEmbeddingRejectsMalformedAndStale(t *testing.T) {
	src, dst := newFacesTestDB(t), newFacesTestDB(t)
	dir := t.TempDir()
	uploads := map[string]string{}
	m := tasks.ActiveEmbedModel()
	for _, key := range []string{"first", "invalid", "stale", "last"} {
		p := filepath.Join(dir, key+".jpg")
		uploads[key] = p
		if err := os.WriteFile(p, []byte(key), 0600); err != nil {
			t.Fatal(err)
		}
		if _, err := dst.Exec("INSERT INTO media(path) VALUES(?)", p); err != nil {
			t.Fatal(err)
		}
		v := make([]byte, m.Dim*4)
		if key != "invalid" {
			v[3] = 63
		}
		profile := media.EmbeddingProfile(m.ID)
		if key == "stale" {
			profile = "incompatible"
		}
		if _, err := src.Exec("INSERT INTO media_embedding(media_path,model,dim,vector,profile) VALUES(?,?,?,?,?)", key, m.ID, m.Dim, v, profile); err != nil {
			t.Fatal(err)
		}
	}
	res := new(importResult)
	if err := importEmbeddings(src, dst, uploads, res); err != nil {
		t.Fatal(err)
	}
	got, err := media.LoadAllEmbeddings(dst, m.ID)
	if err != nil || len(got) != 2 || len(res.Warnings) != 1 {
		t.Fatal("expected two kept and one aggregate warning", len(got), err, res.Warnings)
	}
}
