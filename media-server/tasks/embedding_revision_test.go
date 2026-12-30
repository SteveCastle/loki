package tasks

import (
	"database/sql"
	"errors"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/stevecastle/shrike/media"
)

func TestEmbeddingRevisionAndEviction(t *testing.T) {
	db, err := sql.Open("sqlite", ":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	db.SetMaxOpenConns(1)
	if err := media.InitializeSchema(db); err != nil {
		t.Fatal(err)
	}
	m := ActiveEmbedModel()
	path := filepath.Join(t.TempDir(), "ref.jpg")
	if err := os.WriteFile(path, []byte("original"), 0600); err != nil {
		t.Fatal(err)
	}
	first, err := media.CaptureEmbeddingSource(db, path)
	if err != nil {
		t.Fatal(err)
	}
	if _, err = db.Exec(MediaUpsertSQL, path, first.Size, first.ModifiedNS/1e6); err != nil {
		t.Fatal(err)
	}
	v := make([]float32, m.Dim)
	v[0] = 1
	if err := media.UpsertEmbeddingForSource(db, path, m.ID, v, first); err != nil {
		t.Fatal(err)
	}
	if yes, err := media.HasEmbedding(db, path, m.ID); err != nil || !yes {
		t.Fatal(yes, err)
	}
	for _, invalid := range [][]float32{nil, {1}, make([]float32, m.Dim)} {
		if err := media.UpsertEmbeddingForSource(db, path, m.ID, invalid, first); err == nil {
			t.Fatal("invalid embedding accepted")
		}
	}
	v[0] = float32(math.NaN())
	if err := media.UpsertEmbeddingForSource(db, path, m.ID, v, first); err == nil {
		t.Fatal("NaN accepted")
	}
	v[0] = 1
	if _, err := db.Exec("UPDATE media_embedding SET profile='old'"); err != nil {
		t.Fatal(err)
	}
	if yes, err := media.HasEmbedding(db, path, m.ID); yes || err != nil {
		t.Fatal("accepted incompatible profile", err)
	}
	if err := os.WriteFile(path, []byte("new file"), 0600); err != nil {
		t.Fatal(err)
	}
	changed := time.Unix(0, first.ModifiedNS).Add(time.Second)
	if err := os.Chtimes(path, changed, changed); err != nil {
		t.Fatal(err)
	}
	next, err := media.CaptureEmbeddingSource(db, path)
	if err != nil {
		t.Fatal(err)
	}
	newer := make([]float32, m.Dim)
	newer[1] = 1
	if err := media.UpsertEmbeddingForSource(db, path, m.ID, newer, next); err != nil {
		t.Fatal(err)
	}
	if err := media.UpsertEmbeddingForSource(db, path, m.ID, v, first); !errors.Is(err, media.ErrEmbeddingChanged) {
		t.Fatal("stale writer", err)
	}
	if got, ok, err := media.GetEmbedding(db, path, m.ID); err != nil || !ok || got[1] != 1 {
		t.Fatal("newer vector lost", err)
	}
	idx, err := BuildIndexFromDB(db, m.ID, nil)
	if err != nil {
		t.Fatal(err)
	}
	SetVectorIndexForModel(idx, m.ID)
	defer SetVectorIndex(nil)
	if _, err = db.Exec(MediaUpsertSQL, path, next.Size, next.ModifiedNS/1e6); err != nil {
		t.Fatal(err)
	}
	if hits, err := SearchByVector(db, m.ID, newer, 1); err != nil || len(hits) != 1 {
		t.Fatal("newly encoded vector evicted", hits, err)
	}
	if _, err = db.Exec("UPDATE media_embedding SET profile='',source_size=NULL,source_ns=NULL"); err != nil {
		t.Fatal(err)
	}
	if _, err = db.Exec(MediaUpsertSQL, path, next.Size, float64(next.ModifiedNS/1e6)+1.25); err != nil {
		t.Fatal(err)
	}
	if yes, err := media.HasEmbedding(db, path, m.ID); !yes || err != nil {
		t.Fatal("rounding evicted a legacy vector", err)
	}
	if _, err = db.Exec(MediaUpsertSQL, path, next.Size+1, next.ModifiedNS/1e6); err != nil {
		t.Fatal(err)
	}
	if hits, err := SearchByVector(db, m.ID, newer, 1); err != nil || len(hits) != 0 {
		t.Fatal("stale memory index", hits, err)
	}
	var repairs int
	if err = db.QueryRow("SELECT count(*) FROM embedding_repairs WHERE media_path=? AND model=?", path, m.ID).Scan(&repairs); err != nil || repairs != 1 {
		t.Fatal("missing repair", repairs, err)
	}
	if err := media.UpsertEmbeddingForSource(db, path, m.ID, newer, next); err != nil {
		t.Fatal(err)
	}
	if err = db.QueryRow("SELECT count(*) FROM embedding_repairs").Scan(&repairs); err != nil || repairs != 0 {
		t.Fatal("redundant repair", repairs, err)
	}
	if _, err = db.Exec("UPDATE media_embedding SET profile='',dim=1,vector=x'0000803F'"); err != nil {
		t.Fatal(err)
	}
	if yes, err := media.HasEmbedding(db, path, m.ID); yes || err != nil {
		t.Fatal("accepted incorrect legacy dimension", err)
	}
}

func TestEmbeddingRevisionIdentity(t *testing.T) {
	m := ActiveEmbedModel()
	initial := encoderRevision(m, "encoderA")
	if encoderRevision(m, "encoderB") == initial {
		t.Fatal("digest omitted")
	}
	m.Pooling += "different"
	if encoderRevision(m, "encoderA") == initial {
		t.Fatal("pooling omitted")
	}
}
