package tasks

import (
	"database/sql"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/stevecastle/shrike/media"
)

func TestPublishQueryEmbedding(t *testing.T) {
	db, err := sql.Open("sqlite", ":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	db.SetMaxOpenConns(1)
	if err := media.InitializeSchema(db); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "query.jpg")
	if err := os.WriteFile(path, []byte("photo"), 0600); err != nil {
		t.Fatal(err)
	}
	source, err := media.CaptureEmbeddingSource(db, path)
	if err != nil {
		t.Fatal(err)
	}
	m := ActiveEmbedModel()
	v := make([]float32, m.Dim)
	v[0] = 1
	got, saved, err := publishQueryEmbedding(db, m, path, v, source)
	if err != nil || saved || len(got) != len(v) || got[0] != 1 {
		t.Fatalf("external photo: saved=%t err=%v", saved, err)
	}
	var count int
	if err = db.QueryRow("SELECT (SELECT count(*) FROM media)+(SELECT count(*) FROM media_embedding)").Scan(&count); err != nil || count != 0 {
		t.Fatal("external photo entered library", count, err)
	}
	if _, err = db.Exec(MediaUpsertSQL, path, source.Size, source.ModifiedNS/1e6); err != nil {
		t.Fatal(err)
	}
	if _, saved, err = publishQueryEmbedding(db, m, path, v, source); err != nil || !saved {
		t.Fatal("library photo should be saved", err)
	}
	if err = os.WriteFile(path, []byte("changed photo"), 0600); err != nil {
		t.Fatal(err)
	}
	if got, saved, err = publishQueryEmbedding(db, m, path, v, source); !errors.Is(err, media.ErrEmbeddingChanged) || saved || got != nil {
		t.Fatal("accepted changed photo", err)
	}
}
