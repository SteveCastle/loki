package media

import (
	"context"
	"errors"
	"testing"
)

func TestEmbeddingStreamPagesAndCancellation(t *testing.T) {
	db := newEmbedDB(t)
	defer db.Close()
	db.SetMaxOpenConns(1)
	if _, err := db.Exec(`WITH RECURSIVE ids(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM ids WHERE i<520)
	INSERT INTO media_embedding(media_path,model,dim,vector)
	SELECT printf('item-%d',i),'test',1,x'0000803f' FROM ids`); err != nil {
		t.Fatal(err)
	}
	count := 0
	err := StreamEmbeddings(db, "test", 1, func(path string, v []float32) {
		if len(v) != 1 || v[0] != 1 {
			t.Fatalf("unexpected vector for %s: %v", path, v)
		}
		count++
		// A non-batched implementation would deadlock on this write. A
		// late insert must be left for the rebuild's change replay.
		if count == 1 {
			if err := UpsertEmbedding(db, "late", "test", []float32{1}, 0); err != nil {
				t.Fatal(err)
			}
		}
	})
	if err != nil || count != 520 {
		t.Fatal(err, count)
	}
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	count = 0
	err = StreamEmbeddingsContext(ctx, db, "test", 1, func(string, []float32) { count++; cancel() })
	if !errors.Is(err, context.Canceled) || count != 1 {
		t.Fatal(err, count)
	}
}
