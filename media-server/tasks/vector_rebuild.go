package tasks

import (
	"database/sql"
	"errors"
	"log"
	"sort"
	"sync"

	"github.com/stevecastle/shrike/embedindex"
	"github.com/stevecastle/shrike/embedvec"
	"github.com/stevecastle/shrike/media"
)

// Only one private copy may exist at once. The search lock protects the
// publication and the journal, never the SQLite scan or replay reads.
var (
	rebuildMu         sync.Mutex
	vectorIndexDB     *sql.DB
	vectorBuild       *indexBuild
	invalidEmbeddings map[string]struct{}
)

type indexBuild struct {
	db             *sql.DB
	model          string
	dim            int
	index          embedindex.VectorIndex
	dirty, invalid map[string]struct{}
}

func newVectorBuild(db *sql.DB, model string) *indexBuild {
	m, _ := EmbedModelByID(model)
	return &indexBuild{db: db, model: model, dim: m.Dim, index: embedindex.NewCentered(),
		dirty: map[string]struct{}{}, invalid: map[string]struct{}{}}
}

func clearVectorBuildLocked(db *sql.DB) {
	vectorIndexDB = db
	vectorBuild = nil
	invalidEmbeddings = nil
}

// ResetVectorIndexForDB invalidates a build on the old library, even if it
// finishes after the switch. Until publication, searches use SQLite.
func ResetVectorIndexForDB(db *sql.DB) {
	vectorIndexMu.Lock()
	defer vectorIndexMu.Unlock()
	clearVectorBuildLocked(db)
	vectorIndex, vectorIndexModel = nil, ""
}

// Called with vectorIndexMu held. Legacy callers can omit the database or
// model, while production rebuilds bind both.
func indexMatchesDB(db *sql.DB, model string) bool {
	return vectorIndex != nil && (db == nil || vectorIndexDB == nil || vectorIndexDB == db) &&
		(model == "" || vectorIndexModel == "" || model == vectorIndexModel)
}

// Record only keys, coalescing repeat updates. Replay reads the latest
// committed value rather than relying on the order of worker callbacks.
func recordVectorChange(db *sql.DB, model, path string) {
	b := vectorBuild
	if b != nil && (db == nil || db == b.db) && (model == "" || model == b.model) {
		b.dirty[path] = struct{}{}
	}
}

// InvalidEmbeddingPaths reports only the installed index's rejected rows.
// They remain on disk for inspection or a targeted re-embed.
func InvalidEmbeddingPaths(db *sql.DB, model string, limit int) (int, []string) {
	vectorIndexMu.Lock()
	defer vectorIndexMu.Unlock()
	paths := []string{}
	if !indexMatchesDB(db, model) {
		return 0, paths
	}
	if limit > 0 {
		for path := range invalidEmbeddings {
			paths = append(paths, path)
		}
		sort.Strings(paths)
		paths = paths[:min(limit, len(paths))]
	}
	return len(invalidEmbeddings), paths
}

func (b *indexBuild) scan(progress IndexProgress) error {
	total, done := 0, 0
	if progress != nil {
		if err := b.db.QueryRow("SELECT count(*) FROM media_embedding WHERE model=?", b.model).Scan(&total); err != nil {
			return err
		}
		progress(0, total)
	}
	err := media.StreamEmbeddings(b.db, b.model, b.dim, func(path string, v []float32) {
		if v == nil {
			b.invalid[path] = struct{}{}
		} else {
			b.index.Add(path, v)
		}
		done++
		if progress != nil && done%512 == 0 && done < total {
			progress(done, total)
		}
	})
	if err == nil && progress != nil && total > 0 {
		progress(total, total)
	}
	return err
}

func (b *indexBuild) replay(dirty map[string]struct{}) error {
	paths := make([]string, 0, 512)
	for path := range dirty {
		paths = append(paths, path)
		delete(dirty, path)
		if len(paths) < cap(paths) && len(dirty) > 0 {
			continue
		}
		current, err := media.GetEmbeddingsForPaths(b.db, b.model, paths)
		if err != nil {
			return err
		}
		for _, path := range paths {
			if vec, ok := current[path]; ok && embedvec.Valid(vec, b.dim) {
				b.index.Add(path, vec)
			} else {
				b.index.Delete(path)
			}
			delete(b.invalid, path)
		}
		paths = paths[:0]
	}
	return nil
}

var errIndexSuperseded = errors.New("vector index rebuild superseded")

func rebuildVectorIndex(db *sql.DB, progress IndexProgress) (string, int, error) {
	rebuildMu.Lock()
	defer rebuildMu.Unlock()
	model := ActiveEmbedModel().ID
	b := newVectorBuild(db, model)
	vectorIndexMu.Lock()
	if vectorIndexDB != nil && vectorIndexDB != db {
		vectorIndexMu.Unlock()
		return model, 0, errIndexSuperseded
	}
	vectorBuild = b
	vectorIndexMu.Unlock()
	defer func() {
		vectorIndexMu.Lock()
		if vectorBuild == b {
			vectorBuild = nil
		}
		vectorIndexMu.Unlock()
	}()
	if err := b.scan(progress); err != nil {
		return model, 0, err
	}
	media.SyncEmbeddingChanges(db, model)
	for {
		vectorIndexMu.Lock()
		if vectorBuild != b || ActiveEmbedModel().ID != model {
			vectorIndexMu.Unlock()
			return model, 0, errIndexSuperseded
		}
		if len(b.dirty) == 0 {
			size, skipped := b.index.Len(), len(b.invalid)
			vectorIndex, vectorIndexDB, vectorIndexModel = b.index, db, model
			invalidEmbeddings, vectorBuild = b.invalid, nil
			vectorIndexMu.Unlock()
			if skipped > 0 {
				log.Printf("embedding index: skipped %d invalid %s rows; inspect /api/index/missing?invalid=true for targeted repair", skipped, model)
			}
			return model, size, nil
		}
		dirty := b.dirty
		b.dirty = map[string]struct{}{}
		vectorIndexMu.Unlock()
		if err := b.replay(dirty); err != nil {
			return model, 0, err
		}
	}
}
