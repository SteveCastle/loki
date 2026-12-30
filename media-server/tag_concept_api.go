package main

import (
	"encoding/json"
	"errors"
	"io"
	"net/http"

	"github.com/stevecastle/shrike/tasks"
)

// The library is authoritative for sample membership. The client can neither
// choose a database nor supply an output path or an executable.
func tagConceptHandler(deps *Dependencies) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Cache-Control", "no-store")
		if r.Method != http.MethodPost {
			httpError(w, "use POST", 405)
			return
		}
		var req struct {
			Action, Mode, Label, Sibling string
			Positive, Random             bool
			Offset, Limit                int
			Selection                    *tasks.ConceptSelection
		}
		decoder := json.NewDecoder(http.MaxBytesReader(w, r.Body, 16<<20))
		decoder.DisallowUnknownFields()
		if err := decoder.Decode(&req); err != nil {
			var large *http.MaxBytesError
			if errors.As(err, &large) {
				httpError(w, "selection exceeds 16 MiB", 413)
			} else {
				httpError(w, "invalid concept request", 400)
			}
			return
		}
		if decoder.Decode(new(any)) != io.EOF || req.Label == "" || (req.Mode != "photo" && req.Mode != "video") {
			httpError(w, "choose a tag and Photo or Video", 400)
			return
		}
		q := deps.Queue
		if q == nil || q.Db == nil || q.Db != deps.DB {
			httpError(w, "library unavailable, reconnect to the media server", 503)
			return
		}
		ctx := r.Context()
		var data any
		var err error
		switch req.Action {
		case "examples":
			if req.Limit == 0 {
				req.Limit = 36
			}
			if req.Offset < 0 || req.Limit < 1 || req.Limit > 5000 || (!req.Random && req.Limit > 100) || req.Random && req.Positive {
				httpError(w, "invalid example page", 400)
				return
			}
			data, err = tasks.ListConceptCandidates(ctx, q.Db, req.Mode, req.Label, req.Positive, req.Sibling, req.Offset, req.Limit, req.Random)
		case "status":
			data, err = tasks.TagConceptStatus(ctx, q, req.Mode, req.Label)
		case "train":
			if req.Selection == nil || req.Selection.Label != req.Label {
				httpError(w, "selection does not match tag", 400)
				return
			}
			data, err = tasks.QueueTagConcept(ctx, q, req.Mode, *req.Selection)
		default:
			httpError(w, "unknown concept action", 400)
			return
		}
		if err != nil {
			httpError(w, err.Error(), 400)
			return
		}
		if req.Action == "train" {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusAccepted)
		}
		writeJSON(w, data)
	}
}
