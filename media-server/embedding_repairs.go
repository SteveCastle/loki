package main

import (
	"log"
	"strings"

	"github.com/stevecastle/shrike/jobqueue"
	"github.com/stevecastle/shrike/tasks"
)

// A merge may happen in Electron while the server is offline. The request
// lives in that library until its own queue can accept the replacement job.
// Batch by model and let the regular embedding task skip any already repaired.
func queueEmbeddingRepairs(q *jobqueue.Queue) {
	if q == nil || q.Db == nil {
		return
	}
	rows, err := q.Db.Query(`SELECT r.rowid,r.media_path,r.model,m.path IS NOT NULL FROM embedding_repairs r
 LEFT JOIN media m ON m.path=r.media_path ORDER BY r.rowid LIMIT 256`)
	if err != nil {
		return
	}
	var last int64
	paths := map[string][]string{}
	for rows.Next() {
		var path, model string
		var live bool
		if err := rows.Scan(&last, &path, &model, &live); err != nil {
			rows.Close()
			return
		}
		if _, ok := tasks.EmbedModelByID(model); live && ok && !strings.ContainsAny(path, "\r\n\x00") && !strings.HasPrefix(path, "--") {
			paths[model] = append(paths[model], path)
		}
	}
	rows.Close()
	if rows.Err() != nil || last == 0 {
		return
	}
	for model, batch := range paths {
		if _, err := q.AddJob("", "embed", []string{"--model=" + model}, strings.Join(batch, "\n"), nil); err != nil {
			log.Printf("deferred embedding repair: %v", err)
			return
		}
	}
	if _, err := q.Db.Exec("DELETE FROM embedding_repairs WHERE rowid<=?", last); err != nil {
		log.Printf("could not acknowledge queued embedding repairs: %v", err)
	}
}
