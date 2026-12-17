package tasks

import (
	"embed"
	"encoding/json"
	"fmt"
	"path"
	"sort"
)

// Example workflows ship with the server so a new user can open one in the
// editor and see what a workflow does. They are read-only: opening one starts
// an unsaved workflow, so deleting a saved copy never brings it back.
//
//go:embed examples/*.json
var exampleFS embed.FS

// WorkflowExample is one shipped example.
type WorkflowExample struct {
	ID          string `json:"id"`
	Name        string `json:"name"`
	Description string `json:"description"`
	Graph       Graph  `json:"graph"`
}

// WorkflowExamples returns the shipped examples, by name.
func WorkflowExamples() ([]WorkflowExample, error) {
	files, err := exampleFS.ReadDir("examples")
	if err != nil {
		return nil, err
	}
	out := make([]WorkflowExample, 0, len(files))
	for _, f := range files {
		data, err := exampleFS.ReadFile(path.Join("examples", f.Name()))
		if err != nil {
			return nil, err
		}
		var ex WorkflowExample
		if err := json.Unmarshal(data, &ex); err != nil {
			return nil, fmt.Errorf("example %s: %w", f.Name(), err)
		}
		out = append(out, ex)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Name < out[j].Name })
	return out, nil
}
