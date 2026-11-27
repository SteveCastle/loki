package tasks

import (
	"strconv"
	"strings"

	"github.com/stevecastle/shrike/jobqueue"
)

// TaskOption describes a single configurable parameter for a task.
type TaskOption struct {
	Name        string   `json:"name"`
	Label       string   `json:"label"`
	Type        string   `json:"type"` // "string", "bool", "enum", "multi-enum", "number"
	Choices     []string `json:"choices,omitempty"`
	Default     any      `json:"default,omitempty"`
	Required    bool     `json:"required,omitempty"`
	Description string   `json:"description,omitempty"`
	// Path marks a string option that names something on disk: PathFolder,
	// PathFile or PathFiles (one path per line). The workflow editor gives it
	// a Browse button and a connector of that type instead of a text one.
	Path string `json:"path,omitempty"`
	// Kinds are the media kinds a PathFile / PathFiles option takes (image,
	// video, audio); empty = any file.
	Kinds []string `json:"kinds,omitempty"`
	// Picks names a list the value is picked from that only a running
	// server knows (option_picks.go, GET /tasks?picks=NAME): the workflow
	// editor shows it as a drop-down. Any other value is still accepted.
	Picks string `json:"picks,omitempty"`
}

// TaskOption.Path values.
const (
	PathFolder = "folder"
	PathFile   = "file"
	PathFiles  = "files"
)

// ParseOptions extracts typed option values from a job's Arguments slice,
// falling back to each option's default when the flag is absent.
func ParseOptions(j *jobqueue.Job, options []TaskOption) map[string]any {
	result := make(map[string]any)
	for _, opt := range options {
		if opt.Default != nil {
			result[opt.Name] = opt.Default
		} else {
			switch opt.Type {
			case "bool":
				result[opt.Name] = false
			case "number":
				result[opt.Name] = 0.0
			default:
				result[opt.Name] = ""
			}
		}
	}

	optMap := make(map[string]*TaskOption, len(options))
	for i := range options {
		optMap[options[i].Name] = &options[i]
	}

	args := j.Arguments
	for i := 0; i < len(args); i++ {
		arg := args[i]
		if !strings.HasPrefix(arg, "--") {
			continue
		}
		key := strings.TrimPrefix(arg, "--")
		value := ""
		hasEquals := false
		if eqIdx := strings.Index(key, "="); eqIdx >= 0 {
			value = key[eqIdx+1:]
			key = key[:eqIdx]
			hasEquals = true
		}
		opt, ok := optMap[key]
		if !ok {
			continue
		}
		switch opt.Type {
		case "bool":
			if hasEquals {
				result[key] = value == "true" || value == "1" || value == "yes"
			} else if i+1 < len(args) && isBoolLiteral(args[i+1]) {
				// POST /create's `fields` arrive as "--name value" pairs, so a
				// bool field the UI sets to false shows up as "--name false".
				// Consume an explicit literal so that means false, not true.
				i++
				v := strings.ToLower(args[i])
				result[key] = v == "true" || v == "1" || v == "yes"
			} else {
				result[key] = true
			}
		case "number":
			if !hasEquals && i+1 < len(args) && !strings.HasPrefix(args[i+1], "--") {
				i++
				value = args[i]
			}
			if n, err := strconv.ParseFloat(value, 64); err == nil {
				result[key] = n
			}
		default:
			if !hasEquals && i+1 < len(args) && !strings.HasPrefix(args[i+1], "--") {
				i++
				value = args[i]
			}
			result[key] = value
		}
	}
	return result
}

// isBoolLiteral reports whether s is an explicit boolean value token
// ("true"/"false"/"1"/"0"/"yes"/"no", any case).
func isBoolLiteral(s string) bool {
	switch strings.ToLower(s) {
	case "true", "false", "1", "0", "yes", "no":
		return true
	}
	return false
}
