package tasks

// TimeStamp is in seconds. A nil value selects the midpoint of a video,
// while a pointer to zero explicitly selects the beginning.
type ConceptSample struct {
	Path      string   `json:"path"`
	TimeStamp *float64 `json:"timeStamp"`
	Tag       string   `json:"tag"`
	Positive  bool     `json:"positive"`
	// Palette choices and extra matches are independent of the target tag.
	Manual bool `json:"manual,omitempty"`
	// Keep hand-picked non-matches when drawing a new random sample.
	Pinned bool `json:"pinned,omitempty"`
}

type ConceptSelection struct {
	Label    string `json:"label"`
	Phrase   string `json:"phrase"`
	Temporal bool   `json:"temporal"`
	All      bool   `json:"all"`
	// With All, ordinary positives are exceptions; manual positives are
	// always included. Negatives can be tagged examples or manual choices.
	Positives []ConceptSample `json:"positives"`
	Negatives []ConceptSample `json:"negatives"`
}
