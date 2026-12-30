package tasks

// TimeStamp is in seconds. A nil value selects the midpoint of a video,
// while a pointer to zero explicitly selects the beginning.
type ConceptSample struct {
	Path      string   `json:"path"`
	TimeStamp *float64 `json:"timeStamp"`
	Tag       string   `json:"tag"`
	Positive  bool     `json:"positive"`
}

type ConceptSelection struct {
	Label    string `json:"label"`
	Phrase   string `json:"phrase"`
	Temporal bool   `json:"temporal"`
	All      bool   `json:"all"`
	// When All is set, Positives are exceptions to the tag's current examples.
	Positives []ConceptSample `json:"positives"`
	Negatives []ConceptSample `json:"negatives"`
}
