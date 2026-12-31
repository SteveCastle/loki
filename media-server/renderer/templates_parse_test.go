package renderer

import (
	"bytes"
	"testing"
)

// TestTemplatesParse forces ParseFS over all embedded templates; a syntax error
// in any *.go.html (e.g. an unclosed action) makes initTemplates log.Fatalf,
// failing this test. Guards hand-edited config.go.html changes.
func TestTemplatesParse(t *testing.T) {
	tmpls := Templates()
	if tmpls == nil {
		t.Fatal("Templates() returned nil")
	}
	for _, name := range []string{"config", "jobs"} {
		if tmpls.Lookup(name) == nil {
			t.Errorf("expected template %q to be defined", name)
		}
	}
}

func TestConceptsPanel(t *testing.T) {
	var page bytes.Buffer
	if err := Templates().ExecuteTemplate(&page, "concepts-panel", nil); err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{`id="concept-filter"`, `id="concept-dialog"`, `/api/tags/concepts`} {
		if !bytes.Contains(page.Bytes(), []byte(want)) {
			t.Errorf("concept manager missing %s", want)
		}
	}
}
