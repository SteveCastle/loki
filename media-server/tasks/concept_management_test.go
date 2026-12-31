package tasks

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/stevecastle/shrike/jobqueue"
)

func TestStandaloneConceptManagement(t *testing.T) {
	t.Setenv("LOWKEY_CONFIG_PATH", filepath.Join(t.TempDir(), "config.json"))
	ctx, db := t.Context(), candidateDB(t)
	q := jobqueue.NewQueueWithDB(db)
	t.Cleanup(q.Close)
	dir := conceptDirectory("video")
	if err := os.MkdirAll(dir, 0700); err != nil {
		t.Fatal(err)
	}
	publishTestConcept(t, dir, "a", "long jump", 0)
	publishTestConcept(t, dir, "b", "wave", 1)
	c, err := ListManagedConcepts(ctx, q, "")
	if err != nil || len(c) != 2 || c[0].Label != "" || c[0].Origin != "script" {
		t.Fatal(c, err)
	}
	m := c[1]
	if err = ChangeManagedConcept(ctx, q, "video", m.ID, "rename", "LONG-jump"); err == nil {
		t.Fatal("accepted normalized collision")
	}
	if err = ChangeManagedConcept(ctx, q, "video", m.ID, "rename", "hand motion"); err != nil {
		t.Fatal(err)
	}
	match := func(phrase string) *learnedMotion {
		return matchVideoConcepts([]QueryTerm{{Kind: "text", Value: phrase, Weight: 1}}, loadVideoConcepts(dir))
	}
	if match("wave") != nil || match("a hand motion outdoors") == nil {
		t.Fatal("trigger not replaced")
	}
	c, err = ListManagedConcepts(ctx, q, "")
	if err != nil || len(c) != 2 || c[0].Phrase != "hand motion" {
		t.Fatal(c, err)
	}
	if err = ChangeManagedConcept(ctx, q, "video", c[0].ID, "delete", ""); err != nil {
		t.Fatal(err)
	}
	if match("hand motion") != nil || match("long jump") == nil {
		t.Fatal("wrong model deleted")
	}
}
