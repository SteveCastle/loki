package tasks

import (
	"context"
	"strings"
	"testing"
)

// Every option that names a list names one OptionPicks can resolve, and stays
// a string (a typed or wired-in name must still work).
func TestOptionPicksResolve(t *testing.T) {
	orig := listDreamModels
	listDreamModels = func(context.Context) ([]byte, string, error) { return nil, "", errDreamNotInstalled }
	t.Cleanup(func() { listDreamModels = orig })

	seen := 0
	for id, task := range GetTasks() {
		for _, o := range task.Options {
			if o.Picks == "" {
				continue
			}
			seen++
			if o.Type != "string" {
				t.Errorf("%s.%s picks from a list but is a %s", id, o.Name, o.Type)
			}
			if _, err := OptionPicks(context.Background(), o.Picks); err != nil {
				t.Errorf("%s.%s: %v", id, o.Name, err)
			}
		}
	}
	if seen == 0 {
		t.Error("no option picks from a list")
	}
	if _, err := OptionPicks(context.Background(), "nope"); err == nil || !strings.Contains(err.Error(), "no such list") {
		t.Errorf("unknown list: %v", err)
	}
}
