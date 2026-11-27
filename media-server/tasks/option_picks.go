package tasks

import (
	"context"
	"fmt"

	"github.com/stevecastle/shrike/appconfig"
)

// Lists an option's value is picked from when the list is only known on a
// running server (TaskOption.Picks): the models an engine has, not a fixed
// set of choices. The option stays a string, so a typed or wired-in name
// still works; the workflow editor offers the list as a drop-down.
const (
	PicksDreamModels   = "dream-models"
	PicksReshootModels = "reshoot-models"
)

// OptionPick is one entry of such a list.
type OptionPick struct {
	Value string `json:"value"`
	Label string `json:"label"`
}

// OptionPickList is a list as GET /tasks?picks=NAME serves it.
type OptionPickList struct {
	Picks []OptionPick `json:"picks"`
	// Default says what an empty value runs.
	Default string `json:"default,omitempty"`
	// Note explains an empty list.
	Note string `json:"note,omitempty"`
}

// OptionPicks resolves a list by name.
func OptionPicks(ctx context.Context, name string) (OptionPickList, error) {
	l := OptionPickList{Picks: []OptionPick{}}
	switch name {
	case PicksDreamModels:
		models := DreamModels(ctx, false)
		l.Default, l.Note = models.Default, models.Note
		for _, m := range models.Models {
			label := m.Label
			if label == "" {
				label = m.File
			}
			if m.ArchitectureName != "" {
				label += " · " + m.ArchitectureName
			}
			if !m.Local && m.DownloadGB > 0 {
				label += fmt.Sprintf(" (downloads %.0f GB)", m.DownloadGB)
			}
			l.Picks = append(l.Picks, OptionPick{Value: m.File, Label: label})
		}
	case PicksReshootModels:
		for _, m := range ReshootModelChoices(appconfig.Get()) {
			l.Picks = append(l.Picks, OptionPick{Value: m.File, Label: m.Label + " · " + m.Recipe})
		}
		l.Default = "the Model setting's own file"
		if len(l.Picks) == 0 {
			l.Note = "no extra models are configured (config.json reshootModels)"
		}
	default:
		return l, fmt.Errorf("no such list: %s", name)
	}
	return l, nil
}
