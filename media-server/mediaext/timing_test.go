package mediaext

import "testing"

func TestVideoDuration(t *testing.T) {
	for data, want := range map[string]float64{
		`{"streams":[{"duration":"4.75"}],"format":{"duration":"12"}}`: 4.75,
		`{"streams":[{"duration":"N/A"}],"format":{"duration":"12"}}`:  12,
		`{"streams":[{"duration":"Inf"}],"format":{"duration":"NaN"}}`: 0,
		`{}`: 0,
	} {
		if got := VideoDuration([]byte(data)); got != want {
			t.Fatal(data, got)
		}
	}
}
