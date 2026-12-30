package embedindex

import (
	"math"
	"testing"
)

func TestRejectInvalidVectors(t *testing.T) {
	for _, idx := range []VectorIndex{New(), NewCentered()} {
		idx.Add("ok", []float32{1, 0})
		for _, v := range [][]float32{nil, {0, 0}, {1}, {1, 2, 3}, {1, float32(math.NaN())}, {float32(math.Inf(-1)), 0}} {
			idx.Add("bad", v)
			idx.Add("ok", v)
			if got := idx.Search(v, 2); len(got) != 0 {
				t.Fatal("accepted invalid query", got)
			}
		}
		hits := idx.Search([]float32{1, 0}, 2)
		if len(hits) != 1 || hits[0].Path != "ok" || hits[0].Score != 1 {
			t.Fatal(hits)
		}
	}
}
