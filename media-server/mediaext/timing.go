package mediaext

import (
	"encoding/json"
	"math"
	"strconv"
)

// VideoDuration reads ffprobe output for V:0. Attached artwork and an
// audio track that continues after the picture ends must not shift a seek.
func VideoDuration(output []byte) float64 {
	type timing struct{ Duration string }
	var result struct {
		Streams []timing
		Format  timing
	}
	if json.Unmarshal(output, &result) != nil {
		return 0
	}
	for _, source := range append(result.Streams, result.Format) {
		if d, err := strconv.ParseFloat(source.Duration, 64); err == nil && d > 0 && !math.IsInf(d, 0) {
			return d
		}
	}
	return 0
}
