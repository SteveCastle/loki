package tasks

import (
	"bytes"
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"math/cmplx"
	"os/exec"
	"strconv"
	"strings"

	"github.com/stevecastle/shrike/platform"
)

// A sound track's tempo, for Enhance: the text model cannot hear the track,
// and a BPM is enough for it to pick moves of the right pace and feel. The
// video model does the syncing itself from the track (the prompt only anchors
// the movement to <Audio 1>), so nothing finer than the tempo is given.
// Spectral-flux onsets (weighted down the spectrum like mel bands) and their
// autocorrelation over 60-200 BPM with a prior around 120, folded into one
// octave, 70-140 BPM.

const (
	tempoRate = 11025
	tempoWin  = 512
	tempoHop  = 128
)

// trackTempo is the BPM of `dur` seconds of the track from `start`; 0 when it
// has no clear, regular beat.
func trackTempo(ctx context.Context, path string, start, dur float64) (float64, error) {
	ff := toolPath("ffmpeg")
	if ff == "" {
		return 0, fmt.Errorf("ffmpeg not found")
	}
	cmd := exec.CommandContext(ctx, ff, "-v", "error", "-nostdin",
		"-ss", strconv.FormatFloat(math.Max(0, start), 'f', 4, 64), "-t", strconv.FormatFloat(dur, 'f', 4, 64), "-i", path,
		"-vn", "-ac", "1", "-ar", strconv.Itoa(tempoRate), "-f", "f32le", "-")
	platform.HideSubprocessWindow(cmd)
	var out, errb bytes.Buffer
	cmd.Stdout, cmd.Stderr = &out, &errb
	if err := cmd.Run(); err != nil {
		return 0, fmt.Errorf("decode %s: %v %s", path, err, strings.TrimSpace(errb.String()))
	}
	pcm := make([]float32, out.Len()/4)
	if err := binary.Read(bytes.NewReader(out.Bytes()[:len(pcm)*4]), binary.LittleEndian, pcm); err != nil {
		return 0, err
	}
	return tempoOf(pcm), nil
}

// tempoOf is the BPM of mono samples at tempoRate (0 without a steady beat).
func tempoOf(pcm []float32) float64 {
	on := onsetStrength(pcm)
	fps := float64(tempoRate) / tempoHop
	if len(on) < int(3*fps) {
		return 0
	}
	ac := func(lag int) float64 {
		s := 0.0
		for i := lag; i < len(on); i++ {
			s += on[i] * on[i-lag]
		}
		return s / float64(len(on)-lag)
	}
	zero := ac(0)
	if zero <= 0 {
		return 0
	}
	minLag, maxLag := int(60*fps/200), min(int(math.Ceil(60*fps/60)), len(on)/2-1)
	bestLag, best := 0, 0.0
	for lag := minLag; lag <= maxLag; lag++ {
		w := math.Exp(-0.5 * math.Pow(math.Log2(60*fps/float64(lag)/120), 2))
		if s := ac(lag) * w; s > best {
			best, bestLag = s, lag
		}
	}
	if bestLag <= minLag || ac(bestLag)/zero < 0.25 {
		return 0
	}
	// parabolic refinement between neighbouring lags
	period := float64(bestLag)
	y0, y1, y2 := ac(bestLag-1), ac(bestLag), ac(bestLag+1)
	if d := y0 - 2*y1 + y2; d < 0 {
		period += 0.5 * (y0 - y2) / d
	}
	bpm := 60 * fps / period
	// one octave for every window of a song (a 146 BPM trap beat is felt, and danced, at 73)
	for bpm >= 140 {
		bpm /= 2
	}
	for bpm < 70 {
		bpm *= 2
	}
	return bpm
}

// onsetStrength is the positive spectral flux per hop, less its local mean
// and clipped at zero.
func onsetStrength(pcm []float32) []float64 {
	han := make([]float64, tempoWin)
	for i := range han {
		han[i] = 0.5 - 0.5*math.Cos(2*math.Pi*float64(i)/tempoWin)
	}
	prev := make([]float64, tempoWin/2)
	buf := make([]complex128, tempoWin)
	var flux []float64
	for at := 0; at+tempoWin <= len(pcm); at += tempoHop {
		for i := range buf {
			buf[i] = complex(float64(pcm[at+i])*han[i], 0)
		}
		fft(buf)
		f := 0.0
		for k := 1; k < tempoWin/2; k++ {
			m := math.Log1p(100 * cmplx.Abs(buf[k]))
			if d := m - prev[k]; d > 0 && at > 0 {
				// (weighted down the spectrum, so hi-hats between the beats do not outweigh kicks and snares)
				f += d / math.Sqrt(float64(k))
			}
			prev[k] = m
		}
		flux = append(flux, f)
	}
	out := make([]float64, len(flux))
	for i := range flux {
		s, c := 0.0, 0
		for j := max(0, i-17); j <= min(len(flux)-1, i+17); j++ {
			s += flux[j]
			c++
		}
		out[i] = math.Max(0, flux[i]-s/float64(c))
	}
	return out
}

// fft is an in-place radix-2 FFT (len(a) a power of two).
func fft(a []complex128) {
	n := len(a)
	for i, j := 1, 0; i < n; i++ {
		bit := n >> 1
		for ; j&bit != 0; bit >>= 1 {
			j ^= bit
		}
		j ^= bit
		if i < j {
			a[i], a[j] = a[j], a[i]
		}
	}
	for size := 2; size <= n; size <<= 1 {
		w := cmplx.Exp(complex(0, -2*math.Pi/float64(size)))
		for start := 0; start < n; start += size {
			wk := complex(1, 0)
			for k := 0; k < size/2; k++ {
				u, v := a[start+k], a[start+k+size/2]*wk
				a[start+k], a[start+k+size/2] = u+v, u-v
				wk *= w
			}
		}
	}
}
