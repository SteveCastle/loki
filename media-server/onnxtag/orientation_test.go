//go:build cgo

package onnxtag

import (
	"bytes"
	"image"
	"image/color"
	"testing"
)

func TestExifOrientation(t *testing.T) {
	// JPEG APP1 with an inline SHORT orientation value.
	b := []byte("\xff\xd8\xff\xe1\x00\x1eExif\x00\x00II*\x00\x08\x00\x00\x00\x01\x00\x12\x01\x03\x00\x01\x00\x00\x00\x06\x00\x00\x00")
	if got := jpegOrientation(bytes.NewReader(b)); got != 6 {
		t.Fatal(got)
	}
	for i := range b {
		if got := jpegOrientation(bytes.NewReader(b[:i])); got != 1 {
			t.Fatal(i, got)
		}
	}
	b[16] = 255
	if got := jpegOrientation(bytes.NewReader(b)); got != 1 {
		t.Fatal(got)
	}
	src := image.NewNRGBA(image.Rect(0, 0, 3, 2))
	for i := range 6 {
		src.SetNRGBA(i%3, i/3, color.NRGBA{R: byte(i + 1), A: 255})
	}
	for i, want := range []string{"123456", "321654", "654321", "456123", "142536", "415263", "635241", "362514"} {
		dst := whiteImage(src, i+1)
		var pixels []byte
		for j := range 6 {
			pixels = append(pixels, dst.Pix[j*4]+'0')
		}
		if string(pixels) != want {
			t.Fatal(i+1, string(pixels), want)
		}
	}
	src.SetNRGBA(0, 0, color.NRGBA{R: 20})
	if got := whiteImage(src, 1).RGBAAt(0, 0); got != (color.RGBA{255, 255, 255, 255}) {
		t.Fatal(got)
	}
}
