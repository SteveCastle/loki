//go:build cgo

package onnxtag

import (
	"bufio"
	"encoding/binary"
	"image"
	"image/color"
	"io"

	"golang.org/x/image/draw"
	"golang.org/x/image/math/f64"
)

// Only inspect the primary JPEG directory. Cap work on malformed files and
// never follow embedded thumbnail offsets or allocate from TIFF counts.
func jpegOrientation(src io.ReaderAt) int {
	r := bufio.NewReader(io.NewSectionReader(src, 0, 256<<10))
	var header [4]byte
	if _, err := io.ReadFull(r, header[:2]); err != nil || header[0] != 0xff || header[1] != 0xd8 {
		return 1
	}
	for {
		if _, err := io.ReadFull(r, header[:]); err != nil || header[0] != 0xff || header[1] == 0xda || header[1] == 0xd9 {
			return 1
		}
		size := int(binary.BigEndian.Uint16(header[2:])) - 2
		if size < 0 {
			return 1
		}
		if header[1] != 0xe1 {
			if _, err := r.Discard(size); err != nil {
				return 1
			}
			continue
		}
		payload := make([]byte, size)
		if _, err := io.ReadFull(r, payload); err != nil {
			return 1
		}
		if size < 14 || string(payload[:6]) != "Exif\x00\x00" {
			continue
		}
		tiff := payload[6:]
		var order binary.ByteOrder
		switch string(tiff[:4]) {
		case "II*\x00":
			order = binary.LittleEndian
		case "MM\x00*":
			order = binary.BigEndian
		default:
			return 1
		}
		off := order.Uint32(tiff[4:])
		if off < 8 || off > uint32(len(tiff)-2) {
			return 1
		}
		entries := tiff[off+2:]
		count := min(int(order.Uint16(tiff[off:])), len(entries)/12)
		for range count {
			if order.Uint16(entries) == 0x112 && order.Uint16(entries[2:]) == 3 && order.Uint32(entries[4:]) == 1 {
				return int(order.Uint16(entries[8:]))
			}
			entries = entries[12:]
		}
		return 1
	}
}

// Apply EXIF before cropping and resize. The identity path stays a regular
// Draw. Rotated photos need only the same single white-backed destination.
func whiteImage(img image.Image, orientation int) *image.RGBA {
	b := img.Bounds()
	w, h := b.Dx(), b.Dy()
	if orientation >= 5 && orientation <= 8 {
		w, h = h, w
	}
	dst := image.NewRGBA(image.Rect(0, 0, w, h))
	draw.Draw(dst, dst.Bounds(), image.NewUniform(color.White), image.Point{}, draw.Src)
	if orientation < 2 || orientation > 8 {
		draw.Draw(dst, dst.Bounds(), img, b.Min, draw.Over)
		return dst
	}
	x, y := float64(w), float64(h)
	transforms := [9]f64.Aff3{
		2: {-1, 0, x, 0, 1, 0}, 3: {-1, 0, x, 0, -1, y}, 4: {1, 0, 0, 0, -1, y},
		5: {0, 1, 0, 1, 0, 0}, 6: {0, -1, x, 1, 0, 0}, 7: {0, -1, x, -1, 0, y}, 8: {0, 1, 0, -1, 0, y},
	}
	m := transforms[orientation]
	m[2] -= m[0]*float64(b.Min.X) + m[1]*float64(b.Min.Y)
	m[5] -= m[3]*float64(b.Min.X) + m[4]*float64(b.Min.Y)
	draw.NearestNeighbor.Transform(dst, m, img, b, draw.Over, nil)
	return dst
}
