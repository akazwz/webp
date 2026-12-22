package webp

import (
	"bytes"
	"image"
	"reflect"
	"runtime"
	"testing"

	"github.com/akazwz/webp/internal/testimage"
)

// FuzzProcessors checks that one goroutine and several of them decode the same,
// also if the data is damaged. The images are large enough to be divided.
func FuzzProcessors(f *testing.F) {
	m := testimage.WithAlpha(testimage.Photo(270, 210))
	for _, o := range []Options{{Quality: 1}, {Quality: 40}, {Lossless: true}} {
		f.Add(encode(f, m, &o))
		f.Add(encode(f, testimage.Photo(250, 220), &o))
	}
	f.Fuzz(func(t *testing.T, data []byte) {
		c, err := DecodeConfig(bytes.NewReader(data))
		if err != nil || c.Width*c.Height > 1<<18 {
			return
		}
		defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(1))
		want, wantErr := Decode(bytes.NewReader(data))
		runtime.GOMAXPROCS(5)
		got, err := Decode(bytes.NewReader(data))
		if (err == nil) != (wantErr == nil) {
			t.Fatalf("one processor: %v, several: %v", wantErr, err)
		}
		if err == nil && !reflect.DeepEqual(got, want) {
			t.Error("several processors decode differently")
		}
	})
}

// FuzzEncode encodes arbitrary pixels, with one goroutine and with several.
func FuzzEncode(f *testing.F) {
	f.Add([]byte{0}, uint16(1), uint16(1), uint8(75), uint8(0))
	f.Add(testimage.Photo(30, 20).Pix, uint16(30), uint16(20), uint8(75), uint8(1))
	f.Add(testimage.WithAlpha(testimage.Photo(40, 9)).Pix, uint16(40), uint16(200), uint8(20), uint8(2))
	f.Add([]byte("a few colors, repeated"), uint16(300), uint16(230), uint8(90), uint8(3))
	f.Fuzz(func(t *testing.T, pix []byte, width, height uint16, quality, options uint8) {
		w, h := int(width), int(height)
		if len(pix) == 0 || w == 0 || h == 0 || w*h > 1<<17 {
			return
		}
		m := image.NewNRGBA(image.Rect(0, 0, w, h))
		for i := range m.Pix {
			m.Pix[i] = pix[i%len(pix)]
		}
		if options&2 != 0 { // opaque
			for i := 3; i < len(m.Pix); i += 4 {
				m.Pix[i] = 255
			}
		}
		o := Options{Lossless: options&1 != 0, Quality: 1 + int(quality)%100, Compression: DefaultCompression}
		if options&4 != 0 {
			o.Compression = BestSpeed
		}
		defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(1))
		data := encode(t, m, &o)
		runtime.GOMAXPROCS(5)
		if !bytes.Equal(encode(t, m, &o), data) {
			t.Error("several processors encode differently")
		}
		got := decode(t, data)
		if got.Bounds() != m.Rect {
			t.Fatalf("size %v, want %v", got.Bounds(), m.Rect)
		}
		if o.Lossless && !bytes.Equal(got.(*image.NRGBA).Pix, m.Pix) {
			t.Error("pixels differ")
		}
	})
}
