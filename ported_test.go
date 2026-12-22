package webp

import (
	"bytes"
	"encoding/binary"
	"image"
	"image/color"
	"testing"
	"time"

	"github.com/akazwz/webp/internal/testimage"
)

// The tests in this file are based on those of libwebp, see THIRD_PARTY_NOTICES.

// TestHeaders is based on TestBadHeaders in test_vp8.cc and test_lossless.cc.
func TestHeaders(t *testing.T) {
	t.Parallel()
	riff := func(size byte, rest string) string { return "RIFF" + string([]byte{size, 0, 0, 0}) + rest }
	const (
		vp8  = "WEBPVP8 \x0a\x00\x00\x00"
		vp8l = "WEBPVP8L\x08\x00\x00\x00"
		icc  = "ICCP\x04\x00\x00\x00\xde\xad\xbe\xaf"
		vp8x = "WEBPVP8X\x0a\x00\x00\x00\x0c\x00\x00\x00"
		// A frame of 64x32 pixels that ends after the header.
		frame = "VP8 \x0a\x00\x00\x00\x70\x00\x00\x9d\x01\x2a\x40\x00\x20\x00"
	)
	for _, c := range []struct {
		name, data string
		size       int // zero for the original size
		ok         bool
	}{
		{"signature 1", "RIFG", 32, false},
		{"too short", "RIFF", 22, false},
		{"signature 2", riff(30, "WEBB"), 32, false},
		{"file size", riff(11, "WEBP"), 32, false},
		{"tag", riff(12, "WEBPVQ8 "), 32, false},
		{"chunk size", riff(30, "WEBPVP8 \x80"), 32, false},
		{"no key frame", riff(32, vp8+"\x11\x00\x00\x9d\x01\x2a"), 32, false},
		{"profile", riff(32, vp8+"\x18\x00\x00\x9d\x01\x2a"), 32, false},
		{"invisible", riff(32, vp8+"\x00\x00\x00\x9d\x01\x2a"), 32, false},
		{"sync code", riff(32, vp8+"\x10\x00\x00\x9d\x80\x2a"), 32, false},
		{"partition size", riff(32, vp8+"\x10\xff\x00\x9d\x01\x2a"), 32, false},
		{"only a header", riff(32, vp8+"\x70\x00\x00\x9d\x01\x2a\x40\x00\x20\x00"), 32, true},
		{"extended", riff(60, vp8x+"\x3f\x00\x00\x1f\x00\x00"+icc+frame), 62, true},
		{"no RIFF", vp8x[4:] + "\x3f\x00\x00\x1f\x00\x00" + icc + frame, 0, false},
		{"VP8X size", riff(32, "WEBPVP8X\x06\x00\x00\x00\x0c\x00\x00\x00\x3f\x00\x00\x1f\x00\x00"+icc+frame), 0, false},
		{"partial VP8X", riff(32, vp8x), 0, false},
		{"huge canvas", riff(60, vp8x+"\x00\x00\x01\x00\x00\x01"+frame), 0, false},
		{"canvas width", riff(60, vp8x+"\x63\x00\x00\x63\x00\x00"+frame[:14]+"\x63\x00\x64\x00"), 0, false},
		{"canvas height", riff(60, vp8x+"\x63\x00\x00\x63\x00\x00"+frame[:14]+"\x64\x00\x63\x00"), 0, false},
		{"lossless chunk size", riff(18, "WEBPVP8L\x28"), 32, false},
		{"lossless signature", riff(18, vp8l+"\x65"), 32, false},
		{"lossless size missing", riff(18, vp8l+"\x2f\x77\xc0\x09"), 0, false},
		{"lossless version", riff(18, vp8l+"\x2f\x77\xc0\x09\x80"), 0, false},
	} {
		data := []byte(c.data)
		if c.size > len(data) {
			data = append(data, make([]byte, c.size-len(data))...)
		}
		if _, err := DecodeConfig(bytes.NewReader(data)); (err == nil) != c.ok {
			t.Errorf("%s: DecodeConfig says %v", c.name, err)
		}
		if _, err := Decode(bytes.NewReader(data)); err == nil {
			t.Errorf("%s: Decode finds an image", c.name)
		}
	}
}

// TestLargeCoefficients is based on DecodeCorruptedLossyLargeCoeffs.
func TestLargeCoefficients(t *testing.T) {
	t.Parallel()
	data := "P\x05\x00\x9d\x01*5@`\x02Y\xb0\xf8].\x20\x9d\xa2gaaaaP\x05\x00\x9d\x01*\x03@`section_XMP=\"XMP \"\x02Y\xb0\xf8]." +
		"\xff\xff\xff\xff\x00\x00\x00\xff\xff\xff\xff\x00\r\rEXIF\r\r\r\r\r\r)\xd2\x02\xf8BP\x17]\x00\x00\xf7\x00\x00\xff\xff\xff\xe4\x00a\x20a\x00e[\x17\x00e[\x17"
	var c container
	c.add("VP8 ", []byte(data))
	if _, err := compareWithDwebp(referenceTool(t, "dwebp"), t.TempDir(), c.bytes()); err != nil {
		t.Error(err)
	}
}

// addToPixels changes the samples of a rectangle, which wrap around.
func addToPixels(m *image.NRGBA, r image.Rectangle, v uint8) {
	for y := r.Min.Y; y < r.Max.Y; y++ {
		for x := r.Min.X; x < r.Max.X; x++ {
			c := m.NRGBAAt(x, y)
			m.SetNRGBA(x, y, color.NRGBA{c.R + v, c.G + v, c.B + v, c.A})
		}
	}
}

func fillPixels(m *image.NRGBA, r image.Rectangle, c color.NRGBA) {
	for y := r.Min.Y; y < r.Max.Y; y++ {
		for x := r.Min.X; x < r.Max.X; x++ {
			m.SetNRGBA(x, y, c)
		}
	}
}

func cloneImage(m *image.NRGBA) *image.NRGBA {
	c := *m
	c.Pix = bytes.Clone(m.Pix)
	return &c
}

// TestSlowChanges is based on AnimCarryoverTest: changes that are too small to
// store must not add up.
func TestSlowChanges(t *testing.T) {
	t.Parallel()
	const count, step = 50, 4
	m := testimage.Photo(280, 400)
	area := image.Rect(80, 240, 110, 280)
	fillPixels(m, area, color.NRGBA{220, 215, 210, 255})
	var fading, alternating []*image.NRGBA
	other := cloneImage(m)
	for i := range count {
		if i > 0 {
			addToPixels(m, image.Rect(70, 100, 75, 105), 10*step)
			addToPixels(m, image.Rect(210, 300, 215, 305), 10*step)
			addToPixels(m, area, 256-step)
		}
		fading = append(fading, cloneImage(m))
		v := uint8(step / 2)
		if i%2 == 0 {
			v = -v
		}
		addToPixels(other, image.Rect(70, 100, 75, 105), v)
		alternating = append(alternating, cloneImage(other))
	}
	got := decodeAll(t, encodeAll(t, newAnimation(fading), nil))
	if len(got.Images) != count {
		t.Fatalf("%d images", len(got.Images))
	}
	for i, g := range got.Images {
		a, b := g.(*image.NRGBA).NRGBAAt(95, 260), fading[i].NRGBAAt(95, 260)
		// libwebp's test allows 80.
		for _, d := range []int{int(a.R) - int(b.R), int(a.G) - int(b.G), int(a.B) - int(b.B)} {
			if max(d, -d) > 16 {
				t.Fatalf("image %d has color %v, want %v", i, a, b)
			}
		}
	}
	if got := decodeAll(t, encodeAll(t, newAnimation(alternating), nil)); len(got.Images) != 1 {
		t.Errorf("invisible changes took %d images", len(got.Images))
	}
}

// TestTranslucentAnimation is based on the LossyBlending tests in
// test_animencoder.cc: drawing over translucent pixels must not change them.
func TestTranslucentAnimation(t *testing.T) {
	t.Parallel()
	const size = 64
	full := image.Rect(0, 0, size, size)
	for name, c := range map[string]struct {
		count int
		draw  func(m *image.NRGBA, i int)
	}{
		"corners": {6, func(m *image.NRGBA, i int) {
			fillPixels(m, full, color.NRGBA{40, 80, 120, 128})
			r, g := uint8(i*45), uint8(255-i*40)
			fillPixels(m, image.Rect(6, 6, 10, 10), color.NRGBA{r, g, 50, 255})
			fillPixels(m, image.Rect(54, 54, 58, 58), color.NRGBA{g, r, 200, 255})
		}},
		"origin": {4, func(m *image.NRGBA, i int) {
			fillPixels(m, image.Rect(0, 0, 4, 4), color.NRGBA{100, 150, 200, 128})
			if i == 1 {
				fillPixels(m, image.Rect(20, 20, 40, 40), color.NRGBA{250, 10, 10, 255})
			} else if i == 3 {
				fillPixels(m, image.Rect(20, 20, 40, 40), color.NRGBA{10, 250, 10, 255})
			}
		}},
		"drift": {40, func(m *image.NRGBA, i int) {
			fillPixels(m, image.Rect(16, 16, 48, 48), color.NRGBA{uint8(20 + i*5), 100, 100, 128})
			fillPixels(m, image.Rect(2, 2, 6, 6), color.NRGBA{uint8(i * 47), 0, 255, 255})
			fillPixels(m, image.Rect(58, 58, 62, 62), color.NRGBA{0, uint8(i * 61), 128, 255})
		}},
	} {
		var images []*image.NRGBA
		for i := range c.count {
			m := image.NewNRGBA(full)
			c.draw(m, i)
			images = append(images, m)
		}
		got := decodeAll(t, encodeAll(t, newAnimation(images), nil))
		if len(got.Images) != c.count {
			t.Errorf("%s: %d images", name, len(got.Images))
			continue
		}
		for i, g := range got.Images {
			g := g.(*image.NRGBA)
			for k := 3; k < len(g.Pix); k += 4 {
				if g.Pix[k] != images[i].Pix[k] {
					t.Fatalf("%s: image %d has alpha %d at %d,%d", name, i, g.Pix[k], k/4%size, k/4/size)
				}
			}
			if a, b := g.NRGBAAt(32, 32), images[i].NRGBAAt(32, 32); name == "drift" && max(int(a.R)-int(b.R), int(b.R)-int(a.R)) > 20 {
				t.Fatalf("%s: image %d has color %v, want %v", name, i, a, b)
			}
		}
	}
}

// TestDisposal is based on DirtyRectFullFrameTransition and
// BlendBufferResizeAndBottomRightSubframe.
func TestDisposal(t *testing.T) {
	t.Parallel()
	type frame struct {
		x, y, size int
		c          color.NRGBA
		flags      byte
	}
	type check struct {
		image, x, y int
		low, high   uint8 // red
		alpha       uint8
	}
	for name, c := range map[string]struct {
		frames []frame
		checks []check
	}{
		"full frame": {
			[]frame{
				{2, 2, 12, color.NRGBA{10, 20, 30, 255}, frameOverwrite},
				{8, 8, 4, color.NRGBA{40, 50, 60, 255}, frameOverwrite | frameDispose},
				{10, 10, 4, color.NRGBA{100, 110, 120, 128}, 0},
				{0, 0, 16, color.NRGBA{70, 80, 90, 255}, frameOverwrite | frameDispose},
				{6, 6, 1, color.NRGBA{130, 140, 150, 255}, frameOverwrite | frameDispose},
			},
			[]check{
				{0, 2, 2, 10, 10, 255}, {0, 12, 12, 10, 10, 255}, {0, 15, 15, 0, 0, 0},
				{1, 2, 2, 10, 10, 255}, {1, 8, 8, 40, 40, 255}, {1, 12, 12, 10, 10, 255},
				{2, 8, 8, 0, 0, 0}, {2, 10, 10, 100, 100, 128}, {2, 12, 12, 11, 99, 255},
				{3, 0, 0, 70, 70, 255}, {3, 15, 15, 70, 70, 255},
				{4, 0, 0, 0, 0, 0}, {4, 12, 12, 0, 0, 0}, {4, 6, 6, 130, 130, 255},
			},
		},
		"bottom right": {
			[]frame{
				{0, 0, 1, color.NRGBA{10, 20, 30, 255}, frameOverwrite},
				{2, 2, 2, color.NRGBA{40, 50, 60, 255}, frameDispose},
				{8, 8, 8, color.NRGBA{100, 110, 120, 255}, 0},
				{10, 10, 4, color.NRGBA{20, 30, 40, 255}, frameOverwrite | frameDispose},
				{8, 8, 8, color.NRGBA{200, 210, 220, 128}, 0},
			},
			[]check{
				{2, 15, 15, 100, 100, 255}, {4, 8, 8, 101, 199, 255}, {4, 14, 14, 101, 199, 255},
				{4, 8, 10, 101, 199, 255}, {4, 14, 10, 101, 199, 255}, {4, 10, 10, 200, 200, 128},
			},
		},
	} {
		var b container
		b.addHeader(flagAnimation|flagAlpha, 16, 16)
		b.add("ANIM", make([]byte, 6))
		for _, f := range c.frames {
			m := image.NewNRGBA(image.Rect(0, 0, f.size, f.size))
			fillPixels(m, m.Rect, f.c)
			header := make([]byte, 16)
			putUint24(header, f.x/2)
			putUint24(header[3:], f.y/2)
			putUint24(header[6:], f.size-1)
			putUint24(header[9:], f.size-1)
			binary.LittleEndian.PutUint16(header[12:], 10)
			header[15] = f.flags
			b.add("ANMF", append(header, encode(t, m, &Options{Lossless: true})[containerHeader:]...))
		}
		a := decodeAll(t, b.bytes())
		if len(a.Images) != len(c.frames) || a.Delay[0] != 10*time.Millisecond {
			t.Fatalf("%s: %d images, delay %v", name, len(a.Images), a.Delay[0])
		}
		for _, k := range c.checks {
			if g := a.Images[k.image].(*image.NRGBA).NRGBAAt(k.x, k.y); g.R < k.low || g.R > k.high || g.A != k.alpha {
				t.Errorf("%s: %+v, got %v", name, k, g)
			}
		}
	}
}
