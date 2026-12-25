package webp

import (
	"bytes"
	"encoding/binary"
	"image"
	"image/color"
	"io"
	"os"
	"slices"
	"testing"
	"time"

	"github.com/akazwz/webp/internal/testimage"
)

func newAnimation(images []*image.NRGBA) *Animation {
	a := &Animation{LoopCount: 3}
	for i, m := range images {
		a.Images = append(a.Images, m)
		a.Delay = append(a.Delay, time.Duration(40+i)*time.Millisecond)
	}
	return a
}

func encodeAll(t testing.TB, a *Animation, o *Options) []byte {
	t.Helper()
	var b bytes.Buffer
	if err := EncodeAll(&b, a, o); err != nil {
		t.Fatal(err)
	}
	return b.Bytes()
}

func decodeAll(t testing.TB, data []byte) *Animation {
	t.Helper()
	a, err := DecodeAll(bytes.NewReader(data))
	if err != nil {
		t.Fatal(err)
	}
	return a
}

// testAnimations returns animations that need different kinds of frames.
func testAnimations() map[string]*Animation {
	still := testimage.Animation(61, 47, 1, false)[0]
	return map[string]*Animation{
		"opaque":      newAnimation(testimage.Animation(121, 83, 6, false)),
		"transparent": newAnimation(testimage.Animation(121, 83, 6, true)),
		"empty":       newAnimation([]*image.NRGBA{image.NewNRGBA(image.Rect(0, 0, 9, 9))}),
		"disappearing": newAnimation([]*image.NRGBA{
			still, image.NewNRGBA(still.Rect), still, testimage.WithAlpha(still), image.NewNRGBA(still.Rect),
		}),
		"single": newAnimation([]*image.NRGBA{still}),
	}
}

func TestAnimation(t *testing.T) {
	t.Parallel()
	for name, a := range testAnimations() {
		for _, level := range levels {
			for _, lossless := range []bool{false, true} {
				got := decodeAll(t, encodeAll(t, a, &Options{Lossless: lossless, Compression: level, Quality: 90}))
				if got.LoopCount != a.LoopCount || len(got.Images) != len(a.Images) {
					t.Fatalf("%s: got %d images, loop count %d", name, len(got.Images), got.LoopCount)
				}
				for i, m := range got.Images {
					if got.Delay[i] != a.Delay[i] {
						t.Errorf("%s: delay %d is %v, want %v", name, i, got.Delay[i], a.Delay[i])
					}
					checkImage(t, name, i, a.Images[i].(*image.NRGBA), m.(*image.NRGBA), lossless)
				}
			}
		}
	}
}

// checkImage compares transparency and, where visible, colors.
func checkImage(t *testing.T, name string, i int, want, got *image.NRGBA, lossless bool) {
	t.Helper()
	if want.Rect != got.Rect {
		t.Fatalf("%s: image %d has bounds %v", name, i, got.Rect)
	}
	visible := false
	for k := 0; k < len(want.Pix); k += 4 {
		w, g := want.Pix[k:k+4], got.Pix[k:k+4]
		if w[3] != g[3] || lossless && w[3] != 0 && !bytes.Equal(w, g) {
			t.Fatalf("%s: image %d, pixel %d is %v, want %v", name, i, k/4, g, w)
		}
		visible = visible || w[3] != 0
	}
	if visible && !lossless {
		if p := testimage.PSNR(want, got); p < 28 {
			t.Errorf("%s: image %d has %.2f dB", name, i, p)
		}
	}
}

// TestAnimationSize checks that unchanged parts cost next to nothing.
func TestAnimationSize(t *testing.T) {
	t.Parallel()
	images := testimage.Animation(320, 240, 10, false)
	for _, o := range []Options{{}, {Lossless: true}} {
		first := len(encode(t, images[0], &o))
		all := len(encodeAll(t, newAnimation(images), &o))
		if all > first*3/2 {
			t.Errorf("%+v: %d bytes, the first image alone has %d", o, all, first)
		}
	}
}

func TestEqualImages(t *testing.T) {
	t.Parallel()
	still := testimage.Animation(61, 47, 1, false)[0]
	for _, c := range []struct{ delay, want []time.Duration }{
		{[]time.Duration{time.Second, 2 * time.Second, 0}, []time.Duration{3 * time.Second}},
		{[]time.Duration{4 * time.Hour, 3 * time.Hour, time.Hour}, []time.Duration{4 * time.Hour, 4 * time.Hour}},
	} {
		for _, o := range []Options{{}, {Lossless: true}} {
			a := decodeAll(t, encodeAll(t, &Animation{Images: []image.Image{still, still, still}, Delay: c.delay}, &o))
			if !slices.Equal(a.Delay, c.want) {
				t.Errorf("%+v: delays %v, want %v", o, a.Delay, c.want)
			}
			for _, m := range a.Images[1:] {
				if !bytes.Equal(m.(*image.NRGBA).Pix, a.Images[0].(*image.NRGBA).Pix) {
					t.Errorf("%+v: image changed", o)
				}
			}
		}
	}
}

// TestSlowFade checks that small changes do not get lost.
func TestSlowFade(t *testing.T) {
	t.Parallel()
	var images []*image.NRGBA
	for i := range 60 {
		m := image.NewNRGBA(image.Rect(0, 0, 40, 40))
		for k := range m.Pix {
			m.Pix[k] = uint8(100 + i)
			if k&3 == 3 {
				m.Pix[k] = 255
			}
		}
		images = append(images, m)
	}
	a := decodeAll(t, encodeAll(t, newAnimation(images), nil))
	last := a.Images[len(a.Images)-1].(*image.NRGBA)
	if d := absInt(int(last.Pix[0]) - 159); d > 8 {
		t.Errorf("the last image is off by %d", d)
	}
}

func TestFirstImage(t *testing.T) {
	t.Parallel()
	a := testAnimations()["transparent"]
	data := encodeAll(t, a, &Options{Lossless: true})
	c, format, err := image.DecodeConfig(bytes.NewReader(data))
	if err != nil || format != "webp" || c.Width != 121 || c.Height != 83 || c.ColorModel != color.NRGBAModel {
		t.Fatalf("config %v %q %v", c, format, err)
	}
	checkImage(t, "transparent", 0, a.Images[0].(*image.NRGBA), decode(t, data).(*image.NRGBA), true)
}

func TestDecodeAllStill(t *testing.T) {
	t.Parallel()
	m := testimage.WithAlpha(testimage.Photo(50, 40))
	for _, lossless := range []bool{false, true} {
		a := decodeAll(t, encode(t, m, &Options{Lossless: lossless, Quality: 90}))
		if len(a.Images) != 1 || len(a.Delay) != 1 || a.Delay[0] != 0 {
			t.Fatalf("%d images, delays %v", len(a.Images), a.Delay)
		}
		checkImage(t, "still", 0, m, a.Images[0].(*image.NRGBA), lossless)
	}
}

// TestAnimationSamples decodes animations made with webpmux and gif2webp. They
// combine lossy and lossless frames with all ways to draw and to dispose them.
// The decoder of libwebp gives the same results, up to rounding where
// translucent pixels mix.
func TestAnimationSamples(t *testing.T) {
	t.Parallel()
	for _, c := range []struct {
		name  string
		loops int
		want  []uint32
	}{
		{"animation-gif", 0, []uint32{0xda925018, 0x50c68afc, 0xd2ac6730, 0xa82305ba, 0x834caa4f}},
		{"animation-mixed", 7, []uint32{0x09edc050, 0x3bac6233, 0x1f3b51ba, 0x2534b1d7, 0x90ef1292, 0x51a5fc1f, 0x5e7d9e94}},
	} {
		data, err := os.ReadFile("testdata/" + c.name + ".webp")
		if err != nil {
			t.Fatal(err)
		}
		a := decodeAll(t, data)
		if len(a.Images) != len(c.want) || a.LoopCount != c.loops {
			t.Fatalf("%s: %d images, loop count %d", c.name, len(a.Images), a.LoopCount)
		}
		for i, m := range a.Images {
			if got := checksum(m); got != c.want[i] {
				t.Errorf("%s: image %d has checksum %#08x, want %#08x", c.name, i, got, c.want[i])
			}
		}
	}
}

// TestBlend expects the rounding of libwebp.
func TestBlend(t *testing.T) {
	t.Parallel()
	for _, c := range []struct{ dst, src, want [4]byte }{
		{[4]byte{1, 2, 3, 255}, [4]byte{9, 9, 9, 0}, [4]byte{1, 2, 3, 255}},
		{[4]byte{1, 2, 3, 255}, [4]byte{9, 8, 7, 255}, [4]byte{9, 8, 7, 255}},
		{[4]byte{}, [4]byte{9, 8, 7, 100}, [4]byte{8, 7, 6, 100}},
		{[4]byte{0, 100, 200, 255}, [4]byte{255, 100, 0, 51}, [4]byte{50, 99, 159, 255}},
		{[4]byte{0, 100, 200, 128}, [4]byte{200, 100, 0, 128}, [4]byte{133, 99, 66, 192}},
	} {
		if got := c.dst; true {
			blend(got[:], c.src[:])
			if got != c.want {
				t.Errorf("%v over %v is %v, want %v", c.src, c.dst, got, c.want)
			}
		}
	}
}

func TestEncodeAllErrors(t *testing.T) {
	t.Parallel()
	small, large := image.NewGray(image.Rect(0, 0, 3, 3)), image.NewGray(image.Rect(0, 0, 4, 3))
	for i, a := range []Animation{
		{},
		{Images: []image.Image{small}},
		{Images: []image.Image{small, large}, Delay: make([]time.Duration, 2)},
		{Images: []image.Image{image.NewGray(image.Rectangle{})}, Delay: make([]time.Duration, 1)},
		{Images: []image.Image{small}, Delay: []time.Duration{-time.Second}},
		{Images: []image.Image{small}, Delay: []time.Duration{5 * time.Hour}},
		{Images: []image.Image{small}, Delay: make([]time.Duration, 1), LoopCount: -1},
		{Images: []image.Image{small}, Delay: make([]time.Duration, 1), LoopCount: 1 << 16},
	} {
		if EncodeAll(io.Discard, &a, nil) == nil {
			t.Errorf("%d: no error", i)
		}
	}
	// Bounds need not start at zero.
	moved := image.NewGray(image.Rect(-5, 7, -2, 10))
	if err := EncodeAll(io.Discard, &Animation{Images: []image.Image{small, moved}, Delay: make([]time.Duration, 2)}, nil); err != nil {
		t.Error(err)
	}
}

func TestDecodeAllErrors(t *testing.T) {
	t.Parallel()
	data := encodeAll(t, newAnimation(testimage.Animation(40, 40, 3, true)), nil)
	for n := range len(data) - 1 {
		if _, err := DecodeAll(bytes.NewReader(data[:n])); err == nil {
			t.Fatalf("no error for the first %d of %d bytes", n, len(data))
		} else if n > 0 && err == io.EOF {
			t.Fatalf("EOF for the first %d bytes", n)
		}
	}
	const anmf = containerHeader + 18 + 14 // offset of the first frame
	for name, change := range map[string]func(b []byte){
		"frame outside":   func(b []byte) { b[anmf+8] = 200 },
		"wrong size":      func(b []byte) { b[anmf+14]++ },
		"canvas too big":  func(b []byte) { b[containerHeader+8+4+2] = 1 },
		"no frames":       func(b []byte) { binary.LittleEndian.PutUint32(b[4:], anmf-8) },
		"frame too short": func(b []byte) { binary.LittleEndian.PutUint32(b[anmf+4:], 10) },
	} {
		b := bytes.Clone(data)
		change(b)
		if _, err := DecodeAll(bytes.NewReader(b)); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
}

// rawChunk returns a chunk without padding. The size may be wrong.
func rawChunk(id string, size uint32, content string) string {
	return id + string(binary.LittleEndian.AppendUint32(nil, size)) + content
}

// animationWithTail returns an animation of two frames of 4x4 pixels, with tail
// after the image of the first.
func animationWithTail(t testing.TB, tail string) []byte {
	m := encode(t, testimage.Photo(4, 4), &Options{Lossless: true})[containerHeader:]
	header := make([]byte, 16)
	putUint24(header[6:], 3)
	putUint24(header[9:], 3)
	frame := append(header, m...)
	var c container
	c.addHeader(flagAnimation, 4, 4)
	c.add("ANIM", make([]byte, 6))
	c.add("ANMF", append(bytes.Clone(frame), tail...))
	c.add("ANMF", frame)
	return c.bytes()
}

// frameTails tells what may follow the image of a frame.
var frameTails = []struct {
	name, tail string
	ok         bool
}{
	{"nothing", "", true},
	{"unknown", rawChunk("UNKN", 2, "ab"), true},
	{"two unknown", rawChunk("UNKN", 3, "abc\x00") + rawChunk("ZERO", 0, ""), true},
	{"padding is that of the frame", rawChunk("UNKN", 3, "abc"), true},
	{"content is the padding of the frame", rawChunk("UNKN", 4, "abc"), true},
	{"one byte", "a", false},
	{"part of a header", "UNKN", false},
	{"too large", rawChunk("UNKN", 20, "ab"), false},
	{"huge", rawChunk("UNKN", 1<<32-1, "ab"), false},
	{"image", rawChunk("VP8L", 2, "ab"), false},
	{"lossy image", rawChunk("VP8 ", 2, "ab"), false},
	{"alpha", rawChunk("ALPH", 2, "ab"), false},
	{"header", rawChunk("VP8X", 2, "ab"), false},
	{"animation", rawChunk("ANIM", 2, "ab"), false},
	{"frame", rawChunk("ANMF", 2, "ab"), false},
	{"color profile", rawChunk("ICCP", 2, "ab"), false},
	{"EXIF", rawChunk("EXIF", 2, "ab"), false},
	{"XMP after unknown", rawChunk("UNKN", 0, "") + rawChunk("XMP ", 2, "ab"), false},
}

func TestFrameTails(t *testing.T) {
	t.Parallel()
	for _, c := range frameTails {
		a, err := DecodeAll(bytes.NewReader(animationWithTail(t, c.tail)))
		if (err == nil) != c.ok {
			t.Errorf("%s: %v", c.name, err)
		} else if c.ok && len(a.Images) != 2 {
			t.Errorf("%s: %d images", c.name, len(a.Images))
		}
	}
}

func FuzzDecodeAll(f *testing.F) {
	for _, o := range []Options{{}, {Lossless: true}} {
		f.Add(encodeAll(f, newAnimation(testimage.Animation(24, 20, 3, true)), &o))
		f.Add(encodeAll(f, newAnimation(testimage.Animation(24, 20, 2, false)), &o))
	}
	for _, name := range []string{"animation-gif", "animation-mixed"} {
		data, err := os.ReadFile("testdata/" + name + ".webp")
		if err != nil {
			f.Fatal(err)
		}
		f.Add(data)
	}
	f.Fuzz(func(t *testing.T, data []byte) {
		c, err := DecodeConfig(bytes.NewReader(data))
		if err != nil || c.Width*c.Height > 1<<16 || len(data) > 1<<14 {
			return
		}
		a, err := DecodeAll(bytes.NewReader(data))
		if err != nil {
			return
		}
		for _, m := range a.Images {
			if m.Bounds().Dx() != c.Width || m.Bounds().Dy() != c.Height {
				t.Errorf("size %v, config %v", m.Bounds(), c)
			}
		}
		if _, err := Decode(bytes.NewReader(data)); err != nil {
			t.Errorf("Decode: %v", err)
		}
	})
}
