package webp

import (
	"bytes"
	"fmt"
	"hash/crc32"
	"image"
	"image/color"
	"image/color/palette"
	"image/draw"
	"io"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"sync"
	"testing"

	"github.com/akazwz/webp/internal/dsp"
	"github.com/akazwz/webp/internal/testimage"
	"github.com/akazwz/webp/internal/vp8"
)

func encode(t testing.TB, m image.Image, o *Options) []byte {
	t.Helper()
	var b bytes.Buffer
	if err := Encode(&b, m, o); err != nil {
		t.Fatal(err)
	}
	return b.Bytes()
}

func decode(t testing.TB, data []byte) image.Image {
	t.Helper()
	m, err := Decode(bytes.NewReader(data))
	if err != nil {
		t.Fatal(err)
	}
	return m
}

var levels = []CompressionLevel{BestSpeed, DefaultCompression, BestCompression}

func TestLossy(t *testing.T) {
	t.Parallel()
	m := testimage.Photo(260, 180)
	for _, level := range levels {
		size, quality := 0, 0.0
		for _, q := range []int{10, 50, 75, 100} {
			data := encode(t, m, &Options{Quality: q, Compression: level})
			got := decode(t, data)
			if _, ok := got.(*image.YCbCr); !ok || got.Bounds() != m.Bounds() {
				t.Fatalf("got %T %v", got, got.Bounds())
			}
			p := testimage.PSNR(m, got)
			t.Logf("level %d quality %d: %d bytes, %.2f dB", level, q, len(data), p)
			if len(data) <= size || p <= quality {
				t.Errorf("level %d quality %d: %d bytes, %.2f dB is not above %d bytes, %.2f dB", level, q, len(data), p, size, quality)
			}
			size, quality = len(data), p
		}
	}
}

func TestLossless(t *testing.T) {
	t.Parallel()
	m := testimage.WithAlpha(testimage.Photo(150, 110))
	for _, level := range levels {
		got, ok := decode(t, encode(t, m, &Options{Lossless: true, Compression: level})).(*image.NRGBA)
		if !ok || got.Bounds() != m.Bounds() || !bytes.Equal(got.Pix, m.Pix) {
			t.Errorf("level %d: image differs", level)
		}
	}
}

func TestAlpha(t *testing.T) {
	t.Parallel()
	m := testimage.WithAlpha(testimage.Photo(150, 110))
	for _, level := range levels {
		data := encode(t, m, &Options{Compression: level})
		got, ok := decode(t, data).(*image.NYCbCrA)
		if !ok {
			t.Fatal("no alpha")
		}
		for y := range 110 {
			for x := range 150 {
				if a, b := got.NYCbCrAAt(x, y).A, m.NRGBAAt(x, y).A; a != b {
					t.Fatalf("level %d: alpha at %d,%d is %d, want %d", level, x, y, a, b)
				}
			}
		}
		if p := testimage.PSNR(m, got); p < 28 {
			t.Errorf("level %d: %.2f dB", level, p)
		}
	}
}

func TestSizes(t *testing.T) {
	t.Parallel()
	src := testimage.WithAlpha(testimage.Photo(64, 64))
	for _, w := range []int{1, 2, 3, 15, 16, 17, 33} {
		for _, h := range []int{1, 2, 5, 16, 31} {
			for _, o := range []Options{{}, {Lossless: true}, {Quality: 100, Compression: BestCompression}, {Compression: BestSpeed}} {
				m := src.SubImage(image.Rect(20, 11, 20+w, 11+h))
				data := encode(t, m, &o)
				got := decode(t, data)
				if got.Bounds() != image.Rect(0, 0, w, h) {
					t.Fatalf("%dx%d: got %v", w, h, got.Bounds())
				}
				c, format, err := image.DecodeConfig(bytes.NewReader(data))
				if err != nil || format != "webp" || c.Width != w || c.Height != h {
					t.Fatalf("%dx%d: config %v %q %v", w, h, c, format, err)
				}
				if c.ColorModel.Convert(got.At(0, 0)) != got.At(0, 0) {
					t.Fatalf("%dx%d: wrong color model", w, h)
				}
			}
		}
	}
}

// opaque hides the concrete type of an image.
type opaque struct{ image.Image }

func TestImageTypes(t *testing.T) {
	t.Parallel()
	r := image.Rect(-3, 5, 60, 50)
	src := testimage.Photo(80, 80)
	alpha := testimage.WithAlpha(src)
	images := []draw.Image{
		image.NewNRGBA(r), image.NewRGBA(r), image.NewGray(r), image.NewGray16(r), image.NewNRGBA64(r), image.NewRGBA64(r),
		image.NewPaletted(r, color.Palette{color.Black, color.White, color.NRGBA{200, 30, 40, 128}, color.Transparent}),
	}
	for _, m := range images {
		draw.Draw(m, r, alpha, image.Point{}, draw.Src)
		for _, m := range []image.Image{m, m.(interface {
			SubImage(image.Rectangle) image.Image
		}).SubImage(image.Rect(2, 7, 41, 38))} {
			a, b := encode(t, m, &Options{Lossless: true}), encode(t, opaque{m}, &Options{Lossless: true})
			if !bytes.Equal(a, b) {
				t.Errorf("%T: fast path differs", m)
			}
			got := decode(t, a)
			for y := range m.Bounds().Dy() {
				for x := range m.Bounds().Dx() {
					want := color.NRGBAModel.Convert(m.At(m.Bounds().Min.X+x, m.Bounds().Min.Y+y))
					if got.At(x, y) != want {
						t.Fatalf("%T: pixel %d,%d is %v, want %v", m, x, y, got.At(x, y), want)
					}
				}
			}
			if a, b := encode(t, m, nil), encode(t, opaque{m}, nil); !bytes.Equal(a, b) {
				t.Errorf("%T: lossy fast path differs", m)
			}
		}
	}
}

func TestYCbCr(t *testing.T) {
	t.Parallel()
	first := decode(t, encode(t, testimage.Photo(121, 83), &Options{Quality: 90})).(*image.YCbCr)
	for _, ratio := range []image.YCbCrSubsampleRatio{image.YCbCrSubsampleRatio444, image.YCbCrSubsampleRatio422, image.YCbCrSubsampleRatio420} {
		// With an odd origin, 4:2:0 cannot be stored as it is.
		m := image.NewYCbCr(image.Rect(1, 1, 100, 71), ratio)
		for y := 1; y < 71; y++ {
			for x := 1; x < 100; x++ {
				c := first.YCbCrAt(x, y)
				m.Y[m.YOffset(x, y)], m.Cb[m.COffset(x, y)], m.Cr[m.COffset(x, y)] = c.Y, c.Cb, c.Cr
			}
		}
		// The odd origin shifts chroma by half a sample, so compare luma.
		got := decode(t, encode(t, m, &Options{Quality: 95})).(*image.YCbCr)
		sum := 0
		for y := range 70 {
			for x := range 99 {
				d := int(m.Y[m.YOffset(x+1, y+1)]) - int(got.Y[got.YOffset(x, y)])
				sum += d * d
			}
		}
		if mse := float64(sum) / (70 * 99); mse > 6 {
			t.Errorf("%v: mean squared error of luma is %.1f", ratio, mse)
		}
	}
	var y, c [256]byte
	for i := range y {
		y[i], c[i] = byte(min(max(i, 16), 235)), byte(min(max(i, 16), 240))
	}
	fullY, fullC := y, c
	dsp.ExpandLuma(fullY[:])
	dsp.ExpandChroma(fullC[:])
	for i := range y {
		if limitedY[fullY[i]] != y[i] || limitedC[fullC[i]] != c[i] {
			t.Errorf("conversion of %d and %d is not stable", y[i], c[i])
		}
	}
}

// TestPlanes encodes 4:2:0 images, as from JPEG files, which keep their planes.
func TestPlanes(t *testing.T) {
	t.Parallel()
	full := decode(t, encode(t, testimage.Photo(121, 83), &Options{Quality: 90})).(*image.YCbCr)
	for _, r := range []image.Rectangle{full.Rect, image.Rect(2, 4, 101, 75), image.Rect(40, 20, 41, 21), image.Rect(64, 32, 96, 48)} {
		m := full.SubImage(r).(*image.YCbCr)
		got := decode(t, encode(t, m, &Options{Quality: 100})).(*image.YCbCr)
		if got.Rect.Size() != r.Size() {
			t.Fatalf("%v became %v", r, got.Rect)
		}
		sum := [3]int{}
		for y := range r.Dy() {
			for x := range r.Dx() {
				a, b := m.YCbCrAt(r.Min.X+x, r.Min.Y+y), got.YCbCrAt(x, y)
				for i, d := range [3]int{int(a.Y) - int(b.Y), int(a.Cb) - int(b.Cb), int(a.Cr) - int(b.Cr)} {
					sum[i] += d * d
				}
			}
		}
		for i, s := range sum {
			if mse := float64(s) / float64(r.Dx()*r.Dy()); mse > 4 {
				t.Errorf("%v: mean squared error of plane %d is %.1f", r, i, mse)
			}
		}
	}
}

// TestLargeImages covers what depends on the size, such as larger tiles.
func TestLargeImages(t *testing.T) {
	if testing.Short() || raceEnabled {
		t.Skip("slow")
	}
	t.Parallel()
	photo := testimage.Photo(2100, 1500)
	// Flat areas, repeated details and a photo, with too many colors for a
	// palette.
	page := image.NewNRGBA(photo.Rect)
	for y := range 1500 {
		for x := range 2100 {
			c := color.NRGBA{250, 250, uint8(245 + y/300), 255}
			if y%24 < 9 && x%600 < 400 && (x*x/7+x*(y%24))%11 < 4 {
				c = color.NRGBA{40, 40, 40, 255}
			}
			if x > 1500 && y > 1000 {
				c = photo.NRGBAAt(x, y)
			}
			page.SetNRGBA(x, y, c)
		}
	}
	for name, m := range map[string]*image.NRGBA{"photo": photo, "page": page} {
		for _, o := range []Options{{}, {Lossless: true}, {Lossless: true, Compression: BestSpeed}} {
			t.Run(fmt.Sprintf("%s/lossless=%v,level%d", name, o.Lossless, o.Compression), func(t *testing.T) {
				t.Parallel()
				data := encode(t, m, &o)
				got := decode(t, data)
				if o.Lossless && !bytes.Equal(got.(*image.NRGBA).Pix, m.Pix) {
					t.Error("not lossless")
				}
				if !o.Lossless {
					if p := testimage.PSNR(m, got); p < 28 {
						t.Errorf("%.1f dB", p)
					}
				}
				if ok, err := compareWithDwebp(referenceTool(t, "dwebp"), t.TempDir(), data); !ok || err != nil {
					t.Error(ok, err)
				}
			})
		}
	}
}

// TestReproducible checks that the output is the same on all platforms.
func TestReproducible(t *testing.T) {
	t.Parallel()
	m := testimage.WithAlpha(testimage.Photo(400, 300))
	for i, want := range []uint32{0xd82f696c, 0xd3a60ff4, 0xec604119, 0x57ccd58b, 0x18d34642, 0xff697374} {
		o := Options{Lossless: i%2 != 0, Compression: levels[i/2]}
		if got := crc32.ChecksumIEEE(encode(t, m, &o)); got != want {
			t.Errorf("%+v: checksum %#08x, want %#08x", o, got, want)
		}
	}
}

// TestProcessors checks that results do not depend on how many goroutines share
// the work. The images are large enough for all stages to use several.
func TestProcessors(t *testing.T) {
	photo := testimage.Photo(660, 430)
	few := image.NewPaletted(photo.Rect, palette.WebSafe)
	draw.Draw(few, few.Rect, photo, image.Point{}, draw.Src)
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(0))
	for _, m := range []image.Image{testimage.WithAlpha(photo), few} {
		for i := range 2 * len(levels) {
			if raceEnabled && levels[i/2] != DefaultCompression {
				continue // too slow
			}
			o := Options{Lossless: i%2 != 0, Compression: levels[i/2]}
			var data []byte
			var decoded image.Image
			for _, n := range []int{1, 2, 3, 8} {
				runtime.GOMAXPROCS(n)
				d := encode(t, m, &o)
				got := decode(t, d)
				if n == 1 {
					data, decoded = d, got
				} else if !bytes.Equal(d, data) {
					t.Errorf("%+v: %d processors encode differently", o, n)
				} else if !reflect.DeepEqual(got, decoded) {
					t.Errorf("%+v: %d processors decode differently", o, n)
				}
			}
		}
	}
}

func TestEncodeErrors(t *testing.T) {
	t.Parallel()
	m := testimage.Photo(4, 4)
	for _, o := range []Options{{Quality: -1}, {Quality: 101}, {Compression: 7}} {
		if Encode(io.Discard, m, &o) == nil {
			t.Errorf("%+v: no error", o)
		}
	}
	for _, r := range []image.Rectangle{{}, image.Rect(0, 0, MaxDimension+1, 1)} {
		if Encode(io.Discard, image.NewGray(r), nil) == nil {
			t.Errorf("%v: no error", r)
		}
	}
}

func TestDecodeErrors(t *testing.T) {
	t.Parallel()
	for _, o := range []*Options{nil, {Lossless: true}} {
		data := encode(t, testimage.WithAlpha(testimage.Photo(40, 40)), o)
		for n := range len(data) - 8 {
			if _, err := Decode(bytes.NewReader(data[:n])); err == nil {
				t.Fatalf("no error for the first %d of %d bytes", n, len(data))
			} else if n > 0 && err == io.EOF {
				t.Fatalf("EOF for the first %d bytes", n)
			}
		}
	}
}

// TestSamples decodes files with features that Encode does not use. They were
// made from testimage.Photo(101, 75) with libwebp, whose decoder gives the same results.
func TestSamples(t *testing.T) {
	t.Parallel()
	for _, c := range []struct {
		name string
		want uint32
	}{
		{"partitions", 0xcc1c0f5d},
		{"simple-filter", 0xb98afeb0},
		{"strong-filter", 0xc7b76200},
		{"filter-level", 0x7fc6acf7}, // a segment has a negative level
		{"alpha-gradient", 0x9522f7be},
		{"alpha-raw", 0x09f1faff},
		{"alpha-lossy", 0xaf3467ab},
		{"lossless", 0xa5f23a86},
	} {
		data, err := os.ReadFile("testdata/" + c.name + ".webp")
		if err != nil {
			t.Fatal(err)
		}
		if got := checksum(decode(t, data)); got != c.want {
			t.Errorf("%s: checksum %#08x, want %#08x", c.name, got, c.want)
		}
	}
}

// TestDecodeNRGBA checks that DecodeNRGBA agrees with DecodeAll, and with Decode
// on what it accepts, and on the pixels if both return the same type.
func TestDecodeNRGBA(t *testing.T) {
	t.Parallel()
	names, err := filepath.Glob("testdata/*.webp")
	if err != nil || len(names) == 0 {
		t.Fatal("no samples", err)
	}
	for _, name := range names {
		data, err := os.ReadFile(name)
		if err != nil {
			t.Fatal(err)
		}
		got, err := DecodeNRGBA(bytes.NewReader(data))
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if want := decodeAll(t, data).Images[0]; !reflect.DeepEqual(want, image.Image(got)) {
			t.Errorf("%s: DecodeAll returns something else", name)
		}
		if want, ok := decode(t, data).(*image.NRGBA); ok && !reflect.DeepEqual(want, got) {
			t.Errorf("%s: Decode returns something else", name)
		}
		for _, n := range []int{0, 11, len(data) / 2, len(data) - 1} {
			_, wantErr := Decode(bytes.NewReader(data[:n]))
			if _, err := DecodeNRGBA(bytes.NewReader(data[:n])); (err == nil) != (wantErr == nil) {
				t.Errorf("%s, first %d bytes: %v, but Decode says %v", name, n, err, wantErr)
			}
		}
	}
}

// TestPooledPicture checks that what is in the buffers from the pool, which
// DecodeNRGBA uses, makes no difference.
func TestPooledPicture(t *testing.T) {
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(0))
	sizes := [][2]int{{300, 301}, {301, 256}, {257, 215}}
	for h := 1; h <= 50; h++ {
		sizes = append(sizes, [2]int{1 + h*7%67, h})
	}
	for i, size := range sizes {
		m := testimage.Photo(size[0], size[1])
		for _, transparent := range []bool{false, true} {
			if transparent {
				m = testimage.WithAlpha(m)
			}
			data := encode(t, m, &Options{Quality: 1 + i*37%100})
			f, err := readFile(bytes.NewReader(data), readFirst)
			if err != nil {
				t.Fatal(err)
			}
			pic, alpha, err := f.frames[0].decodeLossy(vp8.NewPicture, nil)
			if err != nil {
				t.Fatal(err)
			}
			want := toNRGBA(pic, alpha)
			for _, procs := range []int{1, 4} {
				runtime.GOMAXPROCS(procs)
				dirty := vp8.AcquirePicture(size[0], size[1])
				for _, plane := range [][]byte{dirty.Y, dirty.U, dirty.V} {
					for j := range plane {
						plane[j] = byte(j*31 + i)
					}
				}
				dirty.Release()
				got, err := DecodeNRGBA(bytes.NewReader(data))
				if err != nil {
					t.Fatal(err)
				}
				if !reflect.DeepEqual(got, want) {
					t.Errorf("%v, transparent %v, %d processors: wrong pixels", size, transparent, procs)
				}
			}
		}
	}
}

func FuzzDecode(f *testing.F) {
	m := testimage.WithAlpha(testimage.Photo(37, 29))
	for _, o := range []Options{{}, {Quality: 5}, {Lossless: true}} {
		f.Add(encode(f, m, &o))
		f.Add(encode(f, testimage.Photo(20, 20), &o))
	}
	for _, name := range []string{"partitions", "simple-filter", "alpha-gradient"} {
		data, err := os.ReadFile("testdata/" + name + ".webp")
		if err != nil {
			f.Fatal(err)
		}
		f.Add(data)
	}
	f.Fuzz(func(t *testing.T, data []byte) {
		c, err := DecodeConfig(bytes.NewReader(data))
		if err != nil || c.Width*c.Height > 1<<20 {
			return
		}
		m, err := Decode(bytes.NewReader(data))
		if err == nil && (m.Bounds().Dx() != c.Width || m.Bounds().Dy() != c.Height) {
			t.Errorf("size %v, config %v", m.Bounds(), c)
		}
	})
}

func BenchmarkEncode(b *testing.B) {
	m := testimage.Photo(1024, 768)
	for _, c := range []struct {
		name string
		Options
	}{
		{"lossy/speed", Options{Compression: BestSpeed}},
		{"lossy/default", Options{}},
		{"lossy/best", Options{Compression: BestCompression}},
		{"lossless/speed", Options{Lossless: true, Compression: BestSpeed}},
		{"lossless/default", Options{Lossless: true}},
	} {
		b.Run(c.name, func(b *testing.B) {
			b.SetBytes(int64(len(m.Pix)))
			b.ReportAllocs()
			for b.Loop() {
				if err := Encode(io.Discard, m, &c.Options); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkDecode(b *testing.B) {
	m := testimage.Photo(1024, 768)
	for _, c := range []struct {
		name string
		Options
	}{{"lossy", Options{}}, {"lossless", Options{Lossless: true}}} {
		data := encode(b, m, &c.Options)
		b.Run(c.name, func(b *testing.B) {
			b.SetBytes(int64(len(m.Pix)))
			b.ReportAllocs()
			for b.Loop() {
				decode(b, data)
			}
		})
	}
	data := encode(b, m, nil)
	b.Run("lossy/NRGBA", func(b *testing.B) {
		b.SetBytes(int64(len(m.Pix)))
		b.ReportAllocs()
		for b.Loop() {
			if _, err := DecodeNRGBA(bytes.NewReader(data)); err != nil {
				b.Fatal(err)
			}
		}
	})
}

func checksum(m image.Image) uint32 {
	h := crc32.NewIEEE()
	b := m.Bounds()
	for y := b.Min.Y; y < b.Max.Y; y++ {
		for x := b.Min.X; x < b.Max.X; x++ {
			switch c := m.At(x, y).(type) {
			case color.NRGBA:
				h.Write([]byte{c.R, c.G, c.B, c.A})
			case color.YCbCr:
				h.Write([]byte{c.Y, c.Cb, c.Cr})
			case color.NYCbCrA:
				h.Write([]byte{c.Y, c.Cb, c.Cr, c.A})
			}
		}
	}
	return h.Sum32()
}

func TestLongImages(t *testing.T) {
	t.Parallel()
	for _, r := range []image.Rectangle{image.Rect(0, 0, MaxDimension, 3), image.Rect(0, 0, 3, MaxDimension)} {
		m := testimage.Photo(r.Dx(), r.Dy())
		if got := decode(t, encode(t, m, &Options{Lossless: true})).(*image.NRGBA); !bytes.Equal(got.Pix, m.Pix) {
			t.Errorf("%v: lossless image differs", r)
		}
		if got := decode(t, encode(t, m, nil)); got.Bounds() != r {
			t.Errorf("%v: got %v", r, got.Bounds())
		}
	}
}

func TestConcurrentUse(t *testing.T) {
	t.Parallel()
	m := testimage.WithAlpha(testimage.Photo(90, 70))
	for _, o := range []Options{{}, {Lossless: true}} {
		want := encode(t, m, &o)
		var wg sync.WaitGroup
		for range 8 {
			wg.Go(func() {
				var b bytes.Buffer
				if err := Encode(&b, m, &o); err != nil || !bytes.Equal(b.Bytes(), want) {
					t.Error("results differ", err)
				}
			})
		}
		wg.Wait()
	}
}

// TestOddAlphaAndIcons exercises odd dimensions, translucent edges,
// premultiplied RGBA / sub-images, fully transparent frames, and small
// low-color icons against dwebp.
func TestOddAlphaAndIcons(t *testing.T) {
	t.Parallel()
	dwebp := referenceTool(t, "dwebp")
	tmp := t.TempDir()

	// Odd and extreme dimensions with mixed transparency including odd edges.
	for _, s := range [][2]int{{1, 1}, {1, 17}, {17, 1}, {3, 3}, {37, 29}, {101, 75}} {
		w, h := s[0], s[1]
		mixed := image.NewNRGBA(image.Rect(0, 0, w, h))
		fullTrans := image.NewNRGBA(image.Rect(0, 0, w, h))
		premul := image.NewRGBA(image.Rect(0, 0, w+4, h+4))
		for y := range h {
			for x := range w {
				a := uint8(255)
				if (x+y)%3 == 0 {
					a = 0
				} else if x == w-1 || y == h-1 || (x*y)%5 == 1 {
					a = uint8(1 + (x*37+y*53)%254)
				}
				c := color.NRGBA{uint8(x*19 + 13), uint8(y*23 + 7), uint8((x + y) * 11), a}
				mixed.SetNRGBA(x, y, c)
				fullTrans.SetNRGBA(x, y, color.NRGBA{uint8(x), uint8(y), 128, 0})
				premul.Set(x+2, y+3, c)
			}
		}
		sub := premul.SubImage(image.Rect(2, 3, 2+w, 3+h))
		cases := []struct {
			name string
			img  image.Image
		}{
			{"mixed", mixed},
			{"transparent", fullTrans},
			{"rgba-sub", sub},
		}
		for _, tc := range cases {
			for _, o := range []Options{
				{Compression: BestSpeed},
				{},
				{Lossless: true, Compression: BestSpeed},
				{Lossless: true},
			} {
				data := encode(t, tc.img, &o)
				got := decode(t, data)
				if got.Bounds().Size() != image.Pt(w, h) {
					t.Fatalf("%s %dx%d %+v: size %v", tc.name, w, h, o, got.Bounds())
				}
				if o.Lossless && tc.name == "mixed" {
					if !bytes.Equal(got.(*image.NRGBA).Pix, mixed.Pix) {
						t.Fatalf("%s %dx%d %+v: lossless pixels differ", tc.name, w, h, o)
					}
				}
				if ok, err := compareWithDwebp(dwebp, tmp, data); !ok || err != nil {
					t.Fatalf("%s %dx%d %+v: dwebp mismatch: ok=%v err=%v", tc.name, w, h, o, ok, err)
				}
			}
		}
	}

	// Small low-color icons hitting the indexed fast path.
	for _, ic := range []struct {
		size, colors int
	}{{16, 4}, {32, 16}, {64, 48}, {128, 64}} {
		m := image.NewNRGBA(image.Rect(0, 0, ic.size, ic.size))
		for y := range ic.size {
			for x := range ic.size {
				k := (x/4 + y/4*3 + (x^y)/8) % ic.colors
				a := uint8(255)
				if k == 0 {
					a = 0
				} else if k == 1 {
					a = 128
				}
				m.SetNRGBA(x, y, color.NRGBA{uint8(k * 37), uint8(k * 73), uint8(k * 113), a})
			}
		}
		for _, level := range levels {
			o := Options{Lossless: true, Compression: level}
			data := encode(t, m, &o)
			got := decode(t, data).(*image.NRGBA)
			if !bytes.Equal(got.Pix, m.Pix) {
				t.Fatalf("icon %dx%d (%d colors) level %d: lossless pixels differ", ic.size, ic.size, ic.colors, level)
			}
			if ok, err := compareWithDwebp(dwebp, tmp, data); !ok || err != nil {
				t.Fatalf("icon %dx%d (%d colors) level %d: dwebp mismatch: ok=%v err=%v", ic.size, ic.size, ic.colors, level, ok, err)
			}
		}
	}
}
