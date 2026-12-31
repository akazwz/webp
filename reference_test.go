package webp

import (
	"bytes"
	"crypto/md5"
	"encoding/binary"
	"flag"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	"math/rand/v2"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/akazwz/webp/internal/testimage"
	"github.com/akazwz/webp/internal/vp8"
)

// The tests in this file compare the decoder with that of libwebp. They need
// what mise run reference makes.
const (
	conformanceDir = ".cache/libwebp-test-data"
	referenceDir   = ".cache/libwebp/build"
)

var (
	casesFlag = flag.Int("cases", 1, "multiplier for the number of random cases")
	seedFlag  = flag.Uint64("seed", 0, "seed for the random cases")
)

func referenceTool(t testing.TB, name string) string {
	path, err := filepath.Abs(filepath.Join(referenceDir, name))
	if err == nil {
		_, err = os.Stat(path)
	}
	if err != nil {
		skipReference(t, "libwebp is not built; run: mise run reference")
	}
	return path
}

func conformanceFiles(t testing.TB) []string {
	files, _ := filepath.Glob(conformanceDir + "/*.webp")
	if len(files) == 0 {
		skipReference(t, "no test files of libwebp; run: mise run reference")
	}
	return files
}

func readTestFile(t testing.TB, name string) []byte {
	t.Helper()
	data, err := os.ReadFile(name)
	if err != nil {
		t.Fatal(err)
	}
	return data
}

// samples decodes an image and returns what dwebp writes in the given format,
// without the header for -pam. Lossy images are best compared with -yuv, before
// the conversion to RGB.
func samples(data []byte) (format string, s []byte, err error) {
	c, err := readFile(bytes.NewReader(data), readFirst)
	if err != nil {
		return "-yuv", nil, err
	}
	f := &c.frames[0]
	if f.lossless {
		m, err := f.decodeLossless()
		if err != nil {
			return "-pam", nil, err
		}
		return "-pam", m.Pix, nil
	}
	p, alpha, err := f.decodeLossy(vp8.NewPicture, nil)
	if err != nil {
		return "-yuv", nil, err
	}
	crop := func(plane []byte, stride, w, h int) {
		for y := range h {
			s = append(s, plane[y*stride:][:w]...)
		}
	}
	crop(p.Y, p.Stride(), p.Width, p.Height)
	crop(p.U, p.Stride()/2, (p.Width+1)/2, (p.Height+1)/2)
	crop(p.V, p.Stride()/2, (p.Width+1)/2, (p.Height+1)/2)
	return "-yuv", append(s, alpha...), nil
}

// compareWithDwebp checks that dwebp and we either both reject an image or
// decode it to the same samples. It returns whether it can be decoded.
func compareWithDwebp(dwebp, dir string, data []byte) (ok bool, err error) {
	format, got, err := samples(data)
	f, tmpErr := os.CreateTemp(dir, "*.webp")
	if tmpErr != nil {
		return false, tmpErr
	}
	in, out := f.Name(), f.Name()+".out"
	defer os.Remove(in)
	defer os.Remove(out)
	_, tmpErr = f.Write(data)
	if closeErr := f.Close(); tmpErr != nil || closeErr != nil {
		return false, fmt.Errorf("%v, %v", tmpErr, closeErr)
	}
	msg, dwebpErr := exec.Command(dwebp, in, format, "-o", out).CombinedOutput()
	if (err == nil) != (dwebpErr == nil) {
		return false, fmt.Errorf("we say %v, but dwebp %v\n%s", err, dwebpErr, msg)
	}
	if err != nil {
		return false, nil
	}
	want, err := os.ReadFile(out)
	if err != nil {
		return false, err
	}
	if format == "-pam" {
		want = want[max(len(want)-len(got), 0):]
	}
	// If the alpha chunk that the header announces is missing, dwebp returns
	// opaque samples.
	if len(want) > len(got) && len(bytes.Trim(want[len(got):], "\xff")) == 0 {
		want = want[:len(got)]
	}
	if !bytes.Equal(want, got) {
		return true, fmt.Errorf("dwebp decodes something else")
	}
	return true, nil
}

// TestConformance decodes the files libwebp is tested with. They cover the
// features of both formats, including those no encoder uses.
func TestConformance(t *testing.T) {
	t.Parallel()
	dwebp := referenceTool(t, "dwebp")
	for _, name := range conformanceFiles(t) {
		if ok, err := compareWithDwebp(dwebp, t.TempDir(), readTestFile(t, name)); !ok || err != nil {
			t.Errorf("%s: decoded: %v, %v", filepath.Base(name), ok, err)
		}
	}
}

// pam returns the file dwebp -pam writes.
func pam(t testing.TB, data []byte) []byte {
	t.Helper()
	f, err := readFile(bytes.NewReader(data), readFirst)
	if err != nil {
		t.Fatal(err)
	}
	m, err := f.frames[0].decode()
	if err != nil {
		t.Fatal(err)
	}
	header := fmt.Sprintf("P7\nWIDTH %d\nHEIGHT %d\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n", f.width, f.height)
	return append([]byte(header), m.Pix...)
}

// TestConformanceResults compares the same files, converted to RGB, with the
// expected results that come with them.
func TestConformanceResults(t *testing.T) {
	t.Parallel()
	conformanceFiles(t)
	n := 0
	for line := range strings.Lines(string(readTestFile(t, conformanceDir+"/libwebp_tests.md5"))) {
		sum, name, _ := strings.Cut(strings.TrimSpace(line), "  ")
		name, isPAM := strings.CutSuffix(name, ".pam")
		if !isPAM {
			continue
		}
		n++
		if got := fmt.Sprintf("%x", md5.Sum(pam(t, readTestFile(t, filepath.Join(conformanceDir, name))))); got != sum {
			t.Errorf("%s: MD5 %s, want %s", name, got, sum)
		}
	}
	compare := func(name, want string) {
		n++
		if !bytes.Equal(pam(t, readTestFile(t, filepath.Join(conformanceDir, name))), readTestFile(t, filepath.Join(conformanceDir, want))) {
			t.Errorf("%s differs from %s", name, want)
		}
	}
	for i := range 16 {
		compare(fmt.Sprintf("lossless_vec_1_%d.webp", i), "grid.pam")
		compare(fmt.Sprintf("lossless_vec_2_%d.webp", i), "peak.pam")
	}
	compare("lossless_color_transform.webp", "lossless_color_transform.pam")
	if n != 96+33 {
		t.Errorf("%d files", n)
	}
}

// TestTruncatedConformanceFiles checks that no part of a file passes for a
// complete one.
func TestTruncatedConformanceFiles(t *testing.T) {
	t.Parallel()
	conformanceFiles(t)
	for _, name := range []string{"small_31x13", "small_1x1", "bug3", "very_short", "lossless_vec_1_12", "alpha_filter_1"} {
		data := readTestFile(t, conformanceDir+"/"+name+".webp")
		for n := range len(data) {
			if _, err := Decode(bytes.NewReader(data[:n])); err == nil {
				t.Errorf("%s: no error for %d of %d bytes", name, n, len(data))
			}
		}
	}
}

// TestFirstPartitionSize fabricates sizes of the first partition. For this file,
// only the right one gives an image.
func TestFirstPartitionSize(t *testing.T) {
	t.Parallel()
	conformanceFiles(t)
	data := readTestFile(t, conformanceDir+"/small_31x13.webp")
	b := data[20:]
	size := int(binary.LittleEndian.Uint32(data[16:]))
	right := int(b[0])>>5 | int(b[1])<<3 | int(b[2])<<11
	for n := range len(data) {
		b[0], b[1], b[2] = byte(n&7<<5|1<<4), byte(n>>3), byte(n>>11)
		if _, err := DecodeConfig(bytes.NewReader(data)); (err == nil) != (n < size) {
			t.Errorf("size %d: DecodeConfig says %v", n, err)
		}
		if _, err := Decode(bytes.NewReader(data)); (err == nil) != (n == right) {
			t.Errorf("size %d: Decode says %v", n, err)
		}
	}
}

// inParallel calls f for all numbers below n.
func inParallel(n int, f func(i int)) {
	var wg sync.WaitGroup
	next := make(chan int)
	for range runtime.GOMAXPROCS(0) {
		wg.Go(func() {
			for i := range next {
				f(i)
			}
		})
	}
	for i := range n {
		next <- i
	}
	close(next)
	wg.Wait()
}

// cases scales the number of random cases.
func cases(n int) int {
	if testing.Short() || raceEnabled {
		n /= 10
	}
	return n * *casesFlag
}

func random(i, stream int) *rand.Rand {
	return rand.New(rand.NewPCG(*seedFlag<<32+uint64(i), uint64(stream)))
}

// randomImage returns an image of one of many kinds.
func randomImage(r *rand.Rand, w, h int) *image.NRGBA {
	m := image.NewNRGBA(image.Rect(0, 0, w, h))
	randomColor := func() color.NRGBA {
		return color.NRGBA{uint8(r.Uint32()), uint8(r.Uint32()), uint8(r.Uint32()), 255}
	}
	palette := make([]color.NRGBA, 1+r.IntN([]int{2, 4, 16, 300}[r.IntN(4)]))
	for i := range palette {
		palette[i] = randomColor()
	}
	photo := testimage.Photo(w, h)
	kind, scale := r.IntN(6), 1+r.IntN(40)
	a, b := randomColor(), randomColor()
	for y := range h {
		for x := range w {
			var c color.NRGBA
			switch kind {
			case 0: // photo with noise
				c = photo.NRGBAAt(x, y)
				c.R += uint8(r.IntN(scale))
			case 1: // noise
				c = randomColor()
			case 2: // few colors
				c = palette[r.IntN(len(palette))]
			case 3: // blocks
				c = palette[(x/scale+y/7)%len(palette)]
			case 4: // gradient
				t := (x + y) * 255 / (w + h)
				mix := func(a, b uint8) uint8 { return uint8((int(a)*(255-t) + int(b)*t) / 255) }
				c = color.NRGBA{mix(a.R, b.R), mix(a.G, b.G), mix(a.B, b.B), 255}
			case 5: // extremes
				c = color.NRGBA{uint8(-r.IntN(2)), uint8(-(x / 5 & 1)), uint8(-(y / 3 & 1)), 255}
			}
			m.SetNRGBA(x, y, c)
		}
	}
	switch r.IntN(6) {
	case 0:
		m = testimage.WithAlpha(m)
	case 1: // fully transparent parts
		for i := 3; i < len(m.Pix); i += 4 {
			m.Pix[i] = uint8(-(i / (4 * scale) & 1))
		}
	case 2: // noise
		for i := 3; i < len(m.Pix); i += 4 {
			m.Pix[i] = uint8(r.Uint32())
		}
	}
	return m
}

func randomSize(r *rand.Rand) int { return 1 + r.IntN([]int{4, 20, 70, 200}[r.IntN(4)]) }

func randomOptions(r *rand.Rand) *Options {
	return &Options{Lossless: r.IntN(2) == 0, Quality: 1 + r.IntN(100), Compression: levels[r.IntN(len(levels))]}
}

// TestRandomImages checks that dwebp decodes whatever we encode to the same
// samples as we do, and that lossless samples are the original ones.
func TestRandomImages(t *testing.T) {
	t.Parallel()
	dwebp, dir := referenceTool(t, "dwebp"), t.TempDir()
	inParallel(cases(1500), func(i int) {
		r := random(i, 1)
		m, o := randomImage(r, randomSize(r), randomSize(r)), randomOptions(r)
		data := encode(t, m, o)
		if ok, err := compareWithDwebp(dwebp, dir, data); !ok || err != nil {
			t.Errorf("image %d, %v, %+v: decoded: %v, %v", i, m.Rect.Max, *o, ok, err)
			return
		}
		f, err := readFile(bytes.NewReader(data), readFirst)
		if err != nil {
			t.Error(err)
			return
		}
		got, err := f.frames[0].decode()
		if err != nil {
			t.Error(err)
			return
		}
		for k, v := range got.Pix {
			if (o.Lossless || k&3 == 3) && v != m.Pix[k] {
				t.Errorf("image %d, %v, %+v: sample %d is %d, want %d", i, m.Rect.Max, *o, k, v, m.Pix[k])
				return
			}
		}
	})
}

// TestDamagedFiles checks that we accept the same files as dwebp, and that both
// decode them to the same samples.
func TestDamagedFiles(t *testing.T) {
	t.Parallel()
	dwebp, dir := referenceTool(t, "dwebp"), t.TempDir()
	var files [][]byte
	names, _ := filepath.Glob("testdata/*.webp")
	for _, name := range append(names, conformanceFiles(t)...) {
		data := readTestFile(t, name)
		if len(data) < 60000 && !strings.Contains(name, "animation") {
			files = append(files, data)
		}
	}
	for i := range 40 {
		r := random(i, 2)
		files = append(files, encode(t, randomImage(r, randomSize(r), randomSize(r)), randomOptions(r)))
	}
	accepted := make([]bool, cases(4000))
	inParallel(len(accepted), func(i int) {
		r := random(i, 3)
		data := damage(r, bytes.Clone(files[r.IntN(len(files))]))
		// Neither has a limit for the dimensions, so skip huge images.
		if c, err := DecodeConfig(bytes.NewReader(data)); err == nil && c.Width*c.Height > 1<<22 {
			return
		}
		ok, err := compareWithDwebp(dwebp, dir, data)
		if err != nil {
			name := fmt.Sprintf(".cache/damaged-%d-%d.webp", *seedFlag, i)
			t.Errorf("case %d: %v; see %s", i, err, name)
			os.WriteFile(name, data, 0o600)
		}
		accepted[i] = ok
	})
	n := 0
	for _, ok := range accepted {
		if ok {
			n++
		}
	}
	t.Logf("%d of %d damaged files can be decoded", n, len(accepted))
	if n < len(accepted)/5 || n > len(accepted)*4/5 {
		t.Error("the damage is not balanced")
	}
}

// FuzzReference checks that we accept the same files as dwebp, and that both
// decode them to the same samples. Unlike FuzzDecode it notices wrong pixels,
// but it is slower, as it starts dwebp every time.
func FuzzReference(f *testing.F) {
	dwebp := referenceTool(f, "dwebp")
	names, _ := filepath.Glob("testdata/*.webp")
	for _, name := range append(names, conformanceFiles(f)...) {
		if data := readTestFile(f, name); len(data) < 20000 {
			f.Add(data)
		}
	}
	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) > 20 && string(data[12:16]) == "VP8X" && data[20]&flagAnimation != 0 {
			return // dwebp decodes only still images
		}
		if !bytes.HasPrefix(data, []byte("RIFF")) {
			return // dwebp also decodes frames without a container
		}
		if c, err := DecodeConfig(bytes.NewReader(data)); err == nil && c.Width*c.Height > 1<<18 {
			return
		}
		if _, err := compareWithDwebp(dwebp, t.TempDir(), data); err != nil {
			t.Error(err)
		}
	})
}

func damage(r *rand.Rand, b []byte) []byte {
	switch r.IntN(8) {
	case 0:
		b = b[:r.IntN(len(b))]
	case 1:
		for range 1 + r.IntN(20) {
			b = append(b, byte(r.Uint32()))
		}
	case 2: // in the headers
		b[r.IntN(min(len(b), 60))] ^= 1 << r.IntN(8)
	default:
		for range 1 + r.IntN(3) {
			b[r.IntN(len(b))] = byte(r.Uint32())
		}
	}
	return b
}

// compareWithAnimDump checks that libwebp composes the same images.
func compareWithAnimDump(t *testing.T, tool string, data []byte, a *Animation) error {
	dir := t.TempDir()
	in := filepath.Join(dir, "in.webp")
	if err := os.WriteFile(in, data, 0o600); err != nil {
		return err
	}
	if msg, err := exec.Command(tool, "-pam", "-folder", dir, in).CombinedOutput(); err != nil {
		return fmt.Errorf("anim_dump: %v\n%s", err, msg)
	}
	files, _ := filepath.Glob(dir + "/*.pam")
	if len(files) != len(a.Images) {
		return fmt.Errorf("%d images, anim_dump finds %d", len(a.Images), len(files))
	}
	for i, m := range a.Images {
		want, err := os.ReadFile(files[i])
		if err != nil {
			return err
		}
		got := m.(*image.NRGBA)
		for k, p := range want[max(len(want)-len(got.Pix), 0):] {
			// The colors of invisible pixels do not matter.
			if p != got.Pix[k] && (k&3 == 3 || got.Pix[k|3] != 0) {
				return fmt.Errorf("image %d: sample %d at %d,%d is %d, anim_dump finds %d", i, k&3, k/4%got.Rect.Dx(), k/4/got.Rect.Dx(), got.Pix[k], p)
			}
		}
	}
	return nil
}

// TestRandomAnimations encodes sequences of images that change in places.
func TestRandomAnimations(t *testing.T) {
	t.Parallel()
	tool := referenceTool(t, "anim_dump")
	inParallel(cases(150), func(i int) {
		r := random(i, 4)
		w, h := randomSize(r), randomSize(r)
		m := randomImage(r, w, h)
		a := new(Animation)
		for range 1 + r.IntN(8) {
			next := image.NewNRGBA(m.Rect)
			copy(next.Pix, m.Pix)
			if r.IntN(5) > 0 {
				patch := randomImage(r, 1+r.IntN(w), 1+r.IntN(h))
				draw.Draw(next, patch.Rect.Add(image.Pt(r.IntN(w), r.IntN(h))), patch, image.Point{}, draw.Src)
			}
			m = next
			a.Images, a.Delay = append(a.Images, m), append(a.Delay, time.Duration(1+r.IntN(99))*time.Millisecond)
		}
		o := randomOptions(r)
		data := encodeAll(t, a, o)
		got := decodeAll(t, data)
		if err := compareWithAnimDump(t, tool, data, got); err != nil {
			t.Errorf("animation %d, %v, %+v: %v", i, m.Rect.Max, *o, err)
			return
		}
		if !o.Lossless {
			return
		}
		// Equal images are merged, so go by time.
		k, end := 0, got.Delay[0]
		start := time.Duration(0)
		for j, want := range a.Images {
			for start >= end {
				k++
				end += got.Delay[k]
			}
			if g := got.Images[k].(*image.NRGBA); !sameVisible(g, want.(*image.NRGBA)) {
				t.Errorf("animation %d, %v, %+v: image %d is not lossless", i, m.Rect.Max, *o, j)
				return
			}
			start += a.Delay[j]
		}
	})
}

func sameVisible(a, b *image.NRGBA) bool {
	for i := 0; i < len(a.Pix); i += 4 {
		p, q := a.Pix[i:i+4], b.Pix[i:i+4]
		if p[3] != q[3] || p[3] != 0 && !bytes.Equal(p, q) {
			return false
		}
	}
	return true
}

// TestAnimationFiles compares the results for the files in testdata.
func TestAnimationFiles(t *testing.T) {
	t.Parallel()
	tool := referenceTool(t, "anim_dump")
	files, _ := filepath.Glob("testdata/animation*.webp")
	if len(files) == 0 {
		t.Fatal("no files")
	}
	for _, name := range files {
		data := readTestFile(t, name)
		if err := compareWithAnimDump(t, tool, data, decodeAll(t, data)); err != nil {
			t.Errorf("%s: %v", name, err)
		}
	}
}

// TestRandomFrames decodes animations with all combinations of positions, blend
// and dispose methods, which EncodeAll does not make.
func TestRandomFrames(t *testing.T) {
	t.Parallel()
	tool := referenceTool(t, "anim_dump")
	inParallel(cases(200), func(i int) {
		r := random(i, 5)
		w, h := 1+r.IntN(60), 1+r.IntN(60)
		var c container
		c.addHeader(flagAnimation|flagAlpha, w, h)
		c.add("ANIM", make([]byte, 6))
		for range 1 + r.IntN(8) {
			x, y := r.IntN(w)&^1, r.IntN(h)&^1
			fw, fh := 1+r.IntN(w-x), 1+r.IntN(h-y)
			if r.IntN(4) == 0 {
				x, y, fw, fh = 0, 0, w, h
			}
			image := encode(t, randomImage(r, fw, fh), randomOptions(r))[containerHeader:]
			if string(image[:4]) == "VP8X" {
				image = image[18:]
			}
			b := putUint24s(nil, x/2, y/2, fw-1, fh-1, 10)
			b = append(b, byte(r.IntN(4)))
			c.add("ANMF", append(b, image...))
		}
		data := c.bytes()
		if err := compareWithAnimDump(t, tool, data, decodeAll(t, data)); err != nil {
			t.Errorf("animation %d: %v", i, err)
		}
	})
}

// TestFrameTailsAgainstLibwebp checks that libwebp agrees with TestFrameTails.
func TestFrameTailsAgainstLibwebp(t *testing.T) {
	t.Parallel()
	tool := referenceTool(t, "anim_dump")
	for _, c := range frameTails {
		data := animationWithTail(t, c.tail)
		if c.ok {
			if err := compareWithAnimDump(t, tool, data, decodeAll(t, data)); err != nil {
				t.Errorf("%s: %v", c.name, err)
			}
			continue
		}
		dir := t.TempDir()
		in := filepath.Join(dir, "in.webp")
		if err := os.WriteFile(in, data, 0o600); err != nil {
			t.Fatal(err)
		}
		if exec.Command(tool, "-folder", dir, in).Run() == nil {
			t.Errorf("%s: anim_dump accepts it", c.name)
		}
	}
}

func putUint24s(b []byte, values ...int) []byte {
	for _, v := range values {
		b = append(b, byte(v), byte(v>>8), byte(v>>16))
	}
	return b
}
