package webp

import (
	"bytes"
	"fmt"
	"image"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/akazwz/webp/internal/testimage"
)

// skipReference skips a test for lack of something of libwebp, or fails it if
// REFERENCE is true, as it is where nobody would notice that tests are skipped.
func skipReference(t testing.TB, reason string) {
	t.Helper()
	if os.Getenv("REFERENCE") == "true" {
		t.Fatal(reason)
	}
	t.Skip(reason)
}

// TestAgainstLibwebp checks that dwebp decodes what Encode writes, and that
// both decoders agree on every sample. Lossy samples are compared before the
// conversion to full range.
func TestAgainstLibwebp(t *testing.T) {
	t.Parallel()
	dwebp, err := exec.LookPath("dwebp")
	if err != nil {
		skipReference(t, "dwebp is not installed")
	}
	samples, err := filepath.Glob("testdata/*.webp")
	if err != nil || len(samples) == 0 {
		t.Fatal("no samples", err)
	}
	for _, name := range samples {
		if strings.HasPrefix(filepath.Base(name), "animation") {
			continue // dwebp decodes only still images
		}
		t.Run(filepath.Base(name), func(t *testing.T) {
			t.Parallel()
			data, err := os.ReadFile(name)
			if err != nil {
				t.Fatal(err)
			}
			if ok, err := compareWithDwebp(dwebp, t.TempDir(), data); !ok || err != nil {
				t.Error(ok, err)
			}
		})
	}
	for i, m := range []image.Image{
		testimage.Photo(333, 217), testimage.WithAlpha(testimage.Photo(333, 217)),
		testimage.Photo(17, 16), testimage.Photo(1, 40),
	} {
		for _, level := range levels {
			for _, o := range []Options{{Quality: 1}, {Quality: 20}, {Quality: 60}, {Quality: 100}, {Lossless: true}} {
				o.Compression = level
				t.Run(fmt.Sprintf("image%d/level%d/quality%d", i, level, o.Quality), func(t *testing.T) {
					t.Parallel()
					if ok, err := compareWithDwebp(dwebp, t.TempDir(), encode(t, m, &o)); !ok || err != nil {
						t.Error(ok, err)
					}
				})
			}
		}
	}
}

// TestNRGBAAgainstLibwebp checks that both convert to the same RGB values. The
// sizes cover the borders of images and what is left over after whole vectors.
func TestNRGBAAgainstLibwebp(t *testing.T) {
	t.Parallel()
	dwebp, err := exec.LookPath("dwebp")
	if err != nil {
		skipReference(t, "dwebp is not installed")
	}
	for _, size := range [][2]int{{1, 1}, {1, 40}, {2, 3}, {15, 9}, {16, 16}, {17, 5}, {33, 2}, {333, 217}, {700, 301}} {
		for _, alpha := range []bool{false, true} {
			t.Run(fmt.Sprintf("%dx%d/alpha=%v", size[0], size[1], alpha), func(t *testing.T) {
				t.Parallel()
				m := testimage.Photo(size[0], size[1])
				if alpha {
					m = testimage.WithAlpha(m)
				}
				data := encode(t, m, nil)
				dir := t.TempDir()
				in, out := filepath.Join(dir, "in.webp"), filepath.Join(dir, "out.pam")
				if err := os.WriteFile(in, data, 0o600); err != nil {
					t.Fatal(err)
				}
				if msg, err := exec.Command(dwebp, in, "-pam", "-o", out).CombinedOutput(); err != nil {
					t.Fatalf("dwebp: %v\n%s", err, msg)
				}
				want, err := os.ReadFile(out)
				if err != nil {
					t.Fatal(err)
				}
				got, err := DecodeNRGBA(bytes.NewReader(data))
				if err != nil {
					t.Fatal(err)
				}
				if len(got.Pix) != 4*size[0]*size[1] || !bytes.HasSuffix(want, got.Pix) {
					t.Error("dwebp decodes something else")
				}
			})
		}
	}
}

// TestAnimationAgainstLibwebp checks that libwebp finds the frames in what
// EncodeAll writes, and that it decodes them to the same RGB values.
func TestAnimationAgainstLibwebp(t *testing.T) {
	t.Parallel()
	for _, tool := range []string{"webpmux", "dwebp"} {
		if _, err := exec.LookPath(tool); err != nil {
			skipReference(t, tool+" is not installed")
		}
	}
	for name, a := range testAnimations() {
		for _, lossless := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/lossless=%v", name, lossless), func(t *testing.T) {
				t.Parallel()
				data := encodeAll(t, a, &Options{Lossless: lossless})
				dir := t.TempDir()
				in, single, out := filepath.Join(dir, "in.webp"), filepath.Join(dir, "frame.webp"), filepath.Join(dir, "out.pam")
				if err := os.WriteFile(in, data, 0o600); err != nil {
					t.Fatal(err)
				}
				f, err := readFile(bytes.NewReader(data), readAll)
				if err != nil {
					t.Fatal(err)
				}
				for i := range f.frames {
					if msg, err := exec.Command("webpmux", "-get", "frame", fmt.Sprint(i+1), in, "-o", single).CombinedOutput(); err != nil {
						t.Fatalf("webpmux: %v\n%s", err, msg)
					}
					if msg, err := exec.Command("dwebp", single, "-pam", "-o", out).CombinedOutput(); err != nil {
						t.Fatalf("dwebp: %v\n%s", err, msg)
					}
					want, err := os.ReadFile(out)
					if err != nil {
						t.Fatal(err)
					}
					m, err := f.frames[i].decode()
					if err != nil {
						t.Fatal(err)
					}
					if !bytes.HasSuffix(want, m.Pix) {
						t.Errorf("dwebp decodes frame %d differently", i)
					}
				}
			})
		}
	}
}
