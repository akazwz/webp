package webp

import (
	"bytes"
	"fmt"
	"image"
	"os"
	"os/exec"
	"path/filepath"
	"testing"

	"webp/internal/testimage"
	"webp/internal/vp8"
)

// TestAgainstLibwebp checks that dwebp decodes what Encode writes, and that
// both decoders agree on every sample. Lossy samples are compared before the
// conversion to full range.
func TestAgainstLibwebp(t *testing.T) {
	t.Parallel()
	dwebp, err := exec.LookPath("dwebp")
	if err != nil {
		t.Skip("dwebp is not installed")
	}
	samples, err := filepath.Glob("testdata/*.webp")
	if err != nil || len(samples) == 0 {
		t.Fatal("no samples", err)
	}
	for _, name := range samples {
		t.Run(filepath.Base(name), func(t *testing.T) {
			t.Parallel()
			data, err := os.ReadFile(name)
			if err != nil {
				t.Fatal(err)
			}
			compareWithDwebp(t, dwebp, data)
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
					compareWithDwebp(t, dwebp, encode(t, m, &o))
				})
			}
		}
	}
}

func compareWithDwebp(t *testing.T, dwebp string, data []byte) {
	f, err := readFile(bytes.NewReader(data), false)
	if err != nil {
		t.Fatal(err)
	}
	format, got := "-yuv", []byte(nil)
	if f.lossless {
		format, got = "-pam", decode(t, data).(*image.NRGBA).Pix
	} else {
		p, err := vp8.Decode(f.data)
		if err != nil {
			t.Fatal(err)
		}
		crop := func(plane []byte, stride, w, h int) {
			for y := range h {
				got = append(got, plane[y*stride:][:w]...)
			}
		}
		crop(p.Y, p.Stride(), p.Width, p.Height)
		crop(p.U, p.Stride()/2, (p.Width+1)/2, (p.Height+1)/2)
		crop(p.V, p.Stride()/2, (p.Width+1)/2, (p.Height+1)/2)
		if f.alpha != nil {
			alpha, err := decodeAlpha(f.alpha, p.Width, p.Height)
			if err != nil {
				t.Fatal(err)
			}
			got = append(got, alpha...)
		}
	}
	dir := t.TempDir()
	in, out := filepath.Join(dir, "in.webp"), filepath.Join(dir, "out")
	if err := os.WriteFile(in, data, 0o600); err != nil {
		t.Fatal(err)
	}
	if msg, err := exec.Command(dwebp, in, format, "-o", out).CombinedOutput(); err != nil {
		t.Fatalf("dwebp: %v\n%s", err, msg)
	}
	want, err := os.ReadFile(out)
	if err != nil {
		t.Fatal(err)
	}
	if f.lossless { // skip the header
		want = want[max(len(want)-len(got), 0):]
	}
	if !bytes.HasPrefix(want, got) {
		t.Error("dwebp decodes something else")
	}
}
