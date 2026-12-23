package webp

import (
	"bytes"
	"image"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"testing"

	"github.com/akazwz/webp/internal/testimage"
)

func TestMetadata(t *testing.T) {
	t.Parallel()
	photo := testimage.Photo(20, 30)
	still := func(m image.Image) func(o *Options) []byte {
		return func(o *Options) []byte { return encode(t, m, o) }
	}
	for name, enc := range map[string]func(o *Options) []byte{
		"opaque":      still(photo),
		"transparent": still(testimage.WithAlpha(photo)),
		"animation": func(o *Options) []byte {
			return encodeAll(t, newAnimation(testimage.Animation(20, 30, 3, true)), o)
		},
	} {
		for i, m := range []*Metadata{
			nil,
			{},
			{ICCProfile: []byte("profile")},
			{EXIF: []byte("II*\x00")},
			{XMP: []byte("<x/>.")},
			{ICCProfile: []byte("an odd size"), EXIF: []byte("odd"), XMP: []byte("even")},
			{ICCProfile: []byte{}, EXIF: []byte{1}},
		} {
			for _, lossless := range []bool{false, true} {
				data := enc(&Options{Lossless: lossless, Metadata: m})
				want := Metadata{}
				if m != nil {
					want = *m
				}
				if len(want.ICCProfile) == 0 {
					want.ICCProfile = nil
				}
				got, err := DecodeMetadata(bytes.NewReader(data))
				if err != nil {
					t.Fatalf("%s %d: %v", name, i, err)
				}
				if !reflect.DeepEqual(*got, want) {
					t.Errorf("%s %d: got %q, want %q", name, i, *got, want)
				}
				// The images are the same as without metadata.
				a, b := decodeAll(t, data), decodeAll(t, enc(&Options{Lossless: lossless}))
				if !reflect.DeepEqual(a, b) {
					t.Errorf("%s %d: images differ", name, i)
				}
				if m.flags() == 0 && !bytes.Equal(data, enc(&Options{Lossless: lossless})) {
					t.Errorf("%s %d: file differs without metadata", name, i)
				}
			}
		}
	}
}

func TestMetadataErrors(t *testing.T) {
	t.Parallel()
	data := encode(t, testimage.Photo(20, 20), &Options{Metadata: &Metadata{ICCProfile: []byte("profile"), XMP: []byte("text")}})
	for n := range len(data) {
		if _, err := DecodeMetadata(bytes.NewReader(data[:n])); err == nil || n > 0 && err == io.EOF {
			t.Errorf("%d of %d bytes: %v", n, len(data), err)
		}
	}
	var c container
	c.add("EXIF", []byte("data"))
	if _, err := DecodeMetadata(bytes.NewReader(c.bytes())); err == nil {
		t.Error("no error for a file without image")
	}
}

// TestMetadataAgainstLibwebp lets webpmux extract what we write, and the other
// way round.
func TestMetadataAgainstLibwebp(t *testing.T) {
	t.Parallel()
	if _, err := exec.LookPath("webpmux"); err != nil {
		skipReference(t, "webpmux is not installed")
	}
	dir := t.TempDir()
	path := func(name string) string { return filepath.Join(dir, name) }
	run := func(args ...string) {
		t.Helper()
		if msg, err := exec.Command("webpmux", args...).CombinedOutput(); err != nil {
			t.Fatalf("webpmux %v: %v\n%s", args, err, msg)
		}
	}
	write := func(name string, data []byte) {
		if err := os.WriteFile(path(name), data, 0o600); err != nil {
			t.Fatal(err)
		}
	}
	want := Metadata{ICCProfile: []byte("a profile"), EXIF: []byte("II*\x00data"), XMP: []byte("<xmp/>")}
	kinds := map[string][]byte{"icc": want.ICCProfile, "exif": want.EXIF, "xmp": want.XMP}
	for _, lossless := range []bool{false, true} {
		m := testimage.WithAlpha(testimage.Photo(40, 30))
		write("ours.webp", encode(t, m, &Options{Lossless: lossless, Metadata: &want}))
		write("plain.webp", encode(t, m, &Options{Lossless: lossless}))
		last := "plain.webp"
		for kind, data := range kinds {
			run("-get", kind, path("ours.webp"), "-o", path(kind))
			if got := readTestFile(t, path(kind)); !bytes.Equal(got, data) {
				t.Errorf("webpmux finds %s %q, want %q", kind, got, data)
			}
			run("-set", kind, path(kind), path(last), "-o", path("theirs-"+kind))
			last = "theirs-" + kind
		}
		got, err := DecodeMetadata(bytes.NewReader(readTestFile(t, path(last))))
		if err != nil || !reflect.DeepEqual(*got, want) {
			t.Errorf("got %q, %v", got, err)
		}
	}
}

// TestPaddingOutsideFile checks that, as with libwebp, the padding of the image
// has to be a part of files with a VP8X chunk, but not of others.
func TestPaddingOutsideFile(t *testing.T) {
	odd := func(o *Options) []byte {
		for q := 1; q <= 100; q++ {
			o.Quality = q
			data := encode(t, image.NewGray(image.Rect(0, 0, q, 3)), o)
			if i := bytes.Index(data, []byte("VP8 ")); data[i+4]&1 == 1 {
				data[4]-- // the last byte of the size is even
				return data
			}
		}
		t.Fatal("no image of odd size")
		return nil
	}
	if _, err := Decode(bytes.NewReader(odd(&Options{}))); err != nil {
		t.Error(err)
	}
	// ICC profiles precede the image, so its padding comes last.
	extended := odd(&Options{Metadata: &Metadata{ICCProfile: []byte("profile!")}})
	if _, err := Decode(bytes.NewReader(extended)); err == nil {
		t.Error("the padding is outside the file, but there is no error")
	}
	if _, err := DecodeConfig(bytes.NewReader(extended)); err == nil {
		t.Error("the padding is outside the file, but DecodeConfig returns no error")
	}
}
