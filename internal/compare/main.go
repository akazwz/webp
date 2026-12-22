// Compare measures this library against the cwebp and dwebp tools of libwebp.
//
//	go run ./internal/compare [-only regexp] [-mt] [image files]
//
// Without arguments it uses a synthetic image. Animated GIF files are compared
// with gif2webp. Times are the best of a few runs. Those of libwebp are what its
// tools report for the coding alone, without starting up and accessing files.
// They use a single thread, unless -mt is given. This library uses GOMAXPROCS.
// Quality is measured in RGB on what dwebp decodes, for both encoders.
package main

import (
	"bytes"
	"errors"
	"flag"
	"fmt"
	"image"
	"image/draw"
	"image/gif"
	_ "image/jpeg"
	_ "image/png"
	"log"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/akazwz/webp"
	"github.com/akazwz/webp/internal/testimage"
)

// A setting pairs our options with the closest ones of cwebp.
type setting struct {
	name  string
	ours  webp.Options
	cwebp []string
}

var settings = []setting{
	{"lossy, speed", webp.Options{Compression: webp.BestSpeed}, []string{"-q", "75", "-m", "2"}},
	{"lossy, default", webp.Options{}, []string{"-q", "75", "-m", "4"}},
	{"lossy, best", webp.Options{Compression: webp.BestCompression}, []string{"-q", "75", "-m", "6"}},
	{"lossless, speed", webp.Options{Lossless: true, Compression: webp.BestSpeed}, []string{"-lossless", "-exact", "-q", "75", "-m", "1"}},
	{"lossless, default", webp.Options{Lossless: true}, []string{"-lossless", "-exact", "-q", "75", "-m", "4"}},
	{"lossless, best", webp.Options{Lossless: true, Compression: webp.BestCompression}, []string{"-lossless", "-exact", "-q", "100", "-m", "6"}},
}

var threads = flag.Bool("mt", false, "let the tools of libwebp use several threads")

var only = flag.String("only", "", "compare only settings that match this `regexp`")

func main() {
	log.SetFlags(0)
	flag.Parse()
	for _, tool := range []string{"cwebp", "dwebp"} {
		if _, err := exec.LookPath(tool); err != nil {
			log.Fatalf("%s is not installed; run: mise install", tool)
		}
	}
	dir, err := os.MkdirTemp("", "webp-compare")
	if err != nil {
		log.Fatal(err)
	}
	err = run(dir, flag.Args())
	if err := errors.Join(err, os.RemoveAll(dir)); err != nil {
		log.Fatal(err)
	}
}

func run(dir string, files []string) error {
	filter, err := regexp.Compile(*only)
	if err != nil {
		return err
	}
	settings = slices.DeleteFunc(settings, func(s setting) bool { return !filter.MatchString(s.name) })
	if len(files) == 0 {
		return compare(dir, "synthetic image", testimage.Photo(1024, 768))
	}
	for _, name := range files {
		f, err := os.Open(name)
		if err != nil {
			return err
		}
		if strings.EqualFold(filepath.Ext(name), ".gif") {
			g, err := gif.DecodeAll(f)
			f.Close()
			if err != nil {
				return fmt.Errorf("%s: %w", name, err)
			}
			if len(g.Image) > 1 {
				if err := compareAnimation(dir, name, g); err != nil {
					return fmt.Errorf("%s: %w", name, err)
				}
				continue
			}
			if f, err = os.Open(name); err != nil {
				return err
			}
		}
		m, _, err := image.Decode(f)
		f.Close()
		if err != nil {
			return fmt.Errorf("%s: %w", name, err)
		}
		if err := compare(dir, filepath.Base(name), m); err != nil {
			return fmt.Errorf("%s: %w", name, err)
		}
	}
	return nil
}

func compare(dir, name string, src image.Image) error {
	m := image.NewNRGBA(image.Rect(0, 0, src.Bounds().Dx(), src.Bounds().Dy()))
	draw.Draw(m, m.Rect, src, src.Bounds().Min, draw.Src)
	pam := filepath.Join(dir, "in.pam")
	header := fmt.Sprintf("P7\nWIDTH %d\nHEIGHT %d\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n", m.Rect.Dx(), m.Rect.Dy())
	if err := os.WriteFile(pam, append([]byte(header), m.Pix...), 0o600); err != nil {
		return err
	}
	ours, theirs := filepath.Join(dir, "ours.webp"), filepath.Join(dir, "theirs.webp")

	fmt.Printf("%s, %dx%d\n", name, m.Rect.Dx(), m.Rect.Dy())
	fmt.Printf("%-18s %21s %8s %17s %21s %21s\n", "", "size (bytes)", "", "quality (dB)", "encoding (ms)", "decoding (ms)")
	fmt.Printf("%-18s %10s %10s %8s %8s %8s %10s %10s %10s %10s\n", "",
		"ours", "libwebp", "diff", "ours", "libwebp", "ours", "libwebp", "ours", "libwebp")
	for _, s := range settings {
		var b bytes.Buffer
		encodeOurs, err := best(func() (time.Duration, error) {
			b.Reset()
			start := time.Now()
			err := webp.Encode(&b, m, &s.ours)
			return time.Since(start), err
		})
		if err != nil {
			return err
		}
		if err := os.WriteFile(ours, b.Bytes(), 0o600); err != nil {
			return err
		}
		args := append([]string{"-v", pam, "-o", theirs}, s.cwebp...)
		if !s.ours.Lossless {
			// Otherwise, cwebp converts the colors while it reads the file,
			// and does not count that.
			args = append(args, "-crop", "0", "0", strconv.Itoa(m.Rect.Dx()), strconv.Itoa(m.Rect.Dy()))
		}
		encodeTheirs, err := best(func() (time.Duration, error) { return reported("cwebp", args...) })
		if err != nil {
			return err
		}
		data, err := os.ReadFile(theirs)
		if err != nil {
			return err
		}

		// Both decoders get the same file and produce the same kind of image.
		var decoded image.Image
		decodeOurs, err := best(func() (time.Duration, error) {
			start := time.Now()
			decoded, err = webp.Decode(bytes.NewReader(data))
			return time.Since(start), err
		})
		if err != nil {
			return err
		}
		args = []string{"-v", theirs}
		if _, ok := decoded.(*image.YCbCr); ok {
			args = append(args, "-yuv")
		}
		decodeTheirs, err := best(func() (time.Duration, error) { return reported("dwebp", args...) })
		if err != nil {
			return err
		}
		var quality [2]string
		for i, file := range []string{ours, theirs} {
			got, err := decodeRGBA(dir, file, m.Rect)
			if err != nil {
				return err
			}
			quality[i] = "exact"
			if !bytes.Equal(got.Pix, m.Pix) {
				quality[i] = fmt.Sprintf("%.2f", testimage.PSNR(m, got))
			}
		}
		ms := func(d time.Duration) float64 { return d.Seconds() * 1e3 }
		fmt.Printf("%-18s %10d %10d %+7.1f%% %8s %8s %10.1f %10.1f %10.1f %10.1f\n", s.name,
			b.Len(), len(data), 100*(float64(b.Len())/float64(len(data))-1), quality[0], quality[1],
			ms(encodeOurs), ms(encodeTheirs), ms(decodeOurs), ms(decodeTheirs))
	}
	fmt.Println()
	return nil
}

// best returns the least of three to ten measurements, depending on how slow they are.
func best(measure func() (time.Duration, error)) (time.Duration, error) {
	least := time.Duration(1<<63 - 1)
	start := time.Now()
	for i := 0; i < 10 && (i < 3 || time.Since(start) < time.Second); i++ {
		d, err := measure()
		if err != nil {
			return 0, err
		}
		least = min(least, d)
	}
	return least, nil
}

var reportedTime = regexp.MustCompile(`Time to (?:en|de)code picture: ([0-9.]+)s`)

// reported runs a tool of libwebp and returns the coding time it prints.
func reported(tool string, args ...string) (time.Duration, error) {
	if *threads {
		args = append([]string{"-mt"}, args...)
	}
	out, err := exec.Command(tool, args...).CombinedOutput()
	if err != nil {
		return 0, fmt.Errorf("%s: %w\n%s", tool, err, out)
	}
	match := reportedTime.FindSubmatch(out)
	if match == nil {
		return 0, fmt.Errorf("%s reports no time:\n%s", tool, out)
	}
	seconds, err := strconv.ParseFloat(string(match[1]), 64)
	return time.Duration(seconds * float64(time.Second)), err
}

func decodeRGBA(dir, file string, r image.Rectangle) (*image.NRGBA, error) {
	out := filepath.Join(dir, "out.pam")
	if msg, err := exec.Command("dwebp", file, "-pam", "-o", out).CombinedOutput(); err != nil {
		return nil, fmt.Errorf("dwebp: %w\n%s", err, msg)
	}
	data, err := os.ReadFile(out)
	if err != nil {
		return nil, err
	}
	m := image.NewNRGBA(r)
	if len(data) < len(m.Pix) {
		return nil, errors.New("dwebp: output too short")
	}
	copy(m.Pix, data[len(data)-len(m.Pix):])
	return m, nil
}
