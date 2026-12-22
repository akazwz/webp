package main

import (
	"bytes"
	"fmt"
	"image"
	"image/draw"
	"image/gif"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"time"

	"github.com/akazwz/webp"
	"github.com/akazwz/webp/internal/testimage"
)

// compareAnimation converts a GIF. The time of gif2webp includes starting up
// and reading the file; it uses a single thread, while we use all processors.
// Its key frames are turned off, as we have none.
func compareAnimation(dir, name string, g *gif.GIF) error {
	a := complete(g)
	fmt.Printf("%s, %dx%d, %d images\n", filepath.Base(name), g.Config.Width, g.Config.Height, len(a.Images))
	fmt.Printf("%-18s %21s %8s %17s %21s %14s\n", "", "size (bytes)", "", "quality (dB)", "encoding (ms)", "decoding (ms)")
	fmt.Printf("%-18s %10s %10s %8s %8s %8s %10s %10s %14s\n", "", "ours", "libwebp", "diff", "ours", "libwebp", "ours", "libwebp", "ours")
	for _, s := range settings {
		var b bytes.Buffer
		start := time.Now()
		if err := webp.EncodeAll(&b, a, &s.ours); err != nil {
			return err
		}
		encodeOurs := time.Since(start)

		theirs := filepath.Join(dir, "theirs.webp")
		quality := strconv.Itoa(webp.DefaultQuality)
		args := []string{"-quiet", "-kmin", "0", "-kmax", "0", "-q", quality, "-m", s.cwebp[len(s.cwebp)-1], name, "-o", theirs}
		if !s.ours.Lossless {
			args = append([]string{"-lossy"}, args...)
		}
		start = time.Now()
		if msg, err := exec.Command("gif2webp", args...).CombinedOutput(); err != nil {
			return fmt.Errorf("gif2webp: %w\n%s", err, msg)
		}
		encodeTheirs := time.Since(start)
		data, err := os.ReadFile(theirs)
		if err != nil {
			return err
		}

		start = time.Now()
		got, err := webp.DecodeAll(bytes.NewReader(b.Bytes()))
		if err != nil {
			return err
		}
		decodeOurs := time.Since(start)
		want, err := webp.DecodeAll(bytes.NewReader(data))
		if err != nil {
			return err
		}
		ms := func(d time.Duration) float64 { return d.Seconds() * 1e3 }
		fmt.Printf("%-18s %10d %10d %+7.1f%% %8s %8s %10.0f %10.0f %14.0f\n", s.name,
			b.Len(), len(data), 100*(float64(b.Len())/float64(len(data))-1),
			worst(a, got), worst(a, want), ms(encodeOurs), ms(encodeTheirs), ms(decodeOurs))
	}
	fmt.Println()
	return nil
}

// worst returns the lowest quality of the images in b. They may be fewer than
// in a, as gif2webp merges equal ones, so it matches them by time.
func worst(a, b *webp.Animation) string {
	least := -1.0
	k, end, now := 0, b.Delay[0], time.Duration(0)
	for i, m := range a.Images {
		for now >= end && k < len(b.Images)-1 {
			k++
			end += b.Delay[k]
		}
		now += a.Delay[i]
		if p := testimage.PSNR(m, b.Images[k]); least < 0 || p < least {
			least = p
		}
	}
	if least >= 99 {
		return "exact"
	}
	return fmt.Sprintf("%.2f", least)
}

// complete draws the images of a GIF, which can be partial.
func complete(g *gif.GIF) *webp.Animation {
	a := new(webp.Animation)
	canvas := image.NewNRGBA(image.Rect(0, 0, g.Config.Width, g.Config.Height))
	clone := func() *image.NRGBA {
		m := image.NewNRGBA(canvas.Rect)
		copy(m.Pix, canvas.Pix)
		return m
	}
	for i, m := range g.Image {
		before := canvas
		if g.Disposal[i] == gif.DisposalPrevious {
			before = clone()
		}
		draw.Draw(canvas, m.Rect, m, m.Rect.Min, draw.Over)
		a.Images = append(a.Images, clone())
		a.Delay = append(a.Delay, time.Duration(max(g.Delay[i], 1))*10*time.Millisecond)
		switch g.Disposal[i] {
		case gif.DisposalBackground:
			draw.Draw(canvas, m.Rect, image.Transparent, image.Point{}, draw.Src)
		case gif.DisposalPrevious:
			canvas = before
		}
	}
	return a
}
