package webp_test

import (
	"image"
	"image/draw"
	"image/gif"
	_ "image/png"
	"log"
	"os"
	"time"

	"github.com/akazwz/webp"
)

func ExampleEncode() {
	in, err := os.Open("in.png")
	if err != nil {
		log.Fatal(err)
	}
	defer in.Close()
	m, _, err := image.Decode(in)
	if err != nil {
		log.Fatal(err)
	}
	out, err := os.Create("out.webp")
	if err != nil {
		log.Fatal(err)
	}
	if err := webp.Encode(out, m, &webp.Options{Quality: 80}); err != nil {
		log.Fatal(err)
	}
	if err := out.Close(); err != nil {
		log.Fatal(err)
	}
}

// This converts a GIF. Its images can be partial, while an Animation needs
// complete ones.
func ExampleEncodeAll() {
	in, err := os.Open("in.gif")
	if err != nil {
		log.Fatal(err)
	}
	defer in.Close()
	g, err := gif.DecodeAll(in)
	if err != nil {
		log.Fatal(err)
	}

	a := &webp.Animation{}
	if g.LoopCount != 0 {
		a.LoopCount = g.LoopCount + 1 // GIF counts repetitions
	}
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
		a.Delay = append(a.Delay, time.Duration(g.Delay[i])*10*time.Millisecond)
		switch g.Disposal[i] {
		case gif.DisposalBackground:
			draw.Draw(canvas, m.Rect, image.Transparent, image.Point{}, draw.Src)
		case gif.DisposalPrevious:
			canvas = before
		}
	}

	out, err := os.Create("out.webp")
	if err != nil {
		log.Fatal(err)
	}
	if err := webp.EncodeAll(out, a, nil); err != nil {
		log.Fatal(err)
	}
	if err := out.Close(); err != nil {
		log.Fatal(err)
	}
}
