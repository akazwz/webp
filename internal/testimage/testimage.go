// Package testimage makes images for tests and compares them.
package testimage

import (
	"image"
	"image/color"
	"math"
	"math/rand/v2"
)

// Photo returns an image with gradients, edges and noise.
func Photo(w, h int) *image.NRGBA {
	r := rand.New(rand.NewPCG(1, 2))
	m := image.NewNRGBA(image.Rect(0, 0, w, h))
	for y := range h {
		for x := range w {
			fx, fy := float64(x), float64(y)
			v := 60*math.Sin(fx/17)*math.Cos(fy/23) + 20*math.Sin((fx+fy)/3)
			if (x/40+y/30)%3 == 0 {
				v += 50
			}
			n := float64(r.IntN(9))
			clip := func(v float64) uint8 { return uint8(min(max(v, 0), 255)) }
			m.SetNRGBA(x, y, color.NRGBA{clip(120 + v + n), clip(100 + v/2 + fx/4 + n), clip(140 - v + fy/4 + n), 255})
		}
	}
	return m
}

// WithAlpha returns m, fading out from the center.
func WithAlpha(m *image.NRGBA) *image.NRGBA {
	b := m.Bounds()
	c := image.NewNRGBA(b)
	copy(c.Pix, m.Pix)
	for y := range b.Dy() {
		for x := range b.Dx() {
			d := math.Hypot(float64(x-b.Dx()/2), float64(y-b.Dy()/2))
			c.Pix[c.PixOffset(x, y)+3] = uint8(min(max(255-4*(d-float64(b.Dx())/3), 0), 255))
		}
	}
	return c
}

// PSNR compares the colors of two images in decibels, where a is visible.
func PSNR(a, b image.Image) float64 {
	sum, n := 0.0, 0.0
	r := a.Bounds()
	d := b.Bounds().Min.Sub(r.Min)
	for y := r.Min.Y; y < r.Max.Y; y++ {
		for x := r.Min.X; x < r.Max.X; x++ {
			p := color.NRGBAModel.Convert(a.At(x, y)).(color.NRGBA)
			q := color.NRGBAModel.Convert(b.At(x+d.X, y+d.Y)).(color.NRGBA)
			if p.A == 0 {
				continue
			}
			for _, v := range [3]int{int(p.R) - int(q.R), int(p.G) - int(q.G), int(p.B) - int(q.B)} {
				sum += float64(v * v)
			}
			n += 3
		}
	}
	if sum == 0 {
		return 99
	}
	return 10 * math.Log10(255*255*n/sum)
}
