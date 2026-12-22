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
	at := func(m image.Image, x, y int) color.NRGBA {
		if m, ok := m.(*image.NRGBA); ok {
			return m.NRGBAAt(x, y)
		}
		return color.NRGBAModel.Convert(m.At(x, y)).(color.NRGBA)
	}
	for y := r.Min.Y; y < r.Max.Y; y++ {
		for x := r.Min.X; x < r.Max.X; x++ {
			p, q := at(a, x, y), at(b, x+d.X, y+d.Y)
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

// Animation returns n images of a square and a translucent disc that move over a
// photo, or over nothing if transparent is set.
func Animation(w, h, n int, transparent bool) []*image.NRGBA {
	images := make([]*image.NRGBA, n)
	photo := Photo(w, h)
	for i := range images {
		m := image.NewNRGBA(image.Rect(0, 0, w, h))
		if !transparent {
			copy(m.Pix, photo.Pix)
		}
		for y := range h {
			for x := range w {
				if x >= 3*i && x < 3*i+w/4 && y >= h/4 && y < h/2 {
					m.SetNRGBA(x, y, color.NRGBA{200, uint8(4 * (x - 3*i)), 40, 255})
				}
				if dx, dy := x-w*3/4+2*i, y-h*2/3; transparent && dx*dx+dy*dy < h*h/25 {
					m.SetNRGBA(x, y, color.NRGBA{40, 90, 220, 140})
				}
			}
		}
		images[i] = m
	}
	return images
}
