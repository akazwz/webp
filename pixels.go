package webp

import (
	"encoding/binary"
	"image"
	"image/color"
	"math"
	"sync"
	"sync/atomic"

	"github.com/akazwz/webp/internal/dsp"
	"github.com/akazwz/webp/internal/par"
	"github.com/akazwz/webp/internal/vp8"
)

// forEachBand calls f for bands of rows that cover an image, some of them at the
// same time. Bands start at even rows.
func forEachBand(w, h int, f func(from, to int)) {
	rows := (max(1<<15/w, 1) + 1) &^ 1
	bands := (h + rows - 1) / rows
	par.Do(par.Workers(bands), bands, func(i int) { f(i*rows, min((i+1)*rows, h)) })
}

// rowReader returns a function that stores row y of m as non-premultiplied
// RGBA. Rows and columns count from the top left corner. For the types of the
// image package, several goroutines can call the function.
func rowReader(m image.Image) func(y int, dst []byte) {
	b := m.Bounds()
	w := b.Dx()
	switch m := m.(type) {
	case *image.NRGBA:
		return func(y int, dst []byte) {
			copy(dst[:4*w], m.Pix[m.PixOffset(b.Min.X, b.Min.Y+y):])
		}
	case *image.RGBA:
		return func(y int, dst []byte) {
			dst = dst[:4*w]
			copy(dst, m.Pix[m.PixOffset(b.Min.X, b.Min.Y+y):])
			for i := 0; i+4 <= len(dst); i += 4 {
				p := dst[i : i+4 : i+4]
				if a := uint32(p[3]); a != 255 {
					c := color.NRGBAModel.Convert(color.RGBA{p[0], p[1], p[2], p[3]}).(color.NRGBA)
					p[0], p[1], p[2] = c.R, c.G, c.B
				}
			}
		}
	case *image.Gray:
		return func(y int, dst []byte) {
			dst = dst[:4*w]
			for x, v := range m.Pix[m.PixOffset(b.Min.X, b.Min.Y+y):][:w] {
				p := dst[4*x : 4*x+4 : 4*x+4]
				p[0], p[1], p[2], p[3] = v, v, v, 255
			}
		}
	case *image.Paletted:
		var palette [256]color.NRGBA
		for i, c := range m.Palette {
			palette[i&255] = color.NRGBAModel.Convert(c).(color.NRGBA)
		}
		return func(y int, dst []byte) {
			dst = dst[:4*w]
			for x, v := range m.Pix[m.PixOffset(b.Min.X, b.Min.Y+y):][:w] {
				p, c := dst[4*x:4*x+4:4*x+4], palette[v]
				p[0], p[1], p[2], p[3] = c.R, c.G, c.B, c.A
			}
		}
	case *image.YCbCr:
		return func(y int, dst []byte) {
			dst = dst[:4*w]
			for x := range w {
				yi, ci := m.YOffset(b.Min.X+x, b.Min.Y+y), m.COffset(b.Min.X+x, b.Min.Y+y)
				p := dst[4*x : 4*x+4 : 4*x+4]
				p[0], p[1], p[2] = color.YCbCrToRGB(m.Y[yi], m.Cb[ci], m.Cr[ci])
				p[3] = 255
			}
		}
	}
	return func(y int, dst []byte) {
		for x := range w {
			c := color.NRGBAModel.Convert(m.At(b.Min.X+x, b.Min.Y+y)).(color.NRGBA)
			p := dst[4*x : 4*x+4 : 4*x+4]
			p[0], p[1], p[2], p[3] = c.R, c.G, c.B, c.A
		}
	}
}

// Chroma is averaged in approximately linear light, which keeps thin colored
// details from darkening.
const chromaGamma = 0.80

var gammaTables = sync.OnceValue(func() *struct {
	linear [256]uint16  // 12-bit linear value of a sample
	sample [4096]uint16 // four times the sample of a linear value
} {
	t := new(struct {
		linear [256]uint16
		sample [4096]uint16
	})
	for i := range t.linear {
		t.linear[i] = uint16(math.Pow(float64(i)/255, chromaGamma)*4095 + 0.5)
	}
	for i := range t.sample {
		t.sample[i] = uint16(math.Pow(float64(i)/4095, 1/chromaGamma)*4*255 + 0.5)
	}
	return t
})

// chroma converts to limited range BT.601. It takes samples that are four times
// too large.
func chroma(r, g, b int) (u, v byte) {
	const round = 128<<18 + 1<<17
	return byte((-9719*r - 19081*g + 28800*b + round) >> 18),
		byte((28800*r - 24116*g - 4684*b + round) >> 18)
}

// newPicture converts m to 4:2:0. It also returns the alpha plane, or nil if m
// is opaque.
func newPicture(m image.Image) (*vp8.Picture, []byte) {
	w, h := m.Bounds().Dx(), m.Bounds().Dy()
	p := vp8.NewPicture(w, h)
	if m, ok := m.(*image.YCbCr); ok && fromYCbCr(p, m) {
		p.Extend()
		return p, nil
	}

	var alpha []byte
	if !isOpaque(m) {
		alpha = make([]byte, w*h)
	}
	var transparent atomic.Bool
	read := rowReader(m)
	tables := gammaTables()
	stride := p.Stride()
	even := (w + 1) &^ 1
	forEachBandOf(m, func(from, to int) {
		opaque := true
		rows := make([]byte, 8*even)
		for y := from; y < to; y += 2 {
			r0, r1 := rows[:4*even], rows[4*even:]
			read(y, r0)
			if y+1 < h {
				read(y+1, r1)
			} else {
				copy(r1, r0)
			}
			if w != even {
				copy(r0[4*w:], r0[4*w-4:4*w])
				copy(r1[4*w:], r1[4*w-4:4*w])
			}
			for i, row := range [2][]byte{r0, r1} {
				if y+i >= h {
					break
				}
				out := p.Y[(y+i)*stride:][:w]
				dsp.Luma(out, row)
				if alpha != nil {
					a := alpha[(y+i)*w:][:w]
					for x := range a {
						a[x] = row[4*x+3]
						opaque = opaque && a[x] == 255
					}
				}
			}
			u, v := p.U[y/2*stride/2:][:even/2], p.V[y/2*stride/2:][:even/2]
			for x := range u {
				a, b := r0[8*x:][:8], r1[8*x:][:8]
				var c [3]int
				weight := int(a[3]) + int(a[7]) + int(b[3]) + int(b[7])
				if weight == 4*255 || weight == 0 {
					for i := range c {
						sum := int(tables.linear[a[i]]) + int(tables.linear[a[4+i]]) +
							int(tables.linear[b[i]]) + int(tables.linear[b[4+i]])
						c[i] = int(tables.sample[(sum+2)>>2&4095])
					}
				} else {
					// Transparent pixels must not bleed into visible ones.
					for i := range c {
						sum := int(tables.linear[a[i]])*int(a[3]) + int(tables.linear[a[4+i]])*int(a[7]) +
							int(tables.linear[b[i]])*int(b[3]) + int(tables.linear[b[4+i]])*int(b[7])
						c[i] = int(tables.sample[(sum+weight/2)/weight&4095])
					}
				}
				u[x], v[x] = chroma(c[0], c[1], c[2])
			}
		}
		if !opaque {
			transparent.Store(true)
		}
	})
	if !transparent.Load() {
		alpha = nil
	} else {
		hideTransparent(p, alpha)
	}
	p.Extend()
	return p, alpha
}

// hideTransparent changes the colors of fully transparent pixels, which do not
// matter, to make them cheap. Areas without visible pixels become flat, with the
// colors of the area to their left. In others, luma takes on the average of the
// visible pixels. Chroma has only visible colors there already.
func hideTransparent(p *vp8.Picture, alpha []byte) {
	const size = 8 // of a luma area, half of that for chroma
	stride := p.Stride()
	fill := func(plane []byte, stride, w, h int, v byte) {
		for y := range h {
			row := plane[y*stride:][:w]
			for x := range row {
				row[x] = v
			}
		}
	}
	for y := 0; y < p.Height; y += size {
		h := min(size, p.Height-y)
		hidden := false
		var c [3]byte
		for x := 0; x < p.Width; x += size {
			w := min(size, p.Width-x)
			sum, visible := 0, 0
			for i := range h {
				luma := p.Y[(y+i)*stride+x:][:w]
				for k, a := range alpha[(y+i)*p.Width+x:][:w] {
					if a != 0 {
						sum += int(luma[k])
						visible++
					}
				}
			}
			if visible != 0 {
				hidden = false
				if visible < w*h {
					mean := byte((sum + visible/2) / visible)
					for i := range h {
						luma := p.Y[(y+i)*stride+x:][:w]
						for k, a := range alpha[(y+i)*p.Width+x:][:w] {
							if a == 0 {
								luma[k] = mean
							}
						}
					}
				}
				continue
			}
			py, pu, pv := p.Y[y*stride+x:], p.U[y/2*(stride/2)+x/2:], p.V[y/2*(stride/2)+x/2:]
			if !hidden {
				c, hidden = [3]byte{py[0], pu[0], pv[0]}, true
			}
			fill(py, stride, w, h, c[0])
			fill(pu, stride/2, (w+1)/2, (h+1)/2, c[1])
			fill(pv, stride/2, (w+1)/2, (h+1)/2, c[2])
		}
	}
}

// forEachBandOf is forEachBand for the rows of m. If its type is not known, there
// is a single band, as its methods may not support being called concurrently.
func forEachBandOf(m image.Image, f func(from, to int)) {
	switch m.(type) {
	case *image.NRGBA, *image.RGBA, *image.Gray, *image.Paletted, *image.YCbCr, *image.NYCbCrA,
		*image.NRGBA64, *image.RGBA64, *image.Gray16, *image.CMYK, *image.Uniform:
		forEachBand(m.Bounds().Dx(), m.Bounds().Dy(), f)
	default:
		f(0, m.Bounds().Dy())
	}
}

func isOpaque(m image.Image) bool {
	o, ok := m.(interface{ Opaque() bool })
	return ok && o.Opaque()
}

// packedPixels returns m as 0xAARRGGBB values.
func packedPixels(m image.Image) []uint32 {
	w, h := m.Bounds().Dx(), m.Bounds().Dy()
	pix := make([]uint32, w*h)
	read := rowReader(m)
	forEachBandOf(m, func(from, to int) {
		row := make([]byte, 4*w)
		for y := from; y < to; y++ {
			read(y, row)
			for x := range pix[y*w:][:w] {
				p := binary.BigEndian.Uint32(row[4*x:])
				pix[y*w+x] = p>>8 | p<<24
			}
		}
	})
	return pix
}

// WebP uses the limited range of BT.601 (luma 16 to 235, chroma 16 to 240),
// while the image package uses the full range, like JPEG. These tables convert
// from full to limited range. They undo dsp.ExpandLuma and dsp.ExpandChroma.
var limitedY, limitedC = func() (ly, lc [256]byte) {
	for i := range ly {
		ly[i] = byte(16 + (i*219+127)/255)
		lc[i] = byte((i*224 + 128*(255-224) + 127) / 255)
	}
	return
}()

// toNRGBA converts to RGB, interpolating the chroma samples. If alpha is nil,
// the result is opaque.
func toNRGBA(p *vp8.Picture, alpha []byte) *image.NRGBA {
	w, h := p.Width, p.Height
	m := image.NewNRGBA(image.Rect(0, 0, w, h))
	cw, ch := (w+1)/2, (h+1)/2
	stride := p.Stride()
	forEachBand(w, h, func(from, to int) {
		us, vs := make([]int32, cw), make([]int32, cw)
		for y := from; y < to; y++ {
			// The closest chroma samples weigh three times as much as the second
			// closest, in both directions.
			near := y / 2
			far := min(max(near-1+y&1*2, 0), ch-1)
			u0, u1 := p.U[near*stride/2:][:cw], p.U[far*stride/2:][:cw]
			v0, v1 := p.V[near*stride/2:][:cw], p.V[far*stride/2:][:cw]
			for x := range us {
				us[x], vs[x] = 3*int32(u0[x])+int32(u1[x]), 3*int32(v0[x])+int32(v1[x])
			}
			row, out := p.Y[y*stride:][:w], m.Pix[y*m.Stride:][:4*w]
			for x, l := range row {
				near := x / 2
				far := min(max(near-1+x&1*2, 0), cw-1)
				u, v := (3*us[near]+us[far]+8)>>4, (3*vs[near]+vs[far]+8)>>4
				// BT.601 limited range with 14 fractional bits, in two steps.
				l := int32(l) * 19077 >> 8
				q := out[4*x:][:4]
				q[0] = clampFixed(l + v*26149>>8 - 14234)
				q[1] = clampFixed(l - u*6419>>8 - v*13320>>8 + 8708)
				q[2] = clampFixed(l + u*33050>>8 - 17685)
				q[3] = 255
			}
			if alpha != nil {
				for x, a := range alpha[y*w:][:w] {
					out[4*x+3] = a
				}
			}
		}
	})
	return m
}

// clampFixed rounds a number with 6 fractional bits down to a byte.
func clampFixed(v int32) byte { return byte(min(max(v>>6, 0), 255)) }

// fromYCbCr copies the planes of a 4:2:0 image without a detour through RGB.
func fromYCbCr(p *vp8.Picture, m *image.YCbCr) bool {
	b := m.Bounds()
	if m.SubsampleRatio != image.YCbCrSubsampleRatio420 || (b.Min.X|b.Min.Y)&1 != 0 {
		return false
	}
	stride := p.Stride()
	for y := range p.Height {
		src := m.Y[m.YOffset(b.Min.X, b.Min.Y+y):][:p.Width]
		dst := p.Y[y*stride:][:len(src)]
		for x, v := range src {
			dst[x] = limitedY[v]
		}
	}
	cw := (p.Width + 1) / 2
	for y := range (p.Height + 1) / 2 {
		o := m.COffset(b.Min.X, b.Min.Y+2*y)
		cb, cr := m.Cb[o:][:cw], m.Cr[o:][:cw]
		u, v := p.U[y*stride/2:][:cw], p.V[y*stride/2:][:cw]
		for x := range cb {
			u[x], v[x] = limitedC[cb[x]], limitedC[cr[x]]
		}
	}
	return true
}
