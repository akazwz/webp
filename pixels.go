package webp

import (
	"encoding/binary"
	"image"
	"image/color"
	"math"
	"sync"

	"webp/internal/vp8"
)

// rowReader returns a function that stores row y of m as non-premultiplied
// RGBA. Rows and columns count from the top left corner.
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

// BT.601 limited range conversion with 16 fractional bits; chroma takes
// samples that are four times too large.
func luma(r, g, b int) byte {
	return byte((16839*r + 33059*g + 6420*b + 16<<16 + 1<<15) >> 16)
}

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
	opaque := true
	read := rowReader(m)
	tables := gammaTables()
	stride := p.Stride()
	even := (w + 1) &^ 1
	rows := make([]byte, 8*even)
	for y := 0; y < h; y += 2 {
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
			for x := range out {
				q := row[4*x:][:4]
				out[x] = luma(int(q[0]), int(q[1]), int(q[2]))
			}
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
	p.Extend()
	if opaque {
		alpha = nil
	}
	return p, alpha
}

func isOpaque(m image.Image) bool {
	o, ok := m.(interface{ Opaque() bool })
	return ok && o.Opaque()
}

// packedPixels returns m as 0xAARRGGBB values.
func packedPixels(m image.Image) []uint32 {
	w, h := m.Bounds().Dx(), m.Bounds().Dy()
	pix := make([]uint32, w*h)
	row := make([]byte, 4*w)
	read := rowReader(m)
	for y := range h {
		read(y, row)
		for x := range pix[y*w:][:w] {
			p := binary.BigEndian.Uint32(row[4*x:])
			pix[y*w+x] = p>>8 | p<<24
		}
	}
	return pix
}

// WebP uses the limited range of BT.601 (luma 16 to 235, chroma 16 to 240),
// while the image package uses the full range, like JPEG. These tables convert
// samples between the two. Going from limited to full range and back changes
// nothing.
var limitedY, limitedC, fullY, fullC = func() (ly, lc, fy, fc [256]byte) {
	for i := range ly {
		ly[i] = byte(16 + (i*219+127)/255)
		lc[i] = byte((i*224 + 128*(255-224) + 127) / 255)
		fy[i] = byte(min((max(i-16, 0)*255+109)/219, 255))
		fc[i] = byte(min(max((i*255-128*(255-224)+112)/224, 0), 255))
	}
	return
}()

func toYCbCr(p *vp8.Picture) *image.YCbCr {
	w, h := p.Width, p.Height
	m := &image.YCbCr{
		Y: p.Y, Cb: p.U, Cr: p.V,
		YStride: p.Stride(), CStride: p.Stride() / 2,
		SubsampleRatio: image.YCbCrSubsampleRatio420,
		Rect:           image.Rect(0, 0, w, h),
	}
	for i, v := range m.Y {
		m.Y[i] = fullY[v]
	}
	for i, v := range m.Cb {
		m.Cb[i] = fullC[v]
	}
	for i, v := range m.Cr {
		m.Cr[i] = fullC[v]
	}
	return m
}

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
