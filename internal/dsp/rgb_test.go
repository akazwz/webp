package dsp

import (
	"bytes"
	"math/rand/v2"
	"testing"
)

// reference converts one pixel after the other, straight from the definition.
func reference(dst, y, u0, u1, v0, v1, alpha []byte) {
	cw := (len(y) + 1) / 2
	for x, l := range y {
		n := x / 2
		f := min(max(n-1+x&1*2, 0), cw-1)
		mix := func(a, b []byte) int32 {
			return (9*int32(a[n]) + 3*int32(b[n]) + 3*int32(a[f]) + int32(b[f]) + 8) >> 4
		}
		u, v, l := mix(u0, u1), mix(v0, v1), int32(l)*19077>>8
		dst[4*x] = clampFixed(l + v*26149>>8 - 14234)
		dst[4*x+1] = clampFixed(l - u*6419>>8 - v*13320>>8 + 8708)
		dst[4*x+2] = clampFixed(l + u*33050>>8 - 17685)
		dst[4*x+3] = 255
		if alpha != nil {
			dst[4*x+3] = alpha[x]
		}
	}
}

func TestYUVToNRGBA(t *testing.T) {
	r := rand.New(rand.NewPCG(5, 6))
	for n := range 60_000 {
		w := 1 + r.IntN(100)
		cw := (w + 1) / 2
		var p [6][]byte
		for i := range p {
			p[i] = make([]byte, w)
			fill(r, p[i])
		}
		y, alpha := p[0], p[1]
		if n%2 == 0 {
			alpha = nil
		}
		want, got := make([]byte, 4*w), make([]byte, 4*w)
		reference(want, y, p[2][:cw], p[3][:cw], p[4][:cw], p[5][:cw], alpha)
		u, v := make([]uint16, cw+2), make([]uint16, cw+2)
		BlendChroma(u, p[2][:cw], p[3][:cw])
		BlendChroma(v, p[4][:cw], p[5][:cw])
		YUVToNRGBA(got, y, u, v, alpha)
		if !bytes.Equal(got, want) {
			t.Fatalf("width %d: got %v, want %v", w, got, want)
		}
	}
	// All colors.
	y, c, d := make([]byte, 256), make([]byte, 128), make([]byte, 128)
	for i := range y {
		y[i] = byte(i)
	}
	want, got := make([]byte, 1024), make([]byte, 1024)
	u, v := make([]uint16, 130), make([]uint16, 130)
	for i := range 1 << 16 {
		for j := range c {
			c[j], d[j] = byte(i), byte(i>>8)
		}
		reference(want, y, c, c, d, d, nil)
		BlendChroma(u, c, c)
		BlendChroma(v, d, d)
		YUVToNRGBA(got, y, u, v, nil)
		if !bytes.Equal(got, want) {
			t.Fatalf("u %d, v %d differ", byte(i), i>>8)
		}
	}
}

func TestGreen(t *testing.T) {
	r := rand.New(rand.NewPCG(3, 4))
	for n := range 100 {
		pix := make([]uint32, n)
		for i := range pix {
			pix[i] = r.Uint32()
		}
		got := make([]byte, n+1) // the last byte must stay zero
		Green(got, pix)
		for i, p := range pix {
			if got[i] != byte(p>>8) {
				t.Fatalf("%d pixels: %d differs", n, i)
			}
		}
		if got[n] != 0 {
			t.Fatalf("%d pixels: writes too much", n)
		}
	}
}
