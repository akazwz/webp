package dsp

import (
	"math/rand/v2"
	"testing"
)

func TestZeroRun(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))
	for range 20000 {
		pix := make([]uint32, r.IntN(80))
		mask := uint32(0xff) << (8 * r.IntN(4))
		for i := range pix {
			pix[i] = r.Uint32() &^ mask
		}
		want := len(pix)
		if len(pix) > 0 && r.IntN(4) > 0 {
			want = r.IntN(len(pix))
			pix[want] |= mask & -mask << r.IntN(8)
		}
		got := ZeroRun(pix, mask)
		if got > want {
			t.Fatalf("ZeroRun is %d, but pixel %d of %d has bits", got, want, len(pix))
		}
		if useSIMD && want == len(pix) && got < want-15 {
			t.Fatalf("ZeroRun is %d of %d", got, want)
		}
	}
}

func TestLastHashed(t *testing.T) {
	const mul = 0x1e35a7bd
	r := rand.New(rand.NewPCG(3, 4))
	for range 20000 {
		pix := make([]uint32, r.IntN(100))
		colors := 1 + r.IntN(40)
		for i := range pix {
			pix[i] = uint32(r.IntN(colors)) * 0x01020305
		}
		bits := 1 + r.IntN(11)
		slot := uint32(r.IntN(1 << bits))
		want := -1
		for i, p := range pix {
			if p*mul>>(32-bits) == slot {
				want = i
			}
		}
		if got := LastHashed(pix, mul, uint(32-bits), slot); got != want {
			t.Fatalf("LastHashed is %d of %d with %d bits, want %d", got, len(pix), bits, want)
		}
	}
}

func TestAddScaledTiles(t *testing.T) {
	r := rand.New(rand.NewPCG(5, 6))
	for range 20000 {
		bits := 2 + r.IntN(8)
		pix := make([]uint32, r.IntN(300))
		multipliers := make([]uint32, len(pix)>>bits+1)
		for i := range pix {
			pix[i] = r.Uint32()
		}
		for i := range multipliers {
			multipliers[i] = r.Uint32()
			if r.IntN(4) == 0 {
				multipliers[i] = 0
			}
		}
		want := make([]uint32, len(pix))
		for i, p := range pix {
			m := multipliers[i>>bits]
			scaled := func(k, v uint32) uint32 { return uint32(int32(int8(k)) * int32(int8(v)) >> 5) }
			red := p>>16 + scaled(m, p>>8)
			blue := p + scaled(m>>8, p>>8) + scaled(m>>16, red)
			want[i] = p&0xff00ff00 | red&0xff<<16 | blue&0xff
		}
		in := append([]uint32(nil), pix...)
		n := AddScaledTiles(pix, multipliers, bits)
		if useSIMD && bits >= 3 && n < len(pix)-15 {
			t.Fatalf("%d of %d pixels are done", n, len(pix))
		}
		for i := range pix {
			w := in[i]
			if i < n {
				w = want[i]
			}
			if pix[i] != w {
				t.Fatalf("pixel %d of %d, with %d done, is %#x, want %#x", i, len(pix), n, pix[i], w)
			}
		}
	}
}
