package vp8l

import (
	"math/rand/v2"
	"testing"

	"github.com/akazwz/webp/internal/dsp"
)

func TestPredictPair(t *testing.T) {
	single := func(left, top, topLeft, topRight uint32, mode int) uint32 {
		switch mode {
		case 1:
			return left
		case 2:
			return top
		case 3:
			return topRight
		case 4:
			return topLeft
		case 5:
			return average(average(left, topRight), top)
		case 6:
			return average(left, topLeft)
		case 7:
			return average(left, top)
		case 8:
			return average(topLeft, top)
		case 9:
			return average(top, topRight)
		case 10:
			return average(average(left, topLeft), average(top, topRight))
		case 11:
			return selectPixel(left, top, topLeft)
		case 12:
			return clampedGradient(left, top, topLeft)
		case 13:
			return clampedHalf(left, top, topLeft)
		}
		return black
	}
	r := rand.New(rand.NewPCG(3, 4))
	for n := range 500000 {
		var v [5]uint64
		for i := range v {
			v[i] = r.Uint64()
			if n%2 == 0 { // extreme and similar values
				v[i] = v[i]&0x0101010101010101*255 ^ r.Uint64()&0x0303030303030303
			}
		}
		left, top, topLeft, topRight, p := v[0], v[1], v[2], v[3], v[4]
		for mode := range 14 {
			want := uint64(single(uint32(left), uint32(top), uint32(topLeft), uint32(topRight), mode)) |
				uint64(single(uint32(left>>32), uint32(top>>32), uint32(topLeft>>32), uint32(topRight>>32), mode))<<32
			if got := predictPair(left, top, topLeft, topRight, mode); got != want {
				t.Fatalf("mode %d of %016x: got %016x, want %016x", mode, v, got, want)
			}
		}
		if got, want := subPairs(p, left), uint64(subPixels(uint32(p), uint32(left)))|uint64(subPixels(uint32(p>>32), uint32(left>>32)))<<32; got != want {
			t.Fatalf("%016x - %016x = %016x, want %016x", p, left, got, want)
		}
		var want uint64
		for s := 0; s < 64; s += 8 {
			b := byte(p >> s)
			want += uint64(min(b, -b))
		}
		if got := pairEnergy(p) * dsp.Every16 >> 48; got != want {
			t.Fatalf("energy of %016x is %d, want %d", p, got, want)
		}
	}
}
