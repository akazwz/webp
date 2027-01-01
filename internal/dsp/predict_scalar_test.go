package dsp

import (
	"math/rand/v2"
	"testing"
)

// TestPredict4Scalar compares with smootherIndex and plain averages.
func TestPredict4Scalar(t *testing.T) {
	r := rand.New(rand.NewPCG(9, 10))
	for range 20000 {
		var b [16]byte
		for i := range b {
			b[i] = byte(r.Uint32())
			if r.IntN(4) == 0 {
				b[i] = -(b[i] & 1)
			}
		}
		var s, want smoother
		s.init(&b)
		for i := range 11 {
			x, y, z := uint(b[i]), uint(b[i+1]), uint(b[i+2])
			want[i], want[12+i] = uint8((x+y+1)>>1), uint8((x+2*y+z+2)>>2)
		}
		want[11] = uint8((uint(b[11]) + uint(b[12]) + 1) >> 1)
		want[23] = uint8((uint(b[1]) + 3*uint(b[0]) + 2) >> 2)
		want[24] = uint8((uint(b[11]) + 3*uint(b[12]) + 2) >> 2)
		want[25] = b[0]
		if s != want {
			t.Fatalf("%v: got %v, want %v", b, s, want)
		}
		for mode := modeV; mode < numModes; mode++ {
			var dst [4 * Stride]byte
			predict4Scalar(dst[:], &b, &s, mode)
			for i, k := range smootherIndex[mode] {
				if got := dst[i/4*Stride+i%4]; got != s[k] {
					t.Fatalf("mode %d, pixel %d: got %d, want %d", mode, i, got, s[k])
				}
			}
		}
	}
}
