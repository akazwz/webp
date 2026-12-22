package vp8l

import (
	"math/rand/v2"
	"testing"
)

// TestPredictRow compares rows, which use SIMD, with single pixels, which are
// too short for it.
func TestPredictRow(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))
	const n = 19
	for range 5000 {
		var top, row [n + 2]uint32
		similar := r.IntN(2) == 0
		for i := range row {
			top[i], row[i] = r.Uint32(), r.Uint32()
			if similar {
				top[i], row[i] = top[i]&0x03030303+0xfc7e00fd, row[i]&0x03030303+0xfc7e00fd
			}
		}
		for mode := range 14 {
			var got [n]uint32
			predictRow(got[:], row[:], top[:], 1, n+1, mode)
			for i := range got {
				var want [1]uint32
				predictRow(want[:], row[:], top[:], i+1, i+2, mode)
				if got[i] != want[0] {
					t.Fatalf("mode %d, pixel %d: got %08x, want %08x", mode, i, got[i], want[0])
				}
			}
		}
	}
}
