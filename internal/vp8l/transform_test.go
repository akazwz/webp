package vp8l

import (
	"math/rand/v2"
	"testing"

	"github.com/akazwz/webp/internal/dsp"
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

// TestUndoTransforms compares rows with single pixels likewise.
func TestUndoTransforms(t *testing.T) {
	r := rand.New(rand.NewPCG(3, 4))
	const n = 19
	for range 5000 {
		var top [n + 2]uint32
		var row [n + 1]uint32
		for i := range top {
			top[i] = r.Uint32()
		}
		for i := range row {
			row[i] = r.Uint32()
		}
		for mode := range 14 {
			got, want := row, row
			undoPredictorRun(got[:], top[:], mode)
			for i := range n {
				undoPredictorRun(want[i:i+2], top[i:i+3], mode)
			}
			if got != want {
				t.Fatalf("mode %d: got %08x, want %08x", mode, got, want)
			}
		}
		m := []uint32{r.Uint32()}
		got, want := row, row
		dsp.AddGreen(got[:])
		subtractGreen(got[:])
		if got != row {
			t.Fatalf("green: got %08x, want %08x", got, row)
		}
		(&transform{bits: 5, width: len(got), data: m}).undoCrossColor(got[:], 0)
		for i := range want {
			(&transform{bits: 5, width: 1, data: m}).undoCrossColor(want[i:i+1], 0)
		}
		if got != want {
			t.Fatalf("multipliers %08x: got %08x, want %08x", m, got, want)
		}
	}
}
