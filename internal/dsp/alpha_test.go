package dsp

import (
	"bytes"
	"math/rand/v2"
	"testing"
)

// TestUnfilter compares rows with single samples, which are too short for SIMD.
func TestUnfilter(t *testing.T) {
	r := rand.New(rand.NewPCG(5, 6))
	for i := range 100000 {
		n := 1 + r.IntN(70)
		row, top := make([]byte, n), make([]byte, n+1)
		left := byte(r.IntN(256))
		// Small differences, and samples close to the limits or anywhere.
		size, base := 1<<r.IntN(9), r.IntN(256)
		for j := range top {
			top[j] = byte(min(max(base+r.IntN(size)-size/2, 0), 255))
		}
		for j := range row {
			if r.IntN(4) == 0 {
				row[j] = byte(r.IntN(size) - size/2)
			}
		}
		if i%2 == 0 {
			left = top[0]
		}
		for name, f := range map[string]func(row, top []byte, left byte){
			"horizontal": func(row, _ []byte, left byte) { UnfilterHorizontal(row, left) },
			"vertical":   func(row, top []byte, _ byte) { UnfilterVertical(row, top[1:]) },
			"gradient":   UnfilterGradient,
		} {
			got, want := bytes.Clone(row), bytes.Clone(row)
			f(got, top, left)
			l := left
			for j := range want {
				f(want[j:j+1], top[j:j+2], l)
				l = want[j]
			}
			if !bytes.Equal(got, want) {
				t.Fatalf("%s, %v below %v after %d: got %v, want %v", name, row, top, left, got, want)
			}
		}
	}
}
