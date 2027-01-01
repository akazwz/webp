package vp8l

import (
	"math/rand/v2"
	"testing"
)

func TestMatchLength(t *testing.T) {
	r := rand.New(rand.NewPCG(5, 6))
	a, b := make([]uint32, 80), make([]uint32, 80)
	for i := range a {
		a[i] = r.Uint32()
	}
	for n := range len(a) + 1 {
		for want := range n + 1 {
			copy(b, a)
			if want < n {
				b[want] ^= 1 << r.IntN(32)
			}
			if got := matchLength(a[:n], b); got != want {
				t.Fatalf("got %d of %d, want %d", got, n, want)
			}
		}
	}
}
