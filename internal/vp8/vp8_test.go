package vp8

import (
	"math/rand/v2"
	"testing"
)

func testPicture(w, h int) *Picture {
	r := rand.New(rand.NewPCG(3, 4))
	p := NewPicture(w, h)
	fill := func(plane []byte, stride int) {
		for i := range plane {
			x, y := i%stride, i/stride
			v := 100 + x%64 + y%48
			if (x/24+y/40)%2 == 0 {
				v += r.IntN(60)
			}
			plane[i] = byte(v)
		}
	}
	fill(p.Y, p.Stride())
	fill(p.U, p.Stride()/2)
	fill(p.V, p.Stride()/2)
	p.Extend()
	return p
}

func TestBoolCoder(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))
	for range 200 {
		type symbol struct {
			bit  bool
			prob uint8
		}
		// Extreme probabilities make long runs of carries.
		symbols := make([]symbol, r.IntN(3000))
		for i := range symbols {
			p := uint8(r.IntN(256))
			if r.IntN(2) == 0 {
				p = []uint8{0, 1, 128, 254, 255}[r.IntN(5)]
			}
			symbols[i] = symbol{r.IntN(256) >= int(p), p}
		}
		w := newBoolWriter(0)
		for _, s := range symbols {
			w.put(s.bit, s.prob)
		}
		rd := newBoolReader(w.finish())
		for i, s := range symbols {
			if rd.get(s.prob) != s.bit {
				t.Fatalf("symbol %d of %d differs", i, len(symbols))
			}
		}
		if rd.overrun() {
			t.Fatal("overrun")
		}
	}
}

func TestTokenProbabilities(t *testing.T) {
	probs := coeffProbs(defaultCoeffProbs)
	flat := slotProbs(&probs)
	for typ := range probs {
		for b := range probs[typ] {
			for c := range probs[typ][b] {
				for i, p := range probs[typ][b][c] {
					if got := flat[typ*probsPerType+b*probsPerBand+c*probsPerContext+i]; got != p {
						t.Fatalf("slot %d %d %d %d: %d, want %d", typ, b, c, i, got, p)
					}
				}
			}
		}
	}
}

// TestReconstruction checks that the encoder predicts from what the decoder
// sees: without the loop filter, both must agree on every sample.
func TestReconstruction(t *testing.T) {
	p := testPicture(170, 131)
	for effort := EffortFast; effort <= EffortBest; effort++ {
		e := newEncoder(p, Options{Quality: 60, Effort: effort})
		e.analyze()
		e.setQuality()
		e.encodeFrame()
		e.filterLevel = 0 // disables the filter
		data, ok := e.assemble()
		if !ok {
			t.Fatal("first partition too large")
		}
		got, err := Decode(data, nil)
		if err != nil {
			t.Fatal(err)
		}
		o := len(got.Y) - got.Stride()
		for x := range got.Stride() {
			if got.Y[o+x] != e.topY[x] {
				t.Fatalf("effort %d: luma differs at column %d", effort, x)
			}
		}
		o = len(got.U) - got.Stride()/2
		for x := range got.Stride() / 2 {
			if got.U[o+x] != e.topU[x] || got.V[o+x] != e.topV[x] {
				t.Fatalf("effort %d: chroma differs at column %d", effort, x)
			}
		}
	}
}

func TestPartitionLimit(t *testing.T) {
	p := testPicture(320, 320)
	for _, limit := range []int{6000, 2000, 1200, 1000} {
		for effort := EffortFast; effort <= EffortBest; effort++ {
			e := newEncoder(p, Options{Quality: 90, Effort: effort})
			e.maxPartition = limit
			data, err := e.encode()
			if err != nil {
				t.Fatalf("limit %d, effort %d: %v", limit, effort, err)
			}
			first := int(data[0])>>5 | int(data[1])<<3 | int(data[2])<<11
			if first > e.maxPartition {
				t.Errorf("limit %d, effort %d: partition has %d bytes", limit, effort, first)
			}
			if _, err := Decode(data, nil); err != nil {
				t.Errorf("limit %d, effort %d: %v", limit, effort, err)
			}
			t.Logf("limit %d, effort %d: modes %d, partition %d", limit, effort, e.numModes, first)
		}
	}
}
