package vp8

import (
	"bytes"
	"math/rand/v2"
	"runtime"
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
	var flat [numTokenIDs]uint8
	fillSlotProbs(&flat, &probs)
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
		got, err := Decode(data, NewPicture, nil)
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
			if _, err := Decode(data, NewPicture, nil); err != nil {
				t.Errorf("limit %d, effort %d: %v", limit, effort, err)
			}
			t.Logf("limit %d, effort %d: modes %d, partition %d", limit, effort, e.numModes, first)
		}
	}
}

// TestMultiPartitionDecode verifies 1-, 4- and 8-partition parallel decoding
// against single-core decoding, and ensures truncated or corrupted 8-partition
// bitstreams never deadlock or panic and match single-core results.
func TestMultiPartitionDecode(t *testing.T) {
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(0))
	for _, tc := range []struct {
		w, h      int
		wantParts int
	}{
		{320, 256, 1},
		{400, 320, 4},
		{800, 640, 8},
	} {
		p := testPicture(tc.w, tc.h)
		data, err := Encode(p, Options{Quality: 75, Effort: EffortFast})
		if err != nil {
			t.Fatalf("%dx%d encode: %v", tc.w, tc.h, err)
		}
		runtime.GOMAXPROCS(1)
		single, err := Decode(data, NewPicture, nil)
		if err != nil {
			t.Fatalf("%dx%d single decode: %v", tc.w, tc.h, err)
		}
		runtime.GOMAXPROCS(8)
		var gotY, gotU, gotV []byte
		parallel, err := Decode(data, NewPicture, func(y, u, v []byte) {
			gotY = append(gotY, y...)
			gotU = append(gotU, u...)
			gotV = append(gotV, v...)
		})
		if err != nil {
			t.Fatalf("%dx%d parallel decode: %v", tc.w, tc.h, err)
		}
		if !bytes.Equal(single.Y, parallel.Y) || !bytes.Equal(single.U, parallel.U) || !bytes.Equal(single.V, parallel.V) {
			t.Fatalf("%dx%d (%d parts): parallel decode differs from single-core", tc.w, tc.h, tc.wantParts)
		}
		if !bytes.Equal(gotY, parallel.Y) || !bytes.Equal(gotU, parallel.U) || !bytes.Equal(gotV, parallel.V) {
			t.Fatalf("%dx%d (%d parts): finish callback bands differ from picture", tc.w, tc.h, tc.wantParts)
		}
		if tc.wantParts != 8 {
			continue
		}
		// Truncation at key offsets across the 8-partition bitstream: parallel
		// decoding must match single-core error behavior and never deadlock.
		cuts := []int{0, 5, 10, 15, 32, len(data) - 1, len(data) - 3, len(data) - 8, len(data) - 16, len(data) - 64}
		for k := 1; k < 20; k++ {
			cuts = append(cuts, len(data)*k/20)
		}
		for _, cut := range cuts {
			if cut < 0 || cut >= len(data) {
				continue
			}
			runtime.GOMAXPROCS(1)
			p1, err1 := Decode(data[:cut], NewPicture, nil)
			runtime.GOMAXPROCS(8)
			p8, err8 := Decode(data[:cut], NewPicture, nil)
			if (err1 == nil) != (err8 == nil) {
				t.Fatalf("8-part truncated to %d/%d: single err=%v, parallel err=%v", cut, len(data), err1, err8)
			}
			if cut <= len(data)-8 && err8 == nil {
				t.Fatalf("8-part truncated to %d/%d bytes: expected error", cut, len(data))
			}
			if err1 == nil && (!bytes.Equal(p1.Y, p8.Y) || !bytes.Equal(p1.U, p8.U) || !bytes.Equal(p1.V, p8.V)) {
				t.Fatalf("8-part truncated to %d/%d: single and parallel decoded differently", cut, len(data))
			}
		}
		// Single-byte corruptions across partitions must match single-core.
		r := rand.New(rand.NewPCG(42, 99))
		for range 20 {
			mut := bytes.Clone(data)
			pos := 10 + r.IntN(len(mut)-10)
			mut[pos] ^= byte(1 + r.IntN(255))
			runtime.GOMAXPROCS(1)
			p1, err1 := Decode(mut, NewPicture, nil)
			runtime.GOMAXPROCS(8)
			p8, err8 := Decode(mut, NewPicture, nil)
			if (err1 == nil) != (err8 == nil) {
				t.Fatalf("corrupt at %d: single err=%v, parallel err=%v", pos, err1, err8)
			}
			if err1 == nil && (!bytes.Equal(p1.Y, p8.Y) || !bytes.Equal(p1.U, p8.U) || !bytes.Equal(p1.V, p8.V)) {
				t.Fatalf("corrupt at %d: single and parallel decoded differently", pos)
			}
		}
	}
}
