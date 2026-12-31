package vp8l

import (
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/akazwz/webp/internal/dsp"
)

// testImages returns images that exercise different transforms.
func testImages(r *rand.Rand) map[string]func(x, y int) uint32 {
	noise := func() uint32 { return r.Uint32() }
	return map[string]func(x, y int) uint32{
		"solid":   func(x, y int) uint32 { return 0x80123456 },
		"noise":   func(x, y int) uint32 { return noise() },
		"two":     func(x, y int) uint32 { return black | noise()&1*0xffffff },
		"four":    func(x, y int) uint32 { return black | noise()&3*0x40 },
		"palette": func(x, y int) uint32 { return noise() & 0xc0c0c000 },
		"gradient": func(x, y int) uint32 {
			return black | uint32(x*3+int(noise()&3))&255<<16 | uint32(y*2)&255<<8 | uint32(x+y)&255
		},
		"pattern": func(x, y int) uint32 { return black | uint32(x%7*y%11)*0x070503 },
		"alpha":   func(x, y int) uint32 { return uint32(x*y)<<24 | noise()&0x070707 },
	}
}

func TestRoundTrip(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))
	sizes := [][2]int{{1, 1}, {2, 1}, {1, 5}, {3, 3}, {17, 9}, {64, 64}, {131, 77}, {5, 400}, {1000, 3}}
	for name, f := range testImages(r) {
		for _, s := range sizes {
			w, h := s[0], s[1]
			pix := make([]uint32, w*h)
			for i := range pix {
				pix[i] = f(i%w, i/w)
			}
			for effort := EffortFast; effort <= EffortBest; effort++ {
				data := Encode(pix, w, h, effort)
				got, c, err := decode(data)
				if err != nil {
					t.Fatalf("%s %dx%d effort %d: %v", name, w, h, effort, err)
				}
				if c.Width != w || c.Height != h || !slices.Equal(got, pix) {
					t.Fatalf("%s %dx%d effort %d: pixels differ", name, w, h, effort)
				}
			}
		}
	}
}

func TestDistanceCodes(t *testing.T) {
	for _, width := range []int{1, 2, 7, 8, 9, 16, 100} {
		for d := 1; d < 3000; d++ {
			if got := distanceFromCode(distanceToCode(d, width), width); got != d {
				t.Fatalf("width %d: distance %d became %d", width, d, got)
			}
		}
	}
}

func TestCodeLengths(t *testing.T) {
	// Fibonacci counts give the deepest trees.
	counts := make([]uint32, 40)
	a, b := uint32(1), uint32(1)
	for i := range counts {
		counts[i] = a
		a, b = b, a+b
	}
	for _, limit := range []int{7, 15} {
		space := 0
		for _, n := range codeLengths(counts, limit) {
			if n == 0 || int(n) > limit {
				t.Fatalf("limit %d: length %d", limit, n)
			}
			space += 1 << (limit - int(n))
		}
		if space != 1<<limit {
			t.Errorf("limit %d: incomplete code", limit)
		}
	}
}

// TestSymbolOutsideAlphabet checks that such symbols of a simple code are
// ignored if another one is left. Only distances have fewer than 256 symbols.
func TestSymbolOutsideAlphabet(t *testing.T) {
	for _, c := range []struct {
		symbols []uint32
		ok      bool
	}{
		{[]uint32{3}, true},
		{[]uint32{40}, false},
		{[]uint32{39, 40}, true},
		{[]uint32{255, 0}, true},
		{[]uint32{40, 255}, false},
	} {
		var w bitWriter
		w.put(0x2f, 8)
		w.put(0, 14+14+1+3) // one pixel
		w.put(0, 3)         // no transform, no cache, a single group
		for _, symbols := range [][]uint32{{1}, {2}, {3}, {255}, c.symbols} {
			w.put(1, 1)
			w.put(uint32(len(symbols)-1), 1)
			w.put(1, 1)
			for _, s := range symbols {
				w.put(s, 8)
			}
		}
		w.put(0, 32)
		pix, _, err := decode(w.finish())
		if (err == nil) != c.ok {
			t.Errorf("%v: %v", c.symbols, err)
		} else if c.ok && pix[0] != 0xff020103 {
			t.Errorf("%v: pixel %#x", c.symbols, pix[0])
		}
	}
}

func decode(data []byte) (pix []uint32, c Config, err error) {
	if c, err = DecodeConfig(data); err == nil {
		err = Decode(data, func(rows []uint32, addGreen bool) {
			pix = append(pix, rows...)
			if addGreen {
				dsp.AddGreen(pix[len(pix)-len(rows):])
			}
		}, nil)
	}
	return pix, c, err
}

// TestMergedCost compares the cost of merging two histograms with that of the
// merged one.
func TestMergedCost(t *testing.T) {
	r := rand.New(rand.NewPCG(5, 6))
	for range 2000 {
		var h [2]*histogram
		for i := range h {
			h[i] = newHistogram(0)
			for range r.IntN(400) {
				h[i].counts[r.IntN(len(h[i].counts))] += uint32(r.IntN(50))
			}
			for range r.IntN(5) { // make runs, also at the ends of parts
				k := []int{0, histBlue - 9, histBlue, histDist, histGreen - 9, len(h[i].counts) - 9}[r.IntN(6)]
				for range r.IntN(9) {
					h[i].counts[k]++
					k++
				}
			}
			h[i].updateCost()
		}
		got := h[0].mergedCost(h[1], maxCost)
		h[0].merge(h[1])
		h[0].updateCost()
		if d := got - h[0].cost; d > 0.5 || d < -0.5 {
			t.Fatalf("merged cost %f, want %f", got, h[0].cost)
		}
	}
}
