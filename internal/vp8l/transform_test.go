package vp8l

import (
	"bytes"
	"math/rand/v2"
	"slices"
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
	const maxN = 30
	for i := range 10000 {
		n := 1 + i%maxN
		var top [maxN + 2]uint32
		var row [maxN + 1]uint32
		similar := r.IntN(2) == 0
		for i := range top {
			top[i] = r.Uint32()
			if similar {
				top[i] = top[i]&0x03030303 + 0xfc7e00fd
			}
		}
		for i := range row {
			row[i] = r.Uint32()
			if similar {
				row[i] = row[i]&0x03030303 + 0xfe000200
			}
		}
		// Graphics have runs of equal pixels, and nothing to add to those.
		if i%4 < 2 {
			for i := 1; i < len(top); i++ {
				if r.IntN(8) > 0 {
					top[i] = top[i-1]
				}
			}
			for i := range row {
				if r.IntN(8) > 0 {
					row[i] = 0
				}
			}
		}
		for mode := range 14 {
			got, want := row, row
			undoPredictorRun(got[:n+1], top[:n+2], mode)
			for i := range n {
				undoPredictorRun(want[i:i+2], top[i:i+3], mode)
			}
			if got != want {
				t.Fatalf("mode %d: got %08x, want %08x", mode, got, want)
			}
		}
		m := []uint32{r.Uint32()}
		got, want := row, row
		dsp.AddGreen(got[:n])
		subtractGreen(got[:n])
		if got != row {
			t.Fatalf("green: got %08x, want %08x", got, row)
		}
		(&transform{bits: 5, width: n, data: m}).undoCrossColor(got[:n], 0)
		for i := range want[:n] {
			(&transform{bits: 5, width: 1, data: m}).undoCrossColor(want[i:i+1], 0)
		}
		if got != want {
			t.Fatalf("multipliers %08x: got %08x, want %08x", m, got, want)
		}
	}
}

// TestUndoTiles compares whole images with single pixels. Tiles often have the same
// mode or multipliers as the ones next to them, and nothing to add.
func TestUndoTiles(t *testing.T) {
	r := rand.New(rand.NewPCG(5, 6))
	for i := range 3000 {
		width, height, bits := 1+r.IntN(120), 1+r.IntN(12), 2+r.IntN(4)
		perRow := tiles(width, bits)
		tileData := func(value func() uint32) []uint32 {
			data := make([]uint32, perRow*tiles(height, bits))
			for i := range data {
				if data[i] = value(); i > 0 && r.IntN(2) == 0 {
					data[i] = data[i-1]
				}
			}
			return data
		}
		pix := make([]uint32, width*height)
		for i := range pix {
			if r.IntN(1+i%60) == 0 {
				pix[i] = r.Uint32() & 0x030303ff
			}
		}

		modes := tileData(func() uint32 { return uint32(r.IntN(16)) << 8 })
		if i%2 == 0 {
			modes = tileData(func() uint32 { return uint32(1+r.IntN(13)) << 8 })
		}
		got, want := slices.Clone(pix), slices.Clone(pix)
		above := make([]uint32, width+1)
		predictor := &transform{bits: bits, width: width, data: modes}
		first := r.IntN(height + 1) // as rows come in bands
		predictor.undoPredictor(got[:first*width], 0, above)
		if first > 0 {
			copy(above, got[(first-1)*width:])
		}
		predictor.undoPredictor(got[first*width:], first, above)
		for i, p := range want {
			x, y := i%width, i/width
			mode := int(modes[y>>bits*perRow+x>>bits] >> 8 & 15)
			switch {
			case i == 0:
				want[i] = addPixels(p, black)
			case y == 0:
				want[i] = addPixels(p, want[i-1])
			case x == 0:
				want[i] = addPixels(p, want[i-width])
			default:
				undoPredictorRun(want[i-1:i+1], slices.Clone(want[i-width-1:i-width+2]), mode)
			}
		}
		if !slices.Equal(got, want) {
			t.Fatalf("%dx%d, %d bits: predictor differs", width, height, bits)
		}

		multipliers := tileData(r.Uint32)
		got, want = slices.Clone(pix), slices.Clone(pix)
		(&transform{bits: bits, width: width, data: multipliers}).undoCrossColor(got, 0)
		for i := range want {
			m := multipliers[i/width>>bits*perRow+i%width>>bits]
			(&transform{bits: 9, width: 1, data: []uint32{m}}).undoCrossColor(want[i:i+1], 0)
		}
		if !slices.Equal(got, want) {
			t.Fatalf("%dx%d, %d bits: cross color differs", width, height, bits)
		}

		const cacheBits = 5
		var table, slow [1 << maxCacheBits]uint32
		dsp.StoreHashed(&table, pix, cacheMul, 32-cacheBits)
		for _, p := range pix {
			slow[cacheIndex(p, cacheBits)] = p
		}
		if table != slow {
			t.Fatalf("%d pixels: cache differs", len(pix))
		}

		a, b := make([]byte, 4*len(pix)), make([]byte, 4*len(pix))
		dsp.AddGreenStoreRGBA(a, pix)
		dsp.AddGreen(pix)
		dsp.StoreRGBA(b, pix)
		if !bytes.Equal(a, b) {
			t.Fatalf("%d pixels: colors differ", len(pix))
		}
	}
}
