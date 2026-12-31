package vp8l

import (
	"bytes"
	"encoding/binary"
	"math/rand/v2"
	"runtime"
	"testing"

	"github.com/akazwz/webp/internal/dsp"
)

// decodeBytes returns the pixels as bytes, and their green bytes.
func decodeBytes(data []byte, width, height int, indexed bool) (rgba, green []byte, usedIndexed bool, err error) {
	rgba, green = make([]byte, 4*width*height), make([]byte, width*height)
	n := 0
	var emitIndexed func(rows Indexed)
	if indexed {
		emitIndexed = func(rows Indexed) {
			usedIndexed = true
			rows.StoreRGBA(rgba[4*n:])
			rows.StoreGreen(green[n:])
			n += rows.Pixels()
		}
	}
	err = DecodeRaw(data, width, height, func(rows []uint32, addGreen bool) {
		if addGreen {
			dsp.AddGreen(rows)
		}
		for _, p := range rows {
			binary.BigEndian.PutUint32(rgba[4*n:], p<<8|p>>24)
			green[n] = byte(p >> 8)
			n++
		}
	}, emitIndexed)
	return rgba, green, usedIndexed, err
}

func compareIndexed(t *testing.T, data []byte, width, height int) (usedIndexed bool, err error) {
	t.Helper()
	want, wantGreen, _, wantErr := decodeBytes(data, width, height, false)
	got, gotGreen, usedIndexed, err := decodeBytes(data, width, height, true)
	if (err == nil) != (wantErr == nil) {
		t.Fatalf("%dx%d: %v with bytes, %v with pixels", width, height, err, wantErr)
	}
	if err == nil && (!bytes.Equal(got, want) || !bytes.Equal(gotGreen, wantGreen)) {
		t.Fatalf("%dx%d: bytes and pixels differ", width, height)
	}
	return usedIndexed, err
}

// flatImage returns an image with some colors, or of green only. The lower half has
// other colors than the upper one, so that large images use several groups of codes.
func flatImage(r *rand.Rand, width, height, colors int) []uint32 {
	palette := make([]uint32, colors)
	for i := range palette {
		palette[i] = r.Uint32()
		if colors > 200 {
			palette[i] = black | uint32(r.IntN(256))<<8
		}
	}
	pix := make([]uint32, width*height)
	for i := range pix {
		switch {
		case i > 0 && r.IntN(3) > 0:
			pix[i] = pix[i-1]
		case i > width && r.IntN(3) > 0:
			pix[i] = pix[i-width]
		default:
			k := r.IntN(1 + r.IntN(colors))
			if 2*i > len(pix) {
				k = colors - 1 - k
			}
			pix[i] = palette[k]
		}
	}
	return pix
}

// TestIndexed compares the decoder for bytes with the one for pixels, also on
// damaged data.
func TestIndexed(t *testing.T) {
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(0))
	r := rand.New(rand.NewPCG(7, 8))
	used, damaged := 0, 0
	for i := range 400 {
		runtime.GOMAXPROCS(1 + 3*(i&1))
		width, height := 1+r.IntN(90), 1+r.IntN(90)
		if i%20 < 2 {
			width, height = 200+r.IntN(9), 200
		}
		colors := []int{1, 2, 3, 4, 5, 16, 17, 60, 200, 256}[r.IntN(10)]
		data := EncodeRaw(flatImage(r, width, height, colors), width, height, Effort(r.IntN(3)))
		if u, err := compareIndexed(t, data, width, height); err != nil {
			t.Fatal(err)
		} else if u {
			used++
		}
		for range 20 {
			bad := bytes.Clone(data)
			for range 1 + r.IntN(3) {
				bad[r.IntN(len(bad))] ^= 1 << r.IntN(8)
			}
			if u, err := compareIndexed(t, bad, width, height); u && err == nil {
				damaged++
			}
		}
	}
	if used < 200 || damaged < 200 {
		t.Errorf("only %d images and %d damaged ones were decoded as bytes", used, damaged)
	}
}

// TestIndexedEmptySlot decodes pixels from slots of the color cache that nothing
// was stored in, and then copies those.
func TestIndexedEmptySlot(t *testing.T) {
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(0))
	r := rand.New(rand.NewPCG(9, 10))
	for i := range 300 {
		runtime.GOMAXPROCS(1 + 3*(i&1))
		width, height := 1+r.IntN(40), 1+r.IntN(40)
		if i%10 == 0 {
			width, height = 256, 150
		}
		const cacheBits = 4
		w := new(bitWriter)
		w.put(0, 1) // no transform
		w.put(1, 1)
		w.put(cacheBits, 4)
		w.put(0, 1) // one group
		n := numLiterals + numLengthCodes + 1<<cacheBits
		// All 5 codes: green has lengths for 16 symbols of 4 bits, the others one
		// symbol, and distances one that stands for the pixel to the left.
		green := []int{3, 7, 77, 200, 255, numLiterals, numLiterals + 1, numLiterals + 3}
		for k := range 8 {
			green = append(green, n-1-k*2)
		}
		putFlatCode(w, n, green)
		for _, s := range []uint32{0, 0, 255, 1} {
			w.put(1, 1)
			w.put(0, 1)
			w.put(1, 1)
			w.put(s, 8)
		}
		for range width * height {
			w.put(uint32(r.IntN(16)), 4)
		}
		data := append(w.finish(), make([]byte, 8)...)
		compareIndexed(t, data, width, height)
	}
}

// putFlatCode writes a prefix code of 16 symbols, given in any order.
func putFlatCode(w *bitWriter, n int, symbols []int) {
	w.put(0, 1)
	// The code for lengths has 0 and 4, with one bit each.
	w.put(uint32(len(codeLengthOrder)-4), 4)
	for _, s := range codeLengthOrder {
		if s == 0 || s == 4 {
			w.put(1, 3)
		} else {
			w.put(0, 3)
		}
	}
	w.put(0, 1)
	used := make([]bool, n)
	for _, s := range symbols {
		used[s] = true
	}
	for _, u := range used {
		w.putBool(u)
	}
}

func FuzzIndexed(f *testing.F) {
	r := rand.New(rand.NewPCG(11, 12))
	for _, colors := range []int{2, 4, 16, 60, 200, 256} {
		f.Add(EncodeRaw(flatImage(r, 40, 30, colors), 40, 30, EffortDefault), uint8(39), uint8(29))
	}
	f.Fuzz(func(t *testing.T, data []byte, w, h uint8) {
		compareIndexed(t, data, int(w)+1, int(h)+1)
	})
}

// TestIndexCache compares slots with those of a cache that all pixels are stored in.
// Runs of equal and of repeated values are what replaying copied pixels skips.
func TestIndexCache(t *testing.T) {
	r := rand.New(rand.NewPCG(13, 14))
	for range 3000 {
		bits := 1 + r.IntN(4)
		literal := r.Uint32() &^ 0xff00
		var values []byte
		var used [256]bool
		for range 2 + r.IntN(20) {
			v := byte(r.IntN(256) * r.IntN(3))
			values = append(values, v)
			used[v] = true
		}
		var c indexCache
		c.init(bits, literal, &used)
		want := make([]int, 1<<bits)
		for i := range want {
			want[i] = -1
		}
		var pix []byte
		for range 30 {
			from := len(pix)
			copied := r.IntN(3) > 0
			if n, period := r.IntN(600), 1+r.IntN(20); r.IntN(2) == 0 {
				for range n / 8 {
					pix = append(pix, values[r.IntN(len(values))])
				}
			} else {
				for k := range n {
					if k < period {
						pix = append(pix, values[r.IntN(len(values))])
					} else {
						pix = append(pix, pix[len(pix)-period])
					}
				}
			}
			for _, v := range pix[from:] {
				want[cacheIndex(literal|uint32(v)<<8, bits)] = int(v)
				if e := c.entries[v]; !copied || e&cacheShared == 0 {
					c.slots[e>>16] = uint16(e)
				}
			}
			if copied && c.copied < 0 && len(pix) > from {
				c.copied = from
			}
			slot := uint32(r.IntN(1 << bits))
			if c.slots[slot]&cacheShared == 0 {
				continue
			}
			got := int(uint8(c.latest(pix, slot)))
			if want[slot] >= 0 && got != want[slot] {
				t.Fatalf("slot %d of %d is %d after %d pixels, want %d", slot, 1<<bits, got, len(pix), want[slot])
			}
		}
	}
}
