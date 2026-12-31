package vp8

import (
	"bytes"
	"math/rand/v2"
	"testing"

	"github.com/akazwz/webp/internal/dsp"
)

// TestBoolArithmetic checks the arithmetic of the bool decoder against its
// definition in RFC 6386, for all widths and probabilities.
func TestBoolArithmetic(t *testing.T) {
	for w := uint64(127); w <= 255; w++ {
		for prob := range 256 {
			want := w * uint64(prob) >> 8
			if got := split(fromWidth(w), uint8(prob)); got != want {
				t.Fatalf("split(%d, %d) = %d, want %d", w, prob, got, want)
			}
		}
	}
	for s := uint64(1); s <= 255; s++ {
		shift, v := 0, s
		for ; v < 128; v <<= 1 {
			shift++
		}
		if got := renormShift(s); got != shift {
			t.Fatalf("renormShift(%d) = %d, want %d", s, got, shift)
		}
		if got := renorm(s, shift); width(got) != v-1 || got != fromWidth(v-1) {
			t.Fatalf("renorm(%d) = %#x, want width %d", s, got, v-1)
		}
	}
}

// A plainReader is the decoder of RFC 6386, section 7.3, for one bit at a time.
type plainReader struct {
	data         []byte
	used         int // bits
	value, width uint32
}

func newPlainReader(data []byte) *plainReader {
	r := &plainReader{data: data, width: 255}
	for range 8 {
		r.shift()
	}
	return r
}

func (r *plainReader) shift() {
	r.value <<= 1
	if i := r.used >> 3; i < len(r.data) {
		r.value |= uint32(r.data[i]>>(7-r.used&7)) & 1
	}
	r.used++
}

func (r *plainReader) get(prob uint8) bool {
	split := 1 + (r.width-1)*uint32(prob)>>8
	bit := r.value >= split
	if bit {
		r.value -= split
		r.width -= split
	} else {
		r.width = split
	}
	for ; r.width < 128; r.width <<= 1 {
		r.shift()
	}
	return bit
}

// TestBoolReader compares the decoder with the plain one, also beyond the end of
// the data.
func TestBoolReader(t *testing.T) {
	rnd := rand.New(rand.NewPCG(3, 4))
	for range 20000 {
		data := make([]byte, 1+rnd.IntN(40))
		for i := range data {
			data[i] = byte(rnd.Uint32() >> (rnd.IntN(4) * 8))
		}
		data[0] = min(data[0], 254)
		got, want := newBoolReader(data), newPlainReader(data)
		for i := range 600 {
			prob := uint8(rnd.IntN(256))
			if rnd.IntN(4) == 0 {
				prob = uint8(rnd.IntN(2) * 255)
			}
			before := want.used
			if g, w := got.get(prob), want.get(prob); g != w {
				t.Fatalf("symbol %d of %x: got %v", i, data, g)
			}
			// The symbol was decided by the bits read before it.
			if g, w := got.overrun(), before > 8*len(data); g != w {
				t.Fatalf("symbol %d of %x: overrun %v, want %v", i, data, g, w)
			}
		}
	}
}

// TestReadBlock compares the reader of coefficients, which has its own copy of
// the arithmetic, with one that follows section 13 of the RFC.
func TestReadBlock(t *testing.T) {
	rnd := rand.New(rand.NewPCG(5, 6))
	for n := range 60000 {
		data := make([]byte, 2+rnd.IntN(90))
		for i := range data {
			data[i] = byte(rnd.Uint32())
		}
		data[0] = min(data[0], 254)
		var probs [17][4][16]uint8
		high := rnd.IntN(3)
		for i := range probs {
			for ctx := range 3 {
				for k := range 11 {
					probs[i][ctx][k] = uint8(1 + rnd.IntN(255))
					if high > 0 {
						probs[i][ctx][k] = uint8(1 + rnd.IntN(80)) // many large values
					}
				}
			}
		}
		first, ctx := rnd.IntN(2), uint8(rnd.IntN(3))
		q0, q1 := int32(1+rnd.IntN(264)), int32(1+rnd.IntN(264))

		r, plain := newBoolReader(data), newPlainReader(data)
		var got, want block
		for more := true; more; {
			before := plain.used
			wantBit := plain.get(probs[first][ctx][0])
			if r.get(probs[first][ctx][0]) != wantBit {
				t.Fatalf("%d: first symbol differs", n)
			}
			if !wantBit {
				break
			}
			wantEnd, wantWide, last := plainBlock(plain, &probs, first, int(ctx), q0, q1, &want)
			var end int
			var wide bool
			end, wide, r.pos, r.value, r.n, r.rng, r.last = readBlockBody(&probs, r.data, r.pos, r.value, r.n, r.rng, first, ctx, q0, q1, &got)
			if end != wantEnd || wide != wantWide || got != want {
				t.Fatalf("%d: got %d %v %v, want %d %v %v", n, end, wide, got, wantEnd, wantWide, want)
			}
			if g, w := r.overrun(), last > 8*len(data); g != w {
				t.Fatalf("%d: overrun %v, want %v", n, g, w)
			}
			more = plain.used < 8*len(data)+200 && before < plain.used
			got, want = block{}, block{}
		}
	}
}

// plainBlock also returns how many bits were in use for the last symbol.
func plainBlock(r *plainReader, probs *[17][4][16]uint8, n, ctx int, q0, q1 int32, out *block) (int, bool, int) {
	last, wide := 0, false
	get := func(prob uint8) int32 {
		last = r.used
		if r.get(prob) {
			return 1
		}
		return 0
	}
	p := &probs[n][ctx]
	for {
		for get(p[1]) == 0 {
			if n++; n == 16 {
				return n, wide, last
			}
			p = &probs[n][0]
		}
		v := int32(1)
		if get(p[2]) == 1 {
			switch {
			case get(p[3]) == 0:
				if v = 2; get(p[4]) == 1 {
					v = 3 + get(p[5])
				}
			case get(p[6]) == 0:
				if get(p[7]) == 0 {
					v = 5 + get(159)
				} else {
					v = 7 + 2*get(165)
					v += get(145)
				}
			default:
				b1 := get(p[8])
				b0 := get(p[9+b1])
				cat := 2*b1 + b0
				v = 0
				for _, prob := range [][]uint8{extraBits3, extraBits4, extraBits5, extraBits6}[cat] {
					v = 2*v + get(prob)
				}
				v += 3 + 8<<cat
			}
		}
		next := min(int(v), 2)
		if get(128) == 1 {
			v = -v
		}
		q := q1
		if n == 0 {
			q = q0
		}
		c := int16(v * q)
		wide = wide || c > 2200 || c < -2200
		out[zigzag[n]] = c
		if n++; n == 16 {
			return n, wide, last
		}
		p = &probs[n][next]
		if get(p[0]) == 0 {
			return n, wide, last
		}
	}
}

// TestLuma4 checks that the kernel for macroblocks with 4x4 modes does the same
// as handling one block after the other.
func TestLuma4(t *testing.T) {
	if !dsp.HasLuma4() {
		t.Skip("no SIMD")
	}
	const mbW, dstStride = 3, 50
	r := rand.New(rand.NewPCG(1, 2))
	noise := func(p []byte) {
		kind := r.IntN(3)
		for i := range p {
			switch kind {
			case 0:
				p[i] = byte(r.IntN(256))
			case 1:
				p[i] = byte(r.IntN(2) * 255)
			default:
				p[i] = byte(120 + r.IntN(16))
			}
		}
	}
	for n := range 100000 {
		d := &reconstructor{decoder: &decoder{mbW: mbW}, topIn: newTopRow(mbW)}
		noise(d.topIn.y)
		var left [16]byte
		noise(left[:])
		x := r.IntN(mbW)
		var topY, leftY []byte
		if r.IntN(8) > 0 {
			topY = d.topIn.y[16*x:][:16]
		}
		if r.IntN(8) > 0 {
			leftY = left[:]
		}
		corner := byte(r.IntN(256))

		var mb decodedMB
		for i := range mb.modes {
			mb.modes[i] = uint8(r.IntN(numModesI4))
		}
		var res residual
		limit := []int{3, 60, 700, 2200}[r.IntN(4)]
		density := r.IntN(5)
		for i := range 16 {
			if r.IntN(4) >= density {
				continue
			}
			c, bit := &res.coeffs[i>>2][i&3], uint8(1)<<(i&3)
			res.nzRows[i>>2] |= bit // may be set although all are zero
			c[0] = int16(r.IntN(2*limit+1) - limit)
			if r.IntN(2) > 0 {
				res.acRows[i>>2] |= bit
				for range 1 + r.IntN(20) {
					c[r.IntN(16)] = int16((r.IntN(3) - 1) * (limit - r.IntN(limit)))
				}
			}
		}
		same := res

		d.predictBlocks(&mb, &res, x, topY, leftY, corner)
		want, got := make([]byte, 16*dstStride), make([]byte, 16*dstStride)
		var right [16]byte
		storeLuma(want, dstStride, &d.work, &right)
		d.reconstructLuma4(got, dstStride, &mb, &same, x, topY, leftY, corner)
		if !bytes.Equal(got, want) {
			t.Fatalf("%d: samples differ, modes %v", n, mb.modes)
		}
		if d.luma4.Right != right || d.luma4.Bottom != [16]byte(want[15*dstStride:]) {
			t.Fatalf("%d: borders differ, modes %v", n, mb.modes)
		}
		if same.coeffs != (residual{}).coeffs || res.coeffs != same.coeffs {
			t.Fatalf("%d: coefficients are left", n)
		}
	}
}
