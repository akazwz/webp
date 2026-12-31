//go:build go1.28 && (arm64 || amd64)

package dsp

import (
	"encoding/binary"
	"simd/archsimd"
)

// Residuals are what to add to the rows of four 4x4 blocks and what to subtract.
type residuals struct{ add, sub [64]uint8 }

// luma4Modes selects what each mode consists of. Its indices are for vectors
// like those of a simdSmoother, but shifted by one: the first element is the one
// that repeats the sample at the bottom left.
var luma4Modes = func() (t [16]struct{ two, three, tm, dc [16]uint8 }) {
	for mode := range t {
		m := &t[mode]
		for i := range 16 {
			m.two[i], m.three[i] = 255, 255
			switch {
			case mode == modeDC || mode >= numModes:
				m.dc[i] = 255
			case mode == modeTM:
				m.tm[i] = 255
			default:
				switch v := smootherIndex[mode][i]; {
				case v < 12:
					m.two[i] = v + 1
				case v < 23:
					m.three[i] = v - 12 + 1
				case v == 23:
					m.three[i] = 0
				case v == 24:
					m.three[i] = 12
				case v == 25:
					m.two[i] = 0
				}
			}
		}
	}
	return
}()

// luma4Index gathers samples. Border vectors hold the left samples of a block
// from bottom to top, the corner, and eight samples above.
var luma4Index = struct {
	extend, column      [16]uint8
	left, corner, right [4][16]uint8
}{
	extend: [16]uint8{0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 12, 12},
	column: [16]uint8{12: 15, 13: 11, 14: 7, 15: 3},
	left: [4][16]uint8{
		{12: 3, 13: 2, 14: 1, 15: 0},
		{12: 7, 13: 6, 14: 5, 15: 4},
		{12: 11, 13: 10, 14: 9, 15: 8},
		{12: 15, 13: 14, 14: 13, 15: 12},
	},
	corner: [4][16]uint8{{}, {15: 3}, {15: 7}, {15: 11}},
	right: [4][16]uint8{
		{3, 7, 11, 15, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255},
		{255, 255, 255, 255, 3, 7, 11, 15, 255, 255, 255, 255, 255, 255, 255, 255},
		{255, 255, 255, 255, 255, 255, 255, 255, 3, 7, 11, 15, 255, 255, 255, 255},
		{255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 3, 7, 11, 15},
	},
}

func reconstructLuma4SIMD(dst []byte, stride int, m *Luma4) {
	var res [4]residuals
	for y := range m.NonZero {
		if m.NonZero[y] == 0 {
			continue
		}
		if m.AC[y] == 0 {
			residualDC4(&m.Coeffs[y], &res[y])
		} else {
			residual4(&m.Coeffs[y], &res[y])
		}
	}

	// Each block needs the samples of the one before, so what counts is how long
	// it takes from one to the next: there are no branches, and samples stay in
	// registers.
	k := &luma4Index
	tm := &trueMotion
	column := archsimd.LoadUint8x16Array(&k.column)
	extend := archsimd.LoadUint8x16Array(&k.extend)
	leftEdge := archsimd.LoadUint8x16Array(&m.Left)
	above := archsimd.LoadUint8x16Array(&m.Top)
	corner := archsimd.BroadcastUint8x16(m.Corner)
	topRight := archsimd.BroadcastUint32x4(binary.LittleEndian.Uint32(m.TopRight[:])).ReshapeToUint8s()
	four := archsimd.BroadcastUint16x8(4)
	var right, zero u8x16
	for y := range 4 {
		// The corner, then the samples above.
		row := corner.ConcatWindow(above, 15)
		rest := above.ConcatWindow(topRight, 15)
		left := lookup(leftEdge, archsimd.LoadUint8x16Array(&k.left[y]))
		delta := &res[y]
		var v0, v1, v2, v3 u8x16
		for x := range 4 {
			b := left.ConcatWindow(row, 12)
			row, rest = row.ConcatWindow(rest, 4), rest.ConcatWindow(rest, 4)

			// Averages of two and three samples, as in newSimdSmoother.
			p := lookup(b, extend)
			q, r := p.ConcatWindow(p, 1), p.ConcatWindow(p, 2)
			down := p.Average(r).Sub(p.Xor(r).And(archsimd.LoadUint8x16Array(&smootherConsts.one)))
			two, three := p.Average(q), q.Average(down)

			// Bytes suffice for TM, as either the rise or the fall is zero.
			t := lookup(b, archsimd.LoadUint8x16Array(&tm.top))
			l := lookup(b, archsimd.LoadUint8x16Array(&tm.left))
			c := lookup(b, archsimd.LoadUint8x16Array(&tm.corner))
			motion := t.AddSaturated(l.SubSaturated(c)).SubSaturated(c.SubSaturated(l))

			dc := lookup(sumSides(b).Add(four).ShiftAllRight(3).ReshapeToUint8s(), zero)

			sel := &luma4Modes[m.Modes[4*y+x]&15]
			v := lookup(two, archsimd.LoadUint8x16Array(&sel.two)).
				Or(lookup(three, archsimd.LoadUint8x16Array(&sel.three))).
				Or(motion.And(archsimd.LoadUint8x16Array(&sel.tm))).
				Or(dc.And(archsimd.LoadUint8x16Array(&sel.dc)))
			v = v.AddSaturated(archsimd.LoadUint8x16Array((*[16]uint8)(delta.add[16*x:]))).
				SubSaturated(archsimd.LoadUint8x16Array((*[16]uint8)(delta.sub[16*x:])))
			left = lookup(v, column)
			v0, v1, v2, v3 = v1, v2, v3, v
		}
		right = right.Or(lookup(v3, archsimd.LoadUint8x16Array(&k.right[y])))
		w0, w1, w2, w3 := v0.ReshapeToUint32s(), v1.ReshapeToUint32s(), v2.ReshapeToUint32s(), v3.ReshapeToUint32s()
		a, b := w0.InterleaveLo(w1).ReshapeToUint64s(), w2.InterleaveLo(w3).ReshapeToUint64s()
		c, d := w0.InterleaveHi(w1).ReshapeToUint64s(), w2.InterleaveHi(w3).ReshapeToUint64s()
		above = c.InterleaveHi(d).ReshapeToUint8s()
		o := 4 * y * stride
		storeAt(dst, o, a.InterleaveLo(b).ReshapeToUint8s())
		storeAt(dst, o+stride, a.InterleaveHi(b).ReshapeToUint8s())
		storeAt(dst, o+2*stride, c.InterleaveLo(d).ReshapeToUint8s())
		storeAt(dst, o+3*stride, above)
		if y < 3 {
			corner = lookup(leftEdge, archsimd.LoadUint8x16Array(&k.corner[y+1]))
		}
	}
	above.StoreArray(&m.Bottom)
	right.StoreArray(&m.Right)
}

// residualDC4 is residual4 for blocks with nothing but a first coefficient.
func residualDC4(in *[4]Block, out *residuals) {
	for i := range in {
		v := (int(in[i][0]) + 4) >> 3
		in[i][0] = 0
		archsimd.BroadcastUint8x16(uint8(min(max(v, 0), 255))).StoreArray((*[16]uint8)(out.add[16*i:]))
		archsimd.BroadcastUint8x16(uint8(min(max(-v, 0), 255))).StoreArray((*[16]uint8)(out.sub[16*i:]))
	}
}
