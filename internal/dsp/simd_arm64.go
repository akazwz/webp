//go:build go1.28

package dsp

import "simd/archsimd"

const useSIMD = true // NEON is part of the arm64 baseline.

// transpose4x4 transposes the two 4x4 matrices held side by side in the rows.
func transpose4x4(r0, r1, r2, r3 archsimd.Int16x8) (c0, c1, c2, c3 archsimd.Int16x8) {
	a := r0.InterleaveEven(r1).ToBits().ReshapeToUint32s()
	b := r0.InterleaveOdd(r1).ToBits().ReshapeToUint32s()
	c := r2.InterleaveEven(r3).ToBits().ReshapeToUint32s()
	d := r2.InterleaveOdd(r3).ToBits().ReshapeToUint32s()
	c0 = a.InterleaveEven(c).ReshapeToUint16s().BitsToInt16()
	c1 = b.InterleaveEven(d).ReshapeToUint16s().BitsToInt16()
	c2 = a.InterleaveOdd(c).ReshapeToUint16s().BitsToInt16()
	c3 = b.InterleaveOdd(d).ReshapeToUint16s().BitsToInt16()
	return
}

// Taking the high half of both operands compiles to a single SMULL2 or UMULL2.

// mulAdd2 returns a*ka + b*kb in 32 bits, low and high halves.
func mulAdd2(a, ka, b, kb archsimd.Int16x8) (lo, hi archsimd.Int32x4) {
	lo = a.MulWiden(ka).Add(b.MulWiden(kb))
	hi = a.HiToLo().MulWiden(ka.HiToLo()).Add(b.HiToLo().MulWiden(kb.HiToLo()))
	return
}

var rotation = struct{ cos, sin [8]int16 }{
	cos: [8]int16{20091, 20091, 20091, 20091, 20091, 20091, 20091, 20091},
	sin: [8]int16{-30068, -30068, -30068, -30068, -30068, -30068, -30068, -30068},
}

// rotate returns a*sin - b*cos and a*cos + b*sin, where cos is 1 + 20091/65536
// and sin is 35468/65536. Each product is rounded down.
func rotate(a, b archsimd.Int16x8) (c, d archsimd.Int16x8) {
	cos, sin := archsimd.LoadInt16x8Array(&rotation.cos), archsimd.LoadInt16x8Array(&rotation.sin)
	c = mulHigh(a, sin).Add(a).Sub(mulHigh(b, cos).Add(b))
	d = mulHigh(a, cos).Add(a).Add(mulHigh(b, sin).Add(b))
	return
}

// mulHigh returns the high halves of the signed products.
func mulHigh(a, k archsimd.Int16x8) archsimd.Int16x8 {
	return high16(a.MulWiden(k).ToBits(), a.HiToLo().MulWiden(k.HiToLo()).ToBits()).BitsToInt16()
}

// mulAddHigh returns the high halves of a*k + {b0, b1}, computed in 32 bits.
func mulAddHigh(a, k archsimd.Uint16x8, b0, b1 archsimd.Uint32x4) archsimd.Uint16x8 {
	return high16(a.MulWiden(k).Add(b0), a.HiToLo().MulWiden(k.HiToLo()).Add(b1))
}

// narrow packs values that fit in 16 bits.
func narrow(lo, hi archsimd.Int32x4) archsimd.Int16x8 {
	return lo.ToBits().ReshapeToUint16s().ConcatEven(hi.ToBits().ReshapeToUint16s()).BitsToInt16()
}

// high16 returns the high halves of the 32-bit elements.
func high16(lo, hi archsimd.Uint32x4) archsimd.Uint16x8 {
	return lo.ReshapeToUint16s().ConcatOdd(hi.ReshapeToUint16s())
}

func lookup(v, idx archsimd.Uint8x16) archsimd.Uint8x16 { return v.LookupOrZero(idx) }

// sse16SIMD handles at most 16 rows. NEON's widening accumulate has no
// archsimd equivalent, so the squares are summed in 16-bit lanes: low wraps,
// and high counts multiples of 256 closely enough to undo the wrapping.
func sse16SIMD(a, b []byte, rows int) int {
	if rows <= 0 || rows > 16 {
		panic("dsp: bad row count")
	}
	n := (rows-1)*Stride + 16
	a, b = a[:n], b[:n]
	var low, high archsimd.Uint16x8
	for len(a) >= 16 && len(b) >= 16 {
		p := archsimd.LoadUint8x16Array((*[16]byte)(a))
		q := archsimd.LoadUint8x16Array((*[16]byte)(b))
		d := p.Max(q).Sub(p.Min(q))
		s, t := d.MulWiden(d), d.HiToLo().MulWiden(d.HiToLo())
		low = low.Add(s.Add(t))
		// s.Average(t) is (s+t+1)>>1 without overflow, so each row adds
		// (s+t+1)>>8: the remainder below stays within [-16, 16*255].
		high = high.Add(s.Average(t).ShiftAllRight(7))
		if len(a) < Stride || len(b) < Stride {
			break
		}
		a, b = a[Stride:], b[Stride:]
	}
	// Both horizontal sums fit: at most 8*16*508 = 65024 and 8*16*255 = 32640.
	rest := low.Sub(high.ShiftAllLeft(8)).BitsToInt16()
	return 256*int(high.ReduceSum()) + int(rest.ReduceSum())
}

func shiftRight3(v archsimd.Int8x16) archsimd.Int8x16 { return v.ShiftAllRight(3) }

var maskWeights = [2][8]uint16{
	{1 << 0, 1 << 1, 1 << 2, 1 << 3, 1 << 4, 1 << 5, 1 << 6, 1 << 7},
	{1 << 8, 1 << 9, 1 << 10, 1 << 11, 1 << 12, 1 << 13, 1 << 14, 1 << 15},
}

// nonZeroMask returns a bit for each element.
func nonZeroMask(lo, hi archsimd.Int16x8) uint16 {
	var zero archsimd.Int16x8
	w0, w1 := archsimd.LoadUint16x8Array(&maskWeights[0]), archsimd.LoadUint16x8Array(&maskWeights[1])
	a := w0.AndNot(lo.Equal(zero).ToInt16x8().ToBits())
	b := w1.AndNot(hi.Equal(zero).ToInt16x8().ToBits())
	return a.Or(b).ReduceSum()
}
