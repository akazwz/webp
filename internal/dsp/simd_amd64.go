//go:build go1.28

package dsp

import "simd/archsimd"

var useSIMD = archsimd.X86.AVX2()

// transpose4x4 transposes the two 4x4 matrices held side by side in the rows.
func transpose4x4(r0, r1, r2, r3 archsimd.Int16x8) (c0, c1, c2, c3 archsimd.Int16x8) {
	a := r0.InterleaveLo(r1).ToBits().ReshapeToUint32s()
	b := r2.InterleaveLo(r3).ToBits().ReshapeToUint32s()
	c := r0.InterleaveHi(r1).ToBits().ReshapeToUint32s()
	d := r2.InterleaveHi(r3).ToBits().ReshapeToUint32s()
	a01 := a.InterleaveLo(b).ReshapeToUint64s()
	a23 := a.InterleaveHi(b).ReshapeToUint64s()
	b01 := c.InterleaveLo(d).ReshapeToUint64s()
	b23 := c.InterleaveHi(d).ReshapeToUint64s()
	c0 = a01.InterleaveLo(b01).ReshapeToUint16s().BitsToInt16()
	c1 = a01.InterleaveHi(b01).ReshapeToUint16s().BitsToInt16()
	c2 = a23.InterleaveLo(b23).ReshapeToUint16s().BitsToInt16()
	c3 = a23.InterleaveHi(b23).ReshapeToUint16s().BitsToInt16()
	return
}

// mulAdd2 returns a*ka + b*kb in 32 bits, low and high halves.
func mulAdd2(a, ka, b, kb archsimd.Int16x8) (lo, hi archsimd.Int32x4) {
	k := ka.InterleaveLo(kb)
	return a.InterleaveLo(b).DotProductPairs(k), a.InterleaveHi(b).DotProductPairs(k)
}

// narrow packs values that fit in 16 bits.
func narrow(lo, hi archsimd.Int32x4) archsimd.Int16x8 { return lo.ConcatSaturateToInt16(hi) }

// high16 returns the high halves of the 32-bit elements.
func high16(lo, hi archsimd.Uint32x4) archsimd.Uint16x8 {
	return lo.ShiftAllRight(16).BitsToInt32().ConcatSaturateToUint16(hi.ShiftAllRight(16).BitsToInt32())
}

func lookup(v, idx archsimd.Uint8x16) archsimd.Uint8x16 { return v.LookupModOrZero(idx.BitsToInt8()) }

// Factors for DotProductPairs on sign-extended elements.
var rotation = struct{ cos, sin [16]int16 }{
	cos: [16]int16{20091, 0, 20091, 0, 20091, 0, 20091, 0, 20091, 0, 20091, 0, 20091, 0, 20091, 0},
	sin: [16]int16{-30068, 0, -30068, 0, -30068, 0, -30068, 0, -30068, 0, -30068, 0, -30068, 0, -30068, 0},
}

// rotate returns a*sin - b*cos and a*cos + b*sin, where cos is 1 + 20091/65536
// and sin is 35468/65536. Each product is rounded down.
func rotate(a, b archsimd.Int16x8) (c, d archsimd.Int16x8) {
	cos, sin := archsimd.LoadInt16x16Array(&rotation.cos), archsimd.LoadInt16x16Array(&rotation.sin)
	x := a.Enlarge().ExtendToInt32().ToBits().ReshapeToUint16s().BitsToInt16()
	y := b.Enlarge().ExtendToInt32().ToBits().ReshapeToUint16s().BitsToInt16()
	v := x.DotProductPairs(sin).ShiftAllRight(16).Sub(y.DotProductPairs(cos).ShiftAllRight(16))
	w := x.DotProductPairs(cos).ShiftAllRight(16).Add(y.DotProductPairs(sin).ShiftAllRight(16))
	p := v.ConcatSaturateToInt16Grouped(w)
	lo, hi := p.Lo(), p.Hi()
	return lo64(lo, hi).Add(a.Sub(b)), hi64(lo, hi).Add(a.Add(b))
}

// mulAddHigh returns the high halves of a*k + {b0, b1}, computed in 32 bits.
func mulAddHigh(a, k archsimd.Uint16x8, b0, b1 archsimd.Uint32x4) archsimd.Uint16x8 {
	p := a.Enlarge().ExtendToUint32().Mul(k.Enlarge().ExtendToUint32()).Add(b0.Enlarge().SetHi(b1))
	return high16(p.Lo(), p.Hi())
}

func sse16SIMD(a, b []byte, rows int) int {
	if rows <= 0 || rows > 16 {
		panic("dsp: bad row count")
	}
	n := (rows-1)*Stride + 16
	a, b = a[:n], b[:n]
	var zero archsimd.Uint8x32
	var sum archsimd.Int32x8
	for len(a) >= 16 && len(b) >= 16 {
		p := zero.SetLo(archsimd.LoadUint8x16Array((*[16]byte)(a))).ExtendToUint16()
		q := zero.SetLo(archsimd.LoadUint8x16Array((*[16]byte)(b))).ExtendToUint16()
		d := p.Sub(q).BitsToInt16()
		sum = sum.Add(d.DotProductPairs(d))
		if len(a) < Stride || len(b) < Stride {
			break
		}
		a, b = a[Stride:], b[Stride:]
	}
	return int(sum.ReduceSum())
}

// shiftRight3 makes up for the lack of a shift of bytes.
func shiftRight3(v archsimd.Int8x16) archsimd.Int8x16 {
	u := v.ToBits().Xor(archsimd.BroadcastUint8x16(0x80)).ReshapeToUint16s().ShiftAllRight(3).ReshapeToUint8s()
	return u.And(archsimd.BroadcastUint8x16(0x1f)).BitsToInt8().Sub(archsimd.BroadcastInt8x16(16))
}

// nonZeroMask returns a bit for each element. It narrows them first, as masks of
// 16-bit elements convert to bits only with AVX-512.
func nonZeroMask(lo, hi archsimd.Int16x8) uint16 {
	var zero archsimd.Uint8x16
	l, h := lo.SaturateToInt8().ToBits(), hi.SaturateToInt8().ToBits()
	return ^joinHalves(l, h).Equal(zero).ToBits()
}
