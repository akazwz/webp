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

type blockNZ = archsimd.Uint16x8

type nzState struct{ w0, w1 archsimd.Uint16x8 }

func newNZState() nzState {
	return nzState{
		w0: archsimd.LoadUint16x8Array(&maskWeights[0]),
		w1: archsimd.LoadUint16x8Array(&maskWeights[1]),
	}
}

func (s nzState) block(lo, hi archsimd.Int16x8) blockNZ {
	var zero archsimd.Int16x8
	return s.w0.AndNot(lo.Equal(zero).ToInt16x8().ToBits()).Or(s.w1.AndNot(hi.Equal(zero).ToInt16x8().ToBits()))
}

func packNZ2(m0, m1 blockNZ) uint32 {
	s := m0.ConcatAddPairs(m1)
	s = s.ConcatAddPairs(s)
	return s.ConcatAddPairs(s).ReshapeToUint32s().Elem(0)
}

func packNZ4(m0, m1, m2, m3 blockNZ) uint64 {
	s := m0.ConcatAddPairs(m1).ConcatAddPairs(m2.ConcatAddPairs(m3))
	return s.ConcatAddPairs(s).ReshapeToUint64s().Elem(0)
}

var byteBitWeights = [16]uint8{1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128}

func nonZeroMask256SIMD(counts *[256]uint32, mask *[4]uint64) {
	var zero archsimd.Int32x4
	weights := archsimd.LoadUint8x16Array(&byteBitWeights)
	for w := range 4 {
		base := w * 64
		var b [4]archsimd.Uint8x16
		for g := range 4 {
			p := counts[base+g*16:]
			m0 := archsimd.LoadUint32x4Array((*[4]uint32)(p[0:4])).BitsToInt32().Equal(zero).ToInt32x4().ToBits()
			m1 := archsimd.LoadUint32x4Array((*[4]uint32)(p[4:8])).BitsToInt32().Equal(zero).ToInt32x4().ToBits()
			m2 := archsimd.LoadUint32x4Array((*[4]uint32)(p[8:12])).BitsToInt32().Equal(zero).ToInt32x4().ToBits()
			m3 := archsimd.LoadUint32x4Array((*[4]uint32)(p[12:16])).BitsToInt32().Equal(zero).ToInt32x4().ToBits()
			p01 := m0.ReshapeToUint16s().ConcatEven(m1.ReshapeToUint16s())
			p23 := m2.ReshapeToUint16s().ConcatEven(m3.ReshapeToUint16s())
			q := p01.ReshapeToUint8s().ConcatEven(p23.ReshapeToUint8s())
			b[g] = weights.AndNot(q)
		}
		s := b[0].ConcatAddPairs(b[1]).ConcatAddPairs(b[2].ConcatAddPairs(b[3]))
		mask[w] = s.ConcatAddPairs(s).ReshapeToUint64s().Elem(0)
	}
}

func sse4SIMD(a, b []byte, out *[4]int32) {
	a, b = a[:groupLen:groupLen], b[:groupLen:groupLen]
	var s0, s1 i32x4
	for y := 0; y < 4; y++ {
		p, q := load16(a[y*Stride:]), load16(b[y*Stride:])
		lo, hi := widen(p.Max(q).Sub(p.Min(q)))
		s0 = s0.Add(lo.DotProductPairs(lo))
		s1 = s1.Add(hi.DotProductPairs(hi))
	}
	s0.ConcatAddPairs(s1).StoreArray(out)
}

func bins4SIMD(c *[4]Block) {
	limit := archsimd.BroadcastUint16x8(31)
	for b := range c {
		for i := 0; i < 16; i += 8 {
			p := (*[8]int16)(c[b][i:])
			archsimd.LoadInt16x8Array(p).Abs().ShiftAllRight(3).Min(limit).BitsToInt16().StoreArray(p)
		}
	}
}

func subtractScaledSIMD(out, v, a, b []int16, ma, mb int8) {
	v, a = v[:len(out)], a[:len(out)]
	if mb == 0 {
		ka := archsimd.BroadcastInt16x8(int16(ma))
		for i := 0; i+8 <= len(out); i += 8 {
			x := archsimd.LoadInt16x8Array((*[8]int16)(a[i:])).Mul(ka).ShiftAllRight(5)
			archsimd.LoadInt16x8Array((*[8]int16)(v[i:])).Sub(x).StoreArray((*[8]int16)(out[i:]))
		}
		return
	}
	b = b[:len(out)]
	ka, kb := archsimd.BroadcastInt16x8(int16(ma)), archsimd.BroadcastInt16x8(int16(mb))
	for i := 0; i+8 <= len(out); i += 8 {
		x := archsimd.LoadInt16x8Array((*[8]int16)(a[i:])).Mul(ka).ShiftAllRight(5)
		y := archsimd.LoadInt16x8Array((*[8]int16)(b[i:])).Mul(kb).ShiftAllRight(5)
		archsimd.LoadInt16x8Array((*[8]int16)(v[i:])).Sub(x).Sub(y).StoreArray((*[8]int16)(out[i:]))
	}
}

func addGreenSIMD(pix []uint32) int {
	green := archsimd.LoadUint8x16Array(&shuffles.green)
	n := len(pix) &^ 3
	for i := 0; i+4 <= n; i += 4 {
		v := loadPixels(pix, i)
		storePixels(pix, i, v.Add(lookup(v, green)))
	}
	return n
}

func subtractGreenSIMD(pix []uint32) int {
	green := archsimd.LoadUint8x16Array(&shuffles.green)
	n := len(pix) &^ 3
	for i := 0; i+4 <= n; i += 4 {
		v := loadPixels(pix, i)
		storePixels(pix, i, v.Sub(lookup(v, green)))
	}
	return n
}

func storeRGBASIMD(dst []byte, pix []uint32) int {
	idx := archsimd.LoadUint8x16Array(&swapRedBlue)
	n := len(pix) &^ 3
	for i := 0; i+4 <= n; i += 4 {
		lookup(loadPixels(pix, i), idx).StoreArray((*[16]byte)(dst[4*i:]))
	}
	return n
}

func addGreenStoreRGBASIMD(dst []byte, pix []uint32) int {
	green, swap := archsimd.LoadUint8x16Array(&shuffles.green), archsimd.LoadUint8x16Array(&swapRedBlue)
	n := len(pix) &^ 3
	i := 0
	for ; i+16 <= n; i += 16 {
		p, q := (*[16]uint32)(pix[i:i+16:i+16]), (*[64]byte)(dst[4*i:4*i+64:4*i+64])
		a := archsimd.LoadUint32x4Array((*[4]uint32)(p[:4])).ReshapeToUint8s()
		b := archsimd.LoadUint32x4Array((*[4]uint32)(p[4:8])).ReshapeToUint8s()
		c := archsimd.LoadUint32x4Array((*[4]uint32)(p[8:12])).ReshapeToUint8s()
		d := archsimd.LoadUint32x4Array((*[4]uint32)(p[12:])).ReshapeToUint8s()
		lookup(a.Add(lookup(a, green)), swap).StoreArray((*[16]byte)(q[:16]))
		lookup(b.Add(lookup(b, green)), swap).StoreArray((*[16]byte)(q[16:32]))
		lookup(c.Add(lookup(c, green)), swap).StoreArray((*[16]byte)(q[32:48]))
		lookup(d.Add(lookup(d, green)), swap).StoreArray((*[16]byte)(q[48:]))
	}
	for ; i+4 <= n; i += 4 {
		v := loadPixels(pix, i)
		lookup(v.Add(lookup(v, green)), swap).StoreArray((*[16]byte)(dst[4*i:]))
	}
	return n
}

func loadRGBASIMD(dst []uint32, src []byte) (int, bool) {
	idx := archsimd.LoadUint8x16Array(&swapRedBlue)
	alphaAnd := archsimd.BroadcastUint8x16(0xff)
	n := len(dst) &^ 3
	for i := 0; i+4 <= n; i += 4 {
		v := load16(src[4*i:])
		alphaAnd = alphaAnd.And(v)
		storePixels(dst, i, lookup(v, idx))
	}
	opaque := alphaAnd.Or(archsimd.BroadcastUint32x4(0x00ffffff).ReshapeToUint8s()).Equal(archsimd.BroadcastUint8x16(0xff)).Not().None()
	return n, opaque
}

// mulHighU returns the high halves of the unsigned products.
func mulHighU(a, k archsimd.Uint16x8) archsimd.Uint16x8 {
	return high16(a.MulWiden(k), a.HiToLo().MulWiden(k.HiToLo()))
}

var sides = [16]uint8{0, 255, 1, 255, 2, 255, 3, 255, 5, 255, 6, 255, 7, 255, 8, 255}

// sumSides returns, in the first element, the sum of the samples on the left of
// a 4x4 block, which are elements 0 to 3, and above it, which are 5 to 8.
func sumSides(b archsimd.Uint8x16) archsimd.Uint16x8 {
	s := lookup(b, archsimd.LoadUint8x16Array(&sides)).ReshapeToUint16s()
	s = s.ConcatAddPairs(s)
	s = s.ConcatAddPairs(s)
	return s.ConcatAddPairs(s)
}

// expandSIMD converts whole vectors and returns the number of samples done. The
// scale and the rounding have 16 bits. Adding up what their bytes contribute
// separately stays within 16 bits as well.
func expandSIMD(p []byte, k *expandConsts) int {
	black := archsimd.BroadcastUint8x16(k.black)
	high := archsimd.BroadcastUint16x8(k.scale >> 8)
	low := archsimd.BroadcastUint16x8(k.scale & 255)
	roundHigh := archsimd.BroadcastUint16x8(k.round >> 8)
	roundLow := archsimd.BroadcastUint16x8(k.round & 255)
	offset := archsimd.BroadcastInt16x8(int16(k.offset))
	expand := func(v i16x8) u8x16 {
		w := v.ToBits()
		w = w.MulAdd(high, w.MulAdd(low, roundLow).ShiftAllRight(8).Add(roundHigh)).ShiftAllRight(8)
		return v.Add(w.BitsToInt16()).Sub(offset).SaturateToUint8()
	}
	n := 0
	for ; n+16 <= len(p); n += 16 {
		q := (*[16]byte)(p[n:])
		lo, hi := widen(archsimd.LoadUint8x16Array(q).SubSaturated(black))
		joinHalves(expand(lo), expand(hi)).StoreArray(q)
	}
	return n
}

// outerSteps returns (27*v+63)>>7, (18*v+63)>>7 and (9*v+63)>>7.
func outerSteps(v i8x16) (a1, a2, a3 i8x16) {
	// The high bytes of twice the sums are the results.
	k := archsimd.BroadcastInt8x16(18)
	round := archsimd.BroadcastInt16x8(126)
	lo, hi := v.MulWiden(k), v.HiToLo().MulWiden(k)
	sumLo, sumHi := lo.Add(round), hi.Add(round)
	a3 = sumLo.ToBits().ReshapeToUint8s().ConcatOdd(sumHi.ToBits().ReshapeToUint8s()).BitsToInt8()
	sumLo, sumHi = sumLo.Add(lo), sumHi.Add(hi)
	a2 = sumLo.ToBits().ReshapeToUint8s().ConcatOdd(sumHi.ToBits().ReshapeToUint8s()).BitsToInt8()
	sumLo, sumHi = sumLo.Add(lo), sumHi.Add(hi)
	a1 = sumLo.ToBits().ReshapeToUint8s().ConcatOdd(sumHi.ToBits().ReshapeToUint8s()).BitsToInt8()
	return
}
