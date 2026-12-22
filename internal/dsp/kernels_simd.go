//go:build go1.28 && (arm64 || amd64)

package dsp

import "simd/archsimd"

type (
	i16x8 = archsimd.Int16x8
	i32x4 = archsimd.Int32x4
	u8x16 = archsimd.Uint8x16
	u16x8 = archsimd.Uint16x8
)

func load16(p []byte) u8x16 { return archsimd.LoadUint8x16Array((*[16]byte)(p)) }

// widen zero-extends the low and high halves of v.
func widen(v u8x16) (lo, hi i16x8) {
	var zero u8x16
	return v.InterleaveLo(zero).ReshapeToUint16s().BitsToInt16(),
		v.InterleaveHi(zero).ReshapeToUint16s().BitsToInt16()
}

func lo64(a, b i16x8) i16x8 {
	return a.ToBits().ReshapeToUint64s().InterleaveLo(b.ToBits().ReshapeToUint64s()).ReshapeToUint16s().BitsToInt16()
}

func hi64(a, b i16x8) i16x8 {
	return a.ToBits().ReshapeToUint64s().InterleaveHi(b.ToBits().ReshapeToUint64s()).ReshapeToUint16s().BitsToInt16()
}

func forwardDCT4SIMD(src, pred []byte, out *[4]Block) {
	src, pred = src[:groupLen], pred[:groupLen]
	d0, e0 := widen(load16(src[0*Stride:]))
	d1, e1 := widen(load16(src[1*Stride:]))
	d2, e2 := widen(load16(src[2*Stride:]))
	d3, e3 := widen(load16(src[3*Stride:]))
	p0, q0 := widen(load16(pred[0*Stride:]))
	p1, q1 := widen(load16(pred[1*Stride:]))
	p2, q2 := widen(load16(pred[2*Stride:]))
	p3, q3 := widen(load16(pred[3*Stride:]))
	d0, d1, d2, d3 = d0.Sub(p0), d1.Sub(p1), d2.Sub(p2), d3.Sub(p3)
	e0, e1, e2, e3 = e0.Sub(q0), e1.Sub(q1), e2.Sub(q2), e3.Sub(q3)
	k := &forwardConsts
	k2217 := archsimd.LoadInt16x8Array(&k.k2217)
	k5352 := archsimd.LoadInt16x8Array(&k.k5352)
	n5352 := archsimd.LoadInt16x8Array(&k.n5352)

	// One iteration per pair of blocks. The body is not a function of its own
	// because the pending pair would be spilled around the call.
	for h := 0; h < 4; h += 2 {
		o := (*[2]Block)(out[h:])
		c0, c1, c2, c3 := transpose4x4(d0, d1, d2, d3)
		a0, a1, a2, a3 := c0.Add(c3), c1.Add(c2), c1.Sub(c2), c0.Sub(c3)
		h0 := a0.Add(a1).ShiftAllLeft(3)
		h2 := a0.Sub(a1).ShiftAllLeft(3)
		lo, hi := mulAdd2(a2, k2217, a3, k5352)
		rnd := archsimd.LoadInt32x4Array(&k.round1)
		h1 := narrow(lo.Add(rnd).ShiftAllRight(9), hi.Add(rnd).ShiftAllRight(9))
		lo, hi = mulAdd2(a3, k2217, a2, n5352)
		rnd = archsimd.LoadInt32x4Array(&k.round3)
		h3 := narrow(lo.Add(rnd).ShiftAllRight(9), hi.Add(rnd).ShiftAllRight(9))

		c0, c1, c2, c3 = transpose4x4(h0, h1, h2, h3)
		a0, a1, a2, a3 = c0.Add(c3), c1.Add(c2), c1.Sub(c2), c0.Sub(c3)
		seven := archsimd.BroadcastInt16x8(7)
		o0 := a0.Add(a1).Add(seven).ShiftAllRight(4)
		o2 := a0.Sub(a1).Add(seven).ShiftAllRight(4)
		lo, hi = mulAdd2(a2, k2217, a3, k5352)
		rnd = archsimd.LoadInt32x4Array(&k.roundV1)
		o1 := high16(lo.Add(rnd).ToBits(), hi.Add(rnd).ToBits()).BitsToInt16()
		var zero i16x8
		o1 = o1.Add(a3.Equal(zero).ToInt16x8()) // roundV1 adds one; the mask is -1 where a3 == 0
		lo, hi = mulAdd2(a3, k2217, a2, n5352)
		rnd = archsimd.LoadInt32x4Array(&k.roundV3)
		o3 := high16(lo.Add(rnd).ToBits(), hi.Add(rnd).ToBits()).BitsToInt16()

		lo64(o0, o1).StoreArray((*[8]int16)(o[0][0:8]))
		lo64(o2, o3).StoreArray((*[8]int16)(o[0][8:16]))
		hi64(o0, o1).StoreArray((*[8]int16)(o[1][0:8]))
		hi64(o2, o3).StoreArray((*[8]int16)(o[1][8:16]))
		d0, d1, d2, d3 = e0, e1, e2, e3
	}
}

// Constants live in memory: loading them leaves the vector units free, which
// broadcasting from a general register does not.
var forwardConsts = struct {
	k2217, k5352, n5352              [8]int16
	round1, round3, roundV1, roundV3 [4]int32
}{
	k2217:   [8]int16{2217, 2217, 2217, 2217, 2217, 2217, 2217, 2217},
	k5352:   [8]int16{5352, 5352, 5352, 5352, 5352, 5352, 5352, 5352},
	n5352:   [8]int16{-5352, -5352, -5352, -5352, -5352, -5352, -5352, -5352},
	round1:  [4]int32{1812, 1812, 1812, 1812},
	round3:  [4]int32{937, 937, 937, 937},
	roundV1: [4]int32{12000 + 1<<16, 12000 + 1<<16, 12000 + 1<<16, 12000 + 1<<16},
	roundV3: [4]int32{51000, 51000, 51000, 51000},
}

var inverseConsts = struct{ cos, sin [8]int16 }{
	cos: [8]int16{20091, 20091, 20091, 20091, 20091, 20091, 20091, 20091},
	// 35468 - 65536, so mulSin(a) = mulHigh(a, sin) + a
	sin: [8]int16{-30068, -30068, -30068, -30068, -30068, -30068, -30068, -30068},
}

// inversePass is one dimension of the inverse transform.
func inversePass(i0, i1, i2, i3, kCos, kSin i16x8) (_, _, _, _ i16x8) {
	a, b := i0.Add(i2), i0.Sub(i2)
	c := mulHigh(i1, kSin).Add(i1).Sub(mulHigh(i3, kCos).Add(i3))
	d := mulHigh(i1, kCos).Add(i1).Add(mulHigh(i3, kSin).Add(i3))
	return a.Add(d), b.Add(c), b.Sub(c), a.Sub(d)
}

func inverseDCTSIMD(p []byte, in *Block) {
	r01 := archsimd.LoadInt16x8Array((*[8]int16)(in[0:8]))
	r23 := archsimd.LoadInt16x8Array((*[8]int16)(in[8:16]))
	if r01.Abs().Max(r23.Abs()).ReduceMax() > maxNarrowCoeff {
		inverseDCTScalar(p, in, p)
		return
	}
	// Only the low halves matter.
	kCos := archsimd.LoadInt16x8Array(&inverseConsts.cos)
	kSin := archsimd.LoadInt16x8Array(&inverseConsts.sin)
	i0, i1, i2, i3 := transpose4x4(inversePass(r01, hi64(r01, r01), r23, hi64(r23, r23), kCos, kSin))
	i0, i1, i2, i3 = inversePass(i0.Add(archsimd.BroadcastInt16x8(4)), i1, i2, i3, kCos, kSin)
	i0, i1, i2, i3 = transpose4x4(i0, i1, i2, i3)
	lo, hi := widen(load4x4(p))
	lo = lo.Add(lo64(i0, i1).ShiftAllRight(3))
	hi = hi.Add(lo64(i2, i3).ShiftAllRight(3))
	store4x4(p, joinHalves(lo.SaturateToUint8(), hi.SaturateToUint8()))
}

func inverseDCT4SIMD(pred []byte, in *[4]Block, dst []byte) {
	var m u16x8
	for b := range in {
		m = m.Max(archsimd.LoadInt16x8Array((*[8]int16)(in[b][0:8])).Abs())
		m = m.Max(archsimd.LoadInt16x8Array((*[8]int16)(in[b][8:16])).Abs())
	}
	if m.ReduceMax() > maxNarrowCoeff {
		inverseDCT4Scalar(pred, in, dst)
		return
	}
	pred, dst = pred[:groupLen], dst[:groupLen]
	kCos := archsimd.LoadInt16x8Array(&inverseConsts.cos)
	kSin := archsimd.LoadInt16x8Array(&inverseConsts.sin)

	var a0, a1, a2, a3, r0, r1, r2, r3 i16x8
	for h := 0; h < 4; h += 2 {
		a0, a1, a2, a3 = r0, r1, r2, r3
		p := (*[2]Block)(in[h:])
		a01 := archsimd.LoadInt16x8Array((*[8]int16)(p[0][0:8]))
		a23 := archsimd.LoadInt16x8Array((*[8]int16)(p[0][8:16]))
		b01 := archsimd.LoadInt16x8Array((*[8]int16)(p[1][0:8]))
		b23 := archsimd.LoadInt16x8Array((*[8]int16)(p[1][8:16]))
		i0, i1, i2, i3 := lo64(a01, b01), hi64(a01, b01), lo64(a23, b23), hi64(a23, b23)

		a, b := i0.Add(i2), i0.Sub(i2)
		c := mulHigh(i1, kSin).Add(i1).Sub(mulHigh(i3, kCos).Add(i3))
		d := mulHigh(i1, kCos).Add(i1).Add(mulHigh(i3, kSin).Add(i3))
		i0, i1, i2, i3 = transpose4x4(a.Add(d), b.Add(c), b.Sub(c), a.Sub(d))

		i0 = i0.Add(archsimd.BroadcastInt16x8(4))
		a, b = i0.Add(i2), i0.Sub(i2)
		c = mulHigh(i1, kSin).Add(i1).Sub(mulHigh(i3, kCos).Add(i3))
		d = mulHigh(i1, kCos).Add(i1).Add(mulHigh(i3, kSin).Add(i3))
		r0, r1, r2, r3 = transpose4x4(a.Add(d).ShiftAllRight(3), b.Add(c).ShiftAllRight(3),
			b.Sub(c).ShiftAllRight(3), a.Sub(d).ShiftAllRight(3))
	}
	addClip(pred[0*Stride:], a0, r0, dst[0*Stride:])
	addClip(pred[1*Stride:], a1, r1, dst[1*Stride:])
	addClip(pred[2*Stride:], a2, r2, dst[2*Stride:])
	addClip(pred[3*Stride:], a3, r3, dst[3*Stride:])
}

func addClip(pred []byte, a, b i16x8, dst []byte) {
	lo, hi := widen(load16(pred))
	l := lo.Add(a).SaturateToUint8().ReshapeToUint64s()
	h := hi.Add(b).SaturateToUint8().ReshapeToUint64s()
	l.InterleaveLo(h).ReshapeToUint8s().StoreArray((*[16]byte)(dst))
}

// Byte indices that gather zigzag positions 0-7 and 8-15 from the first and
// second half of a block; 0xff selects zero.
var (
	zigzagLo0 = [16]uint8{0, 1, 2, 3, 8, 9, 255, 255, 10, 11, 4, 5, 6, 7, 12, 13}
	zigzagLo1 = [16]uint8{255, 255, 255, 255, 255, 255, 0, 1, 255, 255, 255, 255, 255, 255, 255, 255}
	zigzagHi0 = [16]uint8{255, 255, 255, 255, 255, 255, 255, 255, 14, 15, 255, 255, 255, 255, 255, 255}
	zigzagHi1 = [16]uint8{2, 3, 8, 9, 10, 11, 4, 5, 255, 255, 6, 7, 12, 13, 14, 15}
)

func quantize4SIMD(coeffs, levels *[4]Block, m *Matrix) (nonZero uint64) {
	q0 := archsimd.LoadUint16x8Array((*[8]uint16)(m.Q[0:8])).BitsToInt16()
	q1 := archsimd.LoadUint16x8Array((*[8]uint16)(m.Q[8:16])).BitsToInt16()
	iq0 := archsimd.LoadUint16x8Array((*[8]uint16)(m.IQ[0:8]))
	iq1 := archsimd.LoadUint16x8Array((*[8]uint16)(m.IQ[8:16]))
	sh0 := archsimd.LoadUint16x8Array((*[8]uint16)(m.Sharpen[0:8]))
	sh1 := archsimd.LoadUint16x8Array((*[8]uint16)(m.Sharpen[8:16]))
	b0 := archsimd.LoadUint32x4Array((*[4]uint32)(m.Bias[0:4]))
	b1 := archsimd.LoadUint32x4Array((*[4]uint32)(m.Bias[4:8]))
	b2 := archsimd.LoadUint32x4Array((*[4]uint32)(m.Bias[8:12]))
	b3 := archsimd.LoadUint32x4Array((*[4]uint32)(m.Bias[12:16]))
	limit := archsimd.BroadcastUint16x8(maxLevel)
	zl0 := archsimd.LoadUint8x16Array(&zigzagLo0)
	zl1 := archsimd.LoadUint8x16Array(&zigzagLo1)
	zh0 := archsimd.LoadUint8x16Array(&zigzagHi0)
	zh1 := archsimd.LoadUint8x16Array(&zigzagHi1)
	for b := range coeffs {
		in, out := &coeffs[b], &levels[b]
		x0 := archsimd.LoadInt16x8Array((*[8]int16)(in[0:8]))
		x1 := archsimd.LoadInt16x8Array((*[8]int16)(in[8:16]))
		s0, s1 := x0.ShiftAllRight(15), x1.ShiftAllRight(15)
		c0, c1 := x0.Abs().Add(sh0), x1.Abs().Add(sh1)
		l0 := mulAddHigh(c0, iq0, b0, b1).ShiftAllRight(quantFix - 16).Min(limit).BitsToInt16()
		l1 := mulAddHigh(c1, iq1, b2, b3).ShiftAllRight(quantFix - 16).Min(limit).BitsToInt16()
		l0, l1 = l0.Xor(s0).Sub(s0), l1.Xor(s1).Sub(s1)
		l0.Mul(q0).StoreArray((*[8]int16)(in[0:8]))
		l1.Mul(q1).StoreArray((*[8]int16)(in[8:16]))
		v0, v1 := l0.ToBits().ReshapeToUint8s(), l1.ToBits().ReshapeToUint8s()
		z0 := lookup(v0, zl0).Or(lookup(v1, zl1)).ReshapeToUint16s().BitsToInt16()
		z1 := lookup(v0, zh0).Or(lookup(v1, zh1)).ReshapeToUint16s().BitsToInt16()
		z0.StoreArray((*[8]int16)(out[0:8]))
		z1.StoreArray((*[8]int16)(out[8:16]))
		nonZero |= uint64(nonZeroMask(z0, z1)) << (16 * b)
	}
	return nonZero
}

func texture4SIMD(p []byte, out *[4]int32) {
	p = p[:groupLen]
	a0, b0 := widen(load16(p[0*Stride:]))
	a1, b1 := widen(load16(p[1*Stride:]))
	a2, b2 := widen(load16(p[2*Stride:]))
	a3, b3 := widen(load16(p[3*Stride:]))
	texturePair(a0, a1, a2, a3).ConcatAddPairs(texturePair(b0, b1, b2, b3)).StoreArray(out)
}

func hadamard(r0, r1, r2, r3 i16x8) (h0, h1, h2, h3 i16x8) {
	a0, a1, a2, a3 := r0.Add(r2), r1.Add(r3), r1.Sub(r3), r0.Sub(r2)
	return a0.Add(a1), a3.Add(a2), a3.Sub(a2), a0.Sub(a1)
}

// weights2 duplicates the rows of spectralWeights for two adjacent blocks.
var weights2 = [4][8]int16{
	{38, 32, 20, 9, 38, 32, 20, 9},
	{32, 28, 17, 7, 32, 28, 17, 7},
	{20, 17, 10, 4, 20, 17, 10, 4},
	{9, 7, 4, 2, 9, 7, 4, 2},
}

// texturePair runs the vertical pass first; the weights are symmetric, so the
// transposed coefficients give the same sum.
func texturePair(r0, r1, r2, r3 i16x8) i32x4 {
	r0, r1, r2, r3 = hadamard(r0, r1, r2, r3)
	r0, r1, r2, r3 = transpose4x4(r0, r1, r2, r3)
	r0, r1, r2, r3 = hadamard(r0, r1, r2, r3)
	s0 := r0.Abs().BitsToInt16().DotProductPairs(archsimd.LoadInt16x8Array(&weights2[0]))
	s1 := r1.Abs().BitsToInt16().DotProductPairs(archsimd.LoadInt16x8Array(&weights2[1]))
	s2 := r2.Abs().BitsToInt16().DotProductPairs(archsimd.LoadInt16x8Array(&weights2[2]))
	s3 := r3.Abs().BitsToInt16().DotProductPairs(archsimd.LoadInt16x8Array(&weights2[3]))
	return s0.Add(s1).Add(s2.Add(s3))
}

func sse4SIMD(a, b []byte, out *[4]int32) {
	a, b = a[:groupLen], b[:groupLen]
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

// expandSIMD converts whole vectors and returns the number of samples done.
func expandSIMD(p []byte, k *expandConsts) int {
	black := archsimd.BroadcastUint8x16(k.black)
	scale := archsimd.BroadcastUint16x8(k.scale)
	offset := archsimd.BroadcastInt16x8(int16(k.offset))
	round := archsimd.BroadcastUint32x4(k.round)
	n := 0
	for ; len(p) >= 16; p = p[16:] {
		q := (*[16]byte)(p)
		lo, hi := widen(archsimd.LoadUint8x16Array(q).SubSaturated(black))
		lo = lo.Add(mulAddHigh(lo.ToBits(), scale, round, round).BitsToInt16()).Sub(offset)
		hi = hi.Add(mulAddHigh(hi.ToBits(), scale, round, round).BitsToInt16()).Sub(offset)
		joinHalves(lo.SaturateToUint8(), hi.SaturateToUint8()).StoreArray(q)
		n += 16
	}
	return n
}

var lumaConsts = struct {
	redBlue, green [8]int16
	round          [4]int32
}{
	redBlue: [8]int16{16839, 6420, 16839, 6420, 16839, 6420, 16839, 6420},
	green:   [8]int16{33059 - 1<<15, 0, 33059 - 1<<15, 0, 33059 - 1<<15, 0, 33059 - 1<<15, 0},
	round:   [4]int32{16<<16 + 1<<15, 16<<16 + 1<<15, 16<<16 + 1<<15, 16<<16 + 1<<15},
}

// lumaSIMD converts whole vectors and returns the number of pixels done.
func lumaSIMD(dst, rgba []byte) int {
	k := &lumaConsts
	redBlue, green := archsimd.LoadInt16x8Array(&k.redBlue), archsimd.LoadInt16x8Array(&k.green)
	round := archsimd.LoadInt32x4Array(&k.round)
	low := archsimd.BroadcastUint16x8(255)
	n := 0
	for ; len(dst) >= 16 && len(rgba) >= 64; dst, rgba = dst[16:], rgba[64:] {
		var v [4]i32x4
		for i := range v {
			p := archsimd.LoadUint8x16Array((*[16]byte)(rgba[16*i:])).ReshapeToUint16s()
			ga := p.ShiftAllRight(8)
			// The weight of green has 16 bits; its top bit is added as a shift.
			g := ga.BitsToInt16()
			big := p.And(low.ShiftAllLeft(8)).ReshapeToUint32s().ShiftAllLeft(16).ShiftAllRight(9).BitsToInt32()
			v[i] = p.And(low).BitsToInt16().DotProductPairs(redBlue).Add(g.DotProductPairs(green)).Add(big).Add(round)
		}
		lo := high16(v[0].ToBits(), v[1].ToBits()).BitsToInt16()
		hi := high16(v[2].ToBits(), v[3].ToBits()).BitsToInt16()
		joinHalves(lo.SaturateToUint8(), hi.SaturateToUint8()).StoreArray((*[16]byte)(dst))
		n += 16
	}
	return n
}
