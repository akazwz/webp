//go:build go1.28 && (arm64 || amd64)

package dsp

import (
	"encoding/binary"
	"simd/archsimd"
)

type (
	i16x8 = archsimd.Int16x8
	i32x4 = archsimd.Int32x4
	u8x16 = archsimd.Uint8x16
	u16x8 = archsimd.Uint16x8
)

func load16(p []byte) u8x16 { return archsimd.LoadUint8x16Array((*[16]byte)(p)) }

func load8Widen(p []byte) i16x8 {
	var z u64x2
	lo, _ := widen(z.SetElem(0, binary.LittleEndian.Uint64(p)).ReshapeToUint8s())
	return lo
}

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
	src, pred = src[:groupLen:groupLen], pred[:groupLen:groupLen]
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

func forwardDCT2SIMD(src, pred []byte, out *[2]Block) {
	src, pred = src[:3*Stride+8:3*Stride+8], pred[:3*Stride+8:3*Stride+8]
	d0 := load8Widen(src[0*Stride:]).Sub(load8Widen(pred[0*Stride:]))
	d1 := load8Widen(src[1*Stride:]).Sub(load8Widen(pred[1*Stride:]))
	d2 := load8Widen(src[2*Stride:]).Sub(load8Widen(pred[2*Stride:]))
	d3 := load8Widen(src[3*Stride:]).Sub(load8Widen(pred[3*Stride:]))
	k := &forwardConsts
	k2217 := archsimd.LoadInt16x8Array(&k.k2217)
	k5352 := archsimd.LoadInt16x8Array(&k.k5352)
	n5352 := archsimd.LoadInt16x8Array(&k.n5352)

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
	o1 = o1.Add(a3.Equal(zero).ToInt16x8())
	lo, hi = mulAdd2(a3, k2217, a2, n5352)
	rnd = archsimd.LoadInt32x4Array(&k.roundV3)
	o3 := high16(lo.Add(rnd).ToBits(), hi.Add(rnd).ToBits()).BitsToInt16()

	lo64(o0, o1).StoreArray((*[8]int16)(out[0][0:8]))
	lo64(o2, o3).StoreArray((*[8]int16)(out[0][8:16]))
	hi64(o0, o1).StoreArray((*[8]int16)(out[1][0:8]))
	hi64(o2, o3).StoreArray((*[8]int16)(out[1][8:16]))
}

func forwardDCTSIMD(src, pred []byte, out *Block) {
	s01, s23 := widen(load4x4(src))
	p01, p23 := widen(load4x4(pred))
	s01, s23 = s01.Sub(p01), s23.Sub(p23)
	d0, d1, d2, d3 := s01, hi64(s01, s01), s23, hi64(s23, s23)
	k := &forwardConsts
	k2217 := archsimd.LoadInt16x8Array(&k.k2217)
	k5352 := archsimd.LoadInt16x8Array(&k.k5352)
	n5352 := archsimd.LoadInt16x8Array(&k.n5352)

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
	o1 = o1.Add(a3.Equal(zero).ToInt16x8())
	lo, hi = mulAdd2(a3, k2217, a2, n5352)
	rnd = archsimd.LoadInt32x4Array(&k.roundV3)
	o3 := high16(lo.Add(rnd).ToBits(), hi.Add(rnd).ToBits()).BitsToInt16()

	lo64(o0, o1).StoreArray((*[8]int16)(out[0:8]))
	lo64(o2, o3).StoreArray((*[8]int16)(out[8:16]))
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

// inversePass is one dimension of the inverse transform.
func inversePass(i0, i1, i2, i3 i16x8) (_, _, _, _ i16x8) {
	a, b := i0.Add(i2), i0.Sub(i2)
	c, d := rotate(i1, i3)
	return a.Add(d), b.Add(c), b.Sub(c), a.Sub(d)
}

func inverseDCTSIMD(p []byte, in *Block) {
	r01 := archsimd.LoadInt16x8Array((*[8]int16)(in[0:8]))
	r23 := archsimd.LoadInt16x8Array((*[8]int16)(in[8:16]))
	if r01.Abs().Max(r23.Abs()).ReduceMax() > maxNarrowCoeff {
		inverseDCTScalar(p, in, p)
		return
	}
	inverseDCTCore(p, r01, r23)
}

func inverseDCTFastSIMD(p []byte, in *Block) {
	r01 := archsimd.LoadInt16x8Array((*[8]int16)(in[0:8]))
	r23 := archsimd.LoadInt16x8Array((*[8]int16)(in[8:16]))
	inverseDCTCore(p, r01, r23)
}

func inverseDCTCore(p []byte, r01, r23 i16x8) {
	// Only the low halves matter.
	i0, i1, i2, i3 := transpose4x4(inversePass(r01, hi64(r01, r01), r23, hi64(r23, r23)))
	i0, i1, i2, i3 = inversePass(i0.Add(archsimd.BroadcastInt16x8(4)), i1, i2, i3)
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
	inverseDCT4FastSIMD(pred, in, dst)
}

func inverseDCT4FastSIMD(pred []byte, in *[4]Block, dst []byte) {
	pred, dst = pred[:groupLen:groupLen], dst[:groupLen:groupLen]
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
		c, d := rotate(i1, i3)
		i0, i1, i2, i3 = transpose4x4(a.Add(d), b.Add(c), b.Sub(c), a.Sub(d))

		i0 = i0.Add(archsimd.BroadcastInt16x8(4))
		a, b = i0.Add(i2), i0.Sub(i2)
		c, d = rotate(i1, i3)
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

func addClip8(pred []byte, a i16x8, dst []byte) {
	v := load8Widen(pred).Add(a).SaturateToUint8()
	binary.LittleEndian.PutUint64(dst, v.ReshapeToUint64s().Elem(0))
}

func inverseDCT2SIMD(pred []byte, in *[2]Block, dst []byte) {
	a01 := archsimd.LoadInt16x8Array((*[8]int16)(in[0][0:8]))
	a23 := archsimd.LoadInt16x8Array((*[8]int16)(in[0][8:16]))
	b01 := archsimd.LoadInt16x8Array((*[8]int16)(in[1][0:8]))
	b23 := archsimd.LoadInt16x8Array((*[8]int16)(in[1][8:16]))
	m := a01.Abs().Max(a23.Abs()).Max(b01.Abs().Max(b23.Abs()))
	if m.ReduceMax() > maxNarrowCoeff {
		inverseDCT2Scalar(pred, in, dst)
		return
	}
	pred, dst = pred[:3*Stride+8:3*Stride+8], dst[:3*Stride+8:3*Stride+8]
	i0, i1, i2, i3 := lo64(a01, b01), hi64(a01, b01), lo64(a23, b23), hi64(a23, b23)
	a, b := i0.Add(i2), i0.Sub(i2)
	c, d := rotate(i1, i3)
	i0, i1, i2, i3 = transpose4x4(a.Add(d), b.Add(c), b.Sub(c), a.Sub(d))
	i0 = i0.Add(archsimd.BroadcastInt16x8(4))
	a, b = i0.Add(i2), i0.Sub(i2)
	c, d = rotate(i1, i3)
	r0, r1, r2, r3 := transpose4x4(a.Add(d).ShiftAllRight(3), b.Add(c).ShiftAllRight(3),
		b.Sub(c).ShiftAllRight(3), a.Sub(d).ShiftAllRight(3))
	addClip8(pred[0*Stride:], r0, dst[0*Stride:])
	addClip8(pred[1*Stride:], r1, dst[1*Stride:])
	addClip8(pred[2*Stride:], r2, dst[2*Stride:])
	addClip8(pred[3*Stride:], r3, dst[3*Stride:])
}

func addDC4SIMD(pred []byte, dc *[4]int16, dst []byte) {
	pred, dst = pred[:groupLen:groupLen], dst[:groupLen:groupLen]
	d0 := archsimd.BroadcastInt16x8(int16((int32(dc[0]) + 4) >> 3))
	d1 := archsimd.BroadcastInt16x8(int16((int32(dc[1]) + 4) >> 3))
	d2 := archsimd.BroadcastInt16x8(int16((int32(dc[2]) + 4) >> 3))
	d3 := archsimd.BroadcastInt16x8(int16((int32(dc[3]) + 4) >> 3))
	lo, hi := lo64(d0, d1), lo64(d2, d3)
	addClip(pred[0*Stride:], lo, hi, dst[0*Stride:])
	addClip(pred[1*Stride:], lo, hi, dst[1*Stride:])
	addClip(pred[2*Stride:], lo, hi, dst[2*Stride:])
	addClip(pred[3*Stride:], lo, hi, dst[3*Stride:])
}

func addDCSIMD(p []byte, v int) {
	if v > 255 {
		v = 255
	} else if v < -255 {
		v = -255
	}
	dv := archsimd.BroadcastInt16x8(int16(v))
	lo, hi := widen(load4x4(p))
	store4x4(p, joinHalves(lo.Add(dv).SaturateToUint8(), hi.Add(dv).SaturateToUint8()))
}

// Byte indices that gather zigzag positions 0-7 and 8-15 from the first and
// second half of a block; 0xff selects zero.
var (
	zigzagLo0 = [16]uint8{0, 1, 2, 3, 8, 9, 255, 255, 10, 11, 4, 5, 6, 7, 12, 13}
	zigzagLo1 = [16]uint8{255, 255, 255, 255, 255, 255, 0, 1, 255, 255, 255, 255, 255, 255, 255, 255}
	zigzagHi0 = [16]uint8{255, 255, 255, 255, 255, 255, 255, 255, 14, 15, 255, 255, 255, 255, 255, 255}
	zigzagHi1 = [16]uint8{2, 3, 8, 9, 10, 11, 4, 5, 255, 255, 6, 7, 12, 13, 14, 15}
)

func quantize4SIMD(coeffs, levels *[4]Block, m *Matrix) uint64 {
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
	nz := newNZState()
	var masks [4]blockNZ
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
		masks[b] = nz.block(z0, z1)
	}
	return packNZ4(masks[0], masks[1], masks[2], masks[3])
}

func quantize2SIMD(coeffs, levels *[2]Block, m *Matrix) uint32 {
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
	nz := newNZState()
	var masks [2]blockNZ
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
		masks[b] = nz.block(z0, z1)
	}
	return packNZ2(masks[0], masks[1])
}

func quantizeSIMD(in, out *Block, m *Matrix) uint16 {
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
	return nonZeroMask(z0, z1)
}

func texture2SIMD(p []byte, out *[2]int32) {
	p = p[: 3*Stride+8 : 3*Stride+8]
	s := texturePair(load8Widen(p[0*Stride:]), load8Widen(p[1*Stride:]), load8Widen(p[2*Stride:]), load8Widen(p[3*Stride:]))
	q := s.ConcatAddPairs(s)
	out[0], out[1] = q.Elem(0), q.Elem(1)
}

func texture4SIMD(p []byte, out *[4]int32) {
	p = p[:groupLen:groupLen]
	a0, b0 := widen(load16(p[0*Stride:]))
	a1, b1 := widen(load16(p[1*Stride:]))
	a2, b2 := widen(load16(p[2*Stride:]))
	a3, b3 := widen(load16(p[3*Stride:]))
	texturePair(a0, a1, a2, a3).ConcatAddPairs(texturePair(b0, b1, b2, b3)).StoreArray(out)
}

func texture4ACSIMD(p []byte, out *[4]int32) int32 {
	p = p[:groupLen:groupLen]
	a0, b0 := widen(load16(p[0*Stride:]))
	a1, b1 := widen(load16(p[1*Stride:]))
	a2, b2 := widen(load16(p[2*Stride:]))
	a3, b3 := widen(load16(p[3*Stride:]))
	ta, dcA := texturePairDC(a0, a1, a2, a3)
	tb, dcB := texturePairDC(b0, b1, b2, b3)
	v := ta.ConcatAddPairs(tb)
	v.StoreArray(out)
	return v.ReduceSum() - 38*(dcA+dcB)
}

func texturePairDC(r0, r1, r2, r3 i16x8) (i32x4, int32) {
	r0, r1, r2, r3 = hadamard(r0, r1, r2, r3)
	r0, r1, r2, r3 = transpose4x4(r0, r1, r2, r3)
	r0, r1, r2, r3 = hadamard(r0, r1, r2, r3)
	dc := int32(r0.Elem(0)) + int32(r0.Elem(4))
	s0 := r0.Abs().BitsToInt16().DotProductPairs(archsimd.LoadInt16x8Array(&weights2[0]))
	s1 := r1.Abs().BitsToInt16().DotProductPairs(archsimd.LoadInt16x8Array(&weights2[1]))
	s2 := r2.Abs().BitsToInt16().DotProductPairs(archsimd.LoadInt16x8Array(&weights2[2]))
	s3 := r3.Abs().BitsToInt16().DotProductPairs(archsimd.LoadInt16x8Array(&weights2[3]))
	return s0.Add(s1).Add(s2.Add(s3)), dc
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

func sse2SIMD(a, b []byte, out *[2]int32) {
	a, b = a[:3*Stride+8:3*Stride+8], b[:3*Stride+8:3*Stride+8]
	p01, q01 := load8x2(a[0*Stride:], a[1*Stride:], 0), load8x2(b[0*Stride:], b[1*Stride:], 0)
	p23, q23 := load8x2(a[2*Stride:], a[3*Stride:], 0), load8x2(b[2*Stride:], b[3*Stride:], 0)
	d0, d1 := widen(p01.Max(q01).Sub(p01.Min(q01)))
	d2, d3 := widen(p23.Max(q23).Sub(p23.Min(q23)))
	s := d0.DotProductPairs(d0).Add(d1.DotProductPairs(d1)).Add(d2.DotProductPairs(d2)).Add(d3.DotProductPairs(d3))
	q := s.ConcatAddPairs(s)
	out[0], out[1] = q.Elem(0), q.Elem(1)
}

func fill16SIMD(d *[15*Stride + 16]byte, v byte) {
	w := archsimd.BroadcastUint8x16(v)
	w.StoreArray((*[16]byte)(d[0*Stride:]))
	w.StoreArray((*[16]byte)(d[1*Stride:]))
	w.StoreArray((*[16]byte)(d[2*Stride:]))
	w.StoreArray((*[16]byte)(d[3*Stride:]))
	w.StoreArray((*[16]byte)(d[4*Stride:]))
	w.StoreArray((*[16]byte)(d[5*Stride:]))
	w.StoreArray((*[16]byte)(d[6*Stride:]))
	w.StoreArray((*[16]byte)(d[7*Stride:]))
	w.StoreArray((*[16]byte)(d[8*Stride:]))
	w.StoreArray((*[16]byte)(d[9*Stride:]))
	w.StoreArray((*[16]byte)(d[10*Stride:]))
	w.StoreArray((*[16]byte)(d[11*Stride:]))
	w.StoreArray((*[16]byte)(d[12*Stride:]))
	w.StoreArray((*[16]byte)(d[13*Stride:]))
	w.StoreArray((*[16]byte)(d[14*Stride:]))
	w.StoreArray((*[16]byte)(d[15*Stride:]))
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
		w = w.Mul(high).Add(w.Mul(low).Add(roundLow).ShiftAllRight(8)).Add(roundHigh).ShiftAllRight(8)
		return v.Add(w.BitsToInt16()).Sub(offset).SaturateToUint8()
	}
	n := 0
	for ; len(p) >= 16; p = p[16:] {
		q := (*[16]byte)(p)
		lo, hi := widen(archsimd.LoadUint8x16Array(q).SubSaturated(black))
		joinHalves(expand(lo), expand(hi)).StoreArray(q)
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

var chromaConsts = struct {
	uRG, uB, vRG, vB [8]int16
	round            [4]int32
}{
	uRG:   [8]int16{-9719, -19081, -9719, -19081, -9719, -19081, -9719, -19081},
	uB:    [8]int16{28800, 0, 28800, 0, 28800, 0, 28800, 0},
	vRG:   [8]int16{28800, -24116, 28800, -24116, 28800, -24116, 28800, -24116},
	vB:    [8]int16{-4684, 0, -4684, 0, -4684, 0, -4684, 0},
	round: [4]int32{128<<18 + 1<<17, 128<<18 + 1<<17, 128<<18 + 1<<17, 128<<18 + 1<<17},
}

func rgbaToYUV420SIMD(y0, y1, u, v, r0, r1 []byte) (int, bool) {
	lk := &lumaConsts
	ck := &chromaConsts
	redBlue, green := archsimd.LoadInt16x8Array(&lk.redBlue), archsimd.LoadInt16x8Array(&lk.green)
	roundY := archsimd.LoadInt32x4Array(&lk.round)
	uRG, uB := archsimd.LoadInt16x8Array(&ck.uRG), archsimd.LoadInt16x8Array(&ck.uB)
	vRG, vB := archsimd.LoadInt16x8Array(&ck.vRG), archsimd.LoadInt16x8Array(&ck.vB)
	roundC := archsimd.LoadInt32x4Array(&ck.round)
	low := archsimd.BroadcastUint16x8(255)
	high8 := low.ShiftAllLeft(8)
	low16 := archsimd.BroadcastUint32x4(0xffff)
	alphaAnd := archsimd.BroadcastUint8x16(0xff)

	n := 0
	for ; len(y0) >= 16 && len(y1) >= 16 && len(u) >= 8 && len(v) >= 8 && len(r0) >= 64 && len(r1) >= 64; y0, y1, u, v, r0, r1 = y0[16:], y1[16:], u[8:], v[8:], r0[64:], r1[64:] {
		var lv0, lv1 [4]i32x4
		var rbPair, gPair [4]archsimd.Uint32x4
		for i := range 4 {
			a0 := load16(r0[16*i:])
			a1 := load16(r1[16*i:])
			alphaAnd = alphaAnd.And(a0).And(a1)

			p0, p1 := a0.ReshapeToUint16s(), a1.ReshapeToUint16s()
			rb0, rb1 := p0.And(low), p1.And(low)
			ga0, ga1 := p0.ShiftAllRight(8), p1.ShiftAllRight(8)

			big0 := p0.And(high8).ReshapeToUint32s().ShiftAllLeft(16).ShiftAllRight(9).BitsToInt32()
			lv0[i] = rb0.BitsToInt16().DotProductPairs(redBlue).Add(ga0.BitsToInt16().DotProductPairs(green)).Add(big0).Add(roundY)
			big1 := p1.And(high8).ReshapeToUint32s().ShiftAllLeft(16).ShiftAllRight(9).BitsToInt32()
			lv1[i] = rb1.BitsToInt16().DotProductPairs(redBlue).Add(ga1.BitsToInt16().DotProductPairs(green)).Add(big1).Add(roundY)

			rbS := rb0.Add(rb1).ReshapeToUint64s()
			rbPair[i] = rbS.Add(rbS.ShiftAllRight(32)).ReshapeToUint32s()
			gaS := ga0.Add(ga1).ReshapeToUint64s()
			gPair[i] = gaS.Add(gaS.ShiftAllRight(32)).ReshapeToUint32s()
		}
		lo0 := high16(lv0[0].ToBits(), lv0[1].ToBits()).BitsToInt16()
		hi0 := high16(lv0[2].ToBits(), lv0[3].ToBits()).BitsToInt16()
		joinHalves(lo0.SaturateToUint8(), hi0.SaturateToUint8()).StoreArray((*[16]byte)(y0))

		lo1 := high16(lv1[0].ToBits(), lv1[1].ToBits()).BitsToInt16()
		hi1 := high16(lv1[2].ToBits(), lv1[3].ToBits()).BitsToInt16()
		joinHalves(lo1.SaturateToUint8(), hi1.SaturateToUint8()).StoreArray((*[16]byte)(y1))

		// Combine pairs into two groups of four 2x2 chroma sums.
		rb0 := rbPair[0].InterleaveLo(rbPair[1]).InterleaveLo(rbPair[0].InterleaveHi(rbPair[1]))
		ga0 := gPair[0].InterleaveLo(gPair[1]).InterleaveLo(gPair[0].InterleaveHi(gPair[1]))
		rg0 := rb0.And(low16).Or(ga0.ShiftAllLeft(16)).ReshapeToUint16s().BitsToInt16()
		b0 := rb0.ShiftAllRight(16).ReshapeToUint16s().BitsToInt16()
		u0 := rg0.DotProductPairs(uRG).Add(b0.DotProductPairs(uB)).Add(roundC).ShiftAllRight(18)
		v0 := rg0.DotProductPairs(vRG).Add(b0.DotProductPairs(vB)).Add(roundC).ShiftAllRight(18)

		rb1 := rbPair[2].InterleaveLo(rbPair[3]).InterleaveLo(rbPair[2].InterleaveHi(rbPair[3]))
		ga1 := gPair[2].InterleaveLo(gPair[3]).InterleaveLo(gPair[2].InterleaveHi(gPair[3]))
		rg1 := rb1.And(low16).Or(ga1.ShiftAllLeft(16)).ReshapeToUint16s().BitsToInt16()
		b1 := rb1.ShiftAllRight(16).ReshapeToUint16s().BitsToInt16()
		u1 := rg1.DotProductPairs(uRG).Add(b1.DotProductPairs(uB)).Add(roundC).ShiftAllRight(18)
		v1 := rg1.DotProductPairs(vRG).Add(b1.DotProductPairs(vB)).Add(roundC).ShiftAllRight(18)

		binary.LittleEndian.PutUint64(u, narrow(u0, u1).SaturateToUint8().ReshapeToUint64s().Elem(0))
		binary.LittleEndian.PutUint64(v, narrow(v0, v1).SaturateToUint8().ReshapeToUint64s().Elem(0))
		n += 16
	}
	opaque := alphaAnd.Or(archsimd.BroadcastUint32x4(0x00ffffff).ReshapeToUint8s()).Equal(archsimd.BroadcastUint8x16(0xff)).Not().None()
	return n, opaque
}
