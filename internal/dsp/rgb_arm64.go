//go:build go1.28

package dsp

import "simd/archsimd"

// yuvToNRGBASIMD converts whole vectors and returns the number of pixels done.
func yuvToNRGBASIMD(dst, y []byte, u, v []uint16, alpha []byte) int {
	var zero u8x16
	// Products of samples with factors of 16 bits lose their lowest 8 bits. Those
	// of the high and the low byte of the factor fit 16 bits. For example, 19077
	// is 74*256+133.
	mul := func(k uint16) u16x8 { return archsimd.BroadcastUint16x8(k) }
	yHigh, yLow := mul(19077>>8), mul(19077&255)
	vrHigh, vrLow := mul(26149>>8), mul(26149&255)
	ugHigh, ugLow := mul(6419>>8), mul(6419&255)
	vgHigh := mul(13320 >> 8) // the low byte is 8
	ubHigh, ubLow := mul(33050>>8), mul(33050&255)
	offR, offG := archsimd.BroadcastInt16x8(14234), archsimd.BroadcastInt16x8(8708)
	offB := archsimd.BroadcastUint16x8(17685)
	three, round := mul(3), mul(8)
	opaque := archsimd.BroadcastUint8x16(255)

	// Go does not inline functions as large as the steps below, so they are
	// written out for both halves.
	n := 0
	for ; n+16 <= len(y); n += 16 {
		p, q := (*[10]uint16)(u[n/2:]), (*[10]uint16)(v[n/2:])

		// Upsample chroma.
		near := loadU16(p[1:]).MulAdd(three, round)
		even := near.Add(loadU16(p[0:])).ShiftAllRight(4)
		odd := near.Add(loadU16(p[2:])).ShiftAllRight(4)
		u0, u1 := even.InterleaveLo(odd), even.InterleaveHi(odd)
		near = loadU16(q[1:]).MulAdd(three, round)
		even = near.Add(loadU16(q[0:])).ShiftAllRight(4)
		odd = near.Add(loadU16(q[2:])).ShiftAllRight(4)
		v0, v1 := even.InterleaveLo(odd), even.InterleaveHi(odd)

		s := load16(y[n:])
		l0, l1 := s.InterleaveLo(zero).ReshapeToUint16s(), s.InterleaveHi(zero).ReshapeToUint16s()
		l0 = l0.MulAdd(yHigh, l0.Mul(yLow).ShiftAllRight(8))
		l1 = l1.MulAdd(yHigh, l1.Mul(yLow).ShiftAllRight(8))

		// Sums may wrap, but the results fit. That of blue needs all 16 bits.
		r0 := v0.MulAdd(vrHigh, v0.Mul(vrLow).ShiftAllRight(8).Add(l0)).BitsToInt16().Sub(offR).ShiftAllRight(6)
		r1 := v1.MulAdd(vrHigh, v1.Mul(vrLow).ShiftAllRight(8).Add(l1)).BitsToInt16().Sub(offR).ShiftAllRight(6)
		g0 := u0.MulAdd(ugHigh, v0.MulAdd(vgHigh, v0.ShiftAllRight(5).Add(u0.Mul(ugLow).ShiftAllRight(8))))
		g1 := u1.MulAdd(ugHigh, v1.MulAdd(vgHigh, v1.ShiftAllRight(5).Add(u1.Mul(ugLow).ShiftAllRight(8))))
		b0 := u0.MulAdd(ubHigh, u0.Mul(ubLow).ShiftAllRight(8).Add(l0)).SubSaturated(offB).ShiftAllRight(6).BitsToInt16()
		b1 := u1.MulAdd(ubHigh, u1.Mul(ubLow).ShiftAllRight(8).Add(l1)).SubSaturated(offB).ShiftAllRight(6).BitsToInt16()
		g0, g1 = l0.Sub(g0), l1.Sub(g1)
		a0, a1 := opaque, opaque
		if alpha != nil {
			a0 = load16(alpha[n:])
			a1 = a0.HiToLo()
		}
		out := (*[64]byte)(dst[4*n:])
		rg := r0.SaturateToUint8().InterleaveLo(g0.BitsToInt16().Add(offG).ShiftAllRight(6).SaturateToUint8()).ReshapeToUint16s()
		ba := b0.SaturateToUint8().InterleaveLo(a0).ReshapeToUint16s()
		rg.InterleaveLo(ba).ReshapeToUint8s().StoreArray((*[16]byte)(out[0:]))
		rg.InterleaveHi(ba).ReshapeToUint8s().StoreArray((*[16]byte)(out[16:]))
		rg = r1.SaturateToUint8().InterleaveLo(g1.BitsToInt16().Add(offG).ShiftAllRight(6).SaturateToUint8()).ReshapeToUint16s()
		ba = b1.SaturateToUint8().InterleaveLo(a1).ReshapeToUint16s()
		rg.InterleaveLo(ba).ReshapeToUint8s().StoreArray((*[16]byte)(out[32:]))
		rg.InterleaveHi(ba).ReshapeToUint8s().StoreArray((*[16]byte)(out[48:]))
	}
	return n
}

func blendChromaSIMD(dst []uint16, near, far []byte) int {
	var zero u8x16
	three := archsimd.BroadcastUint16x8(3)
	n := 0
	for ; n+16 <= len(near); n += 16 {
		a, b, out := load16(near[n:]), load16(far[n:]), (*[16]uint16)(dst[n:])
		a.InterleaveLo(zero).ReshapeToUint16s().MulAdd(three, b.InterleaveLo(zero).ReshapeToUint16s()).StoreArray((*[8]uint16)(out[:8]))
		a.InterleaveHi(zero).ReshapeToUint16s().MulAdd(three, b.InterleaveHi(zero).ReshapeToUint16s()).StoreArray((*[8]uint16)(out[8:]))
	}
	return n
}
