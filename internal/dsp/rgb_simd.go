//go:build go1.28 && (arm64 || amd64)

package dsp

import "simd/archsimd"

func loadU16(p []uint16) u16x8 { return archsimd.LoadUint16x8Array((*[8]uint16)(p)) }

func blendChromaSIMD(dst []uint16, near, far []byte) int {
	n := 0
	for ; n+16 <= len(near); n += 16 {
		a0, a1 := widen(load16(near[n:]))
		b0, b1 := widen(load16(far[n:]))
		a0.Add(a0).Add(a0).Add(b0).ToBits().StoreArray((*[8]uint16)(dst[n:]))
		a1.Add(a1).Add(a1).Add(b1).ToBits().StoreArray((*[8]uint16)(dst[n+8:]))
	}
	return n
}

// yuvToNRGBASIMD converts whole vectors and returns the number of pixels done.
func yuvToNRGBASIMD(dst, y []byte, u, v []uint16, alpha []byte) int {
	var zero u8x16
	ky, kvr := archsimd.BroadcastUint16x8(19077), archsimd.BroadcastUint16x8(26149)
	kug, kvg := archsimd.BroadcastUint16x8(6419), archsimd.BroadcastUint16x8(13320)
	kub := archsimd.BroadcastUint16x8(33050)
	offR, offG := archsimd.BroadcastInt16x8(14234), archsimd.BroadcastInt16x8(8708)
	offB := archsimd.BroadcastUint16x8(17685)
	round := archsimd.BroadcastUint16x8(8)
	low, top := archsimd.BroadcastInt16x8(0), archsimd.BroadcastInt16x8(255)
	topB := archsimd.BroadcastUint16x8(255)
	a := [2]u16x8{topB.ShiftAllLeft(8), topB.ShiftAllLeft(8)}

	// upsample returns 16 samples times 256.
	upsample := func(p []uint16) (lo, hi u16x8) {
		near := loadU16(p[1:])
		near = near.Add(near).Add(near).Add(round)
		even := near.Add(loadU16(p)).ShiftAllRight(4).ShiftAllLeft(8)
		odd := near.Add(loadU16(p[2:])).ShiftAllRight(4).ShiftAllLeft(8)
		return even.InterleaveLo(odd), even.InterleaveHi(odd)
	}
	n := 0
	for ; n+16 <= len(y); n += 16 {
		// Zeros below the samples multiply them by 256.
		s := load16(y[n:])
		var l, cu, cv [2]u16x8
		l[0], l[1] = zero.InterleaveLo(s).ReshapeToUint16s(), zero.InterleaveHi(s).ReshapeToUint16s()
		cu[0], cu[1] = upsample(u[n/2:][:10])
		cv[0], cv[1] = upsample(v[n/2:][:10])
		if alpha != nil {
			s := load16(alpha[n:])
			a[0], a[1] = zero.InterleaveLo(s).ReshapeToUint16s(), zero.InterleaveHi(s).ReshapeToUint16s()
		}
		out := dst[4*n:][:64]
		for i := range 2 {
			l := mulHighU(l[i], ky)
			// Sums may wrap, but the results fit. That of blue needs all 16 bits.
			r := l.Add(mulHighU(cv[i], kvr)).BitsToInt16().Sub(offR).ShiftAllRight(6).Max(low).Min(top).ToBits()
			g := l.Sub(mulHighU(cu[i], kug)).Sub(mulHighU(cv[i], kvg)).BitsToInt16().Add(offG).ShiftAllRight(6).Max(low).Min(top).ToBits()
			b := l.Add(mulHighU(cu[i], kub)).SubSaturated(offB).ShiftAllRight(6).Min(topB)
			rg, ba := r.Or(g.ShiftAllLeft(8)), b.Or(a[i])
			rg.InterleaveLo(ba).ReshapeToUint8s().StoreArray((*[16]byte)(out[32*i:]))
			rg.InterleaveHi(ba).ReshapeToUint8s().StoreArray((*[16]byte)(out[32*i+16:]))
		}
	}
	return n
}
