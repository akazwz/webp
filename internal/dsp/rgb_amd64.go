//go:build go1.28

package dsp

import "simd/archsimd"

// A byteFactor multiplies samples. Go only offers the instruction for the high
// halves of 16-bit products as an experiment, but as the samples have eight
// bits, x*k>>8 is x*(k>>8) + x*(k&255)>>8, where all products fit in 16 bits.
type byteFactor struct{ hi, lo [16]uint16 }

func newByteFactor(k uint16) byteFactor { return byteFactor{repeat(k >> 8), repeat(k & 255)} }

// mul returns x*k>>8.
func (f *byteFactor) mul(x archsimd.Uint16x16) archsimd.Uint16x16 {
	return x.Mul(archsimd.LoadUint16x16Array(&f.hi)).Add(x.Mul(archsimd.LoadUint16x16Array(&f.lo)).ShiftAllRight(8))
}

func repeat(v uint16) (r [16]uint16) {
	for i := range r {
		r[i] = v
	}
	return
}

type yuvConsts struct {
	y, vr, ub, ug    byteFactor
	vg               [16]uint16
	offR, offG, offB [16]uint16
	round            [16]uint16
}

// The constants of yuvToNRGBASIMD are too many for the registers, so
// instructions take them from memory. The compiler does so for vectors that are
// used once, hence the second copy.
var yuvEven, yuvOdd = newYUVConsts(), newYUVConsts()

func newYUVConsts() yuvConsts {
	return yuvConsts{
		newByteFactor(19077), newByteFactor(26149), newByteFactor(33050), newByteFactor(6419),
		repeat(13320 >> 8),
		repeat(14234), repeat(8708), repeat(17685),
		repeat(8),
	}
}

// yuvToNRGBASIMD converts most pixels and returns how many. It needs at least 32
// and leaves at most one.
func yuvToNRGBASIMD(dst, y []byte, u, v []uint16, alpha []byte) int {
	if len(y) < 32 {
		return 0
	}
	k, k1 := &yuvEven, &yuvOdd
	top := archsimd.BroadcastUint16x16(255)
	if alpha != nil {
		alpha = alpha[:len(y)]
	}

	// Pixels of even and odd columns are in separate vectors. That spares moving
	// samples between lanes: a chroma sample is the closest one for a pixel of
	// each. The limits of capacity save instructions for the case that it is zero.
	for n := 0; ; {
		c := n >> 1
		p, q := (*[18]uint16)(u[c:c+18:c+18]), (*[18]uint16)(v[c:c+18:c+18])
		near := archsimd.LoadUint16x16Array((*[16]uint16)(p[1:]))
		near = near.Add(near).Add(near).Add(archsimd.LoadUint16x16Array(&k.round))
		u0 := near.Add(archsimd.LoadUint16x16Array((*[16]uint16)(p[0:]))).ShiftAllRight(4)
		u1 := near.Add(archsimd.LoadUint16x16Array((*[16]uint16)(p[2:]))).ShiftAllRight(4)
		near = archsimd.LoadUint16x16Array((*[16]uint16)(q[1:]))
		near = near.Add(near).Add(near).Add(archsimd.LoadUint16x16Array(&k1.round))
		v0 := near.Add(archsimd.LoadUint16x16Array((*[16]uint16)(q[0:]))).ShiftAllRight(4)
		v1 := near.Add(archsimd.LoadUint16x16Array((*[16]uint16)(q[2:]))).ShiftAllRight(4)
		luma := archsimd.LoadUint8x32Array((*[32]byte)(y[n : n+32 : n+32])).ReshapeToUint16s()

		// Sums fit in 16 bits without a sign. Saturation replaces negative results
		// with zero. 13320 is 52*256 + 8, and x*8>>8 is x>>5.
		l := k.y.mul(luma.And(top))
		r0 := l.Add(k.vr.mul(v0)).SubSaturated(archsimd.LoadUint16x16Array(&k.offR)).ShiftAllRight(6).Min(top)
		b0 := l.Add(k.ub.mul(u0)).SubSaturated(archsimd.LoadUint16x16Array(&k.offB)).ShiftAllRight(6).Min(top)
		g0 := l.Add(archsimd.LoadUint16x16Array(&k.offG)).SubSaturated(
			k.ug.mul(u0).Add(v0.Mul(archsimd.LoadUint16x16Array(&k.vg))).Add(v0.ShiftAllRight(5))).ShiftAllRight(6).Min(top)
		l = k1.y.mul(luma.ShiftAllRight(8))
		r1 := l.Add(k1.vr.mul(v1)).SubSaturated(archsimd.LoadUint16x16Array(&k1.offR)).ShiftAllRight(6).Min(top)
		b1 := l.Add(k1.ub.mul(u1)).SubSaturated(archsimd.LoadUint16x16Array(&k1.offB)).ShiftAllRight(6).Min(top)
		g1 := l.Add(archsimd.LoadUint16x16Array(&k1.offG)).SubSaturated(
			k1.ug.mul(u1).Add(v1.Mul(archsimd.LoadUint16x16Array(&k1.vg))).Add(v1.ShiftAllRight(5))).ShiftAllRight(6).Min(top)

		r := r0.Or(r1.ShiftAllLeft(8)).ReshapeToUint8s()
		g := g0.Or(g1.ShiftAllLeft(8)).ReshapeToUint8s()
		b := b0.Or(b1.ShiftAllLeft(8)).ReshapeToUint8s()
		a := archsimd.BroadcastUint8x32(255)
		if alpha != nil {
			a = archsimd.LoadUint8x32Array((*[32]byte)(alpha[n : n+32 : n+32]))
		}
		out := (*[128]byte)(dst[4*n : 4*n+128 : 4*n+128])
		rg0, rg1 := r.InterleaveLo(g).ReshapeToUint16s(), r.InterleaveHi(g).ReshapeToUint16s()
		ba0, ba1 := b.InterleaveLo(a).ReshapeToUint16s(), b.InterleaveHi(a).ReshapeToUint16s()
		rg0.InterleaveLo(ba0).ReshapeToUint8s().StoreArray((*[32]byte)(out[0:]))
		rg0.InterleaveHi(ba0).ReshapeToUint8s().StoreArray((*[32]byte)(out[32:]))
		rg1.InterleaveLo(ba1).ReshapeToUint8s().StoreArray((*[32]byte)(out[64:]))
		rg1.InterleaveHi(ba1).ReshapeToUint8s().StoreArray((*[32]byte)(out[96:]))
		if n += 32; n+32 > len(y) {
			if n >= len(y)&^1 {
				return min(n, len(y))
			}
			n = len(y)&^1 - 32 // once more, partly over the same pixels
		}
	}
}

// blendChromaSIMD stores 3*near + far and returns the number of samples done.
func blendChromaSIMD(dst []uint16, near, far []byte) int {
	far, dst = far[:len(near)], dst[:len(near)]
	blend := func(d *[16]uint16, near, far *[16]byte) {
		a := archsimd.LoadUint8x16Array(near).Enlarge().ExtendToUint16()
		b := archsimd.LoadUint8x16Array(far).Enlarge().ExtendToUint16()
		a.Add(a).Add(a).Add(b).StoreArray(d)
	}
	n := 0
	for ; n+32 <= len(near); n += 32 {
		p, q := (*[32]byte)(near[n:n+32:n+32]), (*[32]byte)(far[n:n+32:n+32])
		d := (*[32]uint16)(dst[n : n+32 : n+32])
		blend((*[16]uint16)(d[:16]), (*[16]byte)(p[:16]), (*[16]byte)(q[:16]))
		blend((*[16]uint16)(d[16:]), (*[16]byte)(p[16:]), (*[16]byte)(q[16:]))
	}
	for ; n+16 <= len(near); n += 16 {
		blend((*[16]uint16)(dst[n:n+16:n+16]), (*[16]byte)(near[n:n+16:n+16]), (*[16]byte)(far[n:n+16:n+16]))
	}
	return n
}
