//go:build go1.28 && (arm64 || amd64)

package dsp

import (
	"encoding/binary"
	"simd/archsimd"
)

type (
	i8x16 = archsimd.Int8x16
	u64x2 = archsimd.Uint64x2
)

// load8x2 joins eight bytes of a and eight of b.
func load8x2(a, b []byte) u8x16 {
	var v u64x2
	return v.SetElem(0, binary.LittleEndian.Uint64(a)).SetElem(1, binary.LittleEndian.Uint64(b)).ReshapeToUint8s()
}

func store8x2(a, b []byte, v u8x16) {
	w := v.ReshapeToUint64s()
	binary.LittleEndian.PutUint64(a, w.Elem(0))
	binary.LittleEndian.PutUint64(b, w.Elem(1))
}

func filterRowsSIMD(a, b []byte, stride int, e Edge) {
	a, b = a[:7*stride+8], b[:7*stride+8]
	p3, p2 := load8x2(a, b), load8x2(a[stride:], b[stride:])
	p1, p0 := load8x2(a[2*stride:], b[2*stride:]), load8x2(a[3*stride:], b[3*stride:])
	q0, q1 := load8x2(a[4*stride:], b[4*stride:]), load8x2(a[5*stride:], b[5*stride:])
	q2, q3 := load8x2(a[6*stride:], b[6*stride:]), load8x2(a[7*stride:], b[7*stride:])
	mask, steep := edgeMasks(p3, p2, p1, p0, q0, q1, q2, q3, e)
	if mask.None() {
		return
	}
	if e.Outer {
		p2, p1, p0, q0, q1, q2 = filterOuter(p2, p1, p0, q0, q1, q2, mask, steep)
		store8x2(a[stride:], b[stride:], p2)
		store8x2(a[6*stride:], b[6*stride:], q2)
	} else {
		p1, p0, q0, q1 = filterInner(p1, p0, q0, q1, mask, steep)
	}
	store8x2(a[2*stride:], b[2*stride:], p1)
	store8x2(a[3*stride:], b[3*stride:], p0)
	store8x2(a[4*stride:], b[4*stride:], q0)
	store8x2(a[5*stride:], b[5*stride:], q1)
}

func filterRowSIMD(p []byte, stride int, e Edge) {
	p = p[:7*stride+16]
	p3, p2, p1, p0 := load16(p), load16(p[stride:]), load16(p[2*stride:]), load16(p[3*stride:])
	q0, q1, q2, q3 := load16(p[4*stride:]), load16(p[5*stride:]), load16(p[6*stride:]), load16(p[7*stride:])
	mask, steep := edgeMasks(p3, p2, p1, p0, q0, q1, q2, q3, e)
	if mask.None() {
		return
	}
	if e.Outer {
		p2, p1, p0, q0, q1, q2 = filterOuter(p2, p1, p0, q0, q1, q2, mask, steep)
		p2.StoreArray((*[16]byte)(p[stride:]))
		q2.StoreArray((*[16]byte)(p[6*stride:]))
	} else {
		p1, p0, q0, q1 = filterInner(p1, p0, q0, q1, mask, steep)
	}
	p1.StoreArray((*[16]byte)(p[2*stride:]))
	p0.StoreArray((*[16]byte)(p[3*stride:]))
	q0.StoreArray((*[16]byte)(p[4*stride:]))
	q1.StoreArray((*[16]byte)(p[5*stride:]))
}

func filterColumnsSIMD(a, b []byte, stride int, e Edge) {
	a, b = a[:7*stride+8], b[:7*stride+8]
	r0, r1 := load8x2(a, b), load8x2(a[stride:], b[stride:])
	r2, r3 := load8x2(a[2*stride:], b[2*stride:]), load8x2(a[3*stride:], b[3*stride:])
	r4, r5 := load8x2(a[4*stride:], b[4*stride:]), load8x2(a[5*stride:], b[5*stride:])
	r6, r7 := load8x2(a[6*stride:], b[6*stride:]), load8x2(a[7*stride:], b[7*stride:])
	p3, p2, p1, p0, q0, q1, q2, q3 := transpose8x8x2(r0, r1, r2, r3, r4, r5, r6, r7)
	mask, steep := edgeMasks(p3, p2, p1, p0, q0, q1, q2, q3, e)
	if mask.None() {
		return
	}
	if e.Outer {
		p2, p1, p0, q0, q1, q2 = filterOuter(p2, p1, p0, q0, q1, q2, mask, steep)
	} else {
		p1, p0, q0, q1 = filterInner(p1, p0, q0, q1, mask, steep)
	}
	r0, r1, r2, r3, r4, r5, r6, r7 = transpose8x8x2(p3, p2, p1, p0, q0, q1, q2, q3)
	store8x2(a, b, r0)
	store8x2(a[stride:], b[stride:], r1)
	store8x2(a[2*stride:], b[2*stride:], r2)
	store8x2(a[3*stride:], b[3*stride:], r3)
	store8x2(a[4*stride:], b[4*stride:], r4)
	store8x2(a[5*stride:], b[5*stride:], r5)
	store8x2(a[6*stride:], b[6*stride:], r6)
	store8x2(a[7*stride:], b[7*stride:], r7)
}

// transpose8x8x2 transposes the 8x8 matrices in the low and high halves.
func transpose8x8x2(r0, r1, r2, r3, r4, r5, r6, r7 u8x16) (c0, c1, c2, c3, c4, c5, c6, c7 u8x16) {
	// The low halves, then the high ones, of rows four apart, and so on.
	a0, a1, a2, a3 := r0.InterleaveLo(r4), r1.InterleaveLo(r5), r2.InterleaveLo(r6), r3.InterleaveLo(r7)
	b0, b1, b2, b3 := r0.InterleaveHi(r4), r1.InterleaveHi(r5), r2.InterleaveHi(r6), r3.InterleaveHi(r7)
	d0, d1, d2, d3 := a0.InterleaveLo(a2), a0.InterleaveHi(a2), a1.InterleaveLo(a3), a1.InterleaveHi(a3)
	e0, e1, e2, e3 := b0.InterleaveLo(b2), b0.InterleaveHi(b2), b1.InterleaveLo(b3), b1.InterleaveHi(b3)
	f0, f1 := d0.InterleaveLo(d2).ReshapeToUint64s(), d0.InterleaveHi(d2).ReshapeToUint64s()
	f2, f3 := d1.InterleaveLo(d3).ReshapeToUint64s(), d1.InterleaveHi(d3).ReshapeToUint64s()
	g0, g1 := e0.InterleaveLo(e2).ReshapeToUint64s(), e0.InterleaveHi(e2).ReshapeToUint64s()
	g2, g3 := e1.InterleaveLo(e3).ReshapeToUint64s(), e1.InterleaveHi(e3).ReshapeToUint64s()
	return f0.InterleaveLo(g0).ReshapeToUint8s(), f0.InterleaveHi(g0).ReshapeToUint8s(),
		f1.InterleaveLo(g1).ReshapeToUint8s(), f1.InterleaveHi(g1).ReshapeToUint8s(),
		f2.InterleaveLo(g2).ReshapeToUint8s(), f2.InterleaveHi(g2).ReshapeToUint8s(),
		f3.InterleaveLo(g3).ReshapeToUint8s(), f3.InterleaveHi(g3).ReshapeToUint8s()
}

func absDiff16(a, b u8x16) u8x16 { return a.Max(b).Sub(a.Min(b)) }

// edgeMasks tells where to filter, and where the samples next to the edge
// differ enough for the weaker filter.
func edgeMasks(p3, p2, p1, p0, q0, q1, q2, q3 u8x16, e Edge) (mask, steep archsimd.Mask8x16) {
	var zero u8x16
	dp, dq := absDiff16(p1, p0), absDiff16(q1, q0)
	near := dp.Max(dq)
	side := absDiff16(p3, p2).Max(absDiff16(p2, p1)).Max(absDiff16(q3, q2)).Max(absDiff16(q2, q1)).Max(near)
	// 4*x+y <= 2*limit+1 is the same as 2*x+y/2 <= limit.
	x := absDiff16(p0, q0)
	low7 := archsimd.BroadcastUint8x16(0x7f)
	half := absDiff16(p1, q1).ReshapeToUint16s().ShiftAllRight(1).ReshapeToUint8s().And(low7)
	across := x.AddSaturated(x).AddSaturated(half)
	over := across.SubSaturated(archsimd.BroadcastUint8x16(e.Limit)).
		Or(side.SubSaturated(archsimd.BroadcastUint8x16(e.Interior)))
	mask = over.Equal(zero)
	steep = near.SubSaturated(archsimd.BroadcastUint8x16(e.Variance)).Equal(zero).Not()
	return
}

// Signed arithmetic saturates where the filter clamps samples to 0 and 255.
func toSigned(v u8x16) i8x16   { return v.Xor(archsimd.BroadcastUint8x16(0x80)).BitsToInt8() }
func fromSigned(v i8x16) u8x16 { return v.ToBits().Xor(archsimd.BroadcastUint8x16(0x80)) }

func filterInner(p1, p0, q0, q1 u8x16, mask, steep archsimd.Mask8x16) (_, _, _, _ u8x16) {
	sp1, sp0, sq0, sq1 := toSigned(p1), toSigned(p0), toSigned(q0), toSigned(q1)
	m, st := mask.ToInt8x16(), steep.ToInt8x16()
	d := sq0.SubSaturated(sp0)
	a := sp1.SubSaturated(sq1).And(st).AddSaturated(d).AddSaturated(d).AddSaturated(d).And(m)
	a1 := shiftRight3(a.AddSaturated(archsimd.BroadcastInt8x16(4)))
	a2 := shiftRight3(a.AddSaturated(archsimd.BroadcastInt8x16(3)))
	// (a1+1)>>1, by way of the unsigned average with 128.
	a3 := fromSigned(a1).Average(archsimd.BroadcastUint8x16(0x80))
	flat := toSigned(a3).AndNot(st)
	return fromSigned(sp1.AddSaturated(flat)), fromSigned(sp0.AddSaturated(a2)),
		fromSigned(sq0.SubSaturated(a1)), fromSigned(sq1.SubSaturated(flat))
}

func filterOuter(p2, p1, p0, q0, q1, q2 u8x16, mask, steep archsimd.Mask8x16) (_, _, _, _, _, _ u8x16) {
	sp2, sp1, sp0 := toSigned(p2), toSigned(p1), toSigned(p0)
	sq0, sq1, sq2 := toSigned(q0), toSigned(q1), toSigned(q2)
	m, st := mask.ToInt8x16(), steep.ToInt8x16()
	d := sq0.SubSaturated(sp0)
	a := sp1.SubSaturated(sq1).AddSaturated(d).AddSaturated(d).AddSaturated(d).And(m)
	weak := a.And(st)
	sp0 = sp0.AddSaturated(shiftRight3(weak.AddSaturated(archsimd.BroadcastInt8x16(3))))
	sq0 = sq0.SubSaturated(shiftRight3(weak.AddSaturated(archsimd.BroadcastInt8x16(4))))

	flat := a.AndNot(st)
	lo, hi := flat.ExtendToInt16(), flat.HiToLo().ExtendToInt16()
	lo9, hi9 := lo.ShiftAllLeft(3).Add(lo), hi.ShiftAllLeft(3).Add(hi)
	round := archsimd.BroadcastInt16x8(63)
	lo, hi = lo9.Add(round), hi9.Add(round)
	a3 := narrow8(lo.ShiftAllRight(7), hi.ShiftAllRight(7))
	lo, hi = lo.Add(lo9), hi.Add(hi9)
	a2 := narrow8(lo.ShiftAllRight(7), hi.ShiftAllRight(7))
	lo, hi = lo.Add(lo9), hi.Add(hi9)
	a1 := narrow8(lo.ShiftAllRight(7), hi.ShiftAllRight(7))
	return fromSigned(sp2.AddSaturated(a3)), fromSigned(sp1.AddSaturated(a2)), fromSigned(sp0.AddSaturated(a1)),
		fromSigned(sq0.SubSaturated(a1)), fromSigned(sq1.SubSaturated(a2)), fromSigned(sq2.SubSaturated(a3))
}

// narrow8 joins values that fit in eight bits.
func narrow8(lo, hi i16x8) i8x16 {
	return lo.TruncToInt8().ToBits().ReshapeToUint64s().InterleaveLo(hi.TruncToInt8().ToBits().ReshapeToUint64s()).ReshapeToUint8s().BitsToInt8()
}
