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

// The following functions access samples at offset o. Slices of constant
// capacity spare the code that keeps empty ones from pointing past their array.

func loadAt(p []byte, o int) u8x16 {
	return archsimd.LoadUint8x16Array((*[16]byte)(p[o : o+16 : o+16]))
}

func storeAt(p []byte, o int, v u8x16) { v.StoreArray((*[16]byte)(p[o : o+16 : o+16])) }

// load8x2 joins eight bytes of a and eight of b.
func load8x2(a, b []byte, o int) u8x16 {
	var v u64x2
	return v.SetElem(0, binary.LittleEndian.Uint64(a[o:o+8:o+8])).
		SetElem(1, binary.LittleEndian.Uint64(b[o:o+8:o+8])).ReshapeToUint8s()
}

func store8x2(a, b []byte, o int, v u8x16) {
	w := v.ReshapeToUint64s()
	binary.LittleEndian.PutUint64(a[o:o+8:o+8], w.Elem(0))
	binary.LittleEndian.PutUint64(b[o:o+8:o+8], w.Elem(1))
}

func filterRowsSIMD(a, b []byte, stride int, e Edge) {
	a, b = a[:7*stride+8], b[:7*stride+8]
	p3, p2 := load8x2(a, b, 0), load8x2(a, b, stride)
	p1, p0 := load8x2(a, b, 2*stride), load8x2(a, b, 3*stride)
	q0, q1 := load8x2(a, b, 4*stride), load8x2(a, b, 5*stride)
	q2, q3 := load8x2(a, b, 6*stride), load8x2(a, b, 7*stride)
	mask, steep := edgeMasks(p3, p2, p1, p0, q0, q1, q2, q3, e)
	if mask.None() {
		return
	}
	if e.Outer {
		p2, p1, p0, q0, q1, q2 = filterOuter(p2, p1, p0, q0, q1, q2, mask, steep)
		store8x2(a, b, stride, p2)
		store8x2(a, b, 6*stride, q2)
	} else {
		p1, p0, q0, q1 = filterInner(p1, p0, q0, q1, mask, steep)
	}
	store8x2(a, b, 2*stride, p1)
	store8x2(a, b, 3*stride, p0)
	store8x2(a, b, 4*stride, q0)
	store8x2(a, b, 5*stride, q1)
}

func filterRowSIMD(p []byte, stride int, e Edge) {
	p = p[:7*stride+16]
	p3, p2, p1, p0 := loadAt(p, 0), loadAt(p, stride), loadAt(p, 2*stride), loadAt(p, 3*stride)
	q0, q1, q2, q3 := loadAt(p, 4*stride), loadAt(p, 5*stride), loadAt(p, 6*stride), loadAt(p, 7*stride)
	mask, steep := edgeMasks(p3, p2, p1, p0, q0, q1, q2, q3, e)
	if mask.None() {
		return
	}
	if e.Outer {
		p2, p1, p0, q0, q1, q2 = filterOuter(p2, p1, p0, q0, q1, q2, mask, steep)
		storeAt(p, stride, p2)
		storeAt(p, 6*stride, q2)
	} else {
		p1, p0, q0, q1 = filterInner(p1, p0, q0, q1, mask, steep)
	}
	storeAt(p, 2*stride, p1)
	storeAt(p, 3*stride, p0)
	storeAt(p, 4*stride, q0)
	storeAt(p, 5*stride, q1)
}

func filterColumnsSIMD(a, b []byte, stride int, e Edge) {
	a, b = a[:7*stride+8], b[:7*stride+8]
	r0, r1 := load8x2(a, b, 0), load8x2(a, b, stride)
	r2, r3 := load8x2(a, b, 2*stride), load8x2(a, b, 3*stride)
	r4, r5 := load8x2(a, b, 4*stride), load8x2(a, b, 5*stride)
	r6, r7 := load8x2(a, b, 6*stride), load8x2(a, b, 7*stride)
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
	store8x2(a, b, 0, r0)
	store8x2(a, b, stride, r1)
	store8x2(a, b, 2*stride, r2)
	store8x2(a, b, 3*stride, r3)
	store8x2(a, b, 4*stride, r4)
	store8x2(a, b, 5*stride, r5)
	store8x2(a, b, 6*stride, r6)
	store8x2(a, b, 7*stride, r7)
}

// filterInnerColumnsSIMD transposes the block, by interleaving the rows of the
// upper half with those of the lower half four times, and back. In between, the
// edges are filtered like horizontal ones.
func filterInnerColumnsSIMD(p []byte, stride int, e Edge) {
	p = p[:15*stride+16]
	r0 := loadAt(p, 0)
	r1 := loadAt(p, stride)
	r2 := loadAt(p, 2*stride)
	r3 := loadAt(p, 3*stride)
	r4 := loadAt(p, 4*stride)
	r5 := loadAt(p, 5*stride)
	r6 := loadAt(p, 6*stride)
	r7 := loadAt(p, 7*stride)
	r8 := loadAt(p, 8*stride)
	r9 := loadAt(p, 9*stride)
	r10 := loadAt(p, 10*stride)
	r11 := loadAt(p, 11*stride)
	r12 := loadAt(p, 12*stride)
	r13 := loadAt(p, 13*stride)
	r14 := loadAt(p, 14*stride)
	r15 := loadAt(p, 15*stride)
	var c, t [16]u8x16
	t[0], t[1] = r0.InterleaveLo(r8), r0.InterleaveHi(r8)
	t[2], t[3] = r1.InterleaveLo(r9), r1.InterleaveHi(r9)
	t[4], t[5] = r2.InterleaveLo(r10), r2.InterleaveHi(r10)
	t[6], t[7] = r3.InterleaveLo(r11), r3.InterleaveHi(r11)
	t[8], t[9] = r4.InterleaveLo(r12), r4.InterleaveHi(r12)
	t[10], t[11] = r5.InterleaveLo(r13), r5.InterleaveHi(r13)
	t[12], t[13] = r6.InterleaveLo(r14), r6.InterleaveHi(r14)
	t[14], t[15] = r7.InterleaveLo(r15), r7.InterleaveHi(r15)
	c[0], c[1] = t[0].InterleaveLo(t[8]), t[0].InterleaveHi(t[8])
	c[2], c[3] = t[1].InterleaveLo(t[9]), t[1].InterleaveHi(t[9])
	c[4], c[5] = t[2].InterleaveLo(t[10]), t[2].InterleaveHi(t[10])
	c[6], c[7] = t[3].InterleaveLo(t[11]), t[3].InterleaveHi(t[11])
	c[8], c[9] = t[4].InterleaveLo(t[12]), t[4].InterleaveHi(t[12])
	c[10], c[11] = t[5].InterleaveLo(t[13]), t[5].InterleaveHi(t[13])
	c[12], c[13] = t[6].InterleaveLo(t[14]), t[6].InterleaveHi(t[14])
	c[14], c[15] = t[7].InterleaveLo(t[15]), t[7].InterleaveHi(t[15])
	t[0], t[1] = c[0].InterleaveLo(c[8]), c[0].InterleaveHi(c[8])
	t[2], t[3] = c[1].InterleaveLo(c[9]), c[1].InterleaveHi(c[9])
	t[4], t[5] = c[2].InterleaveLo(c[10]), c[2].InterleaveHi(c[10])
	t[6], t[7] = c[3].InterleaveLo(c[11]), c[3].InterleaveHi(c[11])
	t[8], t[9] = c[4].InterleaveLo(c[12]), c[4].InterleaveHi(c[12])
	t[10], t[11] = c[5].InterleaveLo(c[13]), c[5].InterleaveHi(c[13])
	t[12], t[13] = c[6].InterleaveLo(c[14]), c[6].InterleaveHi(c[14])
	t[14], t[15] = c[7].InterleaveLo(c[15]), c[7].InterleaveHi(c[15])
	c[0], c[1] = t[0].InterleaveLo(t[8]), t[0].InterleaveHi(t[8])
	c[2], c[3] = t[1].InterleaveLo(t[9]), t[1].InterleaveHi(t[9])
	c[4], c[5] = t[2].InterleaveLo(t[10]), t[2].InterleaveHi(t[10])
	c[6], c[7] = t[3].InterleaveLo(t[11]), t[3].InterleaveHi(t[11])
	c[8], c[9] = t[4].InterleaveLo(t[12]), t[4].InterleaveHi(t[12])
	c[10], c[11] = t[5].InterleaveLo(t[13]), t[5].InterleaveHi(t[13])
	c[12], c[13] = t[6].InterleaveLo(t[14]), t[6].InterleaveHi(t[14])
	c[14], c[15] = t[7].InterleaveLo(t[15]), t[7].InterleaveHi(t[15])
	changed := false
	for i := 0; i < 12; i += 4 {
		v := (*[8]u8x16)(c[i:])
		mask, steep := edgeMasks(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], e)
		if mask.None() {
			continue
		}
		v[2], v[3], v[4], v[5] = filterInner(v[2], v[3], v[4], v[5], mask, steep)
		changed = true
	}
	if !changed {
		return
	}
	t[0], t[1] = c[0].InterleaveLo(c[8]), c[0].InterleaveHi(c[8])
	t[2], t[3] = c[1].InterleaveLo(c[9]), c[1].InterleaveHi(c[9])
	t[4], t[5] = c[2].InterleaveLo(c[10]), c[2].InterleaveHi(c[10])
	t[6], t[7] = c[3].InterleaveLo(c[11]), c[3].InterleaveHi(c[11])
	t[8], t[9] = c[4].InterleaveLo(c[12]), c[4].InterleaveHi(c[12])
	t[10], t[11] = c[5].InterleaveLo(c[13]), c[5].InterleaveHi(c[13])
	t[12], t[13] = c[6].InterleaveLo(c[14]), c[6].InterleaveHi(c[14])
	t[14], t[15] = c[7].InterleaveLo(c[15]), c[7].InterleaveHi(c[15])
	c[0], c[1] = t[0].InterleaveLo(t[8]), t[0].InterleaveHi(t[8])
	c[2], c[3] = t[1].InterleaveLo(t[9]), t[1].InterleaveHi(t[9])
	c[4], c[5] = t[2].InterleaveLo(t[10]), t[2].InterleaveHi(t[10])
	c[6], c[7] = t[3].InterleaveLo(t[11]), t[3].InterleaveHi(t[11])
	c[8], c[9] = t[4].InterleaveLo(t[12]), t[4].InterleaveHi(t[12])
	c[10], c[11] = t[5].InterleaveLo(t[13]), t[5].InterleaveHi(t[13])
	c[12], c[13] = t[6].InterleaveLo(t[14]), t[6].InterleaveHi(t[14])
	c[14], c[15] = t[7].InterleaveLo(t[15]), t[7].InterleaveHi(t[15])
	t[0], t[1] = c[0].InterleaveLo(c[8]), c[0].InterleaveHi(c[8])
	t[2], t[3] = c[1].InterleaveLo(c[9]), c[1].InterleaveHi(c[9])
	t[4], t[5] = c[2].InterleaveLo(c[10]), c[2].InterleaveHi(c[10])
	t[6], t[7] = c[3].InterleaveLo(c[11]), c[3].InterleaveHi(c[11])
	t[8], t[9] = c[4].InterleaveLo(c[12]), c[4].InterleaveHi(c[12])
	t[10], t[11] = c[5].InterleaveLo(c[13]), c[5].InterleaveHi(c[13])
	t[12], t[13] = c[6].InterleaveLo(c[14]), c[6].InterleaveHi(c[14])
	t[14], t[15] = c[7].InterleaveLo(c[15]), c[7].InterleaveHi(c[15])
	c[0], c[1] = t[0].InterleaveLo(t[8]), t[0].InterleaveHi(t[8])
	c[2], c[3] = t[1].InterleaveLo(t[9]), t[1].InterleaveHi(t[9])
	c[4], c[5] = t[2].InterleaveLo(t[10]), t[2].InterleaveHi(t[10])
	c[6], c[7] = t[3].InterleaveLo(t[11]), t[3].InterleaveHi(t[11])
	c[8], c[9] = t[4].InterleaveLo(t[12]), t[4].InterleaveHi(t[12])
	c[10], c[11] = t[5].InterleaveLo(t[13]), t[5].InterleaveHi(t[13])
	c[12], c[13] = t[6].InterleaveLo(t[14]), t[6].InterleaveHi(t[14])
	c[14], c[15] = t[7].InterleaveLo(t[15]), t[7].InterleaveHi(t[15])
	storeAt(p, 0, c[0])
	storeAt(p, stride, c[1])
	storeAt(p, 2*stride, c[2])
	storeAt(p, 3*stride, c[3])
	storeAt(p, 4*stride, c[4])
	storeAt(p, 5*stride, c[5])
	storeAt(p, 6*stride, c[6])
	storeAt(p, 7*stride, c[7])
	storeAt(p, 8*stride, c[8])
	storeAt(p, 9*stride, c[9])
	storeAt(p, 10*stride, c[10])
	storeAt(p, 11*stride, c[11])
	storeAt(p, 12*stride, c[12])
	storeAt(p, 13*stride, c[13])
	storeAt(p, 14*stride, c[14])
	storeAt(p, 15*stride, c[15])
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
