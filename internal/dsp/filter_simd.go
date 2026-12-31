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

// filterLumaSIMD transposes the block, by interleaving the rows of the upper
// half with those of the lower half four times, and back. In between, the edges
// are filtered like horizontal ones. The rows then stay in registers for the
// horizontal edges.
func filterLumaSIMD(p []byte, o, stride int, top bool, outer, inner Edge) {
	above := p[max(o-4*stride, 0):]
	p = p[o:][:15*stride+16]
	r0 := loadAt(p, 0)
	r1 := loadAt(p, 1*stride)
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
	t0, t1 := r0.InterleaveLo(r8), r0.InterleaveHi(r8)
	t2, t3 := r1.InterleaveLo(r9), r1.InterleaveHi(r9)
	t4, t5 := r2.InterleaveLo(r10), r2.InterleaveHi(r10)
	t6, t7 := r3.InterleaveLo(r11), r3.InterleaveHi(r11)
	t8, t9 := r4.InterleaveLo(r12), r4.InterleaveHi(r12)
	t10, t11 := r5.InterleaveLo(r13), r5.InterleaveHi(r13)
	t12, t13 := r6.InterleaveLo(r14), r6.InterleaveHi(r14)
	t14, t15 := r7.InterleaveLo(r15), r7.InterleaveHi(r15)
	r0, r1 = t0.InterleaveLo(t8), t0.InterleaveHi(t8)
	r2, r3 = t1.InterleaveLo(t9), t1.InterleaveHi(t9)
	r4, r5 = t2.InterleaveLo(t10), t2.InterleaveHi(t10)
	r6, r7 = t3.InterleaveLo(t11), t3.InterleaveHi(t11)
	r8, r9 = t4.InterleaveLo(t12), t4.InterleaveHi(t12)
	r10, r11 = t5.InterleaveLo(t13), t5.InterleaveHi(t13)
	r12, r13 = t6.InterleaveLo(t14), t6.InterleaveHi(t14)
	r14, r15 = t7.InterleaveLo(t15), t7.InterleaveHi(t15)
	t0, t1 = r0.InterleaveLo(r8), r0.InterleaveHi(r8)
	t2, t3 = r1.InterleaveLo(r9), r1.InterleaveHi(r9)
	t4, t5 = r2.InterleaveLo(r10), r2.InterleaveHi(r10)
	t6, t7 = r3.InterleaveLo(r11), r3.InterleaveHi(r11)
	t8, t9 = r4.InterleaveLo(r12), r4.InterleaveHi(r12)
	t10, t11 = r5.InterleaveLo(r13), r5.InterleaveHi(r13)
	t12, t13 = r6.InterleaveLo(r14), r6.InterleaveHi(r14)
	t14, t15 = r7.InterleaveLo(r15), r7.InterleaveHi(r15)
	r0, r1 = t0.InterleaveLo(t8), t0.InterleaveHi(t8)
	r2, r3 = t1.InterleaveLo(t9), t1.InterleaveHi(t9)
	r4, r5 = t2.InterleaveLo(t10), t2.InterleaveHi(t10)
	r6, r7 = t3.InterleaveLo(t11), t3.InterleaveHi(t11)
	r8, r9 = t4.InterleaveLo(t12), t4.InterleaveHi(t12)
	r10, r11 = t5.InterleaveLo(t13), t5.InterleaveHi(t13)
	r12, r13 = t6.InterleaveLo(t14), t6.InterleaveHi(t14)
	r14, r15 = t7.InterleaveLo(t15), t7.InterleaveHi(t15)
	changed := false
	if mask, steep := edgeMasks(r0, r1, r2, r3, r4, r5, r6, r7, inner); !mask.None() {
		r2, r3, r4, r5 = filterInner(r2, r3, r4, r5, mask, steep)
		changed = true
	}
	if mask, steep := edgeMasks(r4, r5, r6, r7, r8, r9, r10, r11, inner); !mask.None() {
		r6, r7, r8, r9 = filterInner(r6, r7, r8, r9, mask, steep)
		changed = true
	}
	if mask, steep := edgeMasks(r8, r9, r10, r11, r12, r13, r14, r15, inner); !mask.None() {
		r10, r11, r12, r13 = filterInner(r10, r11, r12, r13, mask, steep)
		changed = true
	}
	if changed {
		t0, t1 = r0.InterleaveLo(r8), r0.InterleaveHi(r8)
		t2, t3 = r1.InterleaveLo(r9), r1.InterleaveHi(r9)
		t4, t5 = r2.InterleaveLo(r10), r2.InterleaveHi(r10)
		t6, t7 = r3.InterleaveLo(r11), r3.InterleaveHi(r11)
		t8, t9 = r4.InterleaveLo(r12), r4.InterleaveHi(r12)
		t10, t11 = r5.InterleaveLo(r13), r5.InterleaveHi(r13)
		t12, t13 = r6.InterleaveLo(r14), r6.InterleaveHi(r14)
		t14, t15 = r7.InterleaveLo(r15), r7.InterleaveHi(r15)
		r0, r1 = t0.InterleaveLo(t8), t0.InterleaveHi(t8)
		r2, r3 = t1.InterleaveLo(t9), t1.InterleaveHi(t9)
		r4, r5 = t2.InterleaveLo(t10), t2.InterleaveHi(t10)
		r6, r7 = t3.InterleaveLo(t11), t3.InterleaveHi(t11)
		r8, r9 = t4.InterleaveLo(t12), t4.InterleaveHi(t12)
		r10, r11 = t5.InterleaveLo(t13), t5.InterleaveHi(t13)
		r12, r13 = t6.InterleaveLo(t14), t6.InterleaveHi(t14)
		r14, r15 = t7.InterleaveLo(t15), t7.InterleaveHi(t15)
		t0, t1 = r0.InterleaveLo(r8), r0.InterleaveHi(r8)
		t2, t3 = r1.InterleaveLo(r9), r1.InterleaveHi(r9)
		t4, t5 = r2.InterleaveLo(r10), r2.InterleaveHi(r10)
		t6, t7 = r3.InterleaveLo(r11), r3.InterleaveHi(r11)
		t8, t9 = r4.InterleaveLo(r12), r4.InterleaveHi(r12)
		t10, t11 = r5.InterleaveLo(r13), r5.InterleaveHi(r13)
		t12, t13 = r6.InterleaveLo(r14), r6.InterleaveHi(r14)
		t14, t15 = r7.InterleaveLo(r15), r7.InterleaveHi(r15)
		r0, r1 = t0.InterleaveLo(t8), t0.InterleaveHi(t8)
		r2, r3 = t1.InterleaveLo(t9), t1.InterleaveHi(t9)
		r4, r5 = t2.InterleaveLo(t10), t2.InterleaveHi(t10)
		r6, r7 = t3.InterleaveLo(t11), t3.InterleaveHi(t11)
		r8, r9 = t4.InterleaveLo(t12), t4.InterleaveHi(t12)
		r10, r11 = t5.InterleaveLo(t13), t5.InterleaveHi(t13)
		r12, r13 = t6.InterleaveLo(t14), t6.InterleaveHi(t14)
		r14, r15 = t7.InterleaveLo(t15), t7.InterleaveHi(t15)
	} else {
		r0 = loadAt(p, 0)
		r1 = loadAt(p, 1*stride)
		r2 = loadAt(p, 2*stride)
		r3 = loadAt(p, 3*stride)
		r4 = loadAt(p, 4*stride)
		r5 = loadAt(p, 5*stride)
		r6 = loadAt(p, 6*stride)
		r7 = loadAt(p, 7*stride)
		r8 = loadAt(p, 8*stride)
		r9 = loadAt(p, 9*stride)
		r10 = loadAt(p, 10*stride)
		r11 = loadAt(p, 11*stride)
		r12 = loadAt(p, 12*stride)
		r13 = loadAt(p, 13*stride)
		r14 = loadAt(p, 14*stride)
		r15 = loadAt(p, 15*stride)
	}
	if top {
		p3, p2 := loadAt(above, 0), loadAt(above, stride)
		p1, p0 := loadAt(above, 2*stride), loadAt(above, 3*stride)
		if mask, steep := edgeMasks(p3, p2, p1, p0, r0, r1, r2, r3, outer); !mask.None() {
			p2, p1, p0, r0, r1, r2 = filterOuter(p2, p1, p0, r0, r1, r2, mask, steep)
			storeAt(above, stride, p2)
			storeAt(above, 2*stride, p1)
			storeAt(above, 3*stride, p0)
		}
	}
	if mask, steep := edgeMasks(r0, r1, r2, r3, r4, r5, r6, r7, inner); !mask.None() {
		r2, r3, r4, r5 = filterInner(r2, r3, r4, r5, mask, steep)
	}
	if mask, steep := edgeMasks(r4, r5, r6, r7, r8, r9, r10, r11, inner); !mask.None() {
		r6, r7, r8, r9 = filterInner(r6, r7, r8, r9, mask, steep)
	}
	if mask, steep := edgeMasks(r8, r9, r10, r11, r12, r13, r14, r15, inner); !mask.None() {
		r10, r11, r12, r13 = filterInner(r10, r11, r12, r13, mask, steep)
	}
	storeAt(p, 0, r0)
	storeAt(p, 1*stride, r1)
	storeAt(p, 2*stride, r2)
	storeAt(p, 3*stride, r3)
	storeAt(p, 4*stride, r4)
	storeAt(p, 5*stride, r5)
	storeAt(p, 6*stride, r6)
	storeAt(p, 7*stride, r7)
	storeAt(p, 8*stride, r8)
	storeAt(p, 9*stride, r9)
	storeAt(p, 10*stride, r10)
	storeAt(p, 11*stride, r11)
	storeAt(p, 12*stride, r12)
	storeAt(p, 13*stride, r13)
	storeAt(p, 14*stride, r14)
	storeAt(p, 15*stride, r15)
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
	// Where across is 0, p0 is q0, and p1 and q1 differ by at most 1. All changes
	// round to 0 then, so flat areas need no filtering.
	mask = over.Equal(zero).And(across.Equal(zero).Not())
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
	a1, a2, a3 := outerSteps(flat)
	return fromSigned(sp2.AddSaturated(a3)), fromSigned(sp1.AddSaturated(a2)), fromSigned(sp0.AddSaturated(a1)),
		fromSigned(sq0.SubSaturated(a1)), fromSigned(sq1.SubSaturated(a2)), fromSigned(sq2.SubSaturated(a3))
}
