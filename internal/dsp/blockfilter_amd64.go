//go:build go1.28

package dsp

import (
	"encoding/binary"
	"simd/archsimd"
)

type u8x32 = archsimd.Uint8x32

// HasBlockFilter reports whether a BlockFilter can be used.
func HasBlockFilter() bool { return useSIMD }

// A BlockFilter filters macroblocks and stores them, from left to right in each
// row. It does so before they get to the picture: that spares storing samples to
// load them again, each time with checks of bounds. Filtering the next macroblock
// changes the last columns of one, so these are held back until then.
type BlockFilter struct {
	// Right has the last column of luma, RightChroma those of U and then V, both
	// before filtering.
	Right, RightChroma [16]byte

	// Vectors 4 to 19 are for the columns, or rows, of the macroblock, and those
	// before for the last four of the one on the left, or above. Luma is in the low
	// halves. The high halves of the first 12 have samples of U and then V.
	columns, rows [20][32]byte

	outerEdge, innerEdge Edge
	outer, inner         limits
}

// SetLimits sets the limits for the edges between macroblocks, and for those
// inside.
func (f *BlockFilter) SetLimits(outer, inner Edge) {
	if outer != f.outerEdge || inner != f.innerEdge {
		f.outerEdge, f.innerEdge = outer, inner
		f.outer.set(outer)
		f.inner.set(inner)
	}
}

// Store filters a macroblock and stores it. In src, U and V are next to each other,
// to the right of luma.
func (f *BlockFilter) Store(src *[16 * Stride]byte, p *Placement) {
	c, r := &f.columns, &f.rows
	leftColumns(c, src)
	f.RightChroma = [16]byte(c[11][16:])
	if p.Filter && p.Left {
		filterOuterEdge((*[8][32]byte)(c[0:]), &f.outer)
	}
	if p.Filter && p.FilterInner {
		rightColumns(c, src)
		f.Right = [16]byte(c[19][:16])
		filterInnerEdge((*[8][32]byte)(c[4:]), &f.inner)
		filterInnerLuma((*[8][32]byte)(c[8:]), &f.inner)
		filterInnerLuma((*[8][32]byte)(c[12:]), &f.inner)
		blockRows(r, c)
	} else {
		lastColumn(&f.Right, src)
		leftRows(r, c, src)
	}
	if p.Filter {
		if p.Top {
			loadAbove(r, p)
			filterOuterEdge((*[8][32]byte)(r[0:]), &f.outer)
			storeAbove(r, p)
		}
		if p.FilterInner {
			filterInnerEdge((*[8][32]byte)(r[4:]), &f.inner)
			filterInnerLuma((*[8][32]byte)(r[8:]), &f.inner)
			filterInnerLuma((*[8][32]byte)(r[12:]), &f.inner)
		}
	}
	if p.Left {
		storeShifted(r, c, p)
	}
	if !p.Left || p.Last {
		storeBlock(r, p)
	}
	if !p.Last {
		lastColumns(c, r)
	}
}

// StoreFlat is Store for a macroblock whose planes have one value each. It does
// nothing and returns false unless all samples that filters would look at have these
// values too, so that there is nothing to filter.
func (f *BlockFilter) StoreFlat(y, u, v uint8, p *Placement) bool {
	luma := archsimd.BroadcastUint8x16(y)
	chroma := archsimd.BroadcastUint8x16(u).ReshapeToUint64s().InterleaveLo(archsimd.BroadcastUint8x16(v).ReshapeToUint64s()).ReshapeToUint8s()
	all := luma.Enlarge().SetHi(chroma)
	c := &f.columns
	if p.Left {
		differ := archsimd.LoadUint8x32Array(&c[0]).Xor(all).Or(archsimd.LoadUint8x32Array(&c[1]).Xor(all)).
			Or(archsimd.LoadUint8x32Array(&c[2]).Xor(all)).Or(archsimd.LoadUint8x32Array(&c[3]).Xor(all))
		if !differ.IsZero() {
			return false
		}
	}
	if p.Top && p.Filter {
		o, oc := p.O-4*p.Stride, p.OC-4*p.StrideC
		var differ u8x16
		for range 4 {
			differ = differ.Or(archsimd.LoadUint8x16Array(at16(p.Y, o)).Xor(luma)).Or(join8(at8(p.U, oc), at8(p.V, oc)).Xor(chroma))
			o, oc = o+p.Stride, oc+p.StrideC
		}
		if !differ.IsZero() {
			return false
		}
	}
	// The last four columns of the macroblock on the left are not stored yet.
	o, oc := p.O, p.OC
	if p.Left {
		o, oc = o-4, oc-4
	}
	us, vs := uint64(u)*0x0101010101010101, uint64(v)*0x0101010101010101
	for {
		at, atC := o, oc
		for range 16 {
			luma.StoreArray(at16(p.Y, at))
			at += p.Stride
		}
		for range 8 {
			binary.LittleEndian.PutUint64(at8(p.U, atC)[:], us)
			binary.LittleEndian.PutUint64(at8(p.V, atC)[:], vs)
			atC += p.StrideC
		}
		if o == p.O || !p.Last {
			break
		}
		o, oc = p.O, p.OC
	}
	luma.StoreArray(&f.Right)
	chroma.StoreArray(&f.RightChroma)
	if !p.Left {
		for i := range 4 {
			all.StoreArray(&c[i])
		}
	}
	return true
}

// FillBlock sets all rows of luma to y0 and then y1, and those of chroma, to the
// right, to u and v. It needs what HasBlockFilter reports.
func FillBlock(dst *[16 * Stride]byte, y0, y1, u, v uint64) {
	var zero u64x2
	luma := zero.SetElem(0, y0).SetElem(1, y1).ReshapeToUint8s()
	all := luma.Enlarge().SetHi(zero.SetElem(0, u).SetElem(1, v).ReshapeToUint8s())
	all.StoreArray((*[32]byte)(dst[0*Stride:]))
	all.StoreArray((*[32]byte)(dst[1*Stride:]))
	all.StoreArray((*[32]byte)(dst[2*Stride:]))
	all.StoreArray((*[32]byte)(dst[3*Stride:]))
	all.StoreArray((*[32]byte)(dst[4*Stride:]))
	all.StoreArray((*[32]byte)(dst[5*Stride:]))
	all.StoreArray((*[32]byte)(dst[6*Stride:]))
	all.StoreArray((*[32]byte)(dst[7*Stride:]))
	luma.StoreArray((*[16]byte)(dst[8*Stride:]))
	luma.StoreArray((*[16]byte)(dst[9*Stride:]))
	luma.StoreArray((*[16]byte)(dst[10*Stride:]))
	luma.StoreArray((*[16]byte)(dst[11*Stride:]))
	luma.StoreArray((*[16]byte)(dst[12*Stride:]))
	luma.StoreArray((*[16]byte)(dst[13*Stride:]))
	luma.StoreArray((*[16]byte)(dst[14*Stride:]))
	luma.StoreArray((*[16]byte)(dst[15*Stride:]))
}

func quads(src *[16 * Stride]byte, o int) u64x2 {
	return archsimd.LoadUint8x16Array((*[16]byte)(src[o:])).ReshapeToUint64s()
}

// leftColumns transposes the first eight columns of all planes.
func leftColumns(c *[20][32]byte, src *[16 * Stride]byte) {
	const chroma = 16 // from luma
	r0 := quads(src, 0*Stride).InterleaveLo(quads(src, 8*Stride)).ReshapeToUint8s().Enlarge().SetHi(quads(src, chroma+0*Stride).ReshapeToUint8s())
	r1 := quads(src, 1*Stride).InterleaveLo(quads(src, 9*Stride)).ReshapeToUint8s().Enlarge().SetHi(quads(src, chroma+1*Stride).ReshapeToUint8s())
	r2 := quads(src, 2*Stride).InterleaveLo(quads(src, 10*Stride)).ReshapeToUint8s().Enlarge().SetHi(quads(src, chroma+2*Stride).ReshapeToUint8s())
	r3 := quads(src, 3*Stride).InterleaveLo(quads(src, 11*Stride)).ReshapeToUint8s().Enlarge().SetHi(quads(src, chroma+3*Stride).ReshapeToUint8s())
	r4 := quads(src, 4*Stride).InterleaveLo(quads(src, 12*Stride)).ReshapeToUint8s().Enlarge().SetHi(quads(src, chroma+4*Stride).ReshapeToUint8s())
	r5 := quads(src, 5*Stride).InterleaveLo(quads(src, 13*Stride)).ReshapeToUint8s().Enlarge().SetHi(quads(src, chroma+5*Stride).ReshapeToUint8s())
	r6 := quads(src, 6*Stride).InterleaveLo(quads(src, 14*Stride)).ReshapeToUint8s().Enlarge().SetHi(quads(src, chroma+6*Stride).ReshapeToUint8s())
	r7 := quads(src, 7*Stride).InterleaveLo(quads(src, 15*Stride)).ReshapeToUint8s().Enlarge().SetHi(quads(src, chroma+7*Stride).ReshapeToUint8s())
	r0, r1, r2, r3, r4, r5, r6, r7 = transpose8x8x4(r0, r1, r2, r3, r4, r5, r6, r7)
	r0.StoreArray(&c[4])
	r1.StoreArray(&c[5])
	r2.StoreArray(&c[6])
	r3.StoreArray(&c[7])
	r4.StoreArray(&c[8])
	r5.StoreArray(&c[9])
	r6.StoreArray(&c[10])
	r7.StoreArray(&c[11])
}

// rightColumns transposes the last eight columns of luma.
func rightColumns(c *[20][32]byte, src *[16 * Stride]byte) {
	h0 := quads(src, 0*Stride).InterleaveHi(quads(src, 8*Stride)).ReshapeToUint8s()
	h1 := quads(src, 1*Stride).InterleaveHi(quads(src, 9*Stride)).ReshapeToUint8s()
	h2 := quads(src, 2*Stride).InterleaveHi(quads(src, 10*Stride)).ReshapeToUint8s()
	h3 := quads(src, 3*Stride).InterleaveHi(quads(src, 11*Stride)).ReshapeToUint8s()
	h4 := quads(src, 4*Stride).InterleaveHi(quads(src, 12*Stride)).ReshapeToUint8s()
	h5 := quads(src, 5*Stride).InterleaveHi(quads(src, 13*Stride)).ReshapeToUint8s()
	h6 := quads(src, 6*Stride).InterleaveHi(quads(src, 14*Stride)).ReshapeToUint8s()
	h7 := quads(src, 7*Stride).InterleaveHi(quads(src, 15*Stride)).ReshapeToUint8s()
	h0, h1, h2, h3, h4, h5, h6, h7 = transpose8x8x2(h0, h1, h2, h3, h4, h5, h6, h7)
	h0.StoreArray((*[16]byte)(c[12][:16]))
	h1.StoreArray((*[16]byte)(c[13][:16]))
	h2.StoreArray((*[16]byte)(c[14][:16]))
	h3.StoreArray((*[16]byte)(c[15][:16]))
	h4.StoreArray((*[16]byte)(c[16][:16]))
	h5.StoreArray((*[16]byte)(c[17][:16]))
	h6.StoreArray((*[16]byte)(c[18][:16]))
	h7.StoreArray((*[16]byte)(c[19][:16]))
}

// lastColumn collects the last column of luma.
func lastColumn(c *[16]byte, src *[16 * Stride]byte) {
	h0 := quads(src, 0*Stride).InterleaveHi(quads(src, 8*Stride)).ReshapeToUint8s()
	h1 := quads(src, 1*Stride).InterleaveHi(quads(src, 9*Stride)).ReshapeToUint8s()
	h2 := quads(src, 2*Stride).InterleaveHi(quads(src, 10*Stride)).ReshapeToUint8s()
	h3 := quads(src, 3*Stride).InterleaveHi(quads(src, 11*Stride)).ReshapeToUint8s()
	h4 := quads(src, 4*Stride).InterleaveHi(quads(src, 12*Stride)).ReshapeToUint8s()
	h5 := quads(src, 5*Stride).InterleaveHi(quads(src, 13*Stride)).ReshapeToUint8s()
	h6 := quads(src, 6*Stride).InterleaveHi(quads(src, 14*Stride)).ReshapeToUint8s()
	h7 := quads(src, 7*Stride).InterleaveHi(quads(src, 15*Stride)).ReshapeToUint8s()
	// Like transpose8x8x2, for just one of the results.
	a := h0.InterleaveLo(h4).InterleaveHi(h2.InterleaveLo(h6))
	b := h1.InterleaveLo(h5).InterleaveHi(h3.InterleaveLo(h7))
	d := h0.InterleaveHi(h4).InterleaveHi(h2.InterleaveHi(h6))
	e := h1.InterleaveHi(h5).InterleaveHi(h3.InterleaveHi(h7))
	f, g := a.InterleaveHi(b).ReshapeToUint64s(), d.InterleaveHi(e).ReshapeToUint64s()
	f.InterleaveHi(g).ReshapeToUint8s().StoreArray(c)
}

// leftRows is the reverse of leftColumns, and takes the other columns from src.
func leftRows(r, c *[20][32]byte, src *[16 * Stride]byte) {
	r0, r1, r2, r3, r4, r5, r6, r7 := transpose8x8x4(
		columnPair(c, 4), columnPair(c, 5), columnPair(c, 6), columnPair(c, 7),
		columnPair(c, 8), columnPair(c, 9), columnPair(c, 10), columnPair(c, 11),
	)
	mergeRows(&r[4], &r[12], r0, quads(src, 0*Stride).InterleaveHi(quads(src, 8*Stride)).ReshapeToUint8s())
	mergeRows(&r[5], &r[13], r1, quads(src, 1*Stride).InterleaveHi(quads(src, 9*Stride)).ReshapeToUint8s())
	mergeRows(&r[6], &r[14], r2, quads(src, 2*Stride).InterleaveHi(quads(src, 10*Stride)).ReshapeToUint8s())
	mergeRows(&r[7], &r[15], r3, quads(src, 3*Stride).InterleaveHi(quads(src, 11*Stride)).ReshapeToUint8s())
	mergeRows(&r[8], &r[16], r4, quads(src, 4*Stride).InterleaveHi(quads(src, 12*Stride)).ReshapeToUint8s())
	mergeRows(&r[9], &r[17], r5, quads(src, 5*Stride).InterleaveHi(quads(src, 13*Stride)).ReshapeToUint8s())
	mergeRows(&r[10], &r[18], r6, quads(src, 6*Stride).InterleaveHi(quads(src, 14*Stride)).ReshapeToUint8s())
	mergeRows(&r[11], &r[19], r7, quads(src, 7*Stride).InterleaveHi(quads(src, 15*Stride)).ReshapeToUint8s())
}

// blockRows is the reverse of leftColumns and rightColumns. Chroma is next to the first
// eight rows of luma.
func blockRows(r, c *[20][32]byte) {
	r0, r1, r2, r3, r4, r5, r6, r7 := transpose8x8x4(columnPair(c, 4),
		columnPair(c, 5),
		columnPair(c, 6),
		columnPair(c, 7),
		columnPair(c, 8),
		columnPair(c, 9),
		columnPair(c, 10),
		columnPair(c, 11),
	)
	h0, h1, h2, h3, h4, h5, h6, h7 := transpose8x8x2(lowHalf(&c[12]), lowHalf(&c[13]), lowHalf(&c[14]), lowHalf(&c[15]), lowHalf(&c[16]), lowHalf(&c[17]), lowHalf(&c[18]), lowHalf(&c[19]))
	mergeRows(&r[4], &r[12], r0, h0)
	mergeRows(&r[5], &r[13], r1, h1)
	mergeRows(&r[6], &r[14], r2, h2)
	mergeRows(&r[7], &r[15], r3, h3)
	mergeRows(&r[8], &r[16], r4, h4)
	mergeRows(&r[9], &r[17], r5, h5)
	mergeRows(&r[10], &r[18], r6, h6)
	mergeRows(&r[11], &r[19], r7, h7)
}

func lowHalf(p *[32]byte) u8x16 { return archsimd.LoadUint8x16Array((*[16]byte)(p[:16])) }

// columnPair loads the halves of a vector one by one: they may have been stored
// that way, and then the processor could not load both at once from its buffer.
func columnPair(c *[20][32]byte, i int) u8x32 {
	return lowHalf(&c[i]).Enlarge().SetHi(archsimd.LoadUint8x16Array((*[16]byte)(c[i][16:])))
}

// mergeRows stores two rows of luma, whose left halves are in the low half of a
// and whose right halves are in b, the first one with chroma from a.
func mergeRows(first, second *[32]byte, a u8x32, b u8x16) {
	l, h := a.Lo().ReshapeToUint64s(), b.ReshapeToUint64s()
	a.SetLo(l.InterleaveLo(h).ReshapeToUint8s()).StoreArray(first)
	l.InterleaveHi(h).ReshapeToUint8s().StoreArray((*[16]byte)(second[:16]))
}

// lastColumns transposes the last four columns of all planes.
func lastColumns(c, r *[20][32]byte) {
	low := func(i int) u64x2 { return archsimd.LoadUint8x16Array((*[16]byte)(r[i][:16])).ReshapeToUint64s() }
	high := func(i int) u8x16 { return archsimd.LoadUint8x16Array((*[16]byte)(r[i][16:])) }
	r0 := low(4).InterleaveHi(low(12)).ReshapeToUint8s().Enlarge().SetHi(high(4))
	r1 := low(5).InterleaveHi(low(13)).ReshapeToUint8s().Enlarge().SetHi(high(5))
	r2 := low(6).InterleaveHi(low(14)).ReshapeToUint8s().Enlarge().SetHi(high(6))
	r3 := low(7).InterleaveHi(low(15)).ReshapeToUint8s().Enlarge().SetHi(high(7))
	r4 := low(8).InterleaveHi(low(16)).ReshapeToUint8s().Enlarge().SetHi(high(8))
	r5 := low(9).InterleaveHi(low(17)).ReshapeToUint8s().Enlarge().SetHi(high(9))
	r6 := low(10).InterleaveHi(low(18)).ReshapeToUint8s().Enlarge().SetHi(high(10))
	r7 := low(11).InterleaveHi(low(19)).ReshapeToUint8s().Enlarge().SetHi(high(11))
	_, _, _, _, r4, r5, r6, r7 = transpose8x8x4(r0, r1, r2, r3, r4, r5, r6, r7)
	r4.StoreArray(&c[0])
	r5.StoreArray(&c[1])
	r6.StoreArray(&c[2])
	r7.StoreArray(&c[3])
}

// transpose8x8x4 transposes the 8x8 matrices in the quarters of the vectors.
func transpose8x8x4(r0, r1, r2, r3, r4, r5, r6, r7 u8x32) (_, _, _, _, _, _, _, _ u8x32) {
	even8 := archsimd.BroadcastUint16x16(0x00ff).ReshapeToUint8s()
	even16 := archsimd.BroadcastUint32x8(0x0000ffff).ReshapeToUint8s()
	even32 := archsimd.BroadcastUint64x4(0xffffffff).ReshapeToUint8s()
	r0, r1 = swap8(r0, r1, even8)
	r2, r3 = swap8(r2, r3, even8)
	r4, r5 = swap8(r4, r5, even8)
	r6, r7 = swap8(r6, r7, even8)
	r0, r2 = swap16(r0, r2, even16)
	r1, r3 = swap16(r1, r3, even16)
	r4, r6 = swap16(r4, r6, even16)
	r5, r7 = swap16(r5, r7, even16)
	r0, r4 = swap32(r0, r4, even32)
	r1, r5 = swap32(r1, r5, even32)
	r2, r6 = swap32(r2, r6, even32)
	r3, r7 = swap32(r3, r7, even32)
	return r0, r1, r2, r3, r4, r5, r6, r7
}

func loadAbove(r *[20][32]byte, p *Placement) {
	o, oc := p.O-4*p.Stride, p.OC-4*p.StrideC
	y, u, v := p.Y, p.U, p.V
	for i := range 4 {
		archsimd.LoadUint8x16Array(at16(y, o)).Enlarge().SetHi(join8(at8(u, oc), at8(v, oc))).StoreArray(&r[i])
		o, oc = o+p.Stride, oc+p.StrideC
	}
}

func storeAbove(r *[20][32]byte, p *Placement) {
	o, oc := p.O-3*p.Stride, p.OC-3*p.StrideC
	y, u, v := p.Y, p.U, p.V
	for i := 1; i < 4; i++ {
		*at16(y, o) = [16]byte(r[i][:16])
		*at8(u, oc) = [8]byte(r[i][16:24])
		*at8(v, oc) = [8]byte(r[i][24:])
		o, oc = o+p.Stride, oc+p.StrideC
	}
}

// storeBlock stores a macroblock.
func storeBlock(r *[20][32]byte, p *Placement) {
	o, oc := p.O, p.OC
	y, u, v := p.Y, p.U, p.V
	for i := 4; i < 20; i++ {
		*at16(y, o) = [16]byte(r[i][:16])
		o += p.Stride
	}
	for i := 4; i < 12; i++ {
		*at8(u, oc) = [8]byte(r[i][16:24])
		*at8(v, oc) = [8]byte(r[i][24:])
		oc += p.StrideC
	}
}

// storeShifted stores the last four columns of the macroblock on the left and
// all but the last four of this one.
func storeShifted(r, c *[20][32]byte, p *Placement) {
	// Transposing gives four rows of the four columns in each quarter.
	c0, c1 := archsimd.LoadUint8x32Array(&c[0]), archsimd.LoadUint8x32Array(&c[1])
	c2, c3 := archsimd.LoadUint8x32Array(&c[2]), archsimd.LoadUint8x32Array(&c[3])
	a0, a1 := c0.Lo().InterleaveLo(c1.Lo()).ReshapeToUint16s(), c0.Lo().InterleaveHi(c1.Lo()).ReshapeToUint16s()
	b0, b1 := c2.Lo().InterleaveLo(c3.Lo()).ReshapeToUint16s(), c2.Lo().InterleaveHi(c3.Lo()).ReshapeToUint16s()
	y, stride := p.Y, p.Stride
	storeShifted4(y, (*[4][32]byte)(r[4:]), a0.InterleaveLo(b0).ReshapeToUint64s(), p.O-4, stride)
	storeShifted4(y, (*[4][32]byte)(r[8:]), a0.InterleaveHi(b0).ReshapeToUint64s(), p.O-4+4*stride, stride)
	storeShifted4(y, (*[4][32]byte)(r[12:]), a1.InterleaveLo(b1).ReshapeToUint64s(), p.O-4+8*stride, stride)
	storeShifted4(y, (*[4][32]byte)(r[16:]), a1.InterleaveHi(b1).ReshapeToUint64s(), p.O-4+12*stride, stride)

	a0, a1 = c0.Hi().InterleaveLo(c1.Hi()).ReshapeToUint16s(), c0.Hi().InterleaveHi(c1.Hi()).ReshapeToUint16s()
	b0, b1 = c2.Hi().InterleaveLo(c3.Hi()).ReshapeToUint16s(), c2.Hi().InterleaveHi(c3.Hi()).ReshapeToUint16s()
	var left [2][32]byte
	a0.InterleaveLo(b0).ReshapeToUint8s().StoreArray((*[16]byte)(left[0][:16]))
	a0.InterleaveHi(b0).ReshapeToUint8s().StoreArray((*[16]byte)(left[0][16:]))
	a1.InterleaveLo(b1).ReshapeToUint8s().StoreArray((*[16]byte)(left[1][:16]))
	a1.InterleaveHi(b1).ReshapeToUint8s().StoreArray((*[16]byte)(left[1][16:]))
	u, v, oc := p.U, p.V, p.OC-4
	for i := range 8 {
		q := &r[4+i]
		w := uint64(binary.LittleEndian.Uint32(left[0][4*i:])) | binary.LittleEndian.Uint64(q[16:24])<<32
		binary.LittleEndian.PutUint64(at8(u, oc)[:], w)
		w = uint64(binary.LittleEndian.Uint32(left[1][4*i:])) | binary.LittleEndian.Uint64(q[24:])<<32
		binary.LittleEndian.PutUint64(at8(v, oc)[:], w)
		oc += p.StrideC
	}
}

// storeShifted4 stores four rows of 16 samples from o on. The first four of each
// are a quarter of left.
func storeShifted4(y []byte, r *[4][32]byte, left u64x2, o, stride int) {
	// Move each quarter to the last one.
	even := left.ShiftAllLeft(32)
	store := func(left u64x2, i, o int) {
		left.ReshapeToUint8s().ConcatWindow(archsimd.LoadUint8x16Array((*[16]byte)(r[i][:16])), 12).StoreArray(at16(y, o))
	}
	store(even.InterleaveLo(even), 0, o)
	o += stride
	store(left.InterleaveLo(left), 1, o)
	o += stride
	store(even, 2, o)
	o += stride
	store(left, 3, o)
}

func at16(p []byte, o int) *[16]byte { return (*[16]byte)(p[o : o+16 : o+16]) }
func at8(p []byte, o int) *[8]byte   { return (*[8]byte)(p[o : o+8 : o+8]) }

// join8 joins eight bytes at a and at b.
func join8(a, b *[8]byte) u8x16 {
	var v u64x2
	x := v.SetElem(0, binary.LittleEndian.Uint64(a[:]))
	y := v.SetElem(0, binary.LittleEndian.Uint64(b[:]))
	return x.InterleaveLo(y).ReshapeToUint8s()
}

// Limits are kept as vectors, together with constants: loading those takes one
// instruction, or none, but making them takes three.
type limits struct {
	limit, interior, variance   [32]byte
	low7, sign, low5            [32]byte
	three, four, eight, sixteen [32]int8
	nineEven, nineOdd           [32]byte
	round                       [16]int16
	lowByte                     [16]uint16
}

func (l *limits) set(e Edge) {
	archsimd.BroadcastUint8x32(e.Limit).StoreArray(&l.limit)
	archsimd.BroadcastUint8x32(e.Interior).StoreArray(&l.interior)
	archsimd.BroadcastUint8x32(e.Variance).StoreArray(&l.variance)
	archsimd.BroadcastUint8x32(0x7f).StoreArray(&l.low7)
	archsimd.BroadcastUint8x32(0x80).StoreArray(&l.sign)
	archsimd.BroadcastUint8x32(0x1f).StoreArray(&l.low5)
	archsimd.BroadcastInt8x32(3).StoreArray(&l.three)
	archsimd.BroadcastInt8x32(4).StoreArray(&l.four)
	archsimd.BroadcastInt8x32(8).StoreArray(&l.eight)
	archsimd.BroadcastInt8x32(16).StoreArray(&l.sixteen)
	archsimd.BroadcastUint16x16(9).ReshapeToUint8s().StoreArray(&l.nineEven)
	archsimd.BroadcastUint16x16(9 << 8).ReshapeToUint8s().StoreArray(&l.nineOdd)
	archsimd.BroadcastInt16x16(63).StoreArray(&l.round)
	archsimd.BroadcastUint16x16(0xff).StoreArray(&l.lowByte)
}

// swap8 exchanges the odd elements of a with the even ones of b, for elements
// of one byte. Go only offers interleaving within halves of 256-bit vectors as an
// experiment. This takes more instructions, but processors can start more of them
// at once.
func swap8(a, b, even u8x32) (u8x32, u8x32) {
	return a.And(even).Or(b.ReshapeToUint16s().ShiftAllLeft(8).ReshapeToUint8s()),
		a.ReshapeToUint16s().ShiftAllRight(8).ReshapeToUint8s().Or(b.AndNot(even))
}

func swap16(a, b, even u8x32) (u8x32, u8x32) {
	return a.And(even).Or(b.ReshapeToUint32s().ShiftAllLeft(16).ReshapeToUint8s()),
		a.ReshapeToUint32s().ShiftAllRight(16).ReshapeToUint8s().Or(b.AndNot(even))
}

func swap32(a, b, even u8x32) (u8x32, u8x32) {
	return a.And(even).Or(b.ReshapeToUint64s().ShiftAllLeft(32).ReshapeToUint8s()),
		a.ReshapeToUint64s().ShiftAllRight(32).ReshapeToUint8s().Or(b.AndNot(even))
}

func swap64(a, b u8x32, even archsimd.Mask8x32) (u8x32, u8x32) {
	w := a.ConcatWindowGrouped(b, 8)
	return a.IfElse(even, w), w.IfElse(even, b)
}

var evenQuads = [32]byte{
	255, 255, 255, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0,
	255, 255, 255, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0,
}

// filterInnerEdge filters the edge in the middle of p. It changes two samples on
// each side.
func filterInnerEdge(p *[8][32]byte, l *limits) {
	p3 := archsimd.LoadUint8x32Array(&p[0])
	p2 := archsimd.LoadUint8x32Array(&p[1])
	p1 := archsimd.LoadUint8x32Array(&p[2])
	p0 := archsimd.LoadUint8x32Array(&p[3])
	q0 := archsimd.LoadUint8x32Array(&p[4])
	q1 := archsimd.LoadUint8x32Array(&p[5])
	q2 := archsimd.LoadUint8x32Array(&p[6])
	q3 := archsimd.LoadUint8x32Array(&p[7])
	var zero u8x32
	near := p1.Max(p0).Sub(p1.Min(p0)).Max(q1.Max(q0).Sub(q1.Min(q0)))
	side := p3.Max(p2).Sub(p3.Min(p2)).Max(p2.Max(p1).Sub(p2.Min(p1))).
		Max(q3.Max(q2).Sub(q3.Min(q2))).Max(q2.Max(q1).Sub(q2.Min(q1))).Max(near)
	x := p0.Max(q0).Sub(p0.Min(q0))
	// 4*x+y <= 2*limit+1 is the same as 2*x+y/2 <= limit.
	half := p1.Max(q1).Sub(p1.Min(q1)).ReshapeToUint16s().ShiftAllRight(1).ReshapeToUint8s().And(archsimd.LoadUint8x32Array(&l.low7))
	mask := x.AddSaturated(x).AddSaturated(half).SubSaturated(archsimd.LoadUint8x32Array(&l.limit)).Or(side.SubSaturated(archsimd.LoadUint8x32Array(&l.interior))).Equal(zero).ToInt8x32()
	gentle := near.SubSaturated(archsimd.LoadUint8x32Array(&l.variance)).Equal(zero).ToInt8x32()

	sign := archsimd.LoadUint8x32Array(&l.sign)
	sp1, sp0 := p1.Xor(sign).BitsToInt8(), p0.Xor(sign).BitsToInt8()
	sq0, sq1 := q0.Xor(sign).BitsToInt8(), q1.Xor(sign).BitsToInt8()
	d := sq0.SubSaturated(sp0)
	a := sp1.SubSaturated(sq1).AndNot(gentle).AddSaturated(d).AddSaturated(d).AddSaturated(d).And(mask)
	// There is no shift of bytes. These are (a+4)>>3 and (a+3)>>3, plus 16.
	low5, bias := archsimd.LoadUint8x32Array(&l.low5), archsimd.LoadInt8x32Array(&l.sixteen)
	a1 := a.AddSaturated(archsimd.LoadInt8x32Array(&l.four)).ToBits().Xor(sign).ReshapeToUint16s().ShiftAllRight(3).ReshapeToUint8s().And(low5)
	a2 := a.AddSaturated(archsimd.LoadInt8x32Array(&l.three)).ToBits().Xor(sign).ReshapeToUint16s().ShiftAllRight(3).ReshapeToUint8s().And(low5)
	flat := a1.Average(zero).BitsToInt8().Sub(archsimd.LoadInt8x32Array(&l.eight)).And(gentle)
	p1 = sp1.AddSaturated(flat).ToBits().Xor(sign)
	p0 = sp0.AddSaturated(a2.BitsToInt8().Sub(bias)).ToBits().Xor(sign)
	q0 = sq0.SubSaturated(a1.BitsToInt8().Sub(bias)).ToBits().Xor(sign)
	q1 = sq1.SubSaturated(flat).ToBits().Xor(sign)
	p1.StoreArray(&p[2])
	p0.StoreArray(&p[3])
	q0.StoreArray(&p[4])
	q1.StoreArray(&p[5])
}

// filterInnerLuma is filterInnerEdge for the low halves only.
func filterInnerLuma(p *[8][32]byte, l *limits) {
	p3 := archsimd.LoadUint8x16Array((*[16]byte)(p[0][:16]))
	p2 := archsimd.LoadUint8x16Array((*[16]byte)(p[1][:16]))
	p1 := archsimd.LoadUint8x16Array((*[16]byte)(p[2][:16]))
	p0 := archsimd.LoadUint8x16Array((*[16]byte)(p[3][:16]))
	q0 := archsimd.LoadUint8x16Array((*[16]byte)(p[4][:16]))
	q1 := archsimd.LoadUint8x16Array((*[16]byte)(p[5][:16]))
	q2 := archsimd.LoadUint8x16Array((*[16]byte)(p[6][:16]))
	q3 := archsimd.LoadUint8x16Array((*[16]byte)(p[7][:16]))
	var zero u8x16
	near := p1.Max(p0).Sub(p1.Min(p0)).Max(q1.Max(q0).Sub(q1.Min(q0)))
	side := p3.Max(p2).Sub(p3.Min(p2)).Max(p2.Max(p1).Sub(p2.Min(p1))).
		Max(q3.Max(q2).Sub(q3.Min(q2))).Max(q2.Max(q1).Sub(q2.Min(q1))).Max(near)
	x := p0.Max(q0).Sub(p0.Min(q0))
	// 4*x+y <= 2*limit+1 is the same as 2*x+y/2 <= limit.
	half := p1.Max(q1).Sub(p1.Min(q1)).ReshapeToUint16s().ShiftAllRight(1).ReshapeToUint8s().And(archsimd.LoadUint8x16Array((*[16]byte)(l.low7[:16])))
	mask := x.AddSaturated(x).AddSaturated(half).SubSaturated(archsimd.LoadUint8x16Array((*[16]byte)(l.limit[:16]))).Or(side.SubSaturated(archsimd.LoadUint8x16Array((*[16]byte)(l.interior[:16])))).Equal(zero).ToInt8x16()
	gentle := near.SubSaturated(archsimd.LoadUint8x16Array((*[16]byte)(l.variance[:16]))).Equal(zero).ToInt8x16()

	sign := archsimd.LoadUint8x16Array((*[16]byte)(l.sign[:16]))
	sp1, sp0 := p1.Xor(sign).BitsToInt8(), p0.Xor(sign).BitsToInt8()
	sq0, sq1 := q0.Xor(sign).BitsToInt8(), q1.Xor(sign).BitsToInt8()
	d := sq0.SubSaturated(sp0)
	a := sp1.SubSaturated(sq1).AndNot(gentle).AddSaturated(d).AddSaturated(d).AddSaturated(d).And(mask)
	// There is no shift of bytes. These are (a+4)>>3 and (a+3)>>3, plus 16.
	low5, bias := archsimd.LoadUint8x16Array((*[16]byte)(l.low5[:16])), archsimd.LoadInt8x16Array((*[16]int8)(l.sixteen[:16]))
	a1 := a.AddSaturated(archsimd.LoadInt8x16Array((*[16]int8)(l.four[:16]))).ToBits().Xor(sign).ReshapeToUint16s().ShiftAllRight(3).ReshapeToUint8s().And(low5)
	a2 := a.AddSaturated(archsimd.LoadInt8x16Array((*[16]int8)(l.three[:16]))).ToBits().Xor(sign).ReshapeToUint16s().ShiftAllRight(3).ReshapeToUint8s().And(low5)
	flat := a1.Average(zero).BitsToInt8().Sub(archsimd.LoadInt8x16Array((*[16]int8)(l.eight[:16]))).And(gentle)
	p1 = sp1.AddSaturated(flat).ToBits().Xor(sign)
	p0 = sp0.AddSaturated(a2.BitsToInt8().Sub(bias)).ToBits().Xor(sign)
	q0 = sq0.SubSaturated(a1.BitsToInt8().Sub(bias)).ToBits().Xor(sign)
	q1 = sq1.SubSaturated(flat).ToBits().Xor(sign)
	p1.StoreArray((*[16]byte)(p[2][:16]))
	p0.StoreArray((*[16]byte)(p[3][:16]))
	q0.StoreArray((*[16]byte)(p[4][:16]))
	q1.StoreArray((*[16]byte)(p[5][:16]))
}

// filterOuterEdge filters the edge in the middle of p. It changes three samples on
// each side.
func filterOuterEdge(p *[8][32]byte, l *limits) {
	p3 := archsimd.LoadUint8x32Array(&p[0])
	p2 := archsimd.LoadUint8x32Array(&p[1])
	p1 := archsimd.LoadUint8x32Array(&p[2])
	p0 := archsimd.LoadUint8x32Array(&p[3])
	q0 := archsimd.LoadUint8x32Array(&p[4])
	q1 := archsimd.LoadUint8x32Array(&p[5])
	q2 := archsimd.LoadUint8x32Array(&p[6])
	q3 := archsimd.LoadUint8x32Array(&p[7])
	var zero u8x32
	near := p1.Max(p0).Sub(p1.Min(p0)).Max(q1.Max(q0).Sub(q1.Min(q0)))
	side := p3.Max(p2).Sub(p3.Min(p2)).Max(p2.Max(p1).Sub(p2.Min(p1))).
		Max(q3.Max(q2).Sub(q3.Min(q2))).Max(q2.Max(q1).Sub(q2.Min(q1))).Max(near)
	x := p0.Max(q0).Sub(p0.Min(q0))
	// 4*x+y <= 2*limit+1 is the same as 2*x+y/2 <= limit.
	half := p1.Max(q1).Sub(p1.Min(q1)).ReshapeToUint16s().ShiftAllRight(1).ReshapeToUint8s().And(archsimd.LoadUint8x32Array(&l.low7))
	mask := x.AddSaturated(x).AddSaturated(half).SubSaturated(archsimd.LoadUint8x32Array(&l.limit)).Or(side.SubSaturated(archsimd.LoadUint8x32Array(&l.interior))).Equal(zero).ToInt8x32()
	gentle := near.SubSaturated(archsimd.LoadUint8x32Array(&l.variance)).Equal(zero).ToInt8x32()

	sign := archsimd.LoadUint8x32Array(&l.sign)
	sp1, sp0 := p1.Xor(sign).BitsToInt8(), p0.Xor(sign).BitsToInt8()
	sq0, sq1 := q0.Xor(sign).BitsToInt8(), q1.Xor(sign).BitsToInt8()
	d := sq0.SubSaturated(sp0)
	a := sp1.SubSaturated(sq1).AddSaturated(d).AddSaturated(d).AddSaturated(d).And(mask)
	weak := a.AndNot(gentle)
	low5, bias := archsimd.LoadUint8x32Array(&l.low5), archsimd.LoadInt8x32Array(&l.sixteen)
	a1 := weak.AddSaturated(archsimd.LoadInt8x32Array(&l.four)).ToBits().Xor(sign).ReshapeToUint16s().ShiftAllRight(3).ReshapeToUint8s().And(low5)
	a2 := weak.AddSaturated(archsimd.LoadInt8x32Array(&l.three)).ToBits().Xor(sign).ReshapeToUint16s().ShiftAllRight(3).ReshapeToUint8s().And(low5)
	sp0 = sp0.AddSaturated(a2.BitsToInt8().Sub(bias))
	sq0 = sq0.SubSaturated(a1.BitsToInt8().Sub(bias))

	// 9, 18 and 27 times each element, plus 63, for even and for odd ones.
	flat := a.And(gentle)
	e := archsimd.LoadUint8x32Array(&l.nineEven).DotProductPairsSaturated(flat)
	o := archsimd.LoadUint8x32Array(&l.nineOdd).DotProductPairsSaturated(flat)
	round, low := archsimd.LoadInt16x16Array(&l.round), archsimd.LoadUint16x16Array(&l.lowByte)
	e1, o1 := e.Add(round), o.Add(round)
	f := e1.ShiftAllRight(7).ToBits().And(low).Or(o1.ShiftAllLeft(1).ToBits().AndNot(low)).ReshapeToUint8s().BitsToInt8()
	p2 = p2.Xor(sign).BitsToInt8().AddSaturated(f).ToBits().Xor(sign)
	q2 = q2.Xor(sign).BitsToInt8().SubSaturated(f).ToBits().Xor(sign)
	e1, o1 = e1.Add(e), o1.Add(o)
	f = e1.ShiftAllRight(7).ToBits().And(low).Or(o1.ShiftAllLeft(1).ToBits().AndNot(low)).ReshapeToUint8s().BitsToInt8()
	p1 = sp1.AddSaturated(f).ToBits().Xor(sign)
	q1 = sq1.SubSaturated(f).ToBits().Xor(sign)
	e1, o1 = e1.Add(e), o1.Add(o)
	f = e1.ShiftAllRight(7).ToBits().And(low).Or(o1.ShiftAllLeft(1).ToBits().AndNot(low)).ReshapeToUint8s().BitsToInt8()
	p0 = sp0.AddSaturated(f).ToBits().Xor(sign)
	q0 = sq0.SubSaturated(f).ToBits().Xor(sign)
	p2.StoreArray(&p[1])
	p1.StoreArray(&p[2])
	p0.StoreArray(&p[3])
	q0.StoreArray(&p[4])
	q1.StoreArray(&p[5])
	q2.StoreArray(&p[6])
}
