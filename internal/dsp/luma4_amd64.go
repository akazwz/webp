//go:build go1.28

package dsp

import "simd/archsimd"

type i16x16 = archsimd.Int16x16

// Factors for the even and for the odd elements, for DotProductPairs, and the
// order of the bytes of a block in residual4.
var rotation32 = struct {
	cosEven, cosOdd, sinEven, sinOdd [16]int16
	rows                             [32]int8
}{
	cosEven: [16]int16{20091, 0, 20091, 0, 20091, 0, 20091, 0, 20091, 0, 20091, 0, 20091, 0, 20091, 0},
	cosOdd:  [16]int16{0, 20091, 0, 20091, 0, 20091, 0, 20091, 0, 20091, 0, 20091, 0, 20091, 0, 20091},
	sinEven: [16]int16{-30068, 0, -30068, 0, -30068, 0, -30068, 0, -30068, 0, -30068, 0, -30068, 0, -30068, 0},
	sinOdd:  [16]int16{0, -30068, 0, -30068, 0, -30068, 0, -30068, 0, -30068, 0, -30068, 0, -30068, 0, -30068},
	rows: [32]int8{
		0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15,
		0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15,
	},
}

// butterfly32 is one pass of four inverse transforms, with the same rotation as
// in rotate. The upper halves of the products are subtracted and added where
// they are, before those of even elements move down.
func butterfly32(i0, i1, i2, i3 i16x16) (_, _, _, _ i16x16) {
	k := &rotation32
	cosEven, cosOdd := archsimd.LoadInt16x16Array(&k.cosEven), archsimd.LoadInt16x16Array(&k.cosOdd)
	sinEven, sinOdd := archsimd.LoadInt16x16Array(&k.sinEven), archsimd.LoadInt16x16Array(&k.sinOdd)
	odd := archsimd.BroadcastUint32x8(0xffff0000).ReshapeToUint16s()
	ce := i1.DotProductPairs(sinEven).ToBits().ReshapeToUint16s().Sub(i3.DotProductPairs(cosEven).ToBits().ReshapeToUint16s())
	co := i1.DotProductPairs(sinOdd).ToBits().ReshapeToUint16s().Sub(i3.DotProductPairs(cosOdd).ToBits().ReshapeToUint16s())
	de := i1.DotProductPairs(cosEven).ToBits().ReshapeToUint16s().Add(i3.DotProductPairs(sinEven).ToBits().ReshapeToUint16s())
	do := i1.DotProductPairs(cosOdd).ToBits().ReshapeToUint16s().Add(i3.DotProductPairs(sinOdd).ToBits().ReshapeToUint16s())
	c := ce.ReshapeToUint32s().ShiftAllRight(16).ReshapeToUint16s().Or(co.And(odd)).BitsToInt16().Add(i1.Sub(i3))
	d := de.ReshapeToUint32s().ShiftAllRight(16).ReshapeToUint16s().Or(do.And(odd)).BitsToInt16().Add(i1.Add(i3))
	a, b := i0.Add(i2), i0.Sub(i2)
	return a.Add(d), b.Add(c), b.Sub(c), a.Sub(d)
}

// residual4 computes the inverse transforms of four blocks and clears them.
func residual4(in *[4]Block, out *residuals) {
	load := func(a, b *[8]int16) u8x32 {
		return archsimd.LoadInt16x8Array(a).Enlarge().SetHi(archsimd.LoadInt16x8Array(b)).ToBits().ReshapeToUint8s()
	}
	even64 := archsimd.LoadUint8x32Array(&evenQuads).BitsToInt8().ToMask()
	// Blocks 0 and 2 are in the low half, and 1 and 3 in the high one.
	r0, r1 := swap64(load((*[8]int16)(in[0][:8]), (*[8]int16)(in[1][:8])), load((*[8]int16)(in[2][:8]), (*[8]int16)(in[3][:8])), even64)
	r2, r3 := swap64(load((*[8]int16)(in[0][8:]), (*[8]int16)(in[1][8:])), load((*[8]int16)(in[2][8:]), (*[8]int16)(in[3][8:])), even64)
	var zero i16x16
	zero.StoreArray((*[16]int16)(&in[0]))
	zero.StoreArray((*[16]int16)(&in[1]))
	zero.StoreArray((*[16]int16)(&in[2]))
	zero.StoreArray((*[16]int16)(&in[3]))

	signed := func(v u8x32) i16x16 { return v.ReshapeToUint16s().BitsToInt16() }
	bytes := func(v i16x16) u8x32 { return v.ToBits().ReshapeToUint8s() }
	i0, i1, i2, i3 := butterfly32(signed(r0), signed(r1), signed(r2), signed(r3))
	even16 := archsimd.BroadcastUint32x8(0x0000ffff).ReshapeToUint8s()
	even32 := archsimd.BroadcastUint64x4(0xffffffff).ReshapeToUint8s()
	r0, r1 = swap16(bytes(i0), bytes(i1), even16)
	r2, r3 = swap16(bytes(i2), bytes(i3), even16)
	r0, r2 = swap32(r0, r2, even32)
	r1, r3 = swap32(r1, r3, even32)
	i0, i1, i2, i3 = butterfly32(signed(r0).Add(archsimd.BroadcastInt16x16(4)), signed(r1), signed(r2), signed(r3))
	i0, i1, i2, i3 = i0.ShiftAllRight(3), i1.ShiftAllRight(3), i2.ShiftAllRight(3), i3.ShiftAllRight(3)

	// Vectors are columns now. Bytes of two of them fit in one.
	top := archsimd.BroadcastInt16x16(255)
	rows := archsimd.LoadInt8x32Array(&rotation32.rows)
	r0 = bytes(i0.Max(zero).Min(top).Or(i1.Max(zero).Min(top).ShiftAllLeft(8)))
	r1 = bytes(i2.Max(zero).Min(top).Or(i3.Max(zero).Min(top).ShiftAllLeft(8)))
	r0, r1 = swap64(r0, r1, even64)
	r2 = bytes(zero.Sub(i0).Max(zero).Min(top).Or(zero.Sub(i1).Max(zero).Min(top).ShiftAllLeft(8)))
	r3 = bytes(zero.Sub(i2).Max(zero).Min(top).Or(zero.Sub(i3).Max(zero).Min(top).ShiftAllLeft(8)))
	r2, r3 = swap64(r2, r3, even64)
	r0.LookupModOrZeroGrouped(rows).StoreArray((*[32]uint8)(out.add[:32]))
	r1.LookupModOrZeroGrouped(rows).StoreArray((*[32]uint8)(out.add[32:]))
	r2.LookupModOrZeroGrouped(rows).StoreArray((*[32]uint8)(out.sub[:32]))
	r3.LookupModOrZeroGrouped(rows).StoreArray((*[32]uint8)(out.sub[32:]))
}
