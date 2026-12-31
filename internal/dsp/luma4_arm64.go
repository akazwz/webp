//go:build go1.28

package dsp

import "simd/archsimd"

// residual4 computes the inverse transforms of four blocks and clears them.
func residual4(in *[4]Block, out *residuals) {
	var zero i16x8
	for h := 0; h < 4; h += 2 {
		p := (*[2]Block)(in[h:])
		a01 := archsimd.LoadInt16x8Array((*[8]int16)(p[0][0:8]))
		a23 := archsimd.LoadInt16x8Array((*[8]int16)(p[0][8:16]))
		b01 := archsimd.LoadInt16x8Array((*[8]int16)(p[1][0:8]))
		b23 := archsimd.LoadInt16x8Array((*[8]int16)(p[1][8:16]))
		zero.StoreArray((*[8]int16)(p[0][0:8]))
		zero.StoreArray((*[8]int16)(p[0][8:16]))
		zero.StoreArray((*[8]int16)(p[1][0:8]))
		zero.StoreArray((*[8]int16)(p[1][8:16]))
		i0, i1, i2, i3 := lo64(a01, b01), hi64(a01, b01), lo64(a23, b23), hi64(a23, b23)
		a, b := i0.Add(i2), i0.Sub(i2)
		c, d := rotate(i1, i3)
		i0, i1, i2, i3 = transpose4x4(a.Add(d), b.Add(c), b.Sub(c), a.Sub(d))
		i0 = i0.Add(archsimd.BroadcastInt16x8(4))
		a, b = i0.Add(i2), i0.Sub(i2)
		c, d = rotate(i1, i3)
		i0, i1, i2, i3 = transpose4x4(a.Add(d).ShiftAllRight(3), b.Add(c).ShiftAllRight(3),
			b.Sub(c).ShiftAllRight(3), a.Sub(d).ShiftAllRight(3))
		a01, a23, b01, b23 = lo64(i0, i1), lo64(i2, i3), hi64(i0, i1), hi64(i2, i3)
		joinHalves(a01.SaturateToUint8(), a23.SaturateToUint8()).StoreArray((*[16]uint8)(out.add[16*h:]))
		joinHalves(b01.SaturateToUint8(), b23.SaturateToUint8()).StoreArray((*[16]uint8)(out.add[16*(h+1):]))
		joinHalves(zero.Sub(a01).SaturateToUint8(), zero.Sub(a23).SaturateToUint8()).StoreArray((*[16]uint8)(out.sub[16*h:]))
		joinHalves(zero.Sub(b01).SaturateToUint8(), zero.Sub(b23).SaturateToUint8()).StoreArray((*[16]uint8)(out.sub[16*(h+1):]))
	}
}
