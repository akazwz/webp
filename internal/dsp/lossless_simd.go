//go:build go1.28 && (arm64 || amd64)

package dsp

import "simd/archsimd"

func loadPixels(p []uint32) u8x16 {
	return archsimd.LoadUint32x4Array((*[4]uint32)(p)).ReshapeToUint8s()
}

// averageDown is the average rounded down, given a vector of ones.
func averageDown(a, b, one u8x16) u8x16 {
	return a.Average(b).Sub(a.Xor(b).And(one))
}

// sumPixels adds up the four bytes of each pixel.
func sumPixels(v u8x16) i32x4 {
	w := v.ReshapeToUint16s()
	w = w.And(archsimd.BroadcastUint16x8(255)).Add(w.ShiftAllRight(8))
	s := w.ReshapeToUint32s()
	return s.And(archsimd.BroadcastUint32x4(0xffff)).Add(s.ShiftAllRight(16)).BitsToInt32()
}

func pixelResidualsSIMD(out, cur, left, top, topLeft, topRight []uint32, mode int) int {
	n := len(out) &^ 3
	cur, left, top, topLeft, topRight = cur[:n], left[:n], top[:n], topLeft[:n], topRight[:n]
	one := archsimd.BroadcastUint8x16(1)
	for i := 0; i+4 <= n; i += 4 {
		var p u8x16
		l, t, tl := loadPixels(left[i:]), loadPixels(top[i:]), loadPixels(topLeft[i:])
		switch mode {
		case 0:
			p = archsimd.BroadcastUint32x4(0xff000000).ReshapeToUint8s()
		case 1:
			p = l
		case 2:
			p = t
		case 3:
			p = loadPixels(topRight[i:])
		case 4:
			p = tl
		case 5:
			p = averageDown(averageDown(l, loadPixels(topRight[i:]), one), t, one)
		case 6:
			p = averageDown(l, tl, one)
		case 7:
			p = averageDown(l, t, one)
		case 8:
			p = averageDown(tl, t, one)
		case 9:
			p = averageDown(t, loadPixels(topRight[i:]), one)
		case 10:
			p = averageDown(averageDown(l, tl, one), averageDown(t, loadPixels(topRight[i:]), one), one)
		case 11:
			closerLeft := sumPixels(absDiff16(l, tl)).Greater(sumPixels(absDiff16(t, tl)))
			p = l.ReshapeToUint32s().IfElse(closerLeft, t.ReshapeToUint32s()).ReshapeToUint8s()
		case 12:
			l0, l1 := widen(l)
			t0, t1 := widen(t)
			c0, c1 := widen(tl)
			p = joinHalves(l0.Add(t0).Sub(c0).SaturateToUint8(), l1.Add(t1).Sub(c1).SaturateToUint8())
		case 13:
			a0, a1 := widen(averageDown(l, t, one))
			c0, c1 := widen(tl)
			p = joinHalves(a0.Add(halve(a0.Sub(c0))).SaturateToUint8(), a1.Add(halve(a1.Sub(c1))).SaturateToUint8())
		}
		loadPixels(cur[i:]).Sub(p).ReshapeToUint32s().StoreArray((*[4]uint32)(out[i:]))
	}
	return n
}

// halve divides by two, rounding toward zero.
func halve(v i16x8) i16x8 { return v.Sub(v.ShiftAllRight(15)).ShiftAllRight(1) }

func subtractScaledSIMD(out, v, a, b []int16, ma, mb int8) {
	v, a, b = v[:len(out)], a[:len(out)], b[:len(out)]
	ka, kb := archsimd.BroadcastInt16x8(int16(ma)), archsimd.BroadcastInt16x8(int16(mb))
	for i := 0; i+8 <= len(out); i += 8 {
		x := archsimd.LoadInt16x8Array((*[8]int16)(a[i:])).Mul(ka).ShiftAllRight(5)
		y := archsimd.LoadInt16x8Array((*[8]int16)(b[i:])).Mul(kb).ShiftAllRight(5)
		archsimd.LoadInt16x8Array((*[8]int16)(v[i:])).Sub(x).Sub(y).StoreArray((*[8]int16)(out[i:]))
	}
}
