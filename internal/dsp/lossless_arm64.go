//go:build go1.28

package dsp

import "simd/archsimd"

// addPixelsSIMD adds other to a multiple of four pixels.
func addPixelsSIMD(pix, other []uint32) {
	i := 0
	for ; i+16 <= len(pix); i += 16 {
		p, q := (*[16]uint32)(pix[i:i+16:i+16]), (*[16]uint32)(other[i:i+16:i+16])
		add := func(p, q *[4]uint32) {
			archsimd.LoadUint32x4Array(p).ReshapeToUint8s().Add(archsimd.LoadUint32x4Array(q).ReshapeToUint8s()).ReshapeToUint32s().StoreArray(p)
		}
		add((*[4]uint32)(p[:4]), (*[4]uint32)(q[:4]))
		add((*[4]uint32)(p[4:8]), (*[4]uint32)(q[4:8]))
		add((*[4]uint32)(p[8:12]), (*[4]uint32)(q[8:12]))
		add((*[4]uint32)(p[12:]), (*[4]uint32)(q[12:]))
	}
	for ; i+4 <= len(pix); i += 4 {
		storePixels(pix, i, loadPixels(pix, i).Add(loadPixels(other, i)))
	}
}

func addPredictionSIMD(pix, top, topLeft, topRight []uint32, mode int) int {
	n := len(pix) &^ 3
	if n == 0 {
		return 0
	}
	top, topLeft, topRight = top[:n], topLeft[:n], topRight[:n]
	one := archsimd.BroadcastUint8x16(1)
	switch mode {
	case 2:
		addPixelsSIMD(pix[:n], top)
	case 3:
		addPixelsSIMD(pix[:n], topRight)
	case 4:
		addPixelsSIMD(pix[:n], topLeft)
	case 8:
		for i := 0; i+4 <= n; i += 4 {
			p := averageDown(loadPixels(topLeft, i), loadPixels(top, i), one)
			storePixels(pix, i, loadPixels(pix, i).Add(p))
		}
	case 9:
		for i := 0; i+4 <= n; i += 4 {
			p := averageDown(loadPixels(top, i), loadPixels(topRight, i), one)
			storePixels(pix, i, loadPixels(pix, i).Add(p))
		}
	}
	return n
}

func addScaledSIMD(pix []uint32, greenToRed, greenToBlue, redToBlue int8) int {
	// Each pixel is two elements, green and blue below alpha and red. The
	// products of signed bytes fit 16 bits.
	fromGreen := archsimd.BroadcastUint32x4(uint32(uint16(greenToRed))<<16 | uint32(uint16(greenToBlue))).ReshapeToUint16s().BitsToInt16()
	fromRed := archsimd.BroadcastUint32x4(uint32(uint16(redToBlue))).ReshapeToUint16s().BitsToInt16()
	high := archsimd.BroadcastUint32x4(0xff00)
	odd := archsimd.BroadcastUint16x8(255)
	predict := func(color archsimd.Uint32x4, k i16x8) u8x16 {
		c := color.ReshapeToUint16s().BitsToInt16().ShiftAllRight(8)
		return c.Mul(k).ShiftAllRight(5).ToBits().And(odd).ReshapeToUint8s()
	}
	n := len(pix) &^ 3
	for i := 0; i+4 <= n; i += 4 {
		q := (*[4]uint32)(pix[i : i+4 : i+4])
		v := archsimd.LoadUint32x4Array(q)
		green := v.And(high)
		w := v.ReshapeToUint8s().Add(predict(green.Or(green.ShiftAllLeft(16)), fromGreen))
		red := w.ReshapeToUint32s().ShiftAllRight(8).And(high)
		w.Add(predict(red, fromRed)).ReshapeToUint32s().StoreArray(q)
	}
	return n
}

// sumDiff adds up the absolute differences of the first eight bytes, of which
// only the first four may differ, and of the others in the second half.
func sumDiff(a, b u8x16) i32x4 { return sumPixels(absDiff16(a, b)) }

func highHalf(v i32x4) i32x4 { return v.HiToLo() }

func allZero(v u8x16) bool {
	return v.ConcatMaxPairs(v).ReshapeToUint64s().Elem(0) == 0
}

// flatRunSIMD returns how many pixels are zero and have an equal one at the same
// index in top.
func flatRunSIMD(pix, top []uint32, left uint32) int {
	l := archsimd.BroadcastUint32x4(left).ReshapeToUint8s()
	i := 0
	for ; i+8 <= len(pix); i += 8 {
		a := loadPixels(pix, i).Or(loadPixels(pix, i+4))
		b := loadPixels(top, i).Xor(l).Or(loadPixels(top, i+4).Xor(l))
		if !allZero(a.Or(b)) {
			break
		}
	}
	return i
}

func addScaledTilesSIMD(pix, multipliers []uint32, bits int) int {
	high := archsimd.BroadcastUint32x4(0xff00)
	odd := archsimd.BroadcastUint16x8(255)
	n := len(pix) &^ 3
	color := archsimd.BroadcastUint32x4(0xffff00).ReshapeToUint8s()
	for x := 0; x < n; {
		// Often only few pixels have colors that change.
		if x+16 <= n {
			a := loadPixels(pix, x).Or(loadPixels(pix, x+4))
			b := loadPixels(pix, x+8).Or(loadPixels(pix, x+12))
			if allZero(a.Or(b).And(color)) {
				x += 16
				continue
			}
		}
		m := multipliers[x>>bits]
		if m&0xffffff == 0 {
			x = x&^(1<<bits-1) + 1<<bits
			continue
		}
		fromGreen := archsimd.BroadcastUint32x4(uint32(uint16(int8(m)))<<16 | uint32(uint16(int8(m>>8)))).ReshapeToUint16s().BitsToInt16()
		fromRed := archsimd.BroadcastUint32x4(uint32(uint16(int8(m >> 16)))).ReshapeToUint16s().BitsToInt16()
		for end := min(x&^(1<<bits-1)+1<<bits, n); x < end; x += 4 {
			q := (*[4]uint32)(pix[x : x+4 : x+4])
			v := archsimd.LoadUint32x4Array(q)
			green := v.And(high)
			c := green.Or(green.ShiftAllLeft(16)).ReshapeToUint16s().BitsToInt16().ShiftAllRight(8)
			w := v.ReshapeToUint8s().Add(c.Mul(fromGreen).ShiftAllRight(5).ToBits().And(odd).ReshapeToUint8s())
			c = w.ReshapeToUint32s().ShiftAllRight(8).And(high).ReshapeToUint16s().BitsToInt16().ShiftAllRight(8)
			w.Add(c.Mul(fromRed).ShiftAllRight(5).ToBits().And(odd).ReshapeToUint8s()).ReshapeToUint32s().StoreArray(q)
		}
	}
	return n
}
