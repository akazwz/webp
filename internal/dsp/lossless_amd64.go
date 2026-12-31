//go:build go1.28

package dsp

import "simd/archsimd"

func loadPixels8(p []uint32, i int) archsimd.Uint8x32 {
	return archsimd.LoadUint32x8Array((*[8]uint32)(p[i : i+8 : i+8])).ReshapeToUint8s()
}

func storePixels8(p []uint32, i int, v archsimd.Uint8x32) {
	v.ReshapeToUint32s().StoreArray((*[8]uint32)(p[i : i+8 : i+8]))
}

func addPredictionSIMD(pix, top, topLeft, topRight []uint32, mode int) int {
	n := len(pix) &^ 3
	if n == 0 {
		return 0
	}
	top, topLeft, topRight = top[:n], topLeft[:n], topRight[:n]
	switch mode {
	case 2:
		addPixelsSIMD(pix[:n], top)
	case 3:
		addPixelsSIMD(pix[:n], topRight)
	case 4:
		addPixelsSIMD(pix[:n], topLeft)
	case 8:
		addAverageSIMD(pix[:n], topLeft, top)
	case 9:
		addAverageSIMD(pix[:n], top, topRight)
	}
	return n
}

func addPixelsSIMD(pix, p []uint32) {
	i := 0
	for ; i+8 <= len(pix); i += 8 {
		storePixels8(pix, i, loadPixels8(pix, i).Add(loadPixels8(p, i)))
	}
	if i+4 <= len(pix) {
		storePixels(pix, i, loadPixels(pix, i).Add(loadPixels(p, i)))
	}
}

func addAverageSIMD(pix, a, b []uint32) {
	one := archsimd.BroadcastUint8x32(1)
	i := 0
	for ; i+8 <= len(pix); i += 8 {
		v, w := loadPixels8(a, i), loadPixels8(b, i)
		storePixels8(pix, i, loadPixels8(pix, i).Add(v.Average(w)).Sub(v.Xor(w).And(one)))
	}
	if i+4 <= len(pix) {
		storePixels(pix, i, loadPixels(pix, i).Add(averageDown(loadPixels(a, i), loadPixels(b, i), one.Lo())))
	}
}

func addScaledSIMD(pix []uint32, greenToRed, greenToBlue, redToBlue int8) int {
	// Each pixel is two elements, green and blue below alpha and red. The
	// products of signed bytes fit 16 bits.
	fromGreen := archsimd.BroadcastUint32x8(uint32(uint16(greenToRed))<<16 | uint32(uint16(greenToBlue))).ReshapeToUint16s().BitsToInt16()
	fromRed := archsimd.BroadcastUint32x8(uint32(uint16(redToBlue))).ReshapeToUint16s().BitsToInt16()
	high := archsimd.BroadcastUint32x8(0xff00)
	odd := archsimd.BroadcastUint16x16(255)
	predict := func(color archsimd.Uint32x8, k archsimd.Int16x16) archsimd.Uint8x32 {
		c := color.ReshapeToUint16s().BitsToInt16().ShiftAllRight(8)
		return c.Mul(k).ShiftAllRight(5).ToBits().And(odd).ReshapeToUint8s()
	}
	convert := func(v archsimd.Uint32x8) archsimd.Uint32x8 {
		green := v.And(high)
		w := v.ReshapeToUint8s().Add(predict(green.Or(green.ShiftAllLeft(16)), fromGreen))
		red := w.ReshapeToUint32s().ShiftAllRight(8).And(high)
		return w.Add(predict(red, fromRed)).ReshapeToUint32s()
	}
	i := 0
	for ; i+8 <= len(pix); i += 8 {
		q := (*[8]uint32)(pix[i : i+8 : i+8])
		convert(archsimd.LoadUint32x8Array(q)).StoreArray(q)
	}
	if i+4 <= len(pix) {
		q := (*[4]uint32)(pix[i : i+4 : i+4])
		convert(archsimd.LoadUint32x4Array(q).Enlarge()).Lo().StoreArray(q)
		i += 4
	}
	return i
}

// sumDiff adds up the absolute differences of the first eight bytes, and of the
// others in the second half.
func sumDiff(a, b u8x16) i32x4 { return a.SumOf8AbsDiff(b).ReshapeToUint32s().BitsToInt32() }

func highHalf(v i32x4) i32x4 {
	w := v.ToBits().ReshapeToUint64s()
	return w.InterleaveHi(w).ReshapeToUint32s().BitsToInt32()
}

func allZero(v u8x16) bool { return v.IsZero() }

// flatRunSIMD returns how many pixels are zero and have an equal one at the same
// index in top.
func flatRunSIMD(pix, top []uint32, left uint32) int {
	l := archsimd.BroadcastUint32x8(left).ReshapeToUint8s()
	i := 0
	for ; i+8 <= len(pix) && loadPixels8(pix, i).Or(loadPixels8(top, i).Xor(l)).IsZero(); i += 8 {
	}
	return i
}

func addScaledTilesSIMD(pix, multipliers []uint32, bits int) int {
	high := archsimd.BroadcastUint32x8(0xff00)
	odd := archsimd.BroadcastUint16x16(255)
	n := len(pix) &^ 7
	color := archsimd.BroadcastUint32x8(0xffff00).ReshapeToUint8s()
	for x := 0; x < n; {
		// Often only few pixels have colors that change.
		if x+16 <= n && loadPixels8(pix, x).Or(loadPixels8(pix, x+8)).And(color).IsZero() {
			x += 16
			continue
		}
		m := multipliers[x>>bits]
		if m&0xffffff == 0 {
			x = x&^(1<<bits-1) + 1<<bits
			continue
		}
		fromGreen := archsimd.BroadcastUint32x8(uint32(uint16(int8(m)))<<16 | uint32(uint16(int8(m>>8)))).ReshapeToUint16s().BitsToInt16()
		fromRed := archsimd.BroadcastUint32x8(uint32(uint16(int8(m >> 16)))).ReshapeToUint16s().BitsToInt16()
		for end := min(x&^(1<<bits-1)+1<<bits, n); x < end; x += 8 {
			q := (*[8]uint32)(pix[x : x+8 : x+8])
			v := archsimd.LoadUint32x8Array(q)
			green := v.And(high)
			c := green.Or(green.ShiftAllLeft(16)).ReshapeToUint16s().BitsToInt16().ShiftAllRight(8)
			w := v.ReshapeToUint8s().Add(c.Mul(fromGreen).ShiftAllRight(5).ToBits().And(odd).ReshapeToUint8s())
			c = w.ReshapeToUint32s().ShiftAllRight(8).And(high).ReshapeToUint16s().BitsToInt16().ShiftAllRight(8)
			w.Add(c.Mul(fromRed).ShiftAllRight(5).ToBits().And(odd).ReshapeToUint8s()).ReshapeToUint32s().StoreArray(q)
		}
	}
	return n
}
