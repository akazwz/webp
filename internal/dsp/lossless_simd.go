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

func addPredictionSIMD(pix, top, topLeft, topRight []uint32, mode int) int {
	n := len(pix) &^ 3
	top, topLeft, topRight = top[:n], topLeft[:n], topRight[:n]
	one := archsimd.BroadcastUint8x16(1)
	for i := 0; i+4 <= n; i += 4 {
		var p u8x16
		switch mode {
		case 2:
			p = loadPixels(top[i:])
		case 3:
			p = loadPixels(topRight[i:])
		case 4:
			p = loadPixels(topLeft[i:])
		case 8:
			p = averageDown(loadPixels(topLeft[i:]), loadPixels(top[i:]), one)
		case 9:
			p = averageDown(loadPixels(top[i:]), loadPixels(topRight[i:]), one)
		}
		loadPixels(pix[i:]).Add(p).ReshapeToUint32s().StoreArray((*[4]uint32)(pix[i:]))
	}
	return n
}

var shuffles = struct{ next, last, second, green [16]uint8 }{
	next:   [16]uint8{255, 255, 255, 255, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11},
	last:   [16]uint8{12, 13, 14, 15, 12, 13, 14, 15, 12, 13, 14, 15, 12, 13, 14, 15},
	second: [16]uint8{255, 255, 255, 255, 255, 255, 255, 255, 4, 5, 6, 7, 4, 5, 6, 7},
	green:  [16]uint8{1, 255, 1, 255, 5, 255, 5, 255, 9, 255, 9, 255, 13, 255, 13, 255},
}

// addFromLeftSIMD handles modes where each pixel depends on the one before. It
// computes four at a time, and that four times, each time getting one more right.
func addFromLeftSIMD(pix []uint32, left uint32, top, topLeft []uint32, mode int) int {
	n := len(pix) &^ 3
	top, topLeft = top[:n], topLeft[:n]
	switch mode {
	case 1:
		last, second := archsimd.LoadUint8x16Array(&shuffles.last), archsimd.LoadUint8x16Array(&shuffles.second)
		l := archsimd.BroadcastUint32x4(left).ReshapeToUint8s()
		for i := 0; i+4 <= n; i += 4 {
			v := loadPixels(pix[i:])
			v = v.Add(v.ReshapeToUint64s().ShiftAllLeft(32).ReshapeToUint8s())
			v = v.Add(lookup(v, second)).Add(l)
			v.ReshapeToUint32s().StoreArray((*[4]uint32)(pix[i:]))
			l = lookup(v, last)
		}
	case 11:
		next := archsimd.LoadUint8x16Array(&shuffles.next)
		for i := 0; i+4 <= n; i += 4 {
			v, t, tl := loadPixels(pix[i:]), loadPixels(top[i:]), loadPixels(topLeft[i:])
			toTop := sumPixels(absDiff16(t, tl))
			vt, vl := v.Add(t), v
			var zero archsimd.Uint32x4
			first := zero.SetElem(0, left).ReshapeToUint8s()
			l := first
			var out u8x16
			for range 4 {
				closerLeft := sumPixels(absDiff16(l, tl)).Greater(toTop)
				out = vl.Add(l).ReshapeToUint32s().IfElse(closerLeft, vt.ReshapeToUint32s()).ReshapeToUint8s()
				l = lookup(out, next).Or(first)
			}
			out.ReshapeToUint32s().StoreArray((*[4]uint32)(pix[i:]))
			left = pix[i+3]
		}
	case 12:
		next := archsimd.LoadUint8x16Array(&shuffles.next)
		for i := 0; i+4 <= n; i += 4 {
			v := loadPixels(pix[i:])
			t0, t1 := widen(loadPixels(top[i:]))
			c0, c1 := widen(loadPixels(topLeft[i:]))
			d0, d1 := t0.Sub(c0), t1.Sub(c1)
			var zero archsimd.Uint32x4
			first := zero.SetElem(0, left).ReshapeToUint8s()
			l := first
			var out u8x16
			for range 4 {
				l0, l1 := widen(l)
				out = v.Add(joinHalves(l0.Add(d0).SaturateToUint8(), l1.Add(d1).SaturateToUint8()))
				l = lookup(out, next).Or(first)
			}
			out.ReshapeToUint32s().StoreArray((*[4]uint32)(pix[i:]))
			left = pix[i+3]
		}
	case 13:
		one := archsimd.BroadcastUint8x16(1)
		next := archsimd.LoadUint8x16Array(&shuffles.next)
		for i := 0; i+4 <= n; i += 4 {
			v, t := loadPixels(pix[i:]), loadPixels(top[i:])
			c0, c1 := widen(loadPixels(topLeft[i:]))
			var zero archsimd.Uint32x4
			first := zero.SetElem(0, left).ReshapeToUint8s()
			l := first
			var out u8x16
			for range 4 {
				a0, a1 := widen(averageDown(l, t, one))
				out = v.Add(joinHalves(a0.Add(halve(a0.Sub(c0))).SaturateToUint8(), a1.Add(halve(a1.Sub(c1))).SaturateToUint8()))
				l = lookup(out, next).Or(first)
			}
			out.ReshapeToUint32s().StoreArray((*[4]uint32)(pix[i:]))
			left = pix[i+3]
		}
	}
	return n
}

func addGreenSIMD(pix []uint32) int {
	green := archsimd.LoadUint8x16Array(&shuffles.green)
	n := len(pix) &^ 3
	for i := 0; i+4 <= n; i += 4 {
		v := loadPixels(pix[i:])
		v.Add(lookup(v, green)).ReshapeToUint32s().StoreArray((*[4]uint32)(pix[i:]))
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
		q := (*[4]uint32)(pix[i:])
		v := archsimd.LoadUint32x4Array(q)
		green := v.And(high)
		w := v.ReshapeToUint8s().Add(predict(green.Or(green.ShiftAllLeft(16)), fromGreen))
		red := w.ReshapeToUint32s().ShiftAllRight(8).And(high)
		w.Add(predict(red, fromRed)).ReshapeToUint32s().StoreArray(q)
	}
	return n
}

var swapRedBlue = [16]uint8{2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15}

func storeRGBASIMD(dst []byte, pix []uint32) int {
	idx := archsimd.LoadUint8x16Array(&swapRedBlue)
	n := len(pix) &^ 3
	for i := 0; i+4 <= n; i += 4 {
		lookup(loadPixels(pix[i:]), idx).StoreArray((*[16]byte)(dst[4*i:]))
	}
	return n
}
