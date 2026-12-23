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
	if n == 0 {
		return 0
	}
	cur, left, top, topLeft, topRight = cur[:n], left[:n], top[:n], topLeft[:n], topRight[:n]
	one := archsimd.BroadcastUint8x16(1)
	switch mode {
	case 0:
		p := archsimd.BroadcastUint32x4(0xff000000).ReshapeToUint8s()
		for i := 0; i+4 <= n; i += 4 {
			loadPixels(cur[i:]).Sub(p).ReshapeToUint32s().StoreArray((*[4]uint32)(out[i:]))
		}
	case 1:
		for i := 0; i+4 <= n; i += 4 {
			loadPixels(cur[i:]).Sub(loadPixels(left[i:])).ReshapeToUint32s().StoreArray((*[4]uint32)(out[i:]))
		}
	case 2:
		for i := 0; i+4 <= n; i += 4 {
			loadPixels(cur[i:]).Sub(loadPixels(top[i:])).ReshapeToUint32s().StoreArray((*[4]uint32)(out[i:]))
		}
	case 3:
		for i := 0; i+4 <= n; i += 4 {
			loadPixels(cur[i:]).Sub(loadPixels(topRight[i:])).ReshapeToUint32s().StoreArray((*[4]uint32)(out[i:]))
		}
	case 4:
		for i := 0; i+4 <= n; i += 4 {
			loadPixels(cur[i:]).Sub(loadPixels(topLeft[i:])).ReshapeToUint32s().StoreArray((*[4]uint32)(out[i:]))
		}
	case 5:
		for i := 0; i+4 <= n; i += 4 {
			p := averageDown(averageDown(loadPixels(left[i:]), loadPixels(topRight[i:]), one), loadPixels(top[i:]), one)
			loadPixels(cur[i:]).Sub(p).ReshapeToUint32s().StoreArray((*[4]uint32)(out[i:]))
		}
	case 6:
		for i := 0; i+4 <= n; i += 4 {
			p := averageDown(loadPixels(left[i:]), loadPixels(topLeft[i:]), one)
			loadPixels(cur[i:]).Sub(p).ReshapeToUint32s().StoreArray((*[4]uint32)(out[i:]))
		}
	case 7:
		for i := 0; i+4 <= n; i += 4 {
			p := averageDown(loadPixels(left[i:]), loadPixels(top[i:]), one)
			loadPixels(cur[i:]).Sub(p).ReshapeToUint32s().StoreArray((*[4]uint32)(out[i:]))
		}
	case 8:
		for i := 0; i+4 <= n; i += 4 {
			p := averageDown(loadPixels(topLeft[i:]), loadPixels(top[i:]), one)
			loadPixels(cur[i:]).Sub(p).ReshapeToUint32s().StoreArray((*[4]uint32)(out[i:]))
		}
	case 9:
		for i := 0; i+4 <= n; i += 4 {
			p := averageDown(loadPixels(top[i:]), loadPixels(topRight[i:]), one)
			loadPixels(cur[i:]).Sub(p).ReshapeToUint32s().StoreArray((*[4]uint32)(out[i:]))
		}
	case 10:
		for i := 0; i+4 <= n; i += 4 {
			p := averageDown(averageDown(loadPixels(left[i:]), loadPixels(topLeft[i:]), one), averageDown(loadPixels(top[i:]), loadPixels(topRight[i:]), one), one)
			loadPixels(cur[i:]).Sub(p).ReshapeToUint32s().StoreArray((*[4]uint32)(out[i:]))
		}
	case 11:
		for i := 0; i+4 <= n; i += 4 {
			l, t, tl := loadPixels(left[i:]), loadPixels(top[i:]), loadPixels(topLeft[i:])
			closerLeft := sumPixels(absDiff16(l, tl)).Greater(sumPixels(absDiff16(t, tl)))
			p := l.ReshapeToUint32s().IfElse(closerLeft, t.ReshapeToUint32s()).ReshapeToUint8s()
			loadPixels(cur[i:]).Sub(p).ReshapeToUint32s().StoreArray((*[4]uint32)(out[i:]))
		}
	case 12:
		for i := 0; i+4 <= n; i += 4 {
			l0, l1 := widen(loadPixels(left[i:]))
			t0, t1 := widen(loadPixels(top[i:]))
			c0, c1 := widen(loadPixels(topLeft[i:]))
			p := joinHalves(l0.Add(t0).Sub(c0).SaturateToUint8(), l1.Add(t1).Sub(c1).SaturateToUint8())
			loadPixels(cur[i:]).Sub(p).ReshapeToUint32s().StoreArray((*[4]uint32)(out[i:]))
		}
	case 13:
		for i := 0; i+4 <= n; i += 4 {
			a0, a1 := widen(averageDown(loadPixels(left[i:]), loadPixels(top[i:]), one))
			c0, c1 := widen(loadPixels(topLeft[i:]))
			p := joinHalves(a0.Add(halve(a0.Sub(c0))).SaturateToUint8(), a1.Add(halve(a1.Sub(c1))).SaturateToUint8())
			loadPixels(cur[i:]).Sub(p).ReshapeToUint32s().StoreArray((*[4]uint32)(out[i:]))
		}
	}
	return n
}

func pixelResidualsL1SIMD(cur, left, top, topLeft, topRight []uint32, mode int) (int, uint32) {
	n := len(cur) &^ 3
	if n == 0 {
		return 0, 0
	}
	cur, left, top, topLeft, topRight = cur[:n], left[:n], top[:n], topLeft[:n], topRight[:n]
	var zero u8x16
	var acc i32x4
	one := archsimd.BroadcastUint8x16(1)
	addRes := func(r u8x16) {
		acc = acc.Add(sumPixels(r.Min(zero.Sub(r))))
	}
	switch mode {
	case 0:
		p := archsimd.BroadcastUint32x4(0xff000000).ReshapeToUint8s()
		for i := 0; i+4 <= n; i += 4 {
			addRes(loadPixels(cur[i:]).Sub(p))
		}
	case 1:
		for i := 0; i+4 <= n; i += 4 {
			addRes(loadPixels(cur[i:]).Sub(loadPixels(left[i:])))
		}
	case 2:
		for i := 0; i+4 <= n; i += 4 {
			addRes(loadPixels(cur[i:]).Sub(loadPixels(top[i:])))
		}
	case 3:
		for i := 0; i+4 <= n; i += 4 {
			addRes(loadPixels(cur[i:]).Sub(loadPixels(topRight[i:])))
		}
	case 4:
		for i := 0; i+4 <= n; i += 4 {
			addRes(loadPixels(cur[i:]).Sub(loadPixels(topLeft[i:])))
		}
	case 5:
		for i := 0; i+4 <= n; i += 4 {
			p := averageDown(averageDown(loadPixels(left[i:]), loadPixels(topRight[i:]), one), loadPixels(top[i:]), one)
			addRes(loadPixels(cur[i:]).Sub(p))
		}
	case 6:
		for i := 0; i+4 <= n; i += 4 {
			p := averageDown(loadPixels(left[i:]), loadPixels(topLeft[i:]), one)
			addRes(loadPixels(cur[i:]).Sub(p))
		}
	case 7:
		for i := 0; i+4 <= n; i += 4 {
			p := averageDown(loadPixels(left[i:]), loadPixels(top[i:]), one)
			addRes(loadPixels(cur[i:]).Sub(p))
		}
	case 8:
		for i := 0; i+4 <= n; i += 4 {
			p := averageDown(loadPixels(topLeft[i:]), loadPixels(top[i:]), one)
			addRes(loadPixels(cur[i:]).Sub(p))
		}
	case 9:
		for i := 0; i+4 <= n; i += 4 {
			p := averageDown(loadPixels(top[i:]), loadPixels(topRight[i:]), one)
			addRes(loadPixels(cur[i:]).Sub(p))
		}
	case 10:
		for i := 0; i+4 <= n; i += 4 {
			p := averageDown(averageDown(loadPixels(left[i:]), loadPixels(topLeft[i:]), one), averageDown(loadPixels(top[i:]), loadPixels(topRight[i:]), one), one)
			addRes(loadPixels(cur[i:]).Sub(p))
		}
	case 11:
		for i := 0; i+4 <= n; i += 4 {
			l, t, tl := loadPixels(left[i:]), loadPixels(top[i:]), loadPixels(topLeft[i:])
			closerLeft := sumPixels(absDiff16(l, tl)).Greater(sumPixels(absDiff16(t, tl)))
			p := l.ReshapeToUint32s().IfElse(closerLeft, t.ReshapeToUint32s()).ReshapeToUint8s()
			addRes(loadPixels(cur[i:]).Sub(p))
		}
	case 12:
		for i := 0; i+4 <= n; i += 4 {
			l0, l1 := widen(loadPixels(left[i:]))
			t0, t1 := widen(loadPixels(top[i:]))
			c0, c1 := widen(loadPixels(topLeft[i:]))
			p := joinHalves(l0.Add(t0).Sub(c0).SaturateToUint8(), l1.Add(t1).Sub(c1).SaturateToUint8())
			addRes(loadPixels(cur[i:]).Sub(p))
		}
	case 13:
		for i := 0; i+4 <= n; i += 4 {
			a0, a1 := widen(averageDown(loadPixels(left[i:]), loadPixels(top[i:]), one))
			c0, c1 := widen(loadPixels(topLeft[i:]))
			p := joinHalves(a0.Add(halve(a0.Sub(c0))).SaturateToUint8(), a1.Add(halve(a1.Sub(c1))).SaturateToUint8())
			addRes(loadPixels(cur[i:]).Sub(p))
		}
	}
	return n, uint32(acc.ReduceSum())
}

// halve divides by two, rounding toward zero.
func halve(v i16x8) i16x8 { return v.Sub(v.ShiftAllRight(15)).ShiftAllRight(1) }

func addPredictionSIMD(pix, top, topLeft, topRight []uint32, mode int) int {
	n := len(pix) &^ 3
	if n == 0 {
		return 0
	}
	top, topLeft, topRight = top[:n], topLeft[:n], topRight[:n]
	one := archsimd.BroadcastUint8x16(1)
	switch mode {
	case 2:
		for i := 0; i+4 <= n; i += 4 {
			loadPixels(pix[i:]).Add(loadPixels(top[i:])).ReshapeToUint32s().StoreArray((*[4]uint32)(pix[i:]))
		}
	case 3:
		for i := 0; i+4 <= n; i += 4 {
			loadPixels(pix[i:]).Add(loadPixels(topRight[i:])).ReshapeToUint32s().StoreArray((*[4]uint32)(pix[i:]))
		}
	case 4:
		for i := 0; i+4 <= n; i += 4 {
			loadPixels(pix[i:]).Add(loadPixels(topLeft[i:])).ReshapeToUint32s().StoreArray((*[4]uint32)(pix[i:]))
		}
	case 8:
		for i := 0; i+4 <= n; i += 4 {
			p := averageDown(loadPixels(topLeft[i:]), loadPixels(top[i:]), one)
			loadPixels(pix[i:]).Add(p).ReshapeToUint32s().StoreArray((*[4]uint32)(pix[i:]))
		}
	case 9:
		for i := 0; i+4 <= n; i += 4 {
			p := averageDown(loadPixels(top[i:]), loadPixels(topRight[i:]), one)
			loadPixels(pix[i:]).Add(p).ReshapeToUint32s().StoreArray((*[4]uint32)(pix[i:]))
		}
	}
	return n
}

var shuffles = struct{ next, last, firstFromLast, second, green [16]uint8 }{
	next:          [16]uint8{255, 255, 255, 255, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11},
	last:          [16]uint8{12, 13, 14, 15, 12, 13, 14, 15, 12, 13, 14, 15, 12, 13, 14, 15},
	firstFromLast: [16]uint8{12, 13, 14, 15, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255},
	second:        [16]uint8{255, 255, 255, 255, 255, 255, 255, 255, 4, 5, 6, 7, 4, 5, 6, 7},
	green:         [16]uint8{1, 255, 1, 255, 5, 255, 5, 255, 9, 255, 9, 255, 13, 255, 13, 255},
}

// addFromLeftSIMD handles modes where each pixel depends on the one before. It
// computes four at a time, and that four times, each time getting one more right.
func addFromLeftSIMD(pix []uint32, left uint32, top, topLeft []uint32, mode int) int {
	n := len(pix) &^ 3
	if n == 0 {
		return 0
	}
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
		ffl := archsimd.LoadUint8x16Array(&shuffles.firstFromLast)
		var zero archsimd.Uint32x4
		first := zero.SetElem(0, left).ReshapeToUint8s()
		for i := 0; i+4 <= n; i += 4 {
			v, t, tl := loadPixels(pix[i:]), loadPixels(top[i:]), loadPixels(topLeft[i:])
			toTop := sumPixels(absDiff16(t, tl))
			vt, vl := v.Add(t), v
			l := first
			for range 3 {
				closerLeft := sumPixels(absDiff16(l, tl)).Greater(toTop)
				out := vl.Add(l).ReshapeToUint32s().IfElse(closerLeft, vt.ReshapeToUint32s()).ReshapeToUint8s()
				l = lookup(out, next).Or(first)
			}
			closerLeft := sumPixels(absDiff16(l, tl)).Greater(toTop)
			out := vl.Add(l).ReshapeToUint32s().IfElse(closerLeft, vt.ReshapeToUint32s()).ReshapeToUint8s()
			out.ReshapeToUint32s().StoreArray((*[4]uint32)(pix[i:]))
			first = lookup(out, ffl)
		}
	case 12:
		next := archsimd.LoadUint8x16Array(&shuffles.next)
		ffl := archsimd.LoadUint8x16Array(&shuffles.firstFromLast)
		var zero archsimd.Uint32x4
		first := zero.SetElem(0, left).ReshapeToUint8s()
		for i := 0; i+4 <= n; i += 4 {
			v := loadPixels(pix[i:])
			t0, t1 := widen(loadPixels(top[i:]))
			c0, c1 := widen(loadPixels(topLeft[i:]))
			d0, d1 := t0.Sub(c0), t1.Sub(c1)
			l := first
			for range 3 {
				l0, l1 := widen(l)
				out := v.Add(joinHalves(l0.Add(d0).SaturateToUint8(), l1.Add(d1).SaturateToUint8()))
				l = lookup(out, next).Or(first)
			}
			l0, l1 := widen(l)
			out := v.Add(joinHalves(l0.Add(d0).SaturateToUint8(), l1.Add(d1).SaturateToUint8()))
			out.ReshapeToUint32s().StoreArray((*[4]uint32)(pix[i:]))
			first = lookup(out, ffl)
		}
	case 13:
		one := archsimd.BroadcastUint8x16(1)
		next := archsimd.LoadUint8x16Array(&shuffles.next)
		ffl := archsimd.LoadUint8x16Array(&shuffles.firstFromLast)
		var zero archsimd.Uint32x4
		first := zero.SetElem(0, left).ReshapeToUint8s()
		for i := 0; i+4 <= n; i += 4 {
			v, t := loadPixels(pix[i:]), loadPixels(top[i:])
			c0, c1 := widen(loadPixels(topLeft[i:]))
			l := first
			for range 3 {
				a0, a1 := widen(averageDown(l, t, one))
				out := v.Add(joinHalves(a0.Add(halve(a0.Sub(c0))).SaturateToUint8(), a1.Add(halve(a1.Sub(c1))).SaturateToUint8()))
				l = lookup(out, next).Or(first)
			}
			a0, a1 := widen(averageDown(l, t, one))
			out := v.Add(joinHalves(a0.Add(halve(a0.Sub(c0))).SaturateToUint8(), a1.Add(halve(a1.Sub(c1))).SaturateToUint8()))
			out.ReshapeToUint32s().StoreArray((*[4]uint32)(pix[i:]))
			first = lookup(out, ffl)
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
		q := (*[4]uint32)(pix[i:])
		v := archsimd.LoadUint32x4Array(q)
		green := v.And(high)
		w := v.ReshapeToUint8s().Add(predict(green.Or(green.ShiftAllLeft(16)), fromGreen))
		red := w.ReshapeToUint32s().ShiftAllRight(8).And(high)
		w.Add(predict(red, fromRed)).ReshapeToUint32s().StoreArray(q)
	}
	return n
}

func crossColorStatsSIMD(pix []uint32, width, x0, y0, x1, y1 int) (sGG, sRG, sBG, sRR, sBR int32) {
	var vGG, vRG, vBG, vRR, vBR i32x4
	w := x1 - x0
	nVec := w &^ 3
	for y := y0; y < y1; y++ {
		row := pix[y*width+x0 : y*width+x1]
		for i := 0; i+4 <= nVec; i += 4 {
			u := archsimd.LoadUint32x4Array((*[4]uint32)(row[i:]))
			b := u.ShiftAllLeft(24).BitsToInt32().ShiftAllRight(24)
			g := u.ShiftAllLeft(16).BitsToInt32().ShiftAllRight(24)
			r := u.ShiftAllLeft(8).BitsToInt32().ShiftAllRight(24)
			vGG = vGG.Add(g.Mul(g))
			vRG = vRG.Add(r.Mul(g))
			vBG = vBG.Add(b.Mul(g))
			vRR = vRR.Add(r.Mul(r))
			vBR = vBR.Add(b.Mul(r))
		}
		for i := nVec; i < w; i++ {
			p := row[i]
			r, g, b := int32(int8(p>>16)), int32(int8(p>>8)), int32(int8(p))
			sGG += g * g
			sRG += r * g
			sBG += b * g
			sRR += r * r
			sBR += b * r
		}
	}
	sGG += vGG.ReduceSum()
	sRG += vRG.ReduceSum()
	sBG += vBG.ReduceSum()
	sRR += vRR.ReduceSum()
	sBR += vBR.ReduceSum()
	return
}

func subScaledTileSIMD(pix []uint32, width, x0, y0, x1, y1 int, greenToRed, greenToBlue, redToBlue int8) {
	fromGreen := archsimd.BroadcastUint32x4(uint32(uint16(greenToRed))<<16 | uint32(uint16(greenToBlue))).ReshapeToUint16s().BitsToInt16()
	fromRed := archsimd.BroadcastUint32x4(uint32(uint16(redToBlue))).ReshapeToUint16s().BitsToInt16()
	high := archsimd.BroadcastUint32x4(0xff00)
	odd := archsimd.BroadcastUint16x8(255)
	predict := func(color archsimd.Uint32x4, k i16x8) u8x16 {
		c := color.ReshapeToUint16s().BitsToInt16().ShiftAllRight(8)
		return c.Mul(k).ShiftAllRight(5).ToBits().And(odd).ReshapeToUint8s()
	}
	w := x1 - x0
	nVec := w &^ 3
	for y := y0; y < y1; y++ {
		row := pix[y*width+x0 : y*width+x1]
		for i := 0; i+4 <= nVec; i += 4 {
			q := (*[4]uint32)(row[i:])
			v := archsimd.LoadUint32x4Array(q)
			green := v.And(high)
			out := v.ReshapeToUint8s().Sub(predict(green.Or(green.ShiftAllLeft(16)), fromGreen))
			if redToBlue != 0 {
				red := v.ShiftAllRight(8).And(high)
				out = out.Sub(predict(red, fromRed))
			}
			out.ReshapeToUint32s().StoreArray(q)
		}
		for i := nVec; i < w; i++ {
			p := row[i]
			g, r := int32(int8(p>>8)), int32(int8(p>>16))
			nr := uint8(int32(p>>16&255) - (g*int32(greenToRed))>>5)
			nb := uint8(int32(p&255) - (g*int32(greenToBlue))>>5 - (r*int32(redToBlue))>>5)
			row[i] = p&^0x00ff00ff | uint32(nr)<<16 | uint32(nb)
		}
	}
}

var swapRedBlue = [16]uint8{2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15}
