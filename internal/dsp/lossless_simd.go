//go:build go1.28 && (arm64 || amd64)

package dsp

import "simd/archsimd"

func loadPixels(p []uint32, i int) u8x16 {
	return archsimd.LoadUint32x4Array((*[4]uint32)(p[i : i+4 : i+4])).ReshapeToUint8s()
}

func storePixels(p []uint32, i int, v u8x16) {
	v.ReshapeToUint32s().StoreArray((*[4]uint32)(p[i : i+4 : i+4]))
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
			storePixels(out, i, loadPixels(cur, i).Sub(p))
		}
	case 1:
		for i := 0; i+4 <= n; i += 4 {
			storePixels(out, i, loadPixels(cur, i).Sub(loadPixels(left, i)))
		}
	case 2:
		for i := 0; i+4 <= n; i += 4 {
			storePixels(out, i, loadPixels(cur, i).Sub(loadPixels(top, i)))
		}
	case 3:
		for i := 0; i+4 <= n; i += 4 {
			storePixels(out, i, loadPixels(cur, i).Sub(loadPixels(topRight, i)))
		}
	case 4:
		for i := 0; i+4 <= n; i += 4 {
			storePixels(out, i, loadPixels(cur, i).Sub(loadPixels(topLeft, i)))
		}
	case 5:
		for i := 0; i+4 <= n; i += 4 {
			p := averageDown(averageDown(loadPixels(left, i), loadPixels(topRight, i), one), loadPixels(top, i), one)
			storePixels(out, i, loadPixels(cur, i).Sub(p))
		}
	case 6:
		for i := 0; i+4 <= n; i += 4 {
			p := averageDown(loadPixels(left, i), loadPixels(topLeft, i), one)
			storePixels(out, i, loadPixels(cur, i).Sub(p))
		}
	case 7:
		for i := 0; i+4 <= n; i += 4 {
			p := averageDown(loadPixels(left, i), loadPixels(top, i), one)
			storePixels(out, i, loadPixels(cur, i).Sub(p))
		}
	case 8:
		for i := 0; i+4 <= n; i += 4 {
			p := averageDown(loadPixels(topLeft, i), loadPixels(top, i), one)
			storePixels(out, i, loadPixels(cur, i).Sub(p))
		}
	case 9:
		for i := 0; i+4 <= n; i += 4 {
			p := averageDown(loadPixels(top, i), loadPixels(topRight, i), one)
			storePixels(out, i, loadPixels(cur, i).Sub(p))
		}
	case 10:
		for i := 0; i+4 <= n; i += 4 {
			p := averageDown(averageDown(loadPixels(left, i), loadPixels(topLeft, i), one), averageDown(loadPixels(top, i), loadPixels(topRight, i), one), one)
			storePixels(out, i, loadPixels(cur, i).Sub(p))
		}
	case 11:
		for i := 0; i+4 <= n; i += 4 {
			l, t, tl := loadPixels(left, i), loadPixels(top, i), loadPixels(topLeft, i)
			closerLeft := sumPixels(absDiff16(l, tl)).Greater(sumPixels(absDiff16(t, tl)))
			p := l.ReshapeToUint32s().IfElse(closerLeft, t.ReshapeToUint32s()).ReshapeToUint8s()
			storePixels(out, i, loadPixels(cur, i).Sub(p))
		}
	case 12:
		for i := 0; i+4 <= n; i += 4 {
			l0, l1 := widen(loadPixels(left, i))
			t0, t1 := widen(loadPixels(top, i))
			c0, c1 := widen(loadPixels(topLeft, i))
			p := joinHalves(l0.Add(t0).Sub(c0).SaturateToUint8(), l1.Add(t1).Sub(c1).SaturateToUint8())
			storePixels(out, i, loadPixels(cur, i).Sub(p))
		}
	case 13:
		for i := 0; i+4 <= n; i += 4 {
			a0, a1 := widen(averageDown(loadPixels(left, i), loadPixels(top, i), one))
			c0, c1 := widen(loadPixels(topLeft, i))
			p := joinHalves(a0.Add(halve(a0.Sub(c0))).SaturateToUint8(), a1.Add(halve(a1.Sub(c1))).SaturateToUint8())
			storePixels(out, i, loadPixels(cur, i).Sub(p))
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
			addRes(loadPixels(cur, i).Sub(p))
		}
	case 1:
		for i := 0; i+4 <= n; i += 4 {
			addRes(loadPixels(cur, i).Sub(loadPixels(left, i)))
		}
	case 2:
		for i := 0; i+4 <= n; i += 4 {
			addRes(loadPixels(cur, i).Sub(loadPixels(top, i)))
		}
	case 3:
		for i := 0; i+4 <= n; i += 4 {
			addRes(loadPixels(cur, i).Sub(loadPixels(topRight, i)))
		}
	case 4:
		for i := 0; i+4 <= n; i += 4 {
			addRes(loadPixels(cur, i).Sub(loadPixels(topLeft, i)))
		}
	case 5:
		for i := 0; i+4 <= n; i += 4 {
			p := averageDown(averageDown(loadPixels(left, i), loadPixels(topRight, i), one), loadPixels(top, i), one)
			addRes(loadPixels(cur, i).Sub(p))
		}
	case 6:
		for i := 0; i+4 <= n; i += 4 {
			p := averageDown(loadPixels(left, i), loadPixels(topLeft, i), one)
			addRes(loadPixels(cur, i).Sub(p))
		}
	case 7:
		for i := 0; i+4 <= n; i += 4 {
			p := averageDown(loadPixels(left, i), loadPixels(top, i), one)
			addRes(loadPixels(cur, i).Sub(p))
		}
	case 8:
		for i := 0; i+4 <= n; i += 4 {
			p := averageDown(loadPixels(topLeft, i), loadPixels(top, i), one)
			addRes(loadPixels(cur, i).Sub(p))
		}
	case 9:
		for i := 0; i+4 <= n; i += 4 {
			p := averageDown(loadPixels(top, i), loadPixels(topRight, i), one)
			addRes(loadPixels(cur, i).Sub(p))
		}
	case 10:
		for i := 0; i+4 <= n; i += 4 {
			p := averageDown(averageDown(loadPixels(left, i), loadPixels(topLeft, i), one), averageDown(loadPixels(top, i), loadPixels(topRight, i), one), one)
			addRes(loadPixels(cur, i).Sub(p))
		}
	case 11:
		for i := 0; i+4 <= n; i += 4 {
			l, t, tl := loadPixels(left, i), loadPixels(top, i), loadPixels(topLeft, i)
			closerLeft := sumPixels(absDiff16(l, tl)).Greater(sumPixels(absDiff16(t, tl)))
			p := l.ReshapeToUint32s().IfElse(closerLeft, t.ReshapeToUint32s()).ReshapeToUint8s()
			addRes(loadPixels(cur, i).Sub(p))
		}
	case 12:
		for i := 0; i+4 <= n; i += 4 {
			l0, l1 := widen(loadPixels(left, i))
			t0, t1 := widen(loadPixels(top, i))
			c0, c1 := widen(loadPixels(topLeft, i))
			p := joinHalves(l0.Add(t0).Sub(c0).SaturateToUint8(), l1.Add(t1).Sub(c1).SaturateToUint8())
			addRes(loadPixels(cur, i).Sub(p))
		}
	case 13:
		for i := 0; i+4 <= n; i += 4 {
			a0, a1 := widen(averageDown(loadPixels(left, i), loadPixels(top, i), one))
			c0, c1 := widen(loadPixels(topLeft, i))
			p := joinHalves(a0.Add(halve(a0.Sub(c0))).SaturateToUint8(), a1.Add(halve(a1.Sub(c1))).SaturateToUint8())
			addRes(loadPixels(cur, i).Sub(p))
		}
	}
	return n, uint32(acc.ReduceSum())
}

// halve divides by two, rounding toward zero.
func halve(v i16x8) i16x8 { return v.Sub(v.ShiftAllRight(15)).ShiftAllRight(1) }

func crossColorStatsSIMD(pix []uint32, width, x0, y0, x1, y1 int) (sGG, sRG, sBG, sRR, sBR int32) {
	var vGG, vRG, vBG, vRR, vBR i32x4
	w := x1 - x0
	nVec := w &^ 3
	for y := y0; y < y1; y++ {
		row := pix[y*width+x0 : y*width+x1]
		for i := 0; i+4 <= nVec; i += 4 {
			u := archsimd.LoadUint32x4Array((*[4]uint32)(row[i : i+4 : i+4]))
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
			q := (*[4]uint32)(row[i : i+4 : i+4])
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

var greenBytes = [16]uint8{1, 5, 9, 13, 1, 5, 9, 13, 1, 5, 9, 13, 1, 5, 9, 13}

func greenSIMD(dst []byte, pix []uint32) int {
	idx := archsimd.LoadUint8x16Array(&greenBytes)
	n := len(pix) &^ 15
	for i := 0; i+16 <= n; i += 16 {
		a, b := lookup(loadPixels(pix, i), idx).ReshapeToUint32s(), lookup(loadPixels(pix, i+4), idx).ReshapeToUint32s()
		c, d := lookup(loadPixels(pix, i+8), idx).ReshapeToUint32s(), lookup(loadPixels(pix, i+12), idx).ReshapeToUint32s()
		joinHalves(a.InterleaveLo(b).ReshapeToUint8s(), c.InterleaveLo(d).ReshapeToUint8s()).StoreArray((*[16]byte)(dst[i:]))
	}
	return n
}

// nextPixel moves the second of four pixels to the front, and the last one to
// the third place.
func nextPixel(v u8x16) u8x16 { return v.ReshapeToUint64s().ShiftAllRight(32).ReshapeToUint8s() }

// highPixels moves the last two of four pixels to the front.
func highPixels(v u8x16) u8x16 {
	w := v.ReshapeToUint64s()
	return w.InterleaveHi(w).ReshapeToUint8s()
}

// firstPixel repeats the first pixel.
func firstPixel(v u8x16) u8x16 {
	w := v.ReshapeToUint32s().InterleaveLo(v.ReshapeToUint32s()).ReshapeToUint8s()
	return joinHalves(w, w)
}

// joinPixels returns the first pixels of the vectors.
func joinPixels(a, b, c, d u8x16) u8x16 {
	ab := a.ReshapeToUint32s().InterleaveLo(b.ReshapeToUint32s())
	cd := c.ReshapeToUint32s().InterleaveLo(d.ReshapeToUint32s())
	return joinHalves(ab.ReshapeToUint8s(), cd.ReshapeToUint8s())
}

// addFromLeftSIMD handles modes where each pixel depends on the one before. The
// steps from one to the next determine the speed, so they have few operations.
// Averages round down, but the processor's round up. Those of the complements are
// the complements of what is needed, so modes with averages work on complements.
//
// Where the pixels above are all equal, which is common in graphics, some modes
// predict the left one.
func addFromLeftSIMD(pix []uint32, left uint32, top, topLeft, topRight []uint32, mode int) int {
	n := len(pix) &^ 3
	if n == 0 {
		return 0
	}
	pix, top, topLeft, topRight = pix[:n], top[:n], topLeft[:n], topRight[:n]
	var zero u8x16
	l := zero.ReshapeToUint32s().SetElem(0, left).ReshapeToUint8s()
	ones := archsimd.BroadcastUint8x16(255)
	switch mode {
	case 1:
		addLeft(pix, left)
	case 5:
		l = l.Xor(ones)
		for i := 0; i+4 <= len(pix); i += 4 {
			v, t, tr := loadPixels(pix, i), loadPixels(top, i).Xor(ones), loadPixels(topRight, i).Xor(ones)
			p0 := l.Average(tr).Average(t).Sub(v)
			p1 := p0.Average(nextPixel(tr)).Average(nextPixel(t)).Sub(nextPixel(v))
			v, t, tr = highPixels(v), highPixels(t), highPixels(tr)
			p2 := p1.Average(tr).Average(t).Sub(v)
			l = p2.Average(nextPixel(tr)).Average(nextPixel(t)).Sub(nextPixel(v))
			storePixels(pix, i, joinPixels(p0, p1, p2, l).Xor(ones))
		}
	case 6, 7:
		if mode == 6 {
			top = topLeft
		}
		l = l.Xor(ones)
		for i := 0; i+4 <= len(pix); i += 4 {
			v, t := loadPixels(pix, i), loadPixels(top, i).Xor(ones)
			p0 := l.Average(t).Sub(v)
			p1 := p0.Average(nextPixel(t)).Sub(nextPixel(v))
			v, t = highPixels(v), highPixels(t)
			p2 := p1.Average(t).Sub(v)
			l = p2.Average(nextPixel(t)).Sub(nextPixel(v))
			storePixels(pix, i, joinPixels(p0, p1, p2, l).Xor(ones))
		}
	case 10:
		l = l.Xor(ones)
		for i := 0; i+4 <= len(pix); i += 4 {
			v, tl := loadPixels(pix, i), loadPixels(topLeft, i).Xor(ones)
			t := loadPixels(top, i).Xor(ones).Average(loadPixels(topRight, i).Xor(ones))
			p0 := l.Average(tl).Average(t).Sub(v)
			p1 := p0.Average(nextPixel(tl)).Average(nextPixel(t)).Sub(nextPixel(v))
			v, t, tl = highPixels(v), highPixels(t), highPixels(tl)
			p2 := p1.Average(tl).Average(t).Sub(v)
			l = p2.Average(nextPixel(tl)).Average(nextPixel(t)).Sub(nextPixel(v))
			storePixels(pix, i, joinPixels(p0, p1, p2, l).Xor(ones))
		}
	case 11:
		addSelected(pix, left, top, topLeft)
	case 12:
		// Of the difference to add and the one to subtract, one is zero.
		for i := 0; i+4 <= len(pix); i += 4 {
			v, t, tl := loadPixels(pix, i), loadPixels(top, i), loadPixels(topLeft, i)
			if allZero(t.Xor(tl)) {
				l = addLeft4(pix[i:i+4], l)
				continue
			}
			more, less := t.SubSaturated(tl), tl.SubSaturated(t)
			p0 := l.AddSaturated(more).SubSaturated(less).Add(v)
			p1 := p0.AddSaturated(nextPixel(more)).SubSaturated(nextPixel(less)).Add(nextPixel(v))
			v, more, less = highPixels(v), highPixels(more), highPixels(less)
			p2 := p1.AddSaturated(more).SubSaturated(less).Add(v)
			l = p2.AddSaturated(nextPixel(more)).SubSaturated(nextPixel(less)).Add(nextPixel(v))
			storePixels(pix, i, joinPixels(p0, p1, p2, l))
		}
	case 13:
		low := archsimd.BroadcastUint8x16(127)
		half := func(v u8x16) u8x16 { return v.ReshapeToUint16s().ShiftAllRight(1).ReshapeToUint8s().And(low) }
		step := func(l, v, t, tl u8x16) u8x16 {
			a := l.Average(t)
			return a.SubSaturated(half(tl.SubSaturated(a))).AddSaturated(half(a.SubSaturated(tl))).Sub(v)
		}
		l = l.Xor(ones)
		for i := 0; i+4 <= len(pix); i += 4 {
			v, t, tl := loadPixels(pix, i), loadPixels(top, i).Xor(ones), loadPixels(topLeft, i).Xor(ones)
			p0 := step(l, v, t, tl)
			p1 := step(p0, nextPixel(v), nextPixel(t), nextPixel(tl))
			v, t, tl = highPixels(v), highPixels(t), highPixels(tl)
			p2 := step(p1, v, t, tl)
			l = step(p2, nextPixel(v), nextPixel(t), nextPixel(tl))
			storePixels(pix, i, joinPixels(p0, p1, p2, l).Xor(ones))
		}
	}
	return n
}

// addSelected adds the left pixel or the one above, whichever is closer to the
// gradient.
func addSelected(pix []uint32, left uint32, top, topLeft []uint32) {
	top, topLeft = top[:len(pix)], topLeft[:len(pix)]
	var zero u8x16
	l := zero.ReshapeToUint32s().SetElem(0, left).ReshapeToUint8s()
	// One pixel in each half, and zeros, so that the sums are for one pixel.
	lower := func(v u8x16) u8x16 {
		return v.ReshapeToUint32s().InterleaveLo(zero.ReshapeToUint32s()).ReshapeToUint8s()
	}
	upper := func(v u8x16) u8x16 {
		return v.ReshapeToUint32s().InterleaveHi(zero.ReshapeToUint32s()).ReshapeToUint8s()
	}
	step := func(l, v, vt, tl u8x16, toTop archsimd.Int32x4) u8x16 {
		closerLeft := sumDiff(l, tl).Greater(toTop)
		return v.Add(l).ReshapeToUint32s().IfElse(closerLeft, vt.ReshapeToUint32s()).ReshapeToUint8s()
	}
	for i := 0; i+4 <= len(pix); i += 4 {
		v, t, tl := loadPixels(pix, i), loadPixels(top, i), loadPixels(topLeft, i)
		if allZero(t.Xor(tl)) {
			l = addLeft4(pix[i:i+4], l)
			continue
		}
		vt := v.Add(t)
		v0, vt0, tl0 := lower(v), lower(vt), lower(tl)
		to := sumDiff(lower(t), tl0)
		p0 := step(l, v0, vt0, tl0, to)
		p1 := step(p0, highPixels(v0), highPixels(vt0), highPixels(tl0), highHalf(to))
		v0, vt0, tl0 = upper(v), upper(vt), upper(tl)
		to = sumDiff(upper(t), tl0)
		p2 := step(p1, v0, vt0, tl0, to)
		l = step(p2, highPixels(v0), highPixels(vt0), highPixels(tl0), highHalf(to))
		storePixels(pix, i, joinPixels(p0, p1, p2, l))
	}
}

var shuffles = struct{ last, second, green [16]uint8 }{
	last:   [16]uint8{12, 13, 14, 15, 12, 13, 14, 15, 12, 13, 14, 15, 12, 13, 14, 15},
	second: [16]uint8{255, 255, 255, 255, 255, 255, 255, 255, 4, 5, 6, 7, 4, 5, 6, 7},
	green:  [16]uint8{1, 255, 1, 255, 5, 255, 5, 255, 9, 255, 9, 255, 13, 255, 13, 255},
}

// addLeft4 adds the left pixel, given at the front of a vector, to four pixels, and
// returns the last one in the same way, followed by zeros.
func addLeft4(pix []uint32, left u8x16) u8x16 {
	var zero u8x16
	second := archsimd.LoadUint8x16Array(&shuffles.second)
	v := loadPixels(pix, 0)
	v = v.Add(v.ReshapeToUint64s().ShiftAllLeft(32).ReshapeToUint8s())
	v = v.Add(lookup(v, second)).Add(firstPixel(left))
	storePixels(pix, 0, v)
	return v.ConcatWindow(zero, 12)
}

// addLeft adds up four pixels at a time. The next four take no part in the steps
// from one round to the next, except for the last one.
func addLeft(pix []uint32, left uint32) {
	last, second := archsimd.LoadUint8x16Array(&shuffles.last), archsimd.LoadUint8x16Array(&shuffles.second)
	l := archsimd.BroadcastUint32x4(left).ReshapeToUint8s()
	sums := func(i int) u8x16 {
		v := loadPixels(pix, i)
		v = v.Add(v.ReshapeToUint64s().ShiftAllLeft(32).ReshapeToUint8s())
		return v.Add(lookup(v, second))
	}
	i := 0
	for ; i+16 <= len(pix); i += 16 {
		q := (*[16]uint32)(pix[i : i+16 : i+16])
		a, b := (*[4]uint32)(q[:4]), (*[4]uint32)(q[4:8])
		c, d := (*[4]uint32)(q[8:12]), (*[4]uint32)(q[12:])
		sum := func(p *[4]uint32) u8x16 {
			v := archsimd.LoadUint32x4Array(p).ReshapeToUint8s()
			v = v.Add(v.ReshapeToUint64s().ShiftAllLeft(32).ReshapeToUint8s())
			return v.Add(lookup(v, second))
		}
		va, vb, vc, vd := sum(a), sum(b), sum(c), sum(d)
		vb = vb.Add(lookup(va, last))
		vd = vd.Add(lookup(vc, last))
		m := lookup(vb, last).Add(l)
		va.Add(l).ReshapeToUint32s().StoreArray(a)
		vb.Add(l).ReshapeToUint32s().StoreArray(b)
		vc.Add(m).ReshapeToUint32s().StoreArray(c)
		vd = vd.Add(m)
		vd.ReshapeToUint32s().StoreArray(d)
		l = lookup(vd, last)
	}
	for ; i+8 <= len(pix); i += 8 {
		v, w := sums(i), sums(i+4)
		w = w.Add(lookup(v, last)).Add(l)
		storePixels(pix, i, v.Add(l))
		storePixels(pix, i+4, w)
		l = lookup(w, last)
	}
	if i+4 <= len(pix) {
		storePixels(pix, i, sums(i).Add(l))
	}
}

// fromLeftModes are the modes that addFromLeftSIMD supports.
const fromLeftModes = 1<<1 | 1<<5 | 1<<6 | 1<<7 | 1<<10 | 1<<11 | 1<<12 | 1<<13

// storeHashedSIMD skips pixels that are equal to the ones before. It returns the
// number of pixels done, except for the last one, which others may be equal to.
func storeHashedSIMD(table *[1 << 11]uint32, pix []uint32, mul uint32, shift uint) int {
	shift &= 31
	i := 0
	for ; i+17 <= len(pix); i += 16 {
		p := (*[17]uint32)(pix[i:])
		a := loadPixels(p[:], 0).Xor(loadPixels(p[:], 1)).Or(loadPixels(p[:], 4).Xor(loadPixels(p[:], 5)))
		b := loadPixels(p[:], 8).Xor(loadPixels(p[:], 9)).Or(loadPixels(p[:], 12).Xor(loadPixels(p[:], 13)))
		if allZero(a.Or(b)) {
			continue
		}
		for k := 1; k < 17; k += 4 {
			q := (*[4]uint32)(p[k:])
			p0, p1, p2, p3 := q[0], q[1], q[2], q[3]
			table[p0*mul>>shift%uint32(len(table))] = p0
			table[p1*mul>>shift%uint32(len(table))] = p1
			table[p2*mul>>shift%uint32(len(table))] = p2
			table[p3*mul>>shift%uint32(len(table))] = p3
		}
	}
	for ; i+5 <= len(pix); i += 4 {
		q := (*[4]uint32)(pix[i+1:])
		p0, p1, p2, p3 := q[0], q[1], q[2], q[3]
		table[p0*mul>>shift%uint32(len(table))] = p0
		table[p1*mul>>shift%uint32(len(table))] = p1
		table[p2*mul>>shift%uint32(len(table))] = p2
		table[p3*mul>>shift%uint32(len(table))] = p3
	}
	return i
}

func zeroRunSIMD(pix []uint32, mask uint32) int {
	m := archsimd.BroadcastUint32x4(mask).ReshapeToUint8s()
	i := 0
	for ; i+16 <= len(pix); i += 16 {
		a := loadPixels(pix, i).Or(loadPixels(pix, i+4))
		b := loadPixels(pix, i+8).Or(loadPixels(pix, i+12))
		if !allZero(a.Or(b).And(m)) {
			break
		}
	}
	return i
}

// lastHashedSIMD returns how many pixels are left without those at the end that do
// not belong at slot. It stops where fewer than 16 are left, or one of the last 16
// belongs there.
func lastHashedSIMD(pix []uint32, mul uint32, shift uint, slot uint32) int {
	m, s := archsimd.BroadcastUint32x4(mul), archsimd.BroadcastUint32x4(slot<<shift)
	high := archsimd.BroadcastUint32x4(^uint32(0) << shift)
	n := len(pix)
	for ; n >= 16; n -= 16 {
		p := (*[16]uint32)(pix[n-16 : n : n])
		hit := func(q *[4]uint32) archsimd.Mask32x4 {
			return archsimd.LoadUint32x4Array(q).Mul(m).And(high).Equal(s)
		}
		a := hit((*[4]uint32)(p[:4])).Or(hit((*[4]uint32)(p[4:8])))
		b := hit((*[4]uint32)(p[8:12])).Or(hit((*[4]uint32)(p[12:])))
		if !allZero(a.Or(b).ToInt32x4().ToBits().ReshapeToUint8s()) {
			break
		}
	}
	return n
}
