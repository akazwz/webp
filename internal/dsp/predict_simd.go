//go:build go1.28 && (arm64 || amd64)

package dsp

import (
	"encoding/binary"
	"simd/archsimd"
)

// The SIMD version of a smoother is a vector of averages of two samples and one
// of averages of three. Their last elements hold what needs a repeated sample.
type simdSmoother struct{ two, three u8x16 }

var smootherConsts = struct{ x, y, z, one [16]uint8 }{
	x:   [16]uint8{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 12, 0, 1},
	y:   [16]uint8{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 12, 12, 0, 0},
	z:   [16]uint8{2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 12, 12, 12, 0, 0},
	one: [16]uint8{1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
}

func newSimdSmoother(b u8x16) simdSmoother {
	k := &smootherConsts
	x := lookup(b, archsimd.LoadUint8x16Array(&k.x))
	y := lookup(b, archsimd.LoadUint8x16Array(&k.y))
	z := lookup(b, archsimd.LoadUint8x16Array(&k.z))
	// Average rounds up, but the first of two averages has to round down.
	down := x.Average(z).Sub(x.Xor(z).And(archsimd.LoadUint8x16Array(&k.one)))
	return simdSmoother{x.Average(y), y.Average(down)}
}

func newSimdThree(b u8x16) u8x16 {
	k := &smootherConsts
	x := lookup(b, archsimd.LoadUint8x16Array(&k.x))
	y := lookup(b, archsimd.LoadUint8x16Array(&k.y))
	z := lookup(b, archsimd.LoadUint8x16Array(&k.z))
	down := x.Average(z).Sub(x.Xor(z).And(archsimd.LoadUint8x16Array(&k.one)))
	return y.Average(down)
}

func lookupThree(three u8x16, mode int) u8x16 {
	return lookup(three, archsimd.LoadUint8x16Array(&simdIndex[mode].three))
}

// simdIndex splits smootherIndex into indices for the two vectors.
var simdIndex = func() (t [numModes]struct{ two, three [16]uint8 }) {
	for mode := range t {
		for i, v := range smootherIndex[mode] {
			two, three := uint8(255), uint8(255)
			switch {
			case v < 12:
				two = v
			case v < 23:
				three = v - 12
			case v == 23:
				three = 15
			case v == 24:
				three = 11
			case v == 25:
				two = 14
			}
			t[mode].two[i], t[mode].three[i] = two, three
		}
	}
	return
}()

// predict returns the rows of a directional mode.
func (s simdSmoother) predict(mode int) u8x16 {
	t := &simdIndex[mode]
	return lookup(s.two, archsimd.LoadUint8x16Array(&t.two)).Or(lookup(s.three, archsimd.LoadUint8x16Array(&t.three)))
}

var trueMotion = struct{ top, left, corner [16]uint8 }{
	top:    [16]uint8{5, 6, 7, 8, 5, 6, 7, 8, 5, 6, 7, 8, 5, 6, 7, 8},
	left:   [16]uint8{3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0},
	corner: [16]uint8{4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4},
}

func predictTM(b u8x16) u8x16 {
	k := &trueMotion
	t0, t1 := widen(lookup(b, archsimd.LoadUint8x16Array(&k.top)))
	l0, l1 := widen(lookup(b, archsimd.LoadUint8x16Array(&k.left)))
	c, _ := widen(lookup(b, archsimd.LoadUint8x16Array(&k.corner)))
	return joinHalves(t0.Add(l0).Sub(c).SaturateToUint8(), t1.Add(l1).Sub(c).SaturateToUint8())
}

func predictTMSIMD(dst, top, left []byte, corner byte) {
	c := archsimd.BroadcastInt16x8(int16(corner))
	if len(top) == 16 {
		t0, t1 := widen(load16(top))
		t0, t1 = t0.Sub(c), t1.Sub(c)
		for y, l := range left {
			v := archsimd.BroadcastInt16x8(int16(l))
			joinHalves(t0.Add(v).SaturateToUint8(), t1.Add(v).SaturateToUint8()).StoreArray((*[16]byte)(dst[y*Stride:]))
		}
		return
	}
	var zero archsimd.Uint64x2
	t0, _ := widen(zero.SetElem(0, binary.LittleEndian.Uint64(top)).ReshapeToUint8s())
	t0 = t0.Sub(c)
	for y, l := range left {
		v := t0.Add(archsimd.BroadcastInt16x8(int16(l))).SaturateToUint8()
		binary.LittleEndian.PutUint64(dst[y*Stride:], v.ReshapeToUint64s().Elem(0))
	}
}

func predictDC(b *[16]byte) u8x16 {
	sum := 4
	for i := range 4 {
		sum += int(b[i]) + int(b[5+i])
	}
	return archsimd.BroadcastUint8x16(uint8(sum >> 3))
}

// joinHalves joins the low halves of two vectors.
func joinHalves(lo, hi u8x16) u8x16 {
	return lo.ReshapeToUint64s().InterleaveLo(hi.ReshapeToUint64s()).ReshapeToUint8s()
}

func predict4SIMD(dst []byte, border *[16]byte, mode int) {
	var v u8x16
	switch b := archsimd.LoadUint8x16Array(border); mode {
	case modeDC:
		v = predictDC(border)
	case modeTM:
		v = predictTM(b)
	default:
		v = newSimdSmoother(b).predict(mode)
	}
	store4x4(dst, v)
}

// store4x4 stores the four rows of a block.
func store4x4(dst []byte, v u8x16) {
	dst = dst[: 3*Stride+4 : 3*Stride+4]
	w := v.ReshapeToUint32s()
	binary.LittleEndian.PutUint32(dst[0*Stride:], w.Elem(0))
	binary.LittleEndian.PutUint32(dst[1*Stride:], w.Elem(1))
	binary.LittleEndian.PutUint32(dst[2*Stride:], w.Elem(2))
	binary.LittleEndian.PutUint32(dst[3*Stride:], w.Elem(3))
}

func load4x4(p []byte) u8x16 {
	p = p[: 3*Stride+4 : 3*Stride+4]
	var w archsimd.Uint32x4
	return w.SetElem(0, binary.LittleEndian.Uint32(p[0*Stride:])).
		SetElem(1, binary.LittleEndian.Uint32(p[1*Stride:])).
		SetElem(2, binary.LittleEndian.Uint32(p[2*Stride:])).
		SetElem(3, binary.LittleEndian.Uint32(p[3*Stride:])).ReshapeToUint8s()
}

func predictAll4SIMD(dst []byte, border *[16]byte) {
	b := archsimd.LoadUint8x16Array(border)
	s := newSimdSmoother(b)
	storeBlocks(dst, predictDC(border), predictTM(b), lookupThree(s.three, modeV), lookupThree(s.three, modeH))
	storeBlocks(dst[16:], lookupThree(s.three, modeRD), s.predict(modeVR), lookupThree(s.three, modeLD), s.predict(modeVL))
	hd, hu := s.predict(modeHD), s.predict(modeHU)
	storeBlocks(dst[4*Stride:], hd, hu, hd, hu)
}

func predictBasic4SIMD(dst []byte, border *[16]byte) {
	b := archsimd.LoadUint8x16Array(border)
	three := newSimdThree(b)
	storeBlocks(dst, predictDC(border), predictTM(b), lookupThree(three, modeV), lookupThree(three, modeH))
}

func predictDiag4SIMD(dst []byte, border *[16]byte) {
	b := archsimd.LoadUint8x16Array(border)
	s := newSimdSmoother(b)
	storeBlocks(dst[16:], lookupThree(s.three, modeRD), s.predict(modeVR), lookupThree(s.three, modeLD), s.predict(modeVL))
	hd, hu := s.predict(modeHD), s.predict(modeHU)
	storeBlocks(dst[4*Stride:], hd, hu, hd, hu)
}

// storeBlocks stores four blocks side by side.
func storeBlocks(dst []byte, b0, b1, b2, b3 u8x16) {
	dst = dst[:groupLen:groupLen]
	w0, w1, w2, w3 := b0.ReshapeToUint32s(), b1.ReshapeToUint32s(), b2.ReshapeToUint32s(), b3.ReshapeToUint32s()
	a, b := w0.InterleaveLo(w1).ReshapeToUint64s(), w2.InterleaveLo(w3).ReshapeToUint64s()
	c, d := w0.InterleaveHi(w1).ReshapeToUint64s(), w2.InterleaveHi(w3).ReshapeToUint64s()
	a.InterleaveLo(b).ReshapeToUint8s().StoreArray((*[16]byte)(dst[0*Stride:]))
	a.InterleaveHi(b).ReshapeToUint8s().StoreArray((*[16]byte)(dst[1*Stride:]))
	c.InterleaveLo(d).ReshapeToUint8s().StoreArray((*[16]byte)(dst[2*Stride:]))
	c.InterleaveHi(d).ReshapeToUint8s().StoreArray((*[16]byte)(dst[3*Stride:]))
}
