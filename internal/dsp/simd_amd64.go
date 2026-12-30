//go:build go1.28

package dsp

import "simd/archsimd"

var useSIMD = archsimd.X86.AVX2()

// transpose4x4 transposes the two 4x4 matrices held side by side in the rows.
func transpose4x4(r0, r1, r2, r3 archsimd.Int16x8) (c0, c1, c2, c3 archsimd.Int16x8) {
	a := r0.InterleaveLo(r1).ToBits().ReshapeToUint32s()
	b := r2.InterleaveLo(r3).ToBits().ReshapeToUint32s()
	c := r0.InterleaveHi(r1).ToBits().ReshapeToUint32s()
	d := r2.InterleaveHi(r3).ToBits().ReshapeToUint32s()
	a01 := a.InterleaveLo(b).ReshapeToUint64s()
	a23 := a.InterleaveHi(b).ReshapeToUint64s()
	b01 := c.InterleaveLo(d).ReshapeToUint64s()
	b23 := c.InterleaveHi(d).ReshapeToUint64s()
	c0 = a01.InterleaveLo(b01).ReshapeToUint16s().BitsToInt16()
	c1 = a01.InterleaveHi(b01).ReshapeToUint16s().BitsToInt16()
	c2 = a23.InterleaveLo(b23).ReshapeToUint16s().BitsToInt16()
	c3 = a23.InterleaveHi(b23).ReshapeToUint16s().BitsToInt16()
	return
}

// mulAdd2 returns a*ka + b*kb in 32 bits, low and high halves.
func mulAdd2(a, ka, b, kb archsimd.Int16x8) (lo, hi archsimd.Int32x4) {
	k := ka.InterleaveLo(kb)
	return a.InterleaveLo(b).DotProductPairs(k), a.InterleaveHi(b).DotProductPairs(k)
}

// narrow packs values that fit in 16 bits.
func narrow(lo, hi archsimd.Int32x4) archsimd.Int16x8 { return lo.ConcatSaturateToInt16(hi) }

// high16 returns the high halves of the 32-bit elements.
func high16(lo, hi archsimd.Uint32x4) archsimd.Uint16x8 {
	return lo.ShiftAllRight(16).BitsToInt32().ConcatSaturateToUint16(hi.ShiftAllRight(16).BitsToInt32())
}

func lookup(v, idx archsimd.Uint8x16) archsimd.Uint8x16 { return v.LookupModOrZero(idx.BitsToInt8()) }

// Factors for DotProductPairs on sign-extended elements.
var rotation = struct{ cos, sin [16]int16 }{
	cos: [16]int16{20091, 0, 20091, 0, 20091, 0, 20091, 0, 20091, 0, 20091, 0, 20091, 0, 20091, 0},
	sin: [16]int16{-30068, 0, -30068, 0, -30068, 0, -30068, 0, -30068, 0, -30068, 0, -30068, 0, -30068, 0},
}

// rotate returns a*sin - b*cos and a*cos + b*sin, where cos is 1 + 20091/65536
// and sin is 35468/65536. Each product is rounded down.
func rotate(a, b archsimd.Int16x8) (c, d archsimd.Int16x8) {
	cos, sin := archsimd.LoadInt16x16Array(&rotation.cos), archsimd.LoadInt16x16Array(&rotation.sin)
	x := a.Enlarge().ExtendToInt32().ToBits().ReshapeToUint16s().BitsToInt16()
	y := b.Enlarge().ExtendToInt32().ToBits().ReshapeToUint16s().BitsToInt16()
	v := x.DotProductPairs(sin).ShiftAllRight(16).Sub(y.DotProductPairs(cos).ShiftAllRight(16))
	w := x.DotProductPairs(cos).ShiftAllRight(16).Add(y.DotProductPairs(sin).ShiftAllRight(16))
	p := v.ConcatSaturateToInt16Grouped(w)
	lo, hi := p.Lo(), p.Hi()
	return lo64(lo, hi).Add(a.Sub(b)), hi64(lo, hi).Add(a.Add(b))
}

// mulAddHigh returns the high halves of a*k + {b0, b1}, computed in 32 bits.
func mulAddHigh(a, k archsimd.Uint16x8, b0, b1 archsimd.Uint32x4) archsimd.Uint16x8 {
	p := a.Enlarge().ExtendToUint32().Mul(k.Enlarge().ExtendToUint32()).Add(b0.Enlarge().SetHi(b1))
	return high16(p.Lo(), p.Hi())
}

func sse16SIMD(a, b []byte, rows int) int {
	if rows <= 0 || rows > 16 {
		panic("dsp: bad row count")
	}
	n := (rows-1)*Stride + 16
	a, b = a[:n], b[:n]
	var zero archsimd.Uint8x32
	var sum archsimd.Int32x8
	for len(a) >= 16 && len(b) >= 16 {
		p := zero.SetLo(archsimd.LoadUint8x16Array((*[16]byte)(a))).ExtendToUint16()
		q := zero.SetLo(archsimd.LoadUint8x16Array((*[16]byte)(b))).ExtendToUint16()
		d := p.Sub(q).BitsToInt16()
		sum = sum.Add(d.DotProductPairs(d))
		if len(a) < Stride || len(b) < Stride {
			break
		}
		a, b = a[Stride:], b[Stride:]
	}
	return int(sum.ReduceSum())
}

// shiftRight3 makes up for the lack of a shift of bytes.
func shiftRight3(v archsimd.Int8x16) archsimd.Int8x16 {
	u := v.ToBits().Xor(archsimd.BroadcastUint8x16(0x80)).ReshapeToUint16s().ShiftAllRight(3).ReshapeToUint8s()
	return u.And(archsimd.BroadcastUint8x16(0x1f)).BitsToInt8().Sub(archsimd.BroadcastInt8x16(16))
}

// nonZeroMask returns a bit for each element. It narrows them first, as masks of
// 16-bit elements convert to bits only with AVX-512.
func nonZeroMask(lo, hi archsimd.Int16x8) uint16 {
	var zero archsimd.Uint8x16
	l, h := lo.SaturateToInt8().ToBits(), hi.SaturateToInt8().ToBits()
	return ^joinHalves(l, h).Equal(zero).ToBits()
}

type blockNZ = uint16

type nzState struct{}

func newNZState() nzState { return nzState{} }

func (nzState) block(lo, hi archsimd.Int16x8) blockNZ { return nonZeroMask(lo, hi) }

func packNZ2(m0, m1 blockNZ) uint32 { return uint32(m0) | uint32(m1)<<16 }

func packNZ4(m0, m1, m2, m3 blockNZ) uint64 {
	return uint64(m0) | uint64(m1)<<16 | uint64(m2)<<32 | uint64(m3)<<48
}

func nonZeroMask256SIMD(counts *[256]uint32, mask *[4]uint64) {
	var zero32 archsimd.Int32x4
	var zero8 archsimd.Uint8x16
	for w := range 4 {
		base := w * 64
		var bits64 uint64
		for g := range 4 {
			p := counts[base+g*16:]
			m0 := archsimd.LoadUint32x4Array((*[4]uint32)(p[0:4])).BitsToInt32().Equal(zero32).ToInt32x4()
			m1 := archsimd.LoadUint32x4Array((*[4]uint32)(p[4:8])).BitsToInt32().Equal(zero32).ToInt32x4()
			m2 := archsimd.LoadUint32x4Array((*[4]uint32)(p[8:12])).BitsToInt32().Equal(zero32).ToInt32x4()
			m3 := archsimd.LoadUint32x4Array((*[4]uint32)(p[12:16])).BitsToInt32().Equal(zero32).ToInt32x4()
			p01 := m0.ConcatSaturateToInt16(m1).SaturateToInt8().ToBits()
			p23 := m2.ConcatSaturateToInt16(m3).SaturateToInt8().ToBits()
			bits64 |= uint64(joinHalves(p01, p23).Equal(zero8).ToBits()) << (16 * g)
		}
		mask[w] = bits64
	}
}

// 256-bit AVX2 kernels for amd64.

func sse4SIMD(a, b []byte, out *[4]int32) {
	a, b = a[:groupLen:groupLen], b[:groupLen:groupLen]
	var zero archsimd.Uint8x32
	var sum archsimd.Int32x8
	for y := 0; y < 4; y++ {
		p := zero.SetLo(load16(a[y*Stride:])).ExtendToUint16()
		q := zero.SetLo(load16(b[y*Stride:])).ExtendToUint16()
		d := p.Sub(q).BitsToInt16()
		sum = sum.Add(d.DotProductPairs(d))
	}
	sum.Lo().ConcatAddPairs(sum.Hi()).StoreArray(out)
}

func bins4SIMD(c *[4]Block) {
	limit := archsimd.BroadcastUint16x16(31)
	for b := range c {
		p := (*[16]int16)(&c[b])
		archsimd.LoadInt16x16Array(p).Abs().ShiftAllRight(3).Min(limit).BitsToInt16().StoreArray(p)
	}
}

func subtractScaledSIMD(out, v, a, b []int16, ma, mb int8) {
	v, a = v[:len(out)], a[:len(out)]
	if mb == 0 {
		ka256 := archsimd.BroadcastInt16x16(int16(ma))
		i := 0
		for ; i+16 <= len(out); i += 16 {
			x := archsimd.LoadInt16x16Array((*[16]int16)(a[i:])).Mul(ka256).ShiftAllRight(5)
			archsimd.LoadInt16x16Array((*[16]int16)(v[i:])).Sub(x).StoreArray((*[16]int16)(out[i:]))
		}
		if i+8 <= len(out) {
			ka := archsimd.BroadcastInt16x8(int16(ma))
			x := archsimd.LoadInt16x8Array((*[8]int16)(a[i:])).Mul(ka).ShiftAllRight(5)
			archsimd.LoadInt16x8Array((*[8]int16)(v[i:])).Sub(x).StoreArray((*[8]int16)(out[i:]))
		}
		return
	}
	b = b[:len(out)]
	ka256, kb256 := archsimd.BroadcastInt16x16(int16(ma)), archsimd.BroadcastInt16x16(int16(mb))
	i := 0
	for ; i+16 <= len(out); i += 16 {
		x := archsimd.LoadInt16x16Array((*[16]int16)(a[i:])).Mul(ka256).ShiftAllRight(5)
		y := archsimd.LoadInt16x16Array((*[16]int16)(b[i:])).Mul(kb256).ShiftAllRight(5)
		archsimd.LoadInt16x16Array((*[16]int16)(v[i:])).Sub(x).Sub(y).StoreArray((*[16]int16)(out[i:]))
	}
	if i+8 <= len(out) {
		ka, kb := archsimd.BroadcastInt16x8(int16(ma)), archsimd.BroadcastInt16x8(int16(mb))
		x := archsimd.LoadInt16x8Array((*[8]int16)(a[i:])).Mul(ka).ShiftAllRight(5)
		y := archsimd.LoadInt16x8Array((*[8]int16)(b[i:])).Mul(kb).ShiftAllRight(5)
		archsimd.LoadInt16x8Array((*[8]int16)(v[i:])).Sub(x).Sub(y).StoreArray((*[8]int16)(out[i:]))
	}
}

var shuffles256 = struct{ green, swapRedBlue [32]uint8 }{
	green: [32]uint8{
		1, 255, 1, 255, 5, 255, 5, 255, 9, 255, 9, 255, 13, 255, 13, 255,
		1, 255, 1, 255, 5, 255, 5, 255, 9, 255, 9, 255, 13, 255, 13, 255,
	},
	swapRedBlue: [32]uint8{
		2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15,
		2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15,
	},
}

func addGreenSIMD(pix []uint32) int {
	green32 := archsimd.LoadUint8x32Array(&shuffles256.green).BitsToInt8()
	i := 0
	for ; i+8 <= len(pix); i += 8 {
		q := (*[8]uint32)(pix[i : i+8 : i+8])
		v := archsimd.LoadUint32x8Array(q).ReshapeToUint8s()
		v.Add(v.LookupModOrZeroGrouped(green32)).ReshapeToUint32s().StoreArray(q)
	}
	if i+4 <= len(pix) {
		green := archsimd.LoadUint8x16Array(&shuffles.green)
		v := loadPixels(pix, i)
		storePixels(pix, i, v.Add(lookup(v, green)))
		i += 4
	}
	return i
}

func subtractGreenSIMD(pix []uint32) int {
	green32 := archsimd.LoadUint8x32Array(&shuffles256.green).BitsToInt8()
	i := 0
	for ; i+8 <= len(pix); i += 8 {
		q := (*[8]uint32)(pix[i : i+8 : i+8])
		v := archsimd.LoadUint32x8Array(q).ReshapeToUint8s()
		v.Sub(v.LookupModOrZeroGrouped(green32)).ReshapeToUint32s().StoreArray(q)
	}
	if i+4 <= len(pix) {
		green := archsimd.LoadUint8x16Array(&shuffles.green)
		v := loadPixels(pix, i)
		storePixels(pix, i, v.Sub(lookup(v, green)))
		i += 4
	}
	return i
}

func storeRGBASIMD(dst []byte, pix []uint32) int {
	idx32 := archsimd.LoadUint8x32Array(&shuffles256.swapRedBlue).BitsToInt8()
	i := 0
	for ; i+8 <= len(pix); i += 8 {
		v := archsimd.LoadUint32x8Array((*[8]uint32)(pix[i : i+8 : i+8])).ReshapeToUint8s()
		v.LookupModOrZeroGrouped(idx32).StoreArray((*[32]byte)(dst[4*i:]))
	}
	if i+4 <= len(pix) {
		idx := archsimd.LoadUint8x16Array(&swapRedBlue)
		lookup(loadPixels(pix, i), idx).StoreArray((*[16]byte)(dst[4*i:]))
		i += 4
	}
	return i
}

func loadRGBASIMD(dst []uint32, src []byte) (int, bool) {
	idx32 := archsimd.LoadUint8x32Array(&shuffles256.swapRedBlue).BitsToInt8()
	alpha32 := archsimd.BroadcastUint8x32(0xff)
	i := 0
	for ; i+8 <= len(dst); i += 8 {
		v := archsimd.LoadUint8x32Array((*[32]byte)(src[4*i:]))
		alpha32 = alpha32.And(v)
		v.LookupModOrZeroGrouped(idx32).ReshapeToUint32s().StoreArray((*[8]uint32)(dst[i : i+8 : i+8]))
	}
	alpha16 := alpha32.Lo().And(alpha32.Hi())
	if i+4 <= len(dst) {
		idx := archsimd.LoadUint8x16Array(&swapRedBlue)
		v := load16(src[4*i:])
		alpha16 = alpha16.And(v)
		storePixels(dst, i, lookup(v, idx))
		i += 4
	}
	opaque := alpha16.Or(archsimd.BroadcastUint32x4(0x00ffffff).ReshapeToUint8s()).Equal(archsimd.BroadcastUint8x16(0xff)).Not().None()
	return i, opaque
}

// mulHighU returns the high halves of the unsigned products.
func mulHighU(a, k archsimd.Uint16x8) archsimd.Uint16x8 {
	p := a.Enlarge().ExtendToUint32().Mul(k.Enlarge().ExtendToUint32())
	return high16(p.Lo(), p.Hi())
}
