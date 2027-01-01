package dsp

import "encoding/binary"

func forwardDCT4Scalar(src, pred []byte, out *[4]Block) {
	for b := range out {
		forwardDCTScalar(src[4*b:], pred[4*b:], &out[b])
	}
}

func forwardDCT2Scalar(src, pred []byte, out *[2]Block) {
	for b := range out {
		forwardDCTScalar(src[4*b:], pred[4*b:], &out[b])
	}
}

func forwardDCTScalar(src, pred []byte, out *Block) {
	var t [16]int32
	for i := 0; i < 4; i++ {
		s := src[i*Stride:][:4]
		p := pred[i*Stride:][:4]
		d0 := int32(s[0]) - int32(p[0])
		d1 := int32(s[1]) - int32(p[1])
		d2 := int32(s[2]) - int32(p[2])
		d3 := int32(s[3]) - int32(p[3])
		a0, a1, a2, a3 := d0+d3, d1+d2, d1-d2, d0-d3
		r := t[4*i:][:4]
		r[0] = (a0 + a1) * 8
		r[1] = (a2*2217 + a3*5352 + 1812) >> 9
		r[2] = (a0 - a1) * 8
		r[3] = (a3*2217 - a2*5352 + 937) >> 9
	}
	for i := 0; i < 4; i++ {
		a0, a1 := t[i]+t[12+i], t[4+i]+t[8+i]
		a2, a3 := t[4+i]-t[8+i], t[i]-t[12+i]
		out[i] = int16((a0 + a1 + 7) >> 4)
		v := (a2*2217 + a3*5352 + 12000) >> 16
		if a3 != 0 {
			v++
		}
		out[4+i] = int16(v)
		out[8+i] = int16((a0 - a1 + 7) >> 4)
		out[12+i] = int16((a3*2217 - a2*5352 + 51000) >> 16)
	}
}

func inverseDCT4Scalar(pred []byte, in *[4]Block, dst []byte) {
	for b := range in {
		inverseDCTSparse(pred[4*b:], &in[b], dst[4*b:])
	}
}

func inverseDCT2Scalar(pred []byte, in *[2]Block, dst []byte) {
	for b := range in {
		inverseDCTSparse(pred[4*b:], &in[b], dst[4*b:])
	}
}

func inverseDCT4FastScalar(pred []byte, in *[4]Block, dst []byte) {
	for b := range in {
		inverseDCTScalar(pred[4*b:], &in[b], dst[4*b:])
	}
}

func addDC4Scalar(pred []byte, dc *[4]int16, dst []byte) {
	for b := range dc {
		v := (int32(dc[b]) + 4) >> 3
		p, o := pred[4*b:], dst[4*b:]
		for y := range 4 {
			pr, or := p[y*Stride:][:4], o[y*Stride:][:4]
			or[0] = clip8(int32(pr[0]) + v)
			or[1] = clip8(int32(pr[1]) + v)
			or[2] = clip8(int32(pr[2]) + v)
			or[3] = clip8(int32(pr[3]) + v)
		}
	}
}

func addDCScalar(p []byte, v int) {
	dv := int32(v)
	for y := range 4 {
		r := p[y*Stride:][:4]
		r[0] = clip8(int32(r[0]) + dv)
		r[1] = clip8(int32(r[1]) + dv)
		r[2] = clip8(int32(r[2]) + dv)
		r[3] = clip8(int32(r[3]) + dv)
	}
}

// The inverse transform multiplies by sqrt(2)*cos(pi/8) and sqrt(2)*sin(pi/8)
// in 16-bit fixed point.
func mulCos(a int32) int32 { return (a*20091)>>16 + a }
func mulSin(a int32) int32 { return (a * 35468) >> 16 }

func clip8(v int32) byte { return byte(min(max(v, 0), 255)) }

func inverseDCTScalar(pred []byte, in *Block, dst []byte) {
	var t [16]int32
	for i := 0; i < 4; i++ {
		i0, i1, i2, i3 := int32(in[i]), int32(in[4+i]), int32(in[8+i]), int32(in[12+i])
		a, b := i0+i2, i0-i2
		c := mulSin(i1) - mulCos(i3)
		d := mulCos(i1) + mulSin(i3)
		t[i], t[4+i], t[8+i], t[12+i] = a+d, b+c, b-c, a-d
	}
	for i := 0; i < 4; i++ {
		r := t[4*i:][:4]
		dc := r[0] + 4
		a, b := dc+r[2], dc-r[2]
		c := mulSin(r[1]) - mulCos(r[3])
		d := mulCos(r[1]) + mulSin(r[3])
		p := pred[i*Stride:][:4]
		o := dst[i*Stride:][:4]
		o[0] = clip8(int32(p[0]) + (a+d)>>3)
		o[1] = clip8(int32(p[1]) + (b+c)>>3)
		o[2] = clip8(int32(p[2]) + (b-c)>>3)
		o[3] = clip8(int32(p[3]) + (a-d)>>3)
	}
}

// inverseDCTSparse is inverseDCTScalar with a shortcut for blocks without
// coefficients in the lower half. That makes the encoder faster, but not the
// decoder, which uses inverseDCTScalar for almost all blocks.
func inverseDCTSparse(pred []byte, in *Block, dst []byte) {
	if *(*[8]int16)(in[8:]) != ([8]int16{}) {
		inverseDCTScalar(pred, in, dst)
		return
	}
	var t [16]int32
	for i := 0; i < 4; i++ {
		a, i1 := int32(in[i]), int32(in[4+i])
		c, d := mulSin(i1), mulCos(i1)
		t[i], t[4+i], t[8+i], t[12+i] = a+d, a+c, a-c, a-d
	}
	for i := 0; i < 4; i++ {
		r := t[4*i:][:4]
		dc := r[0] + 4
		a, b := dc+r[2], dc-r[2]
		c := mulSin(r[1]) - mulCos(r[3])
		d := mulCos(r[1]) + mulSin(r[3])
		p := pred[i*Stride:][:4]
		o := dst[i*Stride:][:4]
		o[0] = clip8(int32(p[0]) + (a+d)>>3)
		o[1] = clip8(int32(p[1]) + (b+c)>>3)
		o[2] = clip8(int32(p[2]) + (b-c)>>3)
		o[3] = clip8(int32(p[3]) + (a-d)>>3)
	}
}

func quantize4Scalar(coeffs, levels *[4]Block, m *Matrix) (nonZero uint64) {
	for b := range coeffs {
		nonZero |= uint64(quantizeScalar(&coeffs[b], &levels[b], m)) << (16 * b)
	}
	return nonZero
}

func quantize2Scalar(coeffs, levels *[2]Block, m *Matrix) (nonZero uint32) {
	for b := range coeffs {
		nonZero |= uint32(quantizeScalar(&coeffs[b], &levels[b], m)) << (16 * b)
	}
	return nonZero
}

func quantizeScalar(in, out *Block, m *Matrix) (nonZero uint16) {
	*out = Block{}
	for y := 0; y < 16; y += 4 {
		row := (*[4]int16)(in[y:])
		// Often all four become zero.
		v := uint64(uint16(row[0])) | uint64(uint16(row[1]))<<16 | uint64(uint16(row[2]))<<32 | uint64(uint16(row[3]))<<48
		negative := v >> 15 & Every16
		v = (v ^ negative*0xffff) + negative
		if (v+0x7fff*Every16-m.Zero[y>>2])&Bias == 0 {
			*row = [4]int16{}
			continue
		}
		for x := range row {
			j := (y + x) & 15
			v := int32(row[x])
			s := v >> 31
			mag := uint32((v^s)-s) + uint32(m.Sharpen[j])
			l := min(int32((mag*uint32(m.IQ[j])+m.Bias[j])>>quantFix), maxLevel)
			n := position[j] & 15
			nonZero |= uint16(uint32(-l)>>31) << n // without a branch
			l = (l ^ s) - s
			row[x] = int16(l * int32(m.Q[j]))
			out[n] = int16(l)
		}
	}
	return nonZero
}

// position is the inverse of zigzag.
var position = [16]uint8{0, 1, 5, 6, 2, 4, 7, 12, 3, 8, 11, 13, 9, 10, 14, 15}

func texture4Scalar(p []byte, out *[4]int32) {
	for b := range out {
		out[b] = textureScalar(p[4*b:])
	}
}

func texture4ACScalar(p []byte, out *[4]int32) int32 {
	var ac int32
	for b := range out {
		t := textureScalar(p[4*b:])
		out[b] = t
		var s int32
		pb := p[4*b:]
		for y := range 4 {
			r := pb[y*Stride:][:4]
			s += int32(r[0]) + int32(r[1]) + int32(r[2]) + int32(r[3])
		}
		ac += t - 38*s
	}
	return ac
}

func texture2Scalar(p []byte, out *[2]int32) {
	for b := range out {
		out[b] = textureScalar(p[4*b:])
	}
}

func textureScalar(p []byte) int32 {
	// Four columns at a time, in lanes of 16 bits. They may be negative: a word is
	// then the sum of its lanes, each in its place.
	r0, r1 := spreadBytes(loadU32(p)), spreadBytes(loadU32(p[Stride:]))
	r2, r3 := spreadBytes(loadU32(p[2*Stride:])), spreadBytes(loadU32(p[3*Stride:]))
	a0, a1, a2, a3 := r0+r2, r1+r3, r1-r3, r0-r2
	r0, r1, r2, r3 = transposeLanes(a0+a1+Bias, a3+a2+Bias, a3-a2+Bias, a0-a1+Bias)
	r0, r1, r2, r3 = r0-Bias, r1-Bias, r2-Bias, r3-Bias
	a0, a1, a2, a3 = r0+r2, r1+r3, r1-r3, r0-r2
	// The weights are symmetric, so it does not matter that this is transposed.
	return weightedSum(a0+a1, 38, 32, 20, 9) + weightedSum(a3+a2, 32, 28, 17, 7) +
		weightedSum(a3-a2, 20, 17, 10, 4) + weightedSum(a0-a1, 9, 7, 4, 2)
}

func loadU32(b []byte) uint32 { return binary.LittleEndian.Uint32(b) }

// spreadBytes puts four bytes into lanes of 16 bits.
func spreadBytes(v uint32) uint64 {
	x := uint64(v)
	x = (x | x<<16) & 0x0000ffff0000ffff
	return (x | x<<8) & LowBytes
}

// transposeLanes turns rows of four lanes into columns.
func transposeLanes(a, b, c, d uint64) (uint64, uint64, uint64, uint64) {
	const even = 0x0000ffff0000ffff
	ab0, ab1 := a&even|b&even<<16, a>>16&even|b&^even
	cd0, cd1 := c&even|d&even<<16, c>>16&even|d&^even
	return ab0&0xffffffff | cd0<<32, ab1&0xffffffff | cd1<<32, ab0>>32 | cd0>>32<<32, ab1>>32 | cd1>>32<<32
}

// weightedSum returns the sum of the absolute values of four lanes times weights.
func weightedSum(x uint64, w0, w1, w2, w3 uint64) int32 {
	x += Bias
	negative := ^x >> 15 & Every16
	x = (x ^ Bias ^ negative*0xffff) + negative
	// The upper halves of these products are sums of two products.
	const even = 0x0000ffff0000ffff
	return int32((x&even*(w0<<32|w2))>>32 + (x>>16&even*(w1<<32|w3))>>32)
}

func abs(v int32) int32 {
	s := v >> 31
	return (v ^ s) - s
}

func sse16Scalar(a, b []byte, rows int) int {
	sum := 0
	for y := 0; y < rows; y++ {
		p, q := (*[16]byte)(a[y*Stride:]), (*[16]byte)(b[y*Stride:])
		for x := 0; x < 16; x += 4 {
			d0, d1 := int(p[x])-int(q[x]), int(p[x+1])-int(q[x+1])
			d2, d3 := int(p[x+2])-int(q[x+2]), int(p[x+3])-int(q[x+3])
			sum += d0*d0 + d1*d1 + d2*d2 + d3*d3
		}
	}
	return sum
}

func sse4Scalar(a, b []byte, out *[4]int32) {
	for x := range out {
		out[x] = sseBlock(a[4*x:], b[4*x:])
	}
}

func sse2Scalar(a, b []byte, out *[2]int32) {
	for x := range out {
		out[x] = sseBlock(a[4*x:], b[4*x:])
	}
}

func sseBlock(a, b []byte) (sum int32) {
	a, b = a[:3*Stride+4], b[:3*Stride+4]
	for y := 0; y < 4*Stride; y += Stride {
		p, q := a[y:y+4], b[y:y+4]
		d0, d1 := int32(p[0])-int32(q[0]), int32(p[1])-int32(q[1])
		d2, d3 := int32(p[2])-int32(q[2]), int32(p[3])-int32(q[3])
		sum += d0*d0 + d1*d1 + d2*d2 + d3*d3
	}
	return sum
}

func rgbaToYUV420Scalar(y0, y1, u, v, r0, r1 []byte) bool {
	const roundC = 128<<18 + 1<<17
	opaque := byte(0xff)
	for x := range u {
		a := r0[8*x:][:8]
		b := r1[8*x:][:8]
		opaque &= a[3] & a[7] & b[3] & b[7]
		y0[2*x] = byte((16839*uint32(a[0]) + 33059*uint32(a[1]) + 6420*uint32(a[2]) + 16<<16 + 1<<15) >> 16)
		y0[2*x+1] = byte((16839*uint32(a[4]) + 33059*uint32(a[5]) + 6420*uint32(a[6]) + 16<<16 + 1<<15) >> 16)
		y1[2*x] = byte((16839*uint32(b[0]) + 33059*uint32(b[1]) + 6420*uint32(b[2]) + 16<<16 + 1<<15) >> 16)
		y1[2*x+1] = byte((16839*uint32(b[4]) + 33059*uint32(b[5]) + 6420*uint32(b[6]) + 16<<16 + 1<<15) >> 16)
		r := int32(a[0]) + int32(a[4]) + int32(b[0]) + int32(b[4])
		g := int32(a[1]) + int32(a[5]) + int32(b[1]) + int32(b[5])
		bl := int32(a[2]) + int32(a[6]) + int32(b[2]) + int32(b[6])
		u[x] = byte((-9719*r - 19081*g + 28800*bl + roundC) >> 18)
		v[x] = byte((28800*r - 24116*g - 4684*bl + roundC) >> 18)
	}
	return opaque == 0xff
}

func filterLumaScalar(p []byte, o, stride int, top bool, outer, inner Edge) {
	for i := 0; i < 12; i += 4 {
		filterColumn8(p[o+i:], stride, inner)
		filterColumn8(p[o+i+8*stride:], stride, inner)
	}
	if top {
		filterRow8(p[o-4*stride:], stride, outer)
		filterRow8(p[o-4*stride+8:], stride, outer)
	}
	for i := 0; i < 12; i += 4 {
		filterRow8(p[o+i*stride:], stride, inner)
		filterRow8(p[o+i*stride+8:], stride, inner)
	}
}

func bins4Scalar(c *[4]Block) {
	for b := range c {
		for i, v := range c[b] {
			c[b][i] = min(max(v, -v)>>3, 31)
		}
	}
}

// fullLuma and fullChroma map limited range samples to full range.
var fullLuma, fullChroma = func() (y, c [256]uint8) {
	for i := range y {
		y[i] = uint8(min((max(i-16, 0)*255+109)/219, 255))
		c[i] = uint8(min(max((i*255-128*(255-224)+112)/224, 0), 255))
	}
	return
}()

// Limited range samples convert to full range as
//
//	v' + (v'*scale+round)>>16 - offset, where v' = max(v-black, 0),
//
// with saturation. The chroma rounding has 64 more to round the tie at 16 up in
// spite of the inexact scale.
type expandConsts struct {
	black         uint8
	scale, offset uint16
	round         uint16
}

var (
	expandLumaConsts   = expandConsts{black: 16, scale: 10773, round: 1 << 15}
	expandChromaConsts = expandConsts{scale: 9070, offset: 18, round: 18<<16 + 1<<15 - 128*9070 + 64}
)

// maxNarrowCoeff bounds the coefficients for which the inverse transform
// cannot overflow 16 bits: each pass grows values by at most 1+1+1.307+0.541.
const maxNarrowCoeff = 2200
