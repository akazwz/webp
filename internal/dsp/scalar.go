package dsp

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
		inverseDCTScalar(pred[4*b:], &in[b], dst[4*b:])
	}
}

func inverseDCT2Scalar(pred []byte, in *[2]Block, dst []byte) {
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
	for n, j := range zigzag {
		j &= 15
		v := int32(in[j])
		s := v >> 31
		mag := uint32((v^s)-s) + uint32(m.Sharpen[j])
		l := min(int32((mag*uint32(m.IQ[j])+m.Bias[j])>>quantFix), maxLevel)
		if l != 0 {
			nonZero |= 1 << n
		}
		l = (l ^ s) - s
		in[j] = int16(l * int32(m.Q[j]))
		out[n] = int16(l)
	}
	return nonZero
}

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
	var t [16]int32
	for i := 0; i < 4; i++ {
		r := p[i*Stride:][:4]
		a0, a1 := int32(r[0])+int32(r[2]), int32(r[1])+int32(r[3])
		a2, a3 := int32(r[1])-int32(r[3]), int32(r[0])-int32(r[2])
		t[4*i], t[4*i+1], t[4*i+2], t[4*i+3] = a0+a1, a3+a2, a3-a2, a0-a1
	}
	var sum int32
	for i := 0; i < 4; i++ {
		a0, a1 := t[i]+t[8+i], t[4+i]+t[12+i]
		a2, a3 := t[4+i]-t[12+i], t[i]-t[8+i]
		sum += int32(spectralWeights[i])*abs(a0+a1) +
			int32(spectralWeights[4+i])*abs(a3+a2) +
			int32(spectralWeights[8+i])*abs(a3-a2) +
			int32(spectralWeights[12+i])*abs(a0-a1)
	}
	return sum
}

func abs(v int32) int32 {
	s := v >> 31
	return (v ^ s) - s
}

func sse16Scalar(a, b []byte, rows int) int {
	sum := 0
	for y := 0; y < rows; y++ {
		p, q := a[y*Stride:][:16], b[y*Stride:][:16]
		for x, v := range p {
			d := int(v) - int(q[x])
			sum += d * d
		}
	}
	return sum
}

func sse4Scalar(a, b []byte, out *[4]int32) {
	*out = [4]int32{}
	for y := 0; y < 4; y++ {
		p, q := a[y*Stride:][:16], b[y*Stride:][:16]
		for x, v := range p {
			d := int32(v) - int32(q[x])
			out[x>>2] += d * d
		}
	}
}

func sse2Scalar(a, b []byte, out *[2]int32) {
	*out = [2]int32{}
	for y := 0; y < 4; y++ {
		p, q := a[y*Stride:][:8], b[y*Stride:][:8]
		for x, v := range p {
			d := int32(v) - int32(q[x])
			out[x>>2] += d * d
		}
	}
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

func absDiff(a, b byte) int32 {
	d := int32(a) - int32(b)
	return max(d, -d)
}

// filterScalar filters eight positions. Samples across the edge are step
// apart, and positions along it are next apart.
func filterScalar(p []byte, step, next int, e Edge) {
	clamp := func(v int32) int32 { return min(max(v, -128), 127) }
	limit, interior := 2*int32(e.Limit)+1, int32(e.Interior)
	for i := range 8 {
		s := p[i*next : i*next+7*step+1]
		p1, p0, q0, q1 := s[2*step], s[3*step], s[4*step], s[5*step]
		if 4*absDiff(p0, q0)+absDiff(p1, q1) > limit {
			continue
		}
		p3, p2, q2, q3 := s[0], s[step], s[6*step], s[7*step]
		dp, dq := absDiff(p1, p0), absDiff(q1, q0)
		if max(absDiff(p3, p2), absDiff(p2, p1), dp, absDiff(q3, q2), absDiff(q2, q1), dq) > interior {
			continue
		}
		a := 3 * (int32(q0) - int32(p0))
		steep := max(dp, dq) > int32(e.Variance)
		if steep || e.Outer {
			a += clamp(int32(p1) - int32(q1))
		}
		a = clamp(a)
		if e.Outer && !steep {
			a1, a2, a3 := (27*a+63)>>7, (18*a+63)>>7, (9*a+63)>>7
			s[step], s[2*step], s[3*step] = clip8(int32(p2)+a3), clip8(int32(p1)+a2), clip8(int32(p0)+a1)
			s[4*step], s[5*step], s[6*step] = clip8(int32(q0)-a1), clip8(int32(q1)-a2), clip8(int32(q2)-a3)
			continue
		}
		a1, a2 := min(a+4, 127)>>3, min(a+3, 127)>>3
		s[3*step], s[4*step] = clip8(int32(p0)+a2), clip8(int32(q0)-a1)
		if !steep {
			a3 := (a1 + 1) >> 1
			s[2*step], s[5*step] = clip8(int32(p1)+a3), clip8(int32(q1)-a3)
		}
	}
}

func filterLumaScalar(p []byte, o, stride int, top bool, outer, inner Edge) {
	for i := 0; i < 12; i += 4 {
		filterScalar(p[o+i:], 1, stride, inner)
		filterScalar(p[o+i+8*stride:], 1, stride, inner)
	}
	if top {
		filterScalar(p[o-4*stride:], stride, 1, outer)
		filterScalar(p[o-4*stride+8:], stride, 1, outer)
	}
	for i := 0; i < 12; i += 4 {
		filterScalar(p[o+i*stride:], stride, 1, inner)
		filterScalar(p[o+i*stride+8:], stride, 1, inner)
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
