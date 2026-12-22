package dsp

import (
	"bytes"
	"math/rand/v2"
	"testing"
)

func testMatrix(dc, ac uint16) *Matrix {
	freq := [16]uint16{0, 30, 60, 90, 30, 60, 90, 90, 60, 90, 90, 90, 90, 90, 90, 90}
	m := &Matrix{}
	for i := range m.Q {
		q, bias := ac, uint32(110)
		if i == 0 {
			q, bias = dc, 96
		}
		m.Q[i] = q
		m.IQ[i] = uint16((1 << quantFix) / uint32(q))
		m.Bias[i] = bias << (quantFix - 8)
		m.Sharpen[i] = uint16(uint32(freq[i]) * uint32(q) >> 11)
	}
	return m
}

// fill writes one of several content types, including the extremes.
func fill(r *rand.Rand, p []byte) {
	switch r.IntN(4) {
	case 0:
		for i := range p {
			p[i] = byte(r.Uint32())
		}
	case 1:
		for i := range p {
			p[i] = byte(-(r.Uint32() & 1))
		}
	case 2:
		v := byte(r.Uint32())
		for i := range p {
			p[i] = v
		}
	default:
		for i := range p {
			p[i] = byte(60 + i%Stride*4 + i/Stride*2 + r.IntN(24))
		}
	}
}

func needSIMD(t *testing.T) {
	if !useSIMD {
		t.Skip("no SIMD kernels in this build")
	}
}

func TestPixelKernelsMatch(t *testing.T) {
	needSIMD(t)
	r := rand.New(rand.NewPCG(1, 2))
	a, b := make([]byte, 16*Stride), make([]byte, 16*Stride)
	for n := 0; n < 200_000; n++ {
		fill(r, a)
		fill(r, b)
		var x, y [4]Block
		forwardDCT4Scalar(a, b, &x)
		forwardDCT4SIMD(a, b, &y)
		if x != y {
			t.Fatalf("ForwardDCT4 differs:\n%v\n%v", x, y)
		}
		var u, v [4]int32
		texture4Scalar(a, &u)
		texture4SIMD(a, &v)
		if u != v {
			t.Fatalf("Texture4 differs: %v %v", u, v)
		}
		sse4Scalar(a, b, &u)
		sse4SIMD(a, b, &v)
		if u != v {
			t.Fatalf("SSE4 differs: %v %v", u, v)
		}
		if n%16 == 0 {
			for _, size := range []int{8, 16} {
				p, q := make([]byte, 16*Stride), make([]byte, 16*Stride)
				predictTMScalar(p, a[:size], b[:size], a[40])
				predictTMSIMD(q, a[:size], b[:size], a[40])
				if !bytes.Equal(p, q) {
					t.Fatalf("PredictTM differs for size %d", size)
				}
			}
			rows := 1 + r.IntN(16)
			if p, q := sse16Scalar(a, b, rows), sse16SIMD(a, b, rows); p != q {
				t.Fatalf("SSE16 differs: %d %d", p, q)
			}
		}
	}
}

func TestCoefficientKernelsMatch(t *testing.T) {
	needSIMD(t)
	r := rand.New(rand.NewPCG(3, 4))
	pred := make([]byte, 4*Stride)
	for n := 0; n < 200_000; n++ {
		limit := []int{1, 40, maxCoeffTest, 32767}[r.IntN(4)]
		var in [4]Block
		for b := range in {
			for i := range in[b] {
				switch r.IntN(4) {
				case 0:
					in[b][i] = int16(limit)
				case 1:
					in[b][i] = int16(-limit)
				default:
					in[b][i] = int16(r.IntN(2*limit+1) - limit)
				}
			}
		}
		if r.IntN(50) == 0 {
			in[1][r.IntN(16)] = -32768
		}
		fill(r, pred)
		d0, d1 := make([]byte, 4*Stride), make([]byte, 4*Stride)
		inverseDCT4Scalar(pred, &in, d0)
		inverseDCT4SIMD(pred, &in, d1)
		if !bytes.Equal(d0, d1) {
			t.Fatalf("InverseDCT4 differs for %v", in)
		}
		m := testMatrix(uint16(4+r.IntN(310)), uint16(4+r.IntN(437)))
		c0, c1 := in, in
		var l0, l1 [4]Block
		z0, z1 := quantize4Scalar(&c0, &l0, m), quantize4SIMD(&c1, &l1, m)
		if c0 != c1 || l0 != l1 || z0 != z1 {
			t.Fatalf("Quantize4 differs for %v", in)
		}
	}
}

const maxCoeffTest = 2200

// Benchmarks process a whole macroblock (16x16 luma pixels) per iteration.
func BenchmarkMacroblock(b *testing.B) {
	r := rand.New(rand.NewPCG(5, 6))
	src, pred, dst := make([]byte, 16*Stride), make([]byte, 16*Stride), make([]byte, 16*Stride)
	for i := range src {
		src[i] = byte(60 + i%Stride*4 + i/Stride*2 + r.IntN(24))
		pred[i] = byte(int(src[i]) + r.IntN(25) - 12)
	}
	m := testMatrix(37, 44)
	var coeffs, deq, levels [4][4]Block
	for y := range coeffs {
		forwardDCT4Scalar(src[y*4*Stride:], pred[y*4*Stride:], &coeffs[y])
	}
	deq = coeffs
	for y := range deq {
		quantize4Scalar(&deq[y], &levels[y], m)
	}
	var tex [4]int32
	run := func(name string, scalar, simd func()) {
		b.Run(name+"/scalar", func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				scalar()
			}
		})
		if useSIMD {
			b.Run(name+"/simd", func(b *testing.B) {
				for i := 0; i < b.N; i++ {
					simd()
				}
			})
		}
	}
	rows := func(f func(y, o int)) func() {
		return func() {
			for y := 0; y < 4; y++ {
				f(y, y*4*Stride)
			}
		}
	}
	run("ForwardDCT",
		rows(func(y, o int) { forwardDCT4Scalar(src[o:], pred[o:], &coeffs[y]) }),
		rows(func(y, o int) { forwardDCT4SIMD(src[o:], pred[o:], &coeffs[y]) }))
	run("InverseDCT",
		rows(func(y, o int) { inverseDCT4Scalar(pred[o:], &deq[y], dst[o:]) }),
		rows(func(y, o int) { inverseDCT4SIMD(pred[o:], &deq[y], dst[o:]) }))
	run("Quantize",
		func() {
			c := coeffs
			for y := range c {
				quantize4Scalar(&c[y], &levels[y], m)
			}
		},
		func() {
			c := coeffs
			for y := range c {
				quantize4SIMD(&c[y], &levels[y], m)
			}
		})
	run("Texture",
		rows(func(y, o int) { texture4Scalar(src[o:], &tex) }),
		rows(func(y, o int) { texture4SIMD(src[o:], &tex) }))
	run("SSE16x16",
		func() { sse16Scalar(src, pred, 16) },
		func() { sse16SIMD(src, pred, 16) })
}

func TestBinsMatch(t *testing.T) {
	if !useSIMD {
		t.Skip("no SIMD")
	}
	r := rand.New(rand.NewPCG(7, 8))
	for range 10000 {
		var a [4]Block
		for b := range a {
			for i := range a[b] {
				a[b][i] = int16(r.IntN(4097)-2048) >> r.IntN(8)
			}
		}
		b := a
		bins4Scalar(&a)
		bins4SIMD(&b)
		if a != b {
			t.Fatalf("bins differ: %v %v", a, b)
		}
	}
}

func TestLoopFiltersMatch(t *testing.T) {
	if !useSIMD {
		t.Skip("no SIMD")
	}
	r := rand.New(rand.NewPCG(5, 6))
	const stride = 24
	for n := range 100000 {
		p := make([]byte, 16*stride)
		base, spread := r.IntN(256), 1<<r.IntN(7)
		for i := range p {
			p[i] = byte(min(max(base+r.IntN(2*spread)-spread, 0), 255))
		}
		e := Edge{uint8(r.IntN(194)), uint8(1 + r.IntN(63)), uint8(r.IntN(3)), n%2 == 0}
		q := bytes.Clone(p)
		filterScalar(p, stride, 1, e)
		filterScalar(p[8:], stride, 1, e)
		filterRowsSIMD(q, q[8:], stride, e)
		if !bytes.Equal(p, q) {
			t.Fatalf("rows differ for %+v", e)
		}
		filterScalar(p, stride, 1, e) // it may change what it has filtered
		filterScalar(p[8:], stride, 1, e)
		filterRowSIMD(q, stride, e)
		if !bytes.Equal(p, q) {
			t.Fatalf("whole rows differ for %+v", e)
		}
		filterScalar(p, 1, stride, e)
		filterScalar(p[8*stride:], 1, stride, e)
		filterColumnsSIMD(q, q[8*stride:], stride, e)
		if !bytes.Equal(p, q) {
			t.Fatalf("columns differ for %+v", e)
		}
	}
}

func TestPredictionsMatch(t *testing.T) {
	if !useSIMD {
		t.Skip("no SIMD")
	}
	r := rand.New(rand.NewPCG(9, 10))
	for range 50000 {
		var b [16]byte
		for i := range b {
			b[i] = byte(r.IntN(256))
			if r.IntN(3) == 0 {
				b[i] = byte(r.IntN(2) * 255)
			}
		}
		want, got := make([]byte, 8*Stride), make([]byte, 8*Stride)
		predictAll4Scalar(want, &b)
		predictAll4SIMD(got, &b)
		for y := range 8 {
			n := 32
			if y >= 4 {
				n = 8
			}
			if !bytes.Equal(want[y*Stride:][:n], got[y*Stride:][:n]) {
				t.Fatalf("row %d differs for %v", y, b)
			}
		}
		mode := r.IntN(numModes)
		single := make([]byte, 4*Stride)
		predict4SIMD(single, &b, mode)
		for y := range 4 {
			o := mode>>3*4*Stride + mode&7*4 + y*Stride
			if !bytes.Equal(want[o:][:4], single[y*Stride:][:4]) {
				t.Fatalf("mode %d differs for %v", mode, b)
			}
		}
	}
}

func TestSingleInverseMatches(t *testing.T) {
	if !useSIMD {
		t.Skip("no SIMD")
	}
	r := rand.New(rand.NewPCG(11, 12))
	for range 100000 {
		var in Block
		limit := []int{4, 200, maxNarrowCoeff, 32767}[r.IntN(4)]
		for i := range in {
			in[i] = int16(r.IntN(2*limit+1) - limit)
		}
		p := make([]byte, 4*Stride)
		for i := range p {
			p[i] = byte(r.IntN(256))
		}
		q := bytes.Clone(p)
		inverseDCTScalar(p, &in, p)
		inverseDCTSIMD(q, &in)
		if !bytes.Equal(p, q) {
			t.Fatalf("differs for %v", in)
		}
	}
}

func TestColorConversionsMatch(t *testing.T) {
	var all [256]byte
	for i := range all {
		all[i] = byte(i)
	}
	y, c := all, all
	ExpandLuma(y[:])
	ExpandChroma(c[:])
	if y != fullLuma || c != fullChroma {
		t.Error("expansion to full range differs")
	}
	r := rand.New(rand.NewPCG(13, 14))
	rgba := make([]byte, 4*16)
	for range 100000 {
		for i := range rgba {
			rgba[i] = byte(r.IntN(256))
			if r.IntN(4) == 0 {
				rgba[i] = byte(r.IntN(2) * 255)
			}
		}
		var got, want [16]byte
		Luma(got[:], rgba)
		for i := range want { // one pixel at a time takes the scalar path
			Luma(want[i:i+1], rgba[4*i:])
		}
		if got != want {
			t.Fatalf("luma differs for %v", rgba)
		}
	}
}

func TestSubtractScaledMatches(t *testing.T) {
	r := rand.New(rand.NewPCG(15, 16))
	for range 20000 {
		var v, a, b, out [16]int16
		for i := range v {
			v[i], a[i], b[i] = int16(r.IntN(256)), int16(r.IntN(256)-128), int16(r.IntN(256)-128)
		}
		ma, mb := int8(r.IntN(256)-128), int8(r.IntN(256)-128)
		SubtractScaled(out[:], v[:], a[:], b[:], ma, mb)
		for i := range out {
			want := int(v[i]) - int(a[i])*int(ma)>>5 - int(b[i])*int(mb)>>5
			if int(out[i]) != want {
				t.Fatalf("%d - %d*%d - %d*%d: got %d, want %d", v[i], a[i], ma, b[i], mb, out[i], want)
			}
		}
	}
}
