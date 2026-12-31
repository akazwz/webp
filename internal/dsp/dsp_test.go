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
		var x2, y2 [2]Block
		forwardDCT2Scalar(a, b, &x2)
		forwardDCT2SIMD(a, b, &y2)
		if x2 != y2 {
			t.Fatalf("ForwardDCT2 differs:\n%v\n%v", x2, y2)
		}
		var x1, y1 Block
		forwardDCTScalar(a, b, &x1)
		forwardDCTSIMD(a, b, &y1)
		if x1 != y1 {
			t.Fatalf("ForwardDCT differs:\n%v\n%v", x1, y1)
		}
		var u, v [4]int32
		texture4Scalar(a, &u)
		texture4SIMD(a, &v)
		if u != v {
			t.Fatalf("Texture4 differs: %v %v", u, v)
		}
		ac0 := texture4ACScalar(a, &u)
		ac1 := texture4ACSIMD(a, &v)
		if u != v || ac0 != ac1 {
			t.Fatalf("Texture4AC differs: (%v,%d) vs (%v,%d)", u, ac0, v, ac1)
		}
		var u2, v2 [2]int32
		texture2Scalar(a, &u2)
		texture2SIMD(a, &v2)
		if u2 != v2 {
			t.Fatalf("Texture2 differs: %v %v", u2, v2)
		}
		sse4Scalar(a, b, &u)
		sse4SIMD(a, b, &v)
		if u != v {
			t.Fatalf("SSE4 differs: %v %v", u, v)
		}
		sse2Scalar(a, b, &u2)
		sse2SIMD(a, b, &v2)
		if u2 != v2 {
			t.Fatalf("SSE2 differs: %v %v", u2, v2)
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
		var in2 [2]Block
		in2[0], in2[1] = in[0], in[1]
		clear(d0)
		clear(d1)
		inverseDCT2Scalar(pred, &in2, d0)
		inverseDCT2SIMD(pred, &in2, d1)
		if !bytes.Equal(d0, d1) {
			t.Fatalf("InverseDCT2 differs for %v", in2)
		}
		dc := [4]int16{in[0][0], in[1][0], in[2][0], in[3][0]}
		clear(d0)
		clear(d1)
		addDC4Scalar(pred, &dc, d0)
		addDC4SIMD(pred, &dc, d1)
		if !bytes.Equal(d0, d1) {
			t.Fatalf("AddDC4 differs for %v", dc)
		}
		p0, p1 := bytes.Clone(pred), bytes.Clone(pred)
		dv := (int(in[0][0]) + 4) >> 3
		addDCScalar(p0, dv)
		addDCSIMD(p1, dv)
		if !bytes.Equal(p0, p1) {
			t.Fatalf("AddDC differs for %d", dv)
		}
		m := testMatrix(uint16(4+r.IntN(310)), uint16(4+r.IntN(437)))
		c0, c1 := in, in
		var l0, l1 [4]Block
		z0, z1 := quantize4Scalar(&c0, &l0, m), quantize4SIMD(&c1, &l1, m)
		if c0 != c1 || l0 != l1 || z0 != z1 {
			t.Fatalf("Quantize4 differs for %v", in)
		}
		c20, c21 := in2, in2
		var l20, l21 [2]Block
		z20, z21 := quantize2Scalar(&c20, &l20, m), quantize2SIMD(&c21, &l21, m)
		if c20 != c21 || l20 != l21 || z20 != z21 {
			t.Fatalf("Quantize2 differs for %v", in2)
		}
		c10, c11 := in[0], in[0]
		var l10, l11 Block
		z10, z11 := quantizeScalar(&c10, &l10, m), quantizeSIMD(&c11, &l11, m)
		if c10 != c11 || l10 != l11 || z10 != z11 {
			t.Fatalf("Quantize differs for %v", in[0])
		}
	}
}

func TestRGBAtoYUV420Match(t *testing.T) {
	needSIMD(t)
	r := rand.New(rand.NewPCG(9, 10))
	const w = 64
	r0, r1 := make([]byte, 4*w), make([]byte, 4*w)
	y0a, y1a, ua, va := make([]byte, w), make([]byte, w), make([]byte, w/2), make([]byte, w/2)
	y0b, y1b, ub, vb := make([]byte, w), make([]byte, w), make([]byte, w/2), make([]byte, w/2)
	for n := range 5000 {
		for i := range r0 {
			r0[i] = byte(r.Uint32())
			r1[i] = byte(r.Uint32())
		}
		if n%2 == 0 {
			for i := 3; i < len(r0); i += 4 {
				r0[i] = 255
				r1[i] = 255
			}
			if n%4 == 2 {
				r1[4*r.IntN(w)+3] = byte(r.IntN(255))
			}
		}
		op0 := rgbaToYUV420Scalar(y0a, y1a, ua, va, r0, r1)
		done, op1 := rgbaToYUV420SIMD(y0b, y1b, ub, vb, r0, r1)
		if done != w || op0 != op1 || !bytes.Equal(y0a, y0b) || !bytes.Equal(y1a, y1b) || !bytes.Equal(ua, ub) || !bytes.Equal(va, vb) {
			t.Fatalf("RGBAtoYUV420 differs at iter %d: done=%d op=(%v,%v)", n, done, op0, op1)
		}
	}
}

func TestLosslessNewSIMDMatch(t *testing.T) {
	needSIMD(t)
	r := rand.New(rand.NewPCG(11, 12))
	const n = 32
	cur := make([]uint32, n)
	left := make([]uint32, n)
	top := make([]uint32, n)
	tl := make([]uint32, n)
	tr := make([]uint32, n)
	out := make([]uint32, n)
	for range 200 {
		for i := range n {
			cur[i], left[i], top[i], tl[i], tr[i] = r.Uint32(), r.Uint32(), r.Uint32(), r.Uint32(), r.Uint32()
		}
		a := append([]uint32(nil), cur...)
		b := append([]uint32(nil), cur...)
		subtractGreenSIMD(a)
		const odd = 0x00ff00ff
		for i, p := range b {
			g := p >> 8 & 255
			b[i] = p&^odd | (p|^uint32(odd)-(g<<16|g))&odd
		}
		for i := range a {
			if a[i] != b[i] {
				t.Fatalf("SubtractGreen differs at %d: %#x vs %#x", i, a[i], b[i])
			}
		}
		for mode := range 14 {
			pixelResidualsSIMD(out, cur, left, top, tl, tr, mode)
			var want uint32
			for _, p := range out {
				for s := uint(0); s < 32; s += 8 {
					v := byte(p >> s)
					want += uint32(min(v, -v))
				}
			}
			done, got := pixelResidualsL1SIMD(cur, left, top, tl, tr, mode)
			if done != n || got != want {
				t.Fatalf("PixelResidualsL1 mode %d: got (%d, %d), want (%d, %d)", mode, done, got, n, want)
			}
		}
	}
	// Verify LoadRGBA round-trips StoreRGBA and opaque detection.
	rgba := make([]byte, 4*(n+3))
	gotPix := make([]uint32, n+3)
	for iter := range 200 {
		wantOpaque := iter%2 == 0
		for i := range rgba {
			rgba[i] = byte(r.Uint32())
		}
		if wantOpaque {
			for i := 3; i < len(rgba); i += 4 {
				rgba[i] = 255
			}
		} else {
			rgba[4*r.IntN(n+3)+3] = byte(r.IntN(255))
		}
		gotOpaque := LoadRGBA(gotPix, rgba)
		if gotOpaque != wantOpaque {
			t.Fatalf("LoadRGBA opaque=%v, want %v", gotOpaque, wantOpaque)
		}
		back := make([]byte, len(rgba))
		StoreRGBA(back, gotPix)
		if !bytes.Equal(back, rgba) {
			t.Fatalf("LoadRGBA/StoreRGBA round-trip mismatch")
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
		// A whole block, below rows that the edge above it changes.
		p = append(bytes.Clone(p[:4*stride]), p...)
		q = bytes.Clone(p)
		outer, inner, top := e, e, n%3 != 0
		outer.Outer, outer.Limit, inner.Outer = true, e.Limit+4, false
		filterLumaScalar(p, 4*stride+4, stride, top, outer, inner)
		filterLumaSIMD(q, 4*stride+4, stride, top, outer, inner)
		if !bytes.Equal(p, q) {
			t.Fatalf("luma block differs for %+v", e)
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
	for n := range 20000 {
		var v, a, b, out [16]int16
		for i := range v {
			v[i], a[i], b[i] = int16(r.IntN(256)), int16(r.IntN(256)-128), int16(r.IntN(256)-128)
		}
		ma, mb := int8(r.IntN(256)-128), int8(r.IntN(256)-128)
		if n%4 == 0 {
			mb = 0
		}
		SubtractScaled(out[:], v[:], a[:], b[:], ma, mb)
		for i := range out {
			want := int(v[i]) - int(a[i])*int(ma)>>5 - int(b[i])*int(mb)>>5
			if int(out[i]) != want {
				t.Fatalf("%d - %d*%d - %d*%d: got %d, want %d", v[i], a[i], ma, b[i], mb, out[i], want)
			}
		}
	}
}

func TestPredictSplitAndMask256Match(t *testing.T) {
	needSIMD(t)
	r := rand.New(rand.NewPCG(17, 18))
	for range 10000 {
		var border [16]byte
		for i := range border {
			border[i] = byte(r.IntN(256))
		}
		var dAll, dSplit [8 * Stride]byte
		predictAll4Scalar(dAll[:], &border)
		predictBasic4SIMD(dSplit[:], &border)
		predictDiag4SIMD(dSplit[:], &border)
		for mode := range numModes {
			off := mode>>3*4*Stride + mode&7*4
			for y := range 4 {
				if !bytes.Equal(dAll[off+y*Stride:][:4], dSplit[off+y*Stride:][:4]) {
					t.Fatalf("PredictBasic4+PredictDiag4 differs at mode %d row %d", mode, y)
				}
			}
		}
		var counts [256]uint32
		for i := range counts {
			if r.IntN(5) == 0 {
				counts[i] = r.Uint32() | 1
			}
		}
		var m0, m1 [4]uint64
		nonZeroMask256Scalar(&counts, &m0)
		nonZeroMask256SIMD(&counts, &m1)
		if m0 != m1 {
			t.Fatalf("NonZeroMask256 differs: scalar=%x simd=%x", m0, m1)
		}
	}
}

func TestCrossColorAndSubScaledMatch(t *testing.T) {
	needSIMD(t)
	r := rand.New(rand.NewPCG(19, 20))
	const w, h = 23, 19
	pixA := make([]uint32, w*h)
	pixB := make([]uint32, w*h)
	for range 2000 {
		for i := range pixA {
			pixA[i] = r.Uint32()
		}
		copy(pixB, pixA)
		x0, y0 := r.IntN(5), r.IntN(5)
		x1, y1 := x0+1+r.IntN(w-x0), y0+1+r.IntN(h-y0)
		a0, a1, a2, a3, a4 := crossColorStatsScalar(pixA, w, x0, y0, x1, y1)
		b0, b1, b2, b3, b4 := crossColorStatsSIMD(pixB, w, x0, y0, x1, y1)
		if a0 != b0 || a1 != b1 || a2 != b2 || a3 != b3 || a4 != b4 {
			t.Fatalf("CrossColorStats differs: (%d,%d,%d,%d,%d) vs (%d,%d,%d,%d,%d)", a0, a1, a2, a3, a4, b0, b1, b2, b3, b4)
		}
		g2r, g2b, r2b := int8(r.IntN(256)-128), int8(r.IntN(256)-128), int8(r.IntN(256)-128)
		if r.IntN(4) == 0 {
			r2b = 0
		}
		subScaledTileScalar(pixA, w, x0, y0, x1, y1, g2r, g2b, r2b)
		subScaledTileSIMD(pixB, w, x0, y0, x1, y1, g2r, g2b, r2b)
		for i := range pixA {
			if pixA[i] != pixB[i] {
				t.Fatalf("SubScaledTile differs at %d: %08x vs %08x (g2r=%d g2b=%d r2b=%d)", i, pixA[i], pixB[i], g2r, g2b, r2b)
			}
		}
	}
}

// TestBlockFilter compares whole planes with those that the scalar code filters
// edge by edge, after storing a row of macroblocks.
func TestBlockFilter(t *testing.T) {
	if !HasBlockFilter() {
		t.Skip("not available")
	}
	rng := rand.New(rand.NewPCG(9, 9))
	var f BlockFilter
	stored, refused := 0, 0
	for n := range 6000 {
		w, h := 1+rng.IntN(4), 1+rng.IntN(3)
		stride, strideC := 16*w, 8*w
		sizes := [3]int{256 * w * h, 64 * w * h, 64 * w * h}
		var got, want [3][]byte
		for i, size := range sizes {
			got[i], want[i] = make([]byte, size), make([]byte, size)
		}
		for y := range h {
			srcs := make([][16 * Stride]byte, w)
			places := make([]Placement, w)
			edges := make([]Edge, w)
			flat := make([]bool, w)
			for x := range w {
				base, spread := rng.IntN(256), 1<<rng.IntN(9)
				for i := range srcs[x] {
					if i%64 == 0 && rng.IntN(4) == 0 {
						base = rng.IntN(256)
					}
					srcs[x][i] = uint8(min(max(base+rng.IntN(spread)-spread/2, 0), 255))
				}
				if flat[x] = n%2 == 0 && rng.IntN(4) > 0; flat[x] {
					// Mostly the same colors, so that there is nothing to filter.
					values := [3]byte{byte(n), byte(n >> 3), byte(n >> 6)}
					if rng.IntN(8) == 0 {
						values[rng.IntN(3)] += byte(rng.IntN(5) - 2)
					}
					for i := range srcs[x] {
						srcs[x][i] = values[max(i%Stride/8-1, 0)]
					}
				}
				edges[x] = Edge{Limit: uint8(rng.IntN(190)), Interior: uint8(rng.IntN(64)), Variance: uint8(rng.IntN(3))}
				places[x] = Placement{Y: got[0], U: got[1], V: got[2],
					O: 16 * (y*stride + x), OC: 8 * (y*strideC + x), Stride: stride, StrideC: strideC,
					Left: x > 0, Top: y > 0, Last: x == w-1, Filter: rng.IntN(8) > 0, FilterInner: rng.IntN(3) > 0}

				src, p := srcs[x][:], &places[x]
				for i := range 16 {
					copy(want[0][p.O+i*stride:][:16], src[i*Stride:])
				}
				for i := range 8 {
					copy(want[1][p.OC+i*strideC:][:8], src[i*Stride+16:])
					copy(want[2][p.OC+i*strideC:][:8], src[i*Stride+24:])
				}
			}
			for x := range w {
				p, inner := &places[x], edges[x]
				outer := inner
				outer.Limit, outer.Outer = inner.Limit+4, true
				before := srcs[x]
				f.SetLimits(outer, inner)
				if !flat[x] {
					f.Store(&srcs[x], p)
				} else if f.StoreFlat(before[0], before[16], before[24], p) {
					stored++
				} else {
					f.Store(&srcs[x], p)
					refused++
				}
				if srcs[x] != before {
					t.Fatal("the source changed")
				}
				for i := range 16 {
					if f.Right[i] != before[i*Stride+15] || f.RightChroma[i] != before[i%8*Stride+23+i/8*8] {
						t.Fatalf("test %d: bad columns on the right", n)
					}
				}
				if !p.Filter {
					continue
				}
				for i, plane := range want {
					o, size, stride := p.O, 16, stride
					if i > 0 {
						o, size, stride = p.OC, 8, strideC
					}
					columns := func(o int, e Edge) {
						for i := 0; i < size; i += 8 {
							filterScalar(plane[o-4+i*stride:], 1, stride, e)
						}
					}
					rows := func(o int, e Edge) {
						for i := 0; i < size; i += 8 {
							filterScalar(plane[o-4*stride+i:], stride, 1, e)
						}
					}
					if p.Left {
						columns(o, outer)
					}
					for i := 4; p.FilterInner && i < size; i += 4 {
						columns(o+i, inner)
					}
					if p.Top {
						rows(o, outer)
					}
					for i := 4; p.FilterInner && i < size; i += 4 {
						rows(o+i*stride, inner)
					}
				}
			}
			for i := range got {
				for j := range got[i] {
					if got[i][j] != want[i][j] {
						t.Fatalf("test %d, row %d of %dx%d: plane %d, sample %d is %d, want %d", n, y, w, h, i, j, got[i][j], want[i][j])
					}
				}
			}
		}
	}
	if stored < 1000 || refused < 1000 {
		t.Errorf("%d flat macroblocks were stored, and %d refused", stored, refused)
	}
}
