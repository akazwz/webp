package dsp

// ForwardDCT4 transforms the differences src-pred of four blocks.
func ForwardDCT4(src, pred []byte, out *[4]Block) {
	if useSIMD {
		forwardDCT4SIMD(src, pred, out)
		return
	}
	forwardDCT4Scalar(src, pred, out)
}

// ForwardDCT2 transforms the differences src-pred of two horizontally adjacent blocks.
func ForwardDCT2(src, pred []byte, out *[2]Block) {
	if useSIMD {
		forwardDCT2SIMD(src, pred, out)
		return
	}
	forwardDCT2Scalar(src, pred, out)
}

// ForwardDCT transforms the differences src-pred of a single 4x4 block.
func ForwardDCT(src, pred []byte, out *Block) {
	if useSIMD {
		forwardDCTSIMD(src, pred, out)
		return
	}
	forwardDCTScalar(src, pred, out)
}

// InverseDCT4 adds the inverse transforms of four blocks to pred and stores
// the result in dst.
func InverseDCT4(pred []byte, in *[4]Block, dst []byte) {
	if useSIMD {
		inverseDCT4SIMD(pred, in, dst)
		return
	}
	inverseDCT4Scalar(pred, in, dst)
}

// InverseDCT4Fast is InverseDCT4 when all input coefficients are known to lie
// within [-2200, 2200].
func InverseDCT4Fast(pred []byte, in *[4]Block, dst []byte) {
	if useSIMD {
		inverseDCT4FastSIMD(pred, in, dst)
		return
	}
	inverseDCT4Scalar(pred, in, dst)
}

// InverseDCT2 adds the inverse transforms of two horizontally adjacent blocks
// to pred and stores the result in dst.
func InverseDCT2(pred []byte, in *[2]Block, dst []byte) {
	if useSIMD {
		inverseDCT2SIMD(pred, in, dst)
		return
	}
	inverseDCT2Scalar(pred, in, dst)
}

// AddDC4 adds four DC-only inverse transforms to pred and stores the result in dst.
func AddDC4(pred []byte, dc *[4]int16, dst []byte) {
	if useSIMD {
		addDC4SIMD(pred, dc, dst)
		return
	}
	addDC4Scalar(pred, dc, dst)
}

// Quantize4 quantizes four blocks. It stores the levels in zigzag order,
// replaces the coefficients by what a decoder will see, and returns a mask of
// the non-zero levels: 16 bits per block, starting with the first level.
func Quantize4(coeffs, levels *[4]Block, m *Matrix) (nonZero uint64) {
	if useSIMD {
		return quantize4SIMD(coeffs, levels, m)
	}
	return quantize4Scalar(coeffs, levels, m)
}

// Quantize2 quantizes two blocks and returns their packed 32-bit non-zero mask.
func Quantize2(coeffs, levels *[2]Block, m *Matrix) (nonZero uint32) {
	if useSIMD {
		return quantize2SIMD(coeffs, levels, m)
	}
	return quantize2Scalar(coeffs, levels, m)
}

// Quantize is Quantize4 for a single block.
func Quantize(in, out *Block, m *Matrix) (nonZero uint16) {
	if useSIMD {
		return quantizeSIMD(in, out, m)
	}
	return quantizeScalar(in, out, m)
}

// Texture4 computes the weighted sum of absolute Hadamard coefficients of four
// blocks. The difference between source and reconstruction estimates how much
// texture was lost.
func Texture4(p []byte, out *[4]int32) {
	if useSIMD {
		texture4SIMD(p, out)
		return
	}
	texture4Scalar(p, out)
}

// Texture4AC computes Texture4 and also returns the sum of AC texture energies
// (excluding the DC term 38*sum(block)) across the four blocks.
func Texture4AC(p []byte, out *[4]int32) int32 {
	if useSIMD {
		return texture4ACSIMD(p, out)
	}
	return texture4ACScalar(p, out)
}

// Texture2 computes Texture4 for two horizontally adjacent blocks.
func Texture2(p []byte, out *[2]int32) {
	if useSIMD {
		texture2SIMD(p, out)
		return
	}
	texture2Scalar(p, out)
}

// SSE16 returns the sum of squared differences of two 16-pixel wide areas.
func SSE16(a, b []byte, rows int) int {
	if useSIMD {
		return sse16SIMD(a, b, rows)
	}
	return sse16Scalar(a, b, rows)
}

// SSE4 returns the sum of squared differences of each of four blocks.
func SSE4(a, b []byte, out *[4]int32) {
	if useSIMD {
		sse4SIMD(a, b, out)
		return
	}
	sse4Scalar(a, b, out)
}

// SSE2 returns the sum of squared differences of two horizontally adjacent blocks.
func SSE2(a, b []byte, out *[2]int32) {
	if useSIMD {
		sse2SIMD(a, b, out)
		return
	}
	sse2Scalar(a, b, out)
}

// An Edge describes how the VP8 loop filter treats an edge between blocks.
// Where samples differ by more than the limits, the edge stays as it is.
type Edge struct {
	Limit    uint8 // of the step across the edge
	Interior uint8 // of the steps on either side
	Variance uint8 // steps next to the edge above this get a weaker filter
	Outer    bool  // between macroblocks: changes three samples per side, not two
}

// FilterRows filters a horizontal edge that is eight samples long in a and
// another one in b. Both start four rows above the edge.
func FilterRows(a, b []byte, stride int, e Edge) {
	if useSIMD {
		filterRowsSIMD(a, b, stride, e)
		return
	}
	filterScalar(a, stride, 1, e)
	filterScalar(b, stride, 1, e)
}

// FilterRow filters a horizontal edge that is 16 samples long. The slice starts
// four rows above the edge.
func FilterRow(p []byte, stride int, e Edge) {
	if useSIMD {
		filterRowSIMD(p, stride, e)
		return
	}
	filterScalar(p, stride, 1, e)
	filterScalar(p[8:], stride, 1, e)
}

// FilterColumns is FilterRows for vertical edges. Both slices start four
// samples to the left of the edge.
func FilterColumns(a, b []byte, stride int, e Edge) {
	if useSIMD {
		filterColumnsSIMD(a, b, stride, e)
		return
	}
	filterScalar(a, 1, stride, e)
	filterScalar(b, 1, stride, e)
}

// FilterLuma filters the edges of a 16x16 block at p[o], except for the one on the
// left, which must be done: the vertical edges inside the block from left to
// right, then, if top is set, the one above, and then the horizontal ones inside.
func FilterLuma(p []byte, o, stride int, top bool, outer, inner Edge) {
	if useSIMD {
		filterLumaSIMD(p, o, stride, top, outer, inner)
		return
	}
	filterLumaScalar(p, o, stride, top, outer, inner)
}

// Fill16 sets a 16x16 block to v.
func Fill16(dst []byte, v byte) {
	d := (*[15*Stride + 16]byte)(dst)
	if useSIMD {
		fill16SIMD(d, v)
		return
	}
	row := d[:16]
	for i := range row {
		row[i] = v
	}
	for y := 1; y < 16; y++ {
		copy(d[y*Stride:][:16], row)
	}
}

// Bins4 replaces each coefficient by its histogram bin, min(|c|/8, 31).
func Bins4(c *[4]Block) {
	if useSIMD {
		bins4SIMD(c)
		return
	}
	bins4Scalar(c)
}

// InverseDCT adds the inverse transform of a single block to p.
func InverseDCT(p []byte, in *Block) {
	if useSIMD {
		inverseDCTSIMD(p, in)
		return
	}
	inverseDCTScalar(p, in, p)
}

// InverseDCTFast is InverseDCT when all input coefficients are known to lie
// within [-2200, 2200].
func InverseDCTFast(p []byte, in *Block) {
	if useSIMD {
		inverseDCTFastSIMD(p, in)
		return
	}
	inverseDCTScalar(p, in, p)
}

// AddDC adds v to every sample of a single 4x4 block in place, clipping to [0, 255].
func AddDC(p []byte, v int) {
	if useSIMD {
		addDCSIMD(p, v)
		return
	}
	addDCScalar(p, v)
}

// Predict4 writes the prediction of a 4x4 block for one of the ten VP8 modes:
// DC, TM, VE, HE, RD, VR, LD, VL, HD and HU. The border holds, in order, the
// left samples from bottom to top, the corner, and eight samples above. The
// last three bytes do not matter.
func Predict4(dst []byte, border *[16]byte, mode int) {
	if useSIMD {
		predict4SIMD(dst, border, mode)
		return
	}
	var s smoother
	s.init(border)
	predict4Scalar(dst, border, &s, mode)
}

// PredictTM writes the TrueMotion prediction of a block with sides of 8 or 16:
// the sample above plus the change from the corner to the sample on the left.
func PredictTM(dst, top, left []byte, corner byte) {
	if useSIMD {
		predictTMSIMD(dst, top, left, corner)
		return
	}
	predictTMScalar(dst, top, left, corner)
}

// PredictAll4 writes all ten predictions, eight side by side and two below.
// It may overwrite the two blocks after those.
func PredictAll4(dst []byte, border *[16]byte) {
	if useSIMD {
		predictAll4SIMD(dst, border)
		return
	}
	predictAll4Scalar(dst, border)
}

// PredictBasic4 writes the four basic 4x4 predictions (DC, TM, V, H) into the
// first four block slots of dst.
func PredictBasic4(dst []byte, border *[16]byte) {
	if useSIMD {
		predictBasic4SIMD(dst, border)
		return
	}
	predictBasic4Scalar(dst, border)
}

// PredictDiag4 writes the six diagonal 4x4 predictions (RD, VR, LD, VL, HD, HU)
// into slots 4..9 of dst. It may overwrite the two blocks after those.
func PredictDiag4(dst []byte, border *[16]byte) {
	if useSIMD {
		predictDiag4SIMD(dst, border)
		return
	}
	predictDiag4Scalar(dst, border)
}

// NonZeroMask256 sets bit i in mask for each non-zero entry counts[i].
func NonZeroMask256(counts *[256]uint32, mask *[4]uint64) {
	if useSIMD {
		nonZeroMask256SIMD(counts, mask)
		return
	}
	nonZeroMask256Scalar(counts, mask)
}

func nonZeroMask256Scalar(counts *[256]uint32, mask *[4]uint64) {
	for w := range 4 {
		base := w * 64
		var m uint64
		for i := range 64 {
			if counts[base+i] != 0 {
				m |= 1 << uint(i)
			}
		}
		mask[w] = m
	}
}

// ExpandLuma converts samples from limited range, 16 to 235, to full range.
func ExpandLuma(p []byte) {
	if useSIMD {
		p = p[expandSIMD(p, &expandLumaConsts):]
	}
	for i, v := range p {
		p[i] = fullLuma[v]
	}
}

// ExpandChroma converts samples from limited range, 16 to 240, to full range.
func ExpandChroma(p []byte) {
	if useSIMD {
		p = p[expandSIMD(p, &expandChromaConsts):]
	}
	for i, v := range p {
		p[i] = fullChroma[v]
	}
}

// Luma converts RGBA pixels to limited range BT.601 luma.
func Luma(dst, rgba []byte) {
	rgba = rgba[:4*len(dst)]
	n := 0
	if useSIMD {
		n = lumaSIMD(dst, rgba)
	}
	for i := n; i < len(dst); i++ {
		p := rgba[4*i:][:4]
		dst[i] = byte((16839*uint32(p[0]) + 33059*uint32(p[1]) + 6420*uint32(p[2]) + 16<<16 + 1<<15) >> 16)
	}
}

// RGBAtoYUV420 converts two rows of RGBA pixels (even width) to limited range
// BT.601 luma and 2x2-averaged chroma. It also reports whether every converted
// pixel had alpha == 255.
func RGBAtoYUV420(y0, y1, u, v, r0, r1 []byte) (opaque bool) {
	w := len(y0) &^ 1
	y0, y1 = y0[:w], y1[:w]
	u, v = u[:w/2], v[:w/2]
	r0, r1 = r0[:4*w], r1[:4*w]
	n := 0
	opaque = true
	if useSIMD {
		n, opaque = rgbaToYUV420SIMD(y0, y1, u, v, r0, r1)
	}
	if n < w {
		if !rgbaToYUV420Scalar(y0[n:], y1[n:], u[n/2:], v[n/2:], r0[4*n:], r1[4*n:]) {
			opaque = false
		}
	}
	return opaque
}
