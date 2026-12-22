package dsp

// ForwardDCT4 transforms the differences src-pred of four blocks.
func ForwardDCT4(src, pred []byte, out *[4]Block) {
	if useSIMD {
		forwardDCT4SIMD(src, pred, out)
		return
	}
	forwardDCT4Scalar(src, pred, out)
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

// Quantize4 quantizes four blocks. It stores the levels in zigzag order,
// replaces the coefficients by what a decoder will see, and returns a mask of
// the non-zero levels: 16 bits per block, starting with the first level.
func Quantize4(coeffs, levels *[4]Block, m *Matrix) (nonZero uint64) {
	if useSIMD {
		return quantize4SIMD(coeffs, levels, m)
	}
	return quantize4Scalar(coeffs, levels, m)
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
