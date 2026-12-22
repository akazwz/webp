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
// replaces coeffs with the dequantized values, and returns a bit mask of the
// blocks that have a non-zero level.
func Quantize4(coeffs, levels *[4]Block, m *Matrix) (nonZero uint32) {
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
