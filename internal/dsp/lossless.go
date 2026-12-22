package dsp

// PixelResiduals subtracts the prediction of a VP8L predictor mode from cur,
// given the pixels to the left, above, above left and above right. It handles
// only whole vectors and returns the number of pixels done, which may be zero.
func PixelResiduals(out, cur, left, top, topLeft, topRight []uint32, mode int) int {
	if useSIMD {
		return pixelResidualsSIMD(out, cur, left, top, topLeft, topRight, mode)
	}
	return 0
}

// SubtractScaled sets out to v - a*ma>>5 - b*mb>>5. All slices need the length
// of out, which must be a multiple of eight. The products must fit 16 bits.
func SubtractScaled(out, v, a, b []int16, ma, mb int8) {
	if useSIMD {
		subtractScaledSIMD(out, v, a, b, ma, mb)
		return
	}
	v, a, b = v[:len(out)], a[:len(out)], b[:len(out)]
	for i := range out {
		out[i] = v[i] - a[i]*int16(ma)>>5 - b[i]*int16(mb)>>5
	}
}
