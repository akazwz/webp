package dsp

import "encoding/binary"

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

// AddPrediction undoes PixelResiduals for the predictor modes that depend only
// on the row above. For the others, it returns zero.
func AddPrediction(pix, top, topLeft, topRight []uint32, mode int) int {
	if useSIMD && 1<<mode&(1<<2|1<<3|1<<4|1<<8|1<<9) != 0 {
		return addPredictionSIMD(pix, top, topLeft, topRight, mode)
	}
	return 0
}

// AddScaled adds to red and blue what a VP8L color transform predicts. It
// returns the number of pixels done, like PixelResiduals.
func AddScaled(pix []uint32, greenToRed, greenToBlue, redToBlue int8) int {
	if useSIMD {
		return addScaledSIMD(pix, greenToRed, greenToBlue, redToBlue)
	}
	return 0
}

// StoreRGBA converts 0xAARRGGBB pixels to bytes in the order red, green, blue,
// alpha.
func StoreRGBA(dst []byte, pix []uint32) {
	dst = dst[:4*len(pix)]
	if useSIMD {
		n := storeRGBASIMD(dst, pix)
		dst, pix = dst[4*n:], pix[n:]
	}
	for i, p := range pix {
		binary.BigEndian.PutUint32(dst[4*i:], p<<8|p>>24)
	}
}

// MakeOpaque sets the alpha of all pixels to 255.
func MakeOpaque(pix []uint32) {
	if useSIMD {
		pix = pix[makeOpaqueSIMD(pix):]
	}
	for i := range pix {
		pix[i] |= 0xff000000
	}
}
