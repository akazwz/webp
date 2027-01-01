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

// PixelResidualsL1 computes the L1 energy (sum of min(b, 256-b) over all bytes)
// of the predictor residuals for whole vectors without writing them to memory.
// It returns the number of pixels processed and their L1 sum.
func PixelResidualsL1(cur, left, top, topLeft, topRight []uint32, mode int) (int, uint32) {
	if useSIMD {
		return pixelResidualsL1SIMD(cur, left, top, topLeft, topRight, mode)
	}
	return 0, 0
}

// SubtractGreen subtracts green from red and blue.
func SubtractGreen(pix []uint32) {
	if useSIMD {
		pix = pix[subtractGreenSIMD(pix):]
	}
	const odd = 0x00ff00ff
	for i, p := range pix {
		g := p >> 8 & 255
		pix[i] = p&^odd | (p|^uint32(odd)-(g<<16|g))&odd
	}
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

// AddPrediction undoes PixelResiduals, given the pixel to the left of the first
// one. For modes that it would not speed up, it returns zero.
func AddPrediction(pix []uint32, left uint32, top, topLeft, topRight []uint32, mode int) int {
	switch {
	case !useSIMD:
	case 1<<mode&(1<<2|1<<3|1<<4|1<<8|1<<9) != 0:
		return addPredictionSIMD(pix, top, topLeft, topRight, mode)
	case 1<<mode&fromLeftModes != 0:
		return addFromLeftSIMD(pix, left, top, topLeft, topRight, mode)
	}
	return 0
}

// AddGreen adds green to red and blue.
func AddGreen(pix []uint32) {
	if useSIMD {
		pix = pix[addGreenSIMD(pix):]
	}
	for i, p := range pix {
		pix[i] = uint32(addGreen(uint64(p)))
	}
}

// AddScaled adds to red and blue what a VP8L color transform predicts. It
// returns the number of pixels done, like PixelResiduals.
func AddScaled(pix []uint32, greenToRed, greenToBlue, redToBlue int8) int {
	if useSIMD {
		return addScaledSIMD(pix, greenToRed, greenToBlue, redToBlue)
	}
	return 0
}

// CrossColorStats computes the signed-channel second moments (sGG, sRG, sBG,
// sRR, sBR) over the rectangle [x0, x1) x [y0, y1) of pix.
func CrossColorStats(pix []uint32, width, x0, y0, x1, y1 int) (sGG, sRG, sBG, sRR, sBR int32) {
	if useSIMD {
		return crossColorStatsSIMD(pix, width, x0, y0, x1, y1)
	}
	return crossColorStatsScalar(pix, width, x0, y0, x1, y1)
}

func crossColorStatsScalar(pix []uint32, width, x0, y0, x1, y1 int) (sGG, sRG, sBG, sRR, sBR int32) {
	for y := y0; y < y1; y++ {
		for _, p := range pix[y*width+x0 : y*width+x1] {
			r, g, b := int32(int8(p>>16)), int32(int8(p>>8)), int32(int8(p))
			sGG += g * g
			sRG += r * g
			sBG += b * g
			sRR += r * r
			sBR += b * r
		}
	}
	return
}

// SubScaledTile subtracts the VP8L cross-color prediction from red and blue
// in place over the rectangle [x0, x1) x [y0, y1) of pix.
func SubScaledTile(pix []uint32, width, x0, y0, x1, y1 int, greenToRed, greenToBlue, redToBlue int8) {
	if useSIMD {
		subScaledTileSIMD(pix, width, x0, y0, x1, y1, greenToRed, greenToBlue, redToBlue)
		return
	}
	subScaledTileScalar(pix, width, x0, y0, x1, y1, greenToRed, greenToBlue, redToBlue)
}

func subScaledTileScalar(pix []uint32, width, x0, y0, x1, y1 int, greenToRed, greenToBlue, redToBlue int8) {
	for y := y0; y < y1; y++ {
		row := pix[y*width+x0 : y*width+x1]
		for x, p := range row {
			g, r := int32(int8(p>>8)), int32(int8(p>>16))
			nr := uint8(int32(p>>16&255) - (g*int32(greenToRed))>>5)
			nb := uint8(int32(p&255) - (g*int32(greenToBlue))>>5 - (r*int32(redToBlue))>>5)
			row[x] = p&^0x00ff00ff | uint32(nr)<<16 | uint32(nb)
		}
	}
}

// StoreRGBA converts 0xAARRGGBB pixels to bytes in the order red, green, blue,
// alpha.
func StoreRGBA(dst []byte, pix []uint32) {
	dst = dst[:4*len(pix)]
	if useSIMD {
		n := storeRGBASIMD(dst, pix)
		dst, pix = dst[4*n:], pix[n:]
	}
	for ; len(pix) >= 2; dst, pix = dst[8:], pix[2:] {
		binary.LittleEndian.PutUint64(dst, toRGBA(uint64(pix[0])|uint64(pix[1])<<32))
	}
	for i, p := range pix {
		binary.LittleEndian.PutUint32(dst[4*i:], uint32(toRGBA(uint64(p))))
	}
}

// AddGreenStoreRGBA is AddGreen followed by StoreRGBA, but does not change pix.
func AddGreenStoreRGBA(dst []byte, pix []uint32) {
	dst = dst[:4*len(pix)]
	if useSIMD {
		n := addGreenStoreRGBASIMD(dst, pix)
		dst, pix = dst[4*n:], pix[n:]
	}
	for ; len(pix) >= 2; dst, pix = dst[8:], pix[2:] {
		binary.LittleEndian.PutUint64(dst, toRGBA(addGreen(uint64(pix[0])|uint64(pix[1])<<32)))
	}
	for i, p := range pix {
		binary.LittleEndian.PutUint32(dst[4*i:], uint32(toRGBA(addGreen(uint64(p)))))
	}
}

// addGreen is AddGreen for two pixels.
func addGreen(p uint64) uint64 {
	green := p >> 8 & 0x000000ff000000ff
	return p&^LowBytes | (p&LowBytes+(green<<16|green))&LowBytes
}

// toRGBA swaps red and blue of two pixels, for storing them as bytes.
func toRGBA(p uint64) uint64 {
	const blue = 0x000000ff000000ff
	return p&^LowBytes | p>>16&blue | p&blue<<16
}

// FlatRun returns how many of the first pixels are zero and have only neighbors
// equal to left above them, on both sides as well. That may be too few. The pixels
// in top start one further to the left and end one further to the right.
func FlatRun(pix, top []uint32, left uint32) int {
	if len(pix) < 8 || pix[0] != 0 || top[0] != left || top[1] != left || !useSIMD {
		return 0
	}
	return max(flatRunSIMD(pix, top[:len(pix)], left)-2, 0)
}

// ZeroRun returns how many of the first pixels have no bits of the mask. That may be
// too few.
func ZeroRun(pix []uint32, mask uint32) int {
	if len(pix) < 16 || pix[0]&mask != 0 || !useSIMD {
		return 0
	}
	return zeroRunSIMD(pix, mask)
}

// LoadRGBA converts bytes in red, green, blue, alpha order to 0xAARRGGBB pixels
// and reports whether every pixel has alpha == 255.
func LoadRGBA(dst []uint32, src []byte) (opaque bool) {
	src = src[:4*len(dst)]
	opaque = true
	if useSIMD {
		n, op := loadRGBASIMD(dst, src)
		opaque = op
		dst, src = dst[n:], src[4*n:]
	}
	var alpha uint32 = 0xff000000
	for i := range dst {
		p := binary.BigEndian.Uint32(src[4*i:])
		v := p>>8 | p<<24
		dst[i] = v
		alpha &= v
	}
	return opaque && alpha == 0xff000000
}

// Green stores the green bytes of the pixels, which hold alpha planes.
func Green(dst []byte, pix []uint32) {
	dst = dst[:len(pix)]
	n := 0
	if useSIMD {
		n = greenSIMD(dst, pix)
	}
	for i, p := range pix[n:] {
		dst[n+i] = byte(p >> 8)
	}
}

// StoreHashed stores each pixel at its product with mul, shifted right by shift.
func StoreHashed(table *[1 << 11]uint32, pix []uint32, mul uint32, shift uint) {
	if len(pix) == 0 {
		return
	}
	table[pix[0]*mul>>(shift&31)%uint32(len(table))] = pix[0]
	if useSIMD {
		pix = pix[storeHashedSIMD(table, pix, mul, shift):]
	}
	for i := 1; i < len(pix); i++ {
		if p := pix[i]; p != pix[i-1] {
			table[p*mul>>(shift&31)%uint32(len(table))] = p
		}
	}
}

// AddScaledTiles is AddScaled for the tiles of a row, which have 1<<bits pixels and
// each their own multipliers: from green to red in the lowest byte, from green to
// blue, and from red to blue. It returns the number of pixels that are done.
func AddScaledTiles(pix, multipliers []uint32, bits int) int {
	if useSIMD && bits >= 3 {
		return addScaledTilesSIMD(pix, multipliers, bits)
	}
	return 0
}

// LastHashed returns the index of the last pixel that StoreHashed would store at
// slot, or -1. The slot must be possible with the shift.
func LastHashed(pix []uint32, mul uint32, shift uint, slot uint32) int {
	shift &= 31
	n := len(pix)
	if n >= 16 && useSIMD {
		n = lastHashedSIMD(pix, mul, shift, slot)
	}
	// It is one of the last 16, or there are fewer.
	for n > 0 && pix[n-1]*mul>>shift != slot {
		n--
	}
	return n - 1
}
