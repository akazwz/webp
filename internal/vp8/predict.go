package vp8

import (
	"encoding/binary"
	"math/bits"

	"github.com/akazwz/webp/internal/dsp"
)

const stride = dsp.Stride

// Prediction modes. The first four apply to all block sizes.
const (
	modeDC = iota
	modeTM
	modeV
	modeH
	modeRD
	modeVR
	modeLD
	modeVL
	modeHD
	modeHU
	numModes   = 4
	numModesI4 = 10
)

// Offsets in a macroblock work buffer: luma on the left, U and V on the right.
const (
	offU    = 16
	offV    = 24
	workLen = 16 * stride
	predLen = (48 + 8) * stride
	predUV  = 32 * stride // chroma predictions
	predI4  = 48 * stride // 4x4 predictions
)

// pred16 and predC locate the prediction of each mode.
var (
	pred16 = [numModes]int{0, 16, 16 * stride, 16*stride + 16}
	predC  = [numModes]int{predUV, predUV + 16, predUV + 8*stride, predUV + 8*stride + 16}
)

// fillRow sets eight or sixteen samples to v.
func fillRow(row []byte, v byte, size int) {
	w := uint64(v) * 0x0101010101010101
	binary.LittleEndian.PutUint64(row, w)
	if size == 16 {
		binary.LittleEndian.PutUint64(row[8:], w)
	}
}

// sum8 returns the sum of the first eight samples.
func sum8(p []byte) int {
	const low = 0x00ff00ff00ff00ff
	v := binary.LittleEndian.Uint64(p)
	return int((v&low + v>>8&low) * 0x0001000100010001 >> 48)
}

// fill sets a square block to v. Offsets are constant, here and in copyRow,
// which leaves a single bounds check.
func fill(dst []byte, v byte, size int) {
	if size == 16 {
		dsp.Fill16(dst, v)
		return
	}
	w := uint64(v) * 0x0101010101010101
	d := (*[7*stride + 8]byte)(dst)
	binary.LittleEndian.PutUint64(d[0*stride:], w)
	binary.LittleEndian.PutUint64(d[1*stride:], w)
	binary.LittleEndian.PutUint64(d[2*stride:], w)
	binary.LittleEndian.PutUint64(d[3*stride:], w)
	binary.LittleEndian.PutUint64(d[4*stride:], w)
	binary.LittleEndian.PutUint64(d[5*stride:], w)
	binary.LittleEndian.PutUint64(d[6*stride:], w)
	binary.LittleEndian.PutUint64(d[7*stride:], w)
}

// copyRow sets all rows of a square block to row.
func copyRow(dst, row []byte, size int) {
	if size == 16 {
		d, r := (*[15*stride + 16]byte)(dst), [16]byte(row)
		*(*[16]byte)(d[0*stride:]) = r
		*(*[16]byte)(d[1*stride:]) = r
		*(*[16]byte)(d[2*stride:]) = r
		*(*[16]byte)(d[3*stride:]) = r
		*(*[16]byte)(d[4*stride:]) = r
		*(*[16]byte)(d[5*stride:]) = r
		*(*[16]byte)(d[6*stride:]) = r
		*(*[16]byte)(d[7*stride:]) = r
		*(*[16]byte)(d[8*stride:]) = r
		*(*[16]byte)(d[9*stride:]) = r
		*(*[16]byte)(d[10*stride:]) = r
		*(*[16]byte)(d[11*stride:]) = r
		*(*[16]byte)(d[12*stride:]) = r
		*(*[16]byte)(d[13*stride:]) = r
		*(*[16]byte)(d[14*stride:]) = r
		*(*[16]byte)(d[15*stride:]) = r
		return
	}
	d, w := (*[7*stride + 8]byte)(dst), binary.LittleEndian.Uint64(row)
	binary.LittleEndian.PutUint64(d[0*stride:], w)
	binary.LittleEndian.PutUint64(d[1*stride:], w)
	binary.LittleEndian.PutUint64(d[2*stride:], w)
	binary.LittleEndian.PutUint64(d[3*stride:], w)
	binary.LittleEndian.PutUint64(d[4*stride:], w)
	binary.LittleEndian.PutUint64(d[5*stride:], w)
	binary.LittleEndian.PutUint64(d[6*stride:], w)
	binary.LittleEndian.PutUint64(d[7*stride:], w)
}

func clip8(v int) byte { return byte(min(max(v, 0), 255)) }

// An i4Border holds the samples around the 4x4 block being coded, and the ones
// the following blocks need: the left column from bottom to top, the corner,
// the row above, and four samples further right.
type i4Border [16 + 1 + 16 + 4 + 3]byte

// init takes the borders of a macroblock, nil outside the picture. The samples
// above the next macroblock default to the last one above this one. The last
// three bytes are padding.
func (b *i4Border) init(top, left []byte, corner byte) {
	if left != nil {
		l := (*[16]byte)(left)
		b[0], b[1], b[2], b[3] = l[15], l[14], l[13], l[12]
		b[4], b[5], b[6], b[7] = l[11], l[10], l[9], l[8]
		b[8], b[9], b[10], b[11] = l[7], l[6], l[5], l[4]
		b[12], b[13], b[14], b[15] = l[3], l[2], l[1], l[0]
	} else {
		const fill129 = uint64(129) * 0x0101010101010101
		binary.LittleEndian.PutUint64(b[0:8], fill129)
		binary.LittleEndian.PutUint64(b[8:16], fill129)
	}
	b[16] = corner
	if top != nil {
		*(*[16]byte)(b[17:33]) = *(*[16]byte)(top)
		v := top[15]
		b[33], b[34], b[35], b[36], b[37], b[38], b[39] = v, v, v, v, v, v, v
	} else {
		const fill127 = uint64(127) * 0x0101010101010101
		binary.LittleEndian.PutUint64(b[17:25], fill127)
		binary.LittleEndian.PutUint64(b[25:33], fill127)
		b[33], b[34], b[35], b[36], b[37], b[38], b[39] = 127, 127, 127, 127, 127, 127, 127
	}
}

// block returns the border of block i, which must be next.
func (b *i4Border) block(i int) *[16]byte {
	return (*[16]byte)(b[12+4*(i&3)-4*(i>>2):])
}

// update replaces the samples around block i by those inside.
func (b *i4Border) update(i int, rec []byte) {
	t := b[13+4*(i&3)-4*(i>>2):]
	*(*[4]byte)(t) = *(*[4]byte)(rec[3*stride:])
	if i&3 != 3 {
		t[4], t[5], t[6] = rec[2*stride+3], rec[stride+3], rec[3]
	} else {
		// The rows below use the same samples to the upper right.
		*(*[4]byte)(t[4:]) = *(*[4]byte)(t[8:])
	}
}

// predictMode writes a single prediction of a square block.
func predictMode(dst, top, left []byte, corner byte, size, mode int) {
	switch {
	case mode == modeTM && top != nil && left != nil:
		dsp.PredictTM(dst, top[:size], left[:size], corner)
	case mode == modeV, mode == modeTM && top != nil:
		if top == nil {
			fill(dst, 127, size)
			return
		}
		copyRow(dst, top, size)
	case mode == modeH, mode == modeTM:
		if left == nil {
			fill(dst, 129, size)
			return
		}
		for y, l := range left[:size] {
			fillRow(dst[y*stride:], l, size)
		}
	default:
		fill(dst, predictDC(top, left), size)
	}
}

// predictDC returns the average of the samples around a block.
func predictDC(top, left []byte) byte {
	n := len(top) + len(left)
	if n == 0 {
		return 128
	}
	sum := 0
	for i := 0; i+8 <= len(top); i += 8 {
		sum += sum8(top[i:])
	}
	for i := 0; i+8 <= len(left); i += 8 {
		sum += sum8(left[i:])
	}
	shift := bits.TrailingZeros(uint(n)) // n is a power of two
	return byte((sum + n/2) >> (shift & 63))
}

// repeatsRow reports whether predictMode sets all rows to the one that
// predictedRow returns. The borders are nil outside the picture.
func repeatsRow(left []byte, mode int) bool {
	return mode == modeDC || mode == modeV || left == nil
}

// predictedRow returns the first eight and the last eight samples of each row.
func predictedRow(top, left []byte, mode int) (lo, hi uint64) {
	v := byte(127)
	switch {
	case mode == modeDC:
		v = predictDC(top, left)
	case mode == modeH:
		v = 129
	case top != nil:
		lo = binary.LittleEndian.Uint64(top)
		return lo, binary.LittleEndian.Uint64(top[len(top)-8:])
	case mode == modeTM:
		v = 129
	}
	lo = uint64(v) * 0x0101010101010101
	return lo, lo
}

// flatPrediction returns the value of all samples around a block, if they have the
// same one and predictMode would repeat it.
func flatPrediction(top, left []byte, corner byte, mode int) (v byte, ok bool) {
	switch {
	case top != nil && left != nil:
		v = top[0]
		ok = left[0] == v && (mode != modeTM || corner == v) && uniform(top) && uniform(left)
	case top != nil:
		v = top[0]
		ok = mode != modeH && uniform(top)
	case left != nil:
		v = left[0]
		ok = mode != modeV && uniform(left)
	}
	return v, ok
}

// uniform reports whether 8 or 16 samples are the same.
func uniform(p []byte) bool {
	w := binary.LittleEndian.Uint64(p)
	return w == w&255*0x0101010101010101 && (len(p) == 8 || w == binary.LittleEndian.Uint64(p[8:]))
}

// predictLuma is predictMode for a macroblock of luma in the picture that has no
// residual. It sets right, which must hold the samples of left if there are any,
// and bottom to the samples at these sides, and returns false for modes that it
// does not handle.
func predictLuma(dst []byte, dstStride int, top, left []byte, mode int, right, bottom *[16]byte) bool {
	const ones = 0x0101010101010101
	var lo, hi uint64
	switch {
	case mode == modeTM && top != nil && left != nil:
		return false
	case top != nil && (mode == modeV || mode == modeTM):
		lo, hi = binary.LittleEndian.Uint64(top), binary.LittleEndian.Uint64(top[8:])
	case left != nil && (mode == modeH || mode == modeTM):
		w := uint64(0)
		for y, v := range (*[16]byte)(left) {
			w = uint64(v) * ones
			o := y * dstStride
			d := dst[o : o+16 : o+16]
			binary.LittleEndian.PutUint64(d, w)
			binary.LittleEndian.PutUint64(d[8:], w)
		}
		binary.LittleEndian.PutUint64(bottom[:], w)
		binary.LittleEndian.PutUint64(bottom[8:], w)
		return true // right is left already
	default:
		v := byte(127)
		if mode == modeDC {
			v = predictDC(top, left)
		} else if mode != modeV {
			v = 129
		}
		lo = uint64(v) * ones
		hi = lo
	}
	for y := range 16 {
		o := y * dstStride
		d := dst[o : o+16 : o+16]
		binary.LittleEndian.PutUint64(d, lo)
		binary.LittleEndian.PutUint64(d[8:], hi)
	}
	binary.LittleEndian.PutUint64(bottom[:], lo)
	binary.LittleEndian.PutUint64(bottom[8:], hi)
	last := hi >> 56 * ones
	binary.LittleEndian.PutUint64(right[:], last)
	binary.LittleEndian.PutUint64(right[8:], last)
	return true
}

// predictChroma is predictLuma for a plane of chroma.
func predictChroma(dst []byte, dstStride int, top, left []byte, mode int, right, bottom *[8]byte) bool {
	const ones = 0x0101010101010101
	var row uint64
	switch {
	case mode == modeTM && top != nil && left != nil:
		return false
	case top != nil && (mode == modeV || mode == modeTM):
		row = binary.LittleEndian.Uint64(top)
	case left != nil && (mode == modeH || mode == modeTM):
		for y, v := range (*[8]byte)(left) {
			row = uint64(v) * ones
			o := y * dstStride
			binary.LittleEndian.PutUint64(dst[o:o+8:o+8], row)
		}
		binary.LittleEndian.PutUint64(bottom[:], row)
		return true // right is left already
	default:
		v := byte(127)
		if mode == modeDC {
			v = predictDC(top, left)
		} else if mode != modeV {
			v = 129
		}
		row = uint64(v) * ones
	}
	for y := range 8 {
		o := y * dstStride
		binary.LittleEndian.PutUint64(dst[o:o+8:o+8], row)
	}
	binary.LittleEndian.PutUint64(bottom[:], row)
	binary.LittleEndian.PutUint64(right[:], row>>56*ones)
	return true
}
