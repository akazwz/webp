package vp8

import (
	"encoding/binary"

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

// fill sets a square block to v.
func fill(dst []byte, v byte, size int) {
	w := uint64(v) * 0x0101010101010101
	if size == 16 {
		for y := range 16 {
			row := dst[y*stride:][:16]
			binary.LittleEndian.PutUint64(row, w)
			binary.LittleEndian.PutUint64(row[8:], w)
		}
		return
	}
	for y := range 8 {
		binary.LittleEndian.PutUint64(dst[y*stride:], w)
	}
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
		if size == 16 {
			row := [16]byte(top)
			for y := range size {
				*(*[16]byte)(dst[y*stride:]) = row
			}
			return
		}
		row := [8]byte(top)
		for y := range size {
			*(*[8]byte)(dst[y*stride:]) = row
		}
	case mode == modeH, mode == modeTM:
		if left == nil {
			fill(dst, 129, size)
			return
		}
		for y, l := range left[:size] {
			fillRow(dst[y*stride:], l, size)
		}
	default:
		sum, n := 0, 0
		for _, p := range top {
			sum += int(p)
		}
		for _, p := range left {
			sum += int(p)
		}
		if n = len(top) + len(left); n == 0 {
			fill(dst, 128, size)
			return
		}
		fill(dst, byte((sum+n/2)/n), size)
	}
}
