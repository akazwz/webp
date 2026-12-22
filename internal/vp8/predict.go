package vp8

import (
	"encoding/binary"

	"webp/internal/dsp"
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
	for y := range size {
		fillRow(dst[y*stride:], v, size)
	}
}

func clip8(v int) byte { return byte(min(max(v, 0), 255)) }

// A smoother holds everything the directional 4x4 modes are made of: averages
// of two and of three neighboring border samples, in that order, then the ones
// that repeat the last sample at either end, and the bottom left sample.
type smoother [32]uint8

func (s *smoother) init(b *[13]byte) {
	for i := range 11 {
		x, y, z := uint(b[i]), uint(b[i+1]), uint(b[i+2])
		s[i] = uint8((x + y + 1) >> 1)
		s[12+i] = uint8((x + 2*y + z + 2) >> 2)
	}
	s[11] = uint8((uint(b[11]) + uint(b[12]) + 1) >> 1)
	s[23] = uint8((uint(b[1]) + 3*uint(b[0]) + 2) >> 2)
	s[24] = uint8((uint(b[11]) + 3*uint(b[12]) + 2) >> 2)
	s[25] = b[0]
}

// smootherIndex lists the elements of a smoother that make up each mode.
var smootherIndex = [numModesI4][16]uint8{
	modeV:  {16, 17, 18, 19, 16, 17, 18, 19, 16, 17, 18, 19, 16, 17, 18, 19},
	modeH:  {14, 14, 14, 14, 13, 13, 13, 13, 12, 12, 12, 12, 23, 23, 23, 23},
	modeRD: {15, 16, 17, 18, 14, 15, 16, 17, 13, 14, 15, 16, 12, 13, 14, 15},
	modeVR: {4, 5, 6, 7, 15, 16, 17, 18, 14, 4, 5, 6, 13, 15, 16, 17},
	modeLD: {17, 18, 19, 20, 18, 19, 20, 21, 19, 20, 21, 22, 20, 21, 22, 24},
	modeVL: {5, 6, 7, 8, 17, 18, 19, 20, 6, 7, 8, 21, 18, 19, 20, 22},
	modeHD: {3, 15, 16, 17, 2, 14, 3, 15, 1, 13, 2, 14, 0, 12, 1, 13},
	modeHU: {2, 13, 1, 12, 1, 12, 0, 23, 0, 23, 25, 25, 25, 25, 25, 25},
}

// predict4 writes one prediction of a 4x4 block. The border holds, in order,
// the left samples from bottom to top, the corner, and eight samples above.
func predict4(dst []byte, b *[13]byte, s *smoother, mode int) {
	switch mode {
	case modeDC:
		sum := 4
		for i := range 4 {
			sum += int(b[i]) + int(b[5+i])
		}
		v := byte(sum >> 3)
		for y := range 4 {
			row := dst[y*stride:][:4]
			row[0], row[1], row[2], row[3] = v, v, v, v
		}
	case modeTM:
		for y := range 4 {
			row := dst[y*stride:][:4]
			d := int(b[3-y]) - int(b[4])
			row[0], row[1] = clip8(int(b[5])+d), clip8(int(b[6])+d)
			row[2], row[3] = clip8(int(b[7])+d), clip8(int(b[8])+d)
		}
	default:
		index := &smootherIndex[mode]
		for y := range 4 {
			row, i := dst[y*stride:][:4], index[4*y:][:4]
			row[0], row[1], row[2], row[3] = s[i[0]&31], s[i[1]&31], s[i[2]&31], s[i[3]&31]
		}
	}
}

// predictAll4 writes the ten predictions, eight in the first row of blocks and
// two below.
func predictAll4(dst []byte, b *[13]byte) {
	var s smoother
	s.init(b)
	for mode := range numModesI4 {
		predict4(dst[mode>>3*4*stride+mode&7*4:], b, &s, mode)
	}
}

// An i4Border holds the samples around the 4x4 block being coded, and the ones
// the following blocks need: the left column from bottom to top, the corner,
// the row above, and four samples further right.
type i4Border [16 + 1 + 16 + 4]byte

// init takes the borders of a macroblock, nil outside the picture. The samples
// above the next macroblock default to the last one above this one.
func (b *i4Border) init(top, left []byte, corner byte) {
	for i := range 16 {
		b[i] = 129
		if left != nil {
			b[i] = left[15-i]
		}
	}
	b[16] = corner
	for i := 17; i < len(b); i++ {
		b[i] = 127
	}
	if top != nil {
		copy(b[17:33], top)
		for i := 33; i < len(b); i++ {
			b[i] = top[15]
		}
	}
}

// block returns the border of block i, which must be next.
func (b *i4Border) block(i int) *[13]byte {
	return (*[13]byte)(b[12+4*(i&3)-4*(i>>2):])
}

// update replaces the samples around block i by those inside.
func (b *i4Border) update(i int, rec []byte) {
	t := b[13+4*(i&3)-4*(i>>2):]
	copy(t[:4], rec[3*stride:])
	if i&3 != 3 {
		t[4], t[5], t[6] = rec[2*stride+3], rec[stride+3], rec[3]
	} else {
		// The rows below use the same samples to the upper right.
		copy(t[4:8], t[8:12])
	}
}

// predictMode writes a single prediction of a square block.
func predictMode(dst, top, left []byte, corner byte, size, mode int) {
	switch {
	case mode == modeTM && top != nil && left != nil:
		for y, l := range left[:size] {
			row := dst[y*stride:][:size]
			d := int(l) - int(corner)
			for x, t := range top[:size] {
				row[x] = clip8(int(t) + d)
			}
		}
	case mode == modeV, mode == modeTM && top != nil:
		if top == nil {
			fill(dst, 127, size)
			return
		}
		for y := range size {
			copy(dst[y*stride:][:size], top)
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
