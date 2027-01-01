package dsp

import "encoding/binary"

// The modes of 4x4 blocks, in the order of the VP8 format.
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
	numModes
)

// A smoother holds everything the directional 4x4 modes are made of: averages
// of two and of three neighboring border samples, in that order, then the ones
// that repeat the last sample at either end, and the bottom left sample.
type smoother [32]uint8

func (s *smoother) init(b *[16]byte) {
	// Eight at a time, some of them twice.
	for _, i := range [2]int{0, 4} {
		x, y := binary.LittleEndian.Uint64(b[i:]), binary.LittleEndian.Uint64(b[i+1:])
		binary.LittleEndian.PutUint64(s[i:], averageUp(x, y))
	}
	for _, i := range [2]int{0, 3} {
		x, y, z := binary.LittleEndian.Uint64(b[i:]), binary.LittleEndian.Uint64(b[i+1:]), binary.LittleEndian.Uint64(b[i+2:])
		binary.LittleEndian.PutUint64(s[12+i:], averageUp(y, x&z+(x^z)>>1&^highBits))
	}
	s[23] = uint8((uint(b[1]) + 3*uint(b[0]) + 2) >> 2)
	s[24] = uint8((uint(b[11]) + 3*uint(b[12]) + 2) >> 2)
	s[25] = b[0]
}

// averageUp returns the averages of bytes, rounded up.
func averageUp(a, b uint64) uint64 { return (a | b) - (a^b)>>1&^highBits }

// smootherIndex lists the elements of a smoother that make up each mode.
var smootherIndex = [numModes][16]uint8{
	modeV:  {16, 17, 18, 19, 16, 17, 18, 19, 16, 17, 18, 19, 16, 17, 18, 19},
	modeH:  {14, 14, 14, 14, 13, 13, 13, 13, 12, 12, 12, 12, 23, 23, 23, 23},
	modeRD: {15, 16, 17, 18, 14, 15, 16, 17, 13, 14, 15, 16, 12, 13, 14, 15},
	modeVR: {4, 5, 6, 7, 15, 16, 17, 18, 14, 4, 5, 6, 13, 15, 16, 17},
	modeLD: {17, 18, 19, 20, 18, 19, 20, 21, 19, 20, 21, 22, 20, 21, 22, 24},
	modeVL: {5, 6, 7, 8, 17, 18, 19, 20, 6, 7, 8, 21, 18, 19, 20, 22},
	modeHD: {3, 15, 16, 17, 2, 14, 3, 15, 1, 13, 2, 14, 0, 12, 1, 13},
	modeHU: {2, 13, 1, 12, 1, 12, 0, 23, 0, 23, 25, 25, 25, 25, 25, 25},
}

// predict4Scalar writes one prediction of a 4x4 block. The border holds, in order,
// the left samples from bottom to top, the corner, and eight samples above.
func predict4Scalar(dst []byte, b *[16]byte, s *smoother, mode int) {
	switch mode {
	case modeDC:
		sum := 4
		for i := range 4 {
			sum += int(b[i]) + int(b[5+i])
		}
		v := byte(sum >> 3)
		for y := range 4 {
			row := dst[y*Stride:][:4]
			row[0], row[1], row[2], row[3] = v, v, v, v
		}
	case modeTM:
		for y := range 4 {
			row := dst[y*Stride:][:4]
			d := int32(b[3-y]) - int32(b[4])
			row[0], row[1] = clip8(int32(b[5])+d), clip8(int32(b[6])+d)
			row[2], row[3] = clip8(int32(b[7])+d), clip8(int32(b[8])+d)
		}
	default:
		// The rows of smootherIndex, which are mostly contiguous.
		at := func(i int) uint32 { return binary.LittleEndian.Uint32(s[i:]) }
		var r0, r1, r2, r3 uint32
		switch mode {
		case modeV:
			r0 = at(16)
			r1, r2, r3 = r0, r0, r0
		case modeH:
			const all = 0x01010101
			r0, r1, r2, r3 = uint32(s[14])*all, uint32(s[13])*all, uint32(s[12])*all, uint32(s[23])*all
		case modeRD:
			r0, r1, r2, r3 = at(15), at(14), at(13), at(12)
		case modeVR:
			r0, r1 = at(4), at(15)
			r2, r3 = r0<<8|uint32(s[14]), r1<<8|uint32(s[13])
		case modeLD:
			r0, r1, r2, r3 = at(17), at(18), at(19), at(20)&0xffffff|uint32(s[24])<<24
		case modeVL:
			r0, r1 = at(5), at(17)
			r2, r3 = r0>>8|uint32(s[21])<<24, r1>>8|uint32(s[22])<<24
		case modeHD:
			// Each row is the one below, moved by two.
			r0 = at(15)<<8 | uint32(s[3])
			r1 = r0<<16 | uint32(s[2]) | uint32(s[14])<<8
			r2 = r1<<16 | uint32(s[1]) | uint32(s[13])<<8
			r3 = r2<<16 | uint32(s[0]) | uint32(s[12])<<8
		case modeHU:
			r0 = uint32(s[2]) | uint32(s[13])<<8 | uint32(s[1])<<16 | uint32(s[12])<<24
			r1 = r0>>16 | uint32(s[0])<<16 | uint32(s[23])<<24
			r3 = uint32(s[25]) * 0x01010101
			r2 = r1>>16 | r3<<16
		}
		_ = dst[3*Stride+3]
		binary.LittleEndian.PutUint32(dst, r0)
		binary.LittleEndian.PutUint32(dst[Stride:], r1)
		binary.LittleEndian.PutUint32(dst[2*Stride:], r2)
		binary.LittleEndian.PutUint32(dst[3*Stride:], r3)
	}
}

func predictTMScalar(dst, top, left []byte, corner byte) {
	for y, l := range left {
		row := dst[y*Stride:][:len(top)]
		d := int32(l) - int32(corner)
		for x, t := range top {
			row[x] = clip8(int32(t) + d)
		}
	}
}

// predictAll4Scalar writes the ten predictions, eight in the first row of blocks and
// two below.
func predictAll4Scalar(dst []byte, b *[16]byte) {
	var s smoother
	s.init(b)
	for mode := range numModes {
		predict4Scalar(dst[mode>>3*4*Stride+mode&7*4:], b, &s, mode)
	}
}

func predictBasic4Scalar(dst []byte, b *[16]byte) {
	var s smoother
	s.init(b)
	for mode := range 4 {
		predict4Scalar(dst[mode*4:], b, &s, mode)
	}
}

func predictDiag4Scalar(dst []byte, b *[16]byte) {
	var s smoother
	s.init(b)
	for mode := 4; mode < numModes; mode++ {
		predict4Scalar(dst[mode>>3*4*Stride+mode&7*4:], b, &s, mode)
	}
}
