package dsp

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
		index := &smootherIndex[mode]
		for y := range 4 {
			row, i := dst[y*Stride:][:4], index[4*y:][:4]
			row[0], row[1], row[2], row[3] = s[i[0]&31], s[i[1]&31], s[i[2]&31], s[i[3]&31]
		}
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
