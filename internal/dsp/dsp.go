// Package dsp implements the pixel and coefficient kernels of the VP8 encoder.
//
// Every kernel has a scalar version, which defines the result, and a SIMD
// version written with simd/archsimd for Go 1.28 and newer. Both produce
// identical output, so the encoded file does not depend on the Go version or
// the CPU.
//
// Kernels work on groups of four horizontally adjacent 4x4 blocks stored in
// work buffers with a stride of Stride bytes.
package dsp

// Stride is the distance in bytes between two rows of a work buffer.
const Stride = 32

// groupLen is the length of the buffer region a group of four blocks covers.
const groupLen = 3*Stride + 16

const (
	quantFix = 17   // fixed-point precision of Matrix.IQ
	maxLevel = 2047 // largest quantized level VP8 can code
)

// Block holds the 16 coefficients of a 4x4 block.
type Block = [16]int16

// Matrix holds the quantizer parameters of one coefficient type, in natural
// (raster) order.
type Matrix struct {
	Q       [16]uint16 // quantizer steps
	IQ      [16]uint16 // (1<<quantFix) / Q
	Sharpen [16]uint16 // added to the magnitude before quantization
	Bias    [16]uint32 // rounding bias, quantFix fractional bits

	// The largest magnitudes that become zero, four to a word. Smaller values are
	// fine, but take longer.
	Zero [4]uint64
}

// SetZero sets Zero, given the other fields. Only the scalar code needs that.
func (m *Matrix) SetZero() {
	if useSIMD {
		return
	}
	m.Zero = [4]uint64{}
	least := uint32(0) // the smallest magnitude that does not become zero
	for i := range 16 {
		if i == 0 || m.IQ[i] != m.IQ[i-1] || m.Bias[i] != m.Bias[i-1] {
			iq := uint32(m.IQ[i])
			least = (1<<quantFix - m.Bias[i] + iq - 1) / iq
		}
		m.Zero[i>>2] |= uint64(min(max(int32(least)-int32(m.Sharpen[i])-1, 0), 0x7fff)) << (16 * (i & 3))
	}
}

// zigzag maps a coding position to its natural-order coefficient index.
var zigzag = [16]uint8{0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15}

// spectralWeights weighs the Hadamard coefficients in Texture4. It is symmetric.
var spectralWeights = [16]int16{
	38, 32, 20, 9,
	32, 28, 17, 7,
	20, 17, 10, 4,
	9, 7, 4, 2,
}
