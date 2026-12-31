package dsp

// A Luma4 describes a luma macroblock with a mode for each 4x4 block.
type Luma4 struct {
	Modes  *[16]uint8
	Coeffs *[4][4]Block // from -2200 to 2200; cleared afterwards
	// NonZero and AC have a bit for each block in a row that has coefficients,
	// and that has others than the first one.
	NonZero, AC [4]uint8

	// The unfiltered samples around the macroblock.
	Top      [16]byte
	TopRight [4]byte
	Left     [16]byte
	Corner   byte

	// The last row and column of the result.
	Bottom, Right [16]byte
}

// HasLuma4 reports whether ReconstructLuma4 can be used.
func HasLuma4() bool { return useSIMD }

// ReconstructLuma4 predicts the blocks and adds their inverse transforms.
func ReconstructLuma4(dst []byte, stride int, m *Luma4) { reconstructLuma4SIMD(dst, stride, m) }
