package dsp

// Arithmetic on the bytes of a word, for processors without SIMD.

const (
	everyByte = 0x0101010101010101
	highBits  = 0x80 * everyByte

	// Every16 is 1 in each lane of 16 bits, and LowBytes the lower byte of each.
	Every16  = 0x0001000100010001
	LowBytes = 0xff * Every16
	// Bias keeps signed values in lanes from borrowing from each other.
	Bias = 0x8000 * Every16
)

// AbsDiffBytes returns |a-b| for each byte.
func AbsDiffBytes(a, b uint64) uint64 {
	d := (a | highBits) - b&^highBits
	same := ^(a ^ b)
	less := ^(a&^b | same&d) & highBits
	mask := less - less>>7 | less
	return (d ^ same&highBits ^ mask) + less>>7
}

// ClampLanes limits the values of lanes, which have the Bias added, to a byte.
func ClampLanes(x uint64) uint64 {
	positive := x >> 15 & Every16
	x &= positive<<15 - positive
	over := (x + 0x7f00*Every16) >> 15 & Every16
	return (x | (over<<8 - over)) & LowBytes
}
