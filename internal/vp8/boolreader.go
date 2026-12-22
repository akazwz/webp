package vp8

import (
	"encoding/binary"
	"math/bits"
)

// normTable has, for each width of the interval, the shift that makes it at least
// 128 in the upper byte, and the resulting width in the lower one.
var normTable = func() (t [256]uint16) {
	for size := 1; size < 256; size++ {
		shift := bits.LeadingZeros8(uint8(size))
		t[size] = uint16(shift<<8 | size<<shift)
	}
	return
}()

// normalize returns the width of the interval after a shift, and the shift.
func normalize(size uint32) (uint32, int) {
	e := normTable[uint8(size)]
	return uint32(e & 255), int(e >> 8 & 7)
}

// A boolReader decodes what a boolWriter wrote. Beyond the data it reads
// zeros.
type boolReader struct {
	data  []byte
	pos   int
	value uint64 // the bits that follow, starting at bit 63
	n     int    // valid bits in value beyond the leading eight; may be negative
	size  uint32 // width of the interval, 128 to 255
	last  int    // bits that the latest symbol took
}

func newBoolReader(data []byte) boolReader {
	return boolReader{data: data, size: 255, n: -8}
}

func (r *boolReader) fill() {
	if r.pos+8 <= len(r.data) {
		// Load whole bytes behind the valid ones.
		r.value |= binary.BigEndian.Uint64(r.data[r.pos:]) >> uint(r.n+8)
		k := (56 - r.n) >> 3
		r.pos += k
		r.n += 8 * k
		// Drop the bits of the partial byte.
		r.value &^= 1<<uint(56-r.n) - 1
		return
	}
	for ; r.n <= 48; r.n += 8 {
		if r.pos < len(r.data) {
			r.value |= uint64(r.data[r.pos]) << uint(48-r.n)
		}
		r.pos++
	}
}

func (r *boolReader) get(prob uint8) bool {
	if r.n < 0 {
		r.fill()
	}
	split := 1 + (r.size-1)*uint32(prob)>>8
	top := uint64(split) << 56
	bit := r.value >= top
	if bit {
		r.value -= top
		r.size -= split
	} else {
		r.size = split
	}
	var shift int
	r.size, shift = normalize(r.size)
	r.value <<= uint(shift)
	r.n -= shift
	r.last = shift
	return bit
}

func (r *boolReader) flag() bool { return r.get(128) }

func (r *boolReader) uint(n int) int {
	v := 0
	for ; n > 0; n-- {
		v <<= 1
		if r.get(128) {
			v |= 1
		}
	}
	return v
}

// signed reads a magnitude followed by a sign.
func (r *boolReader) signed(n int) int {
	v := r.uint(n)
	if r.flag() {
		return -v
	}
	return v
}

// flagged reads a value written by putFlagged.
func (r *boolReader) flagged(n int) int {
	if !r.flag() {
		return 0
	}
	return r.signed(n)
}

// valid reports whether a boolWriter can have written the data. RFC 6386,
// section 7.2 requires the value to stay below the size of the interval.
func (r *boolReader) valid() bool { return len(r.data) == 0 || r.data[0] != 255 }

// overrun reports whether bits beyond the data were needed. Decoding a symbol
// looks at eight bits, even if it takes fewer.
func (r *boolReader) overrun() bool { return r.n+r.last < 8*(r.pos-len(r.data)) }
