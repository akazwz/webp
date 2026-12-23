package vp8

import (
	"encoding/binary"
	"math/bits"
)

// A boolReader decodes what a boolWriter wrote. Beyond the data it reads
// zeros. Value is right-aligned so the current 8-bit window is value >> n,
// avoiding shifting value on every bit.
type boolReader struct {
	data  []byte
	pos   int
	value uint64 // right-aligned valid bits; current window is value >> n
	n     int    // valid bits in value below the leading eight; may be negative
	rng   uint32 // width of the interval minus one, 127 to 254
	last  int    // bits that the latest symbol took
}

func newBoolReader(data []byte) boolReader {
	return boolReader{data: data, rng: 254, n: -8}
}

func (r *boolReader) fill() {
	if r.pos+8 <= len(r.data) {
		r.value = r.value<<56 | binary.BigEndian.Uint64(r.data[r.pos:])>>8
		r.pos += 7
		r.n += 56
		return
	}
	for ; r.n <= 48; r.n += 8 {
		r.value <<= 8
		if r.pos < len(r.data) {
			r.value |= uint64(r.data[r.pos])
		}
		r.pos++
	}
}

func (r *boolReader) get(prob uint8) bool {
	if r.n < 0 {
		r.fill()
	}
	av := uint(r.n) & 63
	split := (r.rng * uint32(prob)) >> 8
	bit := uint32(r.value>>av) > split
	var s uint32
	if bit {
		r.value -= uint64(split+1) << av
		s = r.rng - split
	} else {
		s = split + 1
	}
	shift := bits.LeadingZeros32(s) - 24
	r.rng = s<<(uint(shift)&7) - 1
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
