package vp8

import (
	"encoding/binary"
	"math/bits"
	"runtime"
)

// A boolReader decodes what a boolWriter wrote. Beyond the data it reads
// zeros. Value is right-aligned so the current 8-bit window is value >> n,
// avoiding shifting value on every bit.
type boolReader struct {
	data  []byte
	pos   int
	value uint64 // right-aligned valid bits; current window is value >> n
	n     int    // valid bits in value below the leading eight; may be negative
	rng   uint64 // width of the interval minus one, 127 to 254, as fromWidth returns it
	last  int    // bits that the latest symbol took
}

func newBoolReader(data []byte) boolReader {
	return boolReader{data: data, rng: fromWidth(254), n: -8}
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
	mid := split(r.rng, prob)
	bit := uint32(r.value>>av) > uint32(mid)
	var s uint64
	if bit {
		r.value -= (mid + 1) << av
		s = width(r.rng) - mid
	} else {
		s = mid + 1
	}
	shift := renormShift(s)
	r.rng = renorm(s, shift)
	r.n -= shift
	r.last = shift
	return bit
}

// The following functions are the arithmetic of get, for those that keep the
// state in registers. What limits their speed is how long it takes from one
// width to the next. On arm64 it takes the fewest cycles to have the width in the
// upper bits. On amd64, counting zeros and shifting takes longer than looking up
// the result.
const widthOnTop = runtime.GOARCH == "arm64"

func fromWidth(w uint64) uint64 {
	if widthOnTop {
		return w << 56
	}
	return w
}

func width(rng uint64) uint64 {
	if widthOnTop {
		return rng >> 56
	}
	return rng
}

// split returns where to split the interval: the largest value for a zero.
func split(rng uint64, prob uint8) uint64 {
	if widthOnTop {
		hi, _ := bits.Mul64(rng, uint64(prob))
		return hi
	}
	return rng * uint64(prob) >> 8
}

// renormShift returns how many bits it takes to restore the width s, which is
// from 1 to 255, to at least 128.
func renormShift(s uint64) int {
	if widthOnTop {
		return bits.LeadingZeros64(s) - 56
	}
	return int(renormTable[uint8(s)].shift)
}

// renorm returns the width after that, minus one.
func renorm(s uint64, shift int) uint64 {
	if widthOnTop {
		return s<<(uint(shift+56)&63) - 1<<56
	}
	return uint64(renormTable[uint8(s)].width)
}

var renormTable = func() (t [256]struct{ shift, width uint8 }) {
	for s := 1; s < 256; s++ {
		shift := bits.LeadingZeros8(uint8(s))
		t[s].shift, t[s].width = uint8(shift), uint8(s<<shift-1)
	}
	return
}()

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
