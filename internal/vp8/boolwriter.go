package vp8

import (
	"encoding/binary"
	"math/bits"
)

// A boolWriter is the arithmetic coder of RFC 6386, section 7. It gathers
// output in a 64-bit word and writes six bytes at a time.
type boolWriter struct {
	buf   []byte
	low   uint64 // bottom of the coding interval; the top bit may be a carry
	size  uint32 // width of the interval, 128 to 255 between calls
	count uint   // bits of low beyond the leading eight
}

func newBoolWriter(capacity int) *boolWriter {
	return &boolWriter{buf: make([]byte, 0, capacity), size: 255}
}

// put codes bit, which is zero with probability prob/256.
func (w *boolWriter) put(bit bool, prob uint8) {
	split := 1 + (w.size-1)*uint32(prob)>>8
	if bit {
		w.low += uint64(split)
		w.size -= split
	} else {
		w.size = split
	}
	shift := uint(bits.LeadingZeros8(uint8(w.size)))
	w.size <<= shift
	w.low <<= shift
	w.count += shift
	if w.count >= 48 {
		w.flush()
	}
}

// putTokens codes a sequence of tokens (see tokens.go).
func (w *boolWriter) putTokens(tokens []uint16, probs *[numTokenIDs]uint8) {
	low, size, count := w.low, w.size, w.count
	for _, t := range tokens {
		split := 1 + (size-1)*uint32(probs[(t>>1)&(numTokenIDs-1)])>>8
		// one is all ones if the bit is set.
		one := -uint32(t & 1)
		low += uint64(split & one)
		size = split + (size-2*split)&one
		shift := uint(bits.LeadingZeros8(uint8(size)))
		size <<= shift
		low <<= shift
		count += shift
		if count >= 48 {
			w.low, w.count = low, count
			w.flush()
			low, count = w.low, w.count
		}
	}
	w.low, w.size, w.count = low, size, count
}

func (w *boolWriter) flush() {
	shift := w.count - 40
	v := w.low >> shift
	w.low &= 1<<shift - 1
	w.count -= 48
	if v>>48 != 0 {
		w.carry()
	}
	var b [8]byte
	binary.BigEndian.PutUint64(b[:], v<<16)
	w.buf = append(w.buf, b[:6]...)
}

func (w *boolWriter) carry() {
	i := len(w.buf) - 1
	for ; w.buf[i] == 0xff; i-- {
		w.buf[i] = 0
	}
	w.buf[i]++
}

func (w *boolWriter) putUint(v uint32, n int) {
	for n--; n >= 0; n-- {
		w.put(v>>n&1 != 0, 128)
	}
}

// putFlagged codes a zero flag, or the flag followed by magnitude and sign.
func (w *boolWriter) putFlagged(v, n int) {
	w.put(v != 0, 128)
	if v == 0 {
		return
	}
	w.putUint(uint32(max(v, -v)), n)
	w.put(v < 0, 128)
}

// finish writes the remaining bits and returns the coded bytes.
func (w *boolWriter) finish() []byte {
	n := w.count + 8
	v := w.low
	if v>>n != 0 {
		w.carry()
		v &= 1<<n - 1
	}
	for v <<= 56 - w.count; ; v <<= 8 {
		w.buf = append(w.buf, byte(v>>56))
		if n <= 8 {
			return w.buf
		}
		n -= 8
	}
}
