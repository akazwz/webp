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

func (w *boolWriter) reset(capacity int) {
	if cap(w.buf) < capacity {
		w.buf = make([]byte, 0, capacity)
	} else {
		w.buf = w.buf[:0]
	}
	w.low = 0
	w.size = 255
	w.count = 0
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
	shift := uint(bits.LeadingZeros32(w.size)-24) & 7
	w.size <<= shift
	w.low <<= shift
	w.count += shift
	if w.count >= 48 {
		w.flush()
	}
}

//go:noinline
func flushTokensSlow(buf []byte, v uint64) []byte {
	if v>>48 != 0 {
		i := len(buf) - 1
		for ; buf[i] == 0xff; i-- {
			buf[i] = 0
		}
		buf[i]++
	}
	return append(buf, byte(v>>40), byte(v>>32), byte(v>>24), byte(v>>16), byte(v>>8), byte(v))
}

// putTokens codes a sequence of tokens (see tokens.go).
func (w *boolWriter) putTokens(tokens []uint16, probs *[numTokenIDs]uint8) {
	if len(tokens) == 0 {
		return
	}
	_ = probs[0]
	low, rng, count := w.low, w.size-1, w.count
	buf := w.buf
	n := len(buf)
	if cap(buf)-n < len(tokens)/4+16 {
		grown := make([]byte, n, max(cap(buf)*2, n+len(tokens)/4+64))
		copy(grown, buf)
		buf = grown
	}
	dst := buf[:cap(buf)]
	limit := len(dst) - 8
	for _, t := range tokens {
		split := (rng * uint32(probs[(t>>1)&(numTokenIDs-1)])) >> 8
		s0 := split + 1
		s1 := rng - split
		ns := s0
		add := uint64(0)
		if t&1 != 0 {
			ns = s1
			add = uint64(s0)
		}
		low += add
		shift := uint(bits.LeadingZeros32(ns)) & 7
		rng = ns<<shift - 1
		low <<= shift
		count += shift
		if count >= 48 {
			s := (count - 40) & 63
			v := low >> s
			low &= 1<<s - 1
			count -= 48
			if v>>48 == 0 && n <= limit {
				binary.BigEndian.PutUint64(dst[n:], v<<16)
				n += 6
			} else {
				buf = flushTokensSlow(dst[:n], v)
				n = len(buf)
				dst = buf[:cap(buf)]
				limit = len(dst) - 8
			}
		}
	}
	w.buf, w.low, w.size, w.count = dst[:n], low, rng+1, count
}

func (w *boolWriter) flush() {
	shift := (w.count - 40) & 63
	v := w.low >> shift
	w.low &= 1<<shift - 1
	w.count -= 48
	if v>>48 != 0 {
		w.carry()
	}
	w.buf = append(w.buf, byte(v>>40), byte(v>>32), byte(v>>24), byte(v>>16), byte(v>>8), byte(v))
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
