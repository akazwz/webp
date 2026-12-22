package vp8l

import "encoding/binary"

// A bitWriter packs bits starting from the least significant one.
type bitWriter struct {
	buf  []byte
	bits uint64
	n    uint
}

func (w *bitWriter) put(v uint32, n int) {
	w.bits |= uint64(v) << w.n
	w.n += uint(n)
	if w.n >= 32 {
		w.buf = binary.LittleEndian.AppendUint32(w.buf, uint32(w.bits))
		w.bits >>= 32
		w.n -= 32
	}
}

func (w *bitWriter) putBool(v bool) {
	if v {
		w.put(1, 1)
	} else {
		w.put(0, 1)
	}
}

func (w *bitWriter) size() int { return 8*len(w.buf) + int(w.n) }

func (w *bitWriter) finish() []byte {
	for ; w.n > 0; w.n -= min(w.n, 8) {
		w.buf = append(w.buf, byte(w.bits))
		w.bits >>= 8
	}
	return w.buf
}

// A bitReader reads what a bitWriter wrote. Beyond the data it reads zeros.
type bitReader struct {
	data []byte
	pos  int // of the next byte to load; exceeds len(data) at the end
	bits uint64
	n    uint
}

// fill makes at least 56 bits available.
func (r *bitReader) fill() {
	if r.pos+8 <= len(r.data) {
		r.bits |= binary.LittleEndian.Uint64(r.data[r.pos:]) << r.n
		r.pos += int(63-r.n) >> 3
		r.n |= 56
		return
	}
	for ; r.n < 56; r.n += 8 {
		if r.pos < len(r.data) {
			r.bits |= uint64(r.data[r.pos]) << r.n
		}
		r.pos++
	}
}

// take returns the next n bits, which must be available.
func (r *bitReader) take(n int) uint32 {
	v := uint32(r.bits & (1<<uint(n) - 1))
	r.bits >>= uint(n)
	r.n -= uint(n)
	return v
}

// read returns the next n bits, at most 32.
func (r *bitReader) read(n int) int {
	if r.n < uint(n) {
		r.fill()
	}
	return int(r.take(n))
}

// overrun reports whether more bits were read than there are.
func (r *bitReader) overrun() bool { return r.pos-int(r.n>>3) > len(r.data) }
