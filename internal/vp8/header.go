package vp8

import (
	"encoding/binary"
	"math/bits"

	"github.com/akazwz/webp/internal/par"
)

// assemble writes the frame. It fails if the first partition is too large.
func (e *encoder) assemble() ([]byte, bool) {
	w := &e.modeWriter
	w.reset(4*len(e.mbs) + 1024)
	w.putUint(0, 2) // color space, clamping
	treeProbs := e.writeSegments(w)
	w.put(false, 128) // normal loop filter
	w.putUint(uint32(e.filterLevel), 6)
	w.putUint(0, 3) // sharpness
	w.put(false, 128)
	partitions := e.coefficientPartitions()
	w.putUint(uint32(bits.Len(uint(partitions))-1), 2)
	w.putUint(uint32(e.segments[0].quant), 7)
	w.putFlagged(0, 4)
	w.putFlagged(0, 4)
	w.putFlagged(0, 4)
	w.putFlagged(e.dqUVDC, 4)
	w.putFlagged(e.dqUVAC, 4)
	w.put(false, 128) // no saved probabilities
	for typ := range e.probs {
		for b := range e.probs[typ] {
			for c := range e.probs[typ][b] {
				for i, p := range e.probs[typ][b][c] {
					update := p != defaultCoeffProbs[typ][b][c][i]
					w.put(update, coeffUpdateProbs[typ][b][c][i])
					if update {
						w.putUint(uint32(p), 8)
					}
				}
			}
		}
	}
	skipProb := uint8((len(e.mbs) - e.numSkip) * 255 / len(e.mbs))
	w.put(e.numSkip > 0, 128)
	if e.numSkip > 0 {
		w.putUint(uint32(skipProb), 8)
	}

	probs := fillSlotProbs(&e.slotProbsBuf, &e.probs)
	var parts [8][]byte
	var first []byte
	par.Do(par.Workers(len(e.mbs)/minMBsPerWorker), partitions+1, func(i int) {
		if i < partitions {
			parts[i] = e.writeCoefficients(i, partitions, probs)
			return
		}
		e.writeModes(w, treeProbs, skipProb)
		first = w.finish()
	})
	if len(first) > e.maxPartition {
		return nil, false
	}

	h := len(first)
	tag := h<<5 | 1<<4 // key frame, profile 0, shown
	size := 10 + h + 3*(partitions-1)
	for _, p := range parts[:partitions] {
		size += len(p)
	}
	out := make([]byte, 0, size)
	out = append(out, byte(tag), byte(tag>>8), byte(tag>>16), 0x9d, 0x01, 0x2a,
		byte(e.pic.Width), byte(e.pic.Width>>8), byte(e.pic.Height), byte(e.pic.Height>>8))
	out = append(out, first...)
	for _, p := range parts[:partitions-1] {
		out = append(out, byte(len(p)), byte(len(p)>>8), byte(len(p)>>16))
	}
	for _, p := range parts[:partitions] {
		out = append(out, p...)
	}
	return out, true
}

// coefficientPartitions returns the number of partitions for the coefficients,
// a power of two. Several of them can be written at the same time.
func (e *encoder) coefficientPartitions() int {
	switch {
	case len(e.mbs) >= 2000:
		return 8
	case len(e.mbs) >= 500:
		return 4
	default:
		return 1
	}
}

// writeCoefficients returns partition i of n, which has every n-th row.
func (e *encoder) writeCoefficients(i, n int, probs *[numTokenIDs]uint8) []byte {
	tokens := 0
	for y := i; y < e.mbH; y += n {
		tokens += len(e.rows[y])
	}
	w := &e.partWriters[i]
	w.reset(tokens/6 + 64)
	for y := i; y < e.mbH; y += n {
		w.putTokens(e.rows[y], probs)
	}
	return w.finish()
}

// writeSegments returns the probabilities of the segment tree, or nil if the
// macroblocks do not carry segment numbers.
func (e *encoder) writeSegments(w *boolWriter) *[3]uint8 {
	w.put(e.numSegments > 1, 128)
	if e.numSegments == 1 {
		return nil
	}
	var n [4]int
	for i := range e.mbs {
		n[e.mbs[i].segment]++
	}
	prob := func(a, b int) uint8 {
		if a+b == 0 {
			return 255
		}
		return uint8((255*a + (a+b)/2) / (a + b))
	}
	probs := &[3]uint8{prob(n[0]+n[1], n[2]+n[3]), prob(n[0], n[1]), prob(n[2], n[3])}
	w.put(true, 128) // update the map
	w.put(true, 128) // update the parameters
	w.put(true, 128) // with absolute values
	for i := range e.segments {
		w.putFlagged(e.segments[i].quant, 7)
	}
	for i := range e.segments {
		w.putFlagged(e.segments[i].filter, 6)
	}
	for _, p := range probs {
		w.put(p != 255, 128)
		if p != 255 {
			w.putUint(uint32(p), 8)
		}
	}
	return probs
}

type mode4Code struct {
	nodes [7]uint8
	bits  uint8
	n     uint8
}

// mode4Table encodes the decision path in modeTree for each of the 10 4x4 modes.
var mode4Table = [10]mode4Code{
	modeDC: {nodes: [7]uint8{0}, bits: 0b0, n: 1},
	modeTM: {nodes: [7]uint8{0, 1}, bits: 0b01, n: 2},
	modeV:  {nodes: [7]uint8{0, 1, 2}, bits: 0b011, n: 3},
	modeH:  {nodes: [7]uint8{0, 1, 2, 3, 4}, bits: 0b00111, n: 5},
	modeRD: {nodes: [7]uint8{0, 1, 2, 3, 4, 5}, bits: 0b010111, n: 6},
	modeVR: {nodes: [7]uint8{0, 1, 2, 3, 4, 5}, bits: 0b110111, n: 6},
	modeLD: {nodes: [7]uint8{0, 1, 2, 3, 6}, bits: 0b01111, n: 5},
	modeVL: {nodes: [7]uint8{0, 1, 2, 3, 6, 7}, bits: 0b011111, n: 6},
	modeHD: {nodes: [7]uint8{0, 1, 2, 3, 6, 7, 8}, bits: 0b0111111, n: 7},
	modeHU: {nodes: [7]uint8{0, 1, 2, 3, 6, 7, 8}, bits: 0b1111111, n: 7},
}

func (e *encoder) writeModes(w *boolWriter, treeProbs *[3]uint8, skipProb uint8) {
	clear(e.topModes)
	buf := w.buf
	dst := buf[:cap(buf)]
	n := len(buf)
	limit := cap(buf) - 8
	low, size, count := w.low, w.size, w.count

	for y := range e.mbH {
		var left [4]uint8
		for x := range e.mbW {
			mb := &e.mbs[y*e.mbW+x]
			if treeProbs != nil {
				s := mb.segment
				// bit 0: s >= 2
				split := 1 + (size-1)*uint32(treeProbs[0])>>8
				if s >= 2 {
					low += uint64(split)
					size -= split
				} else {
					size = split
				}
				shift := uint(bits.LeadingZeros32(size)-24) & 7
				size <<= shift
				low <<= shift
				count += shift
				if count >= 48 {
					sh := (count - 40) & 63
					v := low >> sh
					low &= 1<<sh - 1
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
				// bit 1: s&1 != 0
				split = 1 + (size-1)*uint32(treeProbs[1+s>>1])>>8
				if s&1 != 0 {
					low += uint64(split)
					size -= split
				} else {
					size = split
				}
				shift = uint(bits.LeadingZeros32(size)-24) & 7
				size <<= shift
				low <<= shift
				count += shift
				if count >= 48 {
					sh := (count - 40) & 63
					v := low >> sh
					low &= 1<<sh - 1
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
			if e.numSkip > 0 {
				split := 1 + (size-1)*uint32(skipProb)>>8
				if mb.skip {
					low += uint64(split)
					size -= split
				} else {
					size = split
				}
				shift := uint(bits.LeadingZeros32(size)-24) & 7
				size <<= shift
				low <<= shift
				count += shift
				if count >= 48 {
					sh := (count - 40) & 63
					v := low >> sh
					low &= 1<<sh - 1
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
			// !mb.is4x4 with prob 145
			split := 1 + (size-1)*145>>8
			if !mb.is4x4 {
				low += uint64(split)
				size -= split
			} else {
				size = split
			}
			shift := uint(bits.LeadingZeros32(size)-24) & 7
			size <<= shift
			low <<= shift
			count += shift
			if count >= 48 {
				sh := (count - 40) & 63
				v := low >> sh
				low &= 1<<sh - 1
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
			top := e.topModes[4*x:][:4]
			if mb.is4x4 {
				for i, mode := range mb.modes {
					p := &subModeProbs[top[i&3]][left[i>>2]]
					c := &mode4Table[mode]
					bitsVal := c.bits
					for step := uint8(0); step < c.n; step++ {
						split := 1 + (size-1)*uint32(p[c.nodes[step]])>>8
						if bitsVal&1 != 0 {
							low += uint64(split)
							size -= split
						} else {
							size = split
						}
						bitsVal >>= 1
						shift := uint(bits.LeadingZeros32(size)-24) & 7
						size <<= shift
						low <<= shift
						count += shift
						if count >= 48 {
							sh := (count - 40) & 63
							v := low >> sh
							low &= 1<<sh - 1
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
					top[i&3], left[i>>2] = mode, mode
				}
			} else {
				mode := mb.modes[0]
				hi := mode == modeTM || mode == modeH
				split := 1 + (size-1)*156>>8
				if hi {
					low += uint64(split)
					size -= split
				} else {
					size = split
				}
				shift := uint(bits.LeadingZeros32(size)-24) & 7
				size <<= shift
				low <<= shift
				count += shift
				if count >= 48 {
					sh := (count - 40) & 63
					v := low >> sh
					low &= 1<<sh - 1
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
				var bit2 bool
				var prob2 uint32
				if hi {
					bit2, prob2 = mode == modeTM, 128
				} else {
					bit2, prob2 = mode == modeV, 163
				}
				split = 1 + (size-1)*prob2>>8
				if bit2 {
					low += uint64(split)
					size -= split
				} else {
					size = split
				}
				shift = uint(bits.LeadingZeros32(size)-24) & 7
				size <<= shift
				low <<= shift
				count += shift
				if count >= 48 {
					sh := (count - 40) & 63
					v := low >> sh
					low &= 1<<sh - 1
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
				top[0], top[1], top[2], top[3] = mode, mode, mode, mode
				left[0], left[1], left[2], left[3] = mode, mode, mode, mode
			}
			// UV mode
			uv := mb.modeUV
			split = 1 + (size-1)*142>>8
			if uv != modeDC {
				low += uint64(split)
				size -= split
			} else {
				size = split
			}
			shift = uint(bits.LeadingZeros32(size)-24) & 7
			size <<= shift
			low <<= shift
			count += shift
			if count >= 48 {
				sh := (count - 40) & 63
				v := low >> sh
				low &= 1<<sh - 1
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
			if uv != modeDC {
				split = 1 + (size-1)*114>>8
				if uv != modeV {
					low += uint64(split)
					size -= split
				} else {
					size = split
				}
				shift = uint(bits.LeadingZeros32(size)-24) & 7
				size <<= shift
				low <<= shift
				count += shift
				if count >= 48 {
					sh := (count - 40) & 63
					v := low >> sh
					low &= 1<<sh - 1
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
				if uv != modeV {
					split = 1 + (size-1)*183>>8
					if uv != modeH {
						low += uint64(split)
						size -= split
					} else {
						size = split
					}
					shift = uint(bits.LeadingZeros32(size)-24) & 7
					size <<= shift
					low <<= shift
					count += shift
					if count >= 48 {
						sh := (count - 40) & 63
						v := low >> sh
						low &= 1<<sh - 1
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
			}
		}
	}
	w.buf, w.low, w.size, w.count = dst[:n], low, size, count
}
