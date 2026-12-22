package vp8

import (
	"math/bits"

	"github.com/akazwz/webp/internal/par"
)

// assemble writes the frame. It fails if the first partition is too large.
func (e *encoder) assemble() ([]byte, bool) {
	w := newBoolWriter(len(e.mbs) + 1024)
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

	probs := slotProbs(&e.probs)
	parts := make([][]byte, partitions)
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
	for _, p := range parts {
		size += len(p)
	}
	out := make([]byte, 0, size)
	out = append(out, byte(tag), byte(tag>>8), byte(tag>>16), 0x9d, 0x01, 0x2a,
		byte(e.pic.Width), byte(e.pic.Width>>8), byte(e.pic.Height), byte(e.pic.Height>>8))
	out = append(out, first...)
	for _, p := range parts[:partitions-1] {
		out = append(out, byte(len(p)), byte(len(p)>>8), byte(len(p)>>16))
	}
	for _, p := range parts {
		out = append(out, p...)
	}
	return out, true
}

// coefficientPartitions returns the number of partitions for the coefficients,
// a power of two. Several of them can be written at the same time.
func (e *encoder) coefficientPartitions() int {
	if len(e.mbs) < 1000 {
		return 1
	}
	return 4
}

// writeCoefficients returns partition i of n, which has every n-th row.
func (e *encoder) writeCoefficients(i, n int, probs *[numTokenIDs]uint8) []byte {
	tokens := 0
	for y := i; y < e.mbH; y += n {
		tokens += len(e.rows[y])
	}
	w := newBoolWriter(tokens/8 + 64)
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

func (e *encoder) writeModes(w *boolWriter, treeProbs *[3]uint8, skipProb uint8) {
	clear(e.topModes)
	for y := range e.mbH {
		var left [4]uint8
		for x := range e.mbW {
			mb := &e.mbs[y*e.mbW+x]
			if treeProbs != nil {
				s := mb.segment
				w.put(s >= 2, treeProbs[0])
				w.put(s&1 != 0, treeProbs[1+s>>1])
			}
			if e.numSkip > 0 {
				w.put(mb.skip, skipProb)
			}
			w.put(!mb.is4x4, 145)
			top := e.topModes[4*x:][:4]
			if mb.is4x4 {
				for i, mode := range mb.modes {
					writeMode4(w, mode, &subModeProbs[top[i&3]][left[i>>2]])
					top[i&3], left[i>>2] = mode, mode
				}
			} else {
				mode := mb.modes[0]
				w.put(mode == modeTM || mode == modeH, 156)
				if mode == modeTM || mode == modeH {
					w.put(mode == modeTM, 128)
				} else {
					w.put(mode == modeV, 163)
				}
				for i := range top {
					top[i], left[i] = mode, mode
				}
			}
			w.put(mb.modeUV != modeDC, 142)
			if mb.modeUV != modeDC {
				w.put(mb.modeUV != modeV, 114)
				if mb.modeUV != modeV {
					w.put(mb.modeUV != modeH, 183)
				}
			}
		}
	}
}

func writeMode4(w *boolWriter, mode uint8, p *[9]uint8) {
	w.put(mode != modeDC, p[0])
	if mode == modeDC {
		return
	}
	w.put(mode != modeTM, p[1])
	if mode == modeTM {
		return
	}
	w.put(mode != modeV, p[2])
	if mode == modeV {
		return
	}
	w.put(mode >= modeLD, p[3])
	if mode < modeLD {
		w.put(mode != modeH, p[4])
		if mode != modeH {
			w.put(mode != modeRD, p[5])
		}
		return
	}
	w.put(mode != modeLD, p[6])
	if mode != modeLD {
		w.put(mode != modeVL, p[7])
		if mode != modeVL {
			w.put(mode != modeHD, p[8])
		}
	}
}
