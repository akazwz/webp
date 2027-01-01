package dsp

import "encoding/binary"

// The loop filter for processors without SIMD. It handles eight positions at once,
// in the bytes of a word, because branches for each of them are hard to predict.

// above sets the high bit of each byte of x that is above limit, which must be
// less than 128. The other bits are arbitrary.
func above(x uint64, limit uint8) uint64 {
	return x | (x&^highBits + uint64(127-limit)*everyByte)
}

// filterWords filters the edge between s[3] and s[4]. Each word has the samples of
// eight positions along the edge. It returns false if nothing changes. Otherwise,
// s[0] and s[7] stay the same, as do s[1] and s[6] for inner edges.
func filterWords(s *[8]uint64, e Edge) bool {
	p3, p2, p1, p0, q0, q1, q2, q3 := s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]
	step, wide := AbsDiffBytes(p0, q0), AbsDiffBytes(p1, q1)
	// 4*step+wide <= 2*limit+1
	limit := (0x7fff - 2*uint64(e.Limit) - 1) * Every16
	skip := (4*(step&LowBytes)+wide&LowBytes+limit)>>8&(0x80*Every16) |
		(4*(step>>8&LowBytes)+wide>>8&LowBytes+limit)&(0x8000*Every16)
	dp, dq := AbsDiffBytes(p1, p0), AbsDiffBytes(q1, q0)
	skip |= above(AbsDiffBytes(p3, p2), e.Interior) | above(AbsDiffBytes(p2, p1), e.Interior) | above(dp, e.Interior) |
		above(AbsDiffBytes(q3, q2), e.Interior) | above(AbsDiffBytes(q2, q1), e.Interior) | above(dq, e.Interior)
	// Without a step, and if p1 and q1 differ by at most 1, all changes round to 0.
	mask := ^skip & (above(step, 0) | above(wide, 1)) & highBits
	if mask == 0 {
		return false
	}
	mask |= mask - mask>>7
	steep := (above(dp, e.Variance) | above(dq, e.Variance)) & highBits
	steep |= steep - steep>>7

	// From here on, in lanes of 16 bits: first the even bytes, then the odd ones.
	var r [6]uint64 // for p2 to q2
	for shift := uint(0); shift < 16; shift += 8 {
		p1, p0, q0, q1 := p1>>shift&LowBytes, p0>>shift&LowBytes, q0>>shift&LowBytes, q1>>shift&LowBytes
		steep := steep >> shift & LowBytes
		// The step from p1 to q1, plus 128. It counts for outer edges and steep ones.
		c := ClampLanes(Bias + 128*Every16 + p1 - q1)
		if !e.Outer {
			c = c&steep | 128*Every16&^steep
		}
		// The change, plus 128.
		a := ClampLanes(Bias + 3*q0 + c - 3*p0)
		// (change+4)>>3 and (change+3)>>3, both at most 15, plus 16.
		a1, a2 := a+4*Every16, a+3*Every16
		over1, over2 := a1>>8&Every16, a2>>8&Every16
		a1 = (a1 | (over1<<8 - over1)) >> 3 & (31 * Every16)
		a2 = (a2 | (over2<<8 - over2)) >> 3 & (31 * Every16)
		np0 := ClampLanes(Bias - 16*Every16 + p0 + a2)
		nq0 := ClampLanes(Bias + 16*Every16 + q0 - a1)
		if e.Outer {
			p2, q2 := p2>>shift&LowBytes, q2>>shift&LowBytes
			// (27*change+63)>>7 plus 27, and likewise for 18 and 9.
			a9 := 9 * a
			w1 := (3*a9 + 63*Every16) >> 7 & LowBytes
			w2 := (2*a9 + 63*Every16) >> 7 & LowBytes
			w3 := (a9 + 63*Every16) >> 7 & LowBytes
			r[0] |= (ClampLanes(Bias-9*Every16+p2+w3)&^steep | p2&steep) << shift
			r[1] |= (ClampLanes(Bias-18*Every16+p1+w2)&^steep | p1&steep) << shift
			r[2] |= (ClampLanes(Bias-27*Every16+p0+w1)&^steep | np0&steep) << shift
			r[3] |= (ClampLanes(Bias+27*Every16+q0-w1)&^steep | nq0&steep) << shift
			r[4] |= (ClampLanes(Bias+18*Every16+q1-w2)&^steep | q1&steep) << shift
			r[5] |= (ClampLanes(Bias+9*Every16+q2-w3)&^steep | q2&steep) << shift
			continue
		}
		a3 := (a1 + Every16) >> 1 & (31 * Every16) // plus 8
		r[1] |= (ClampLanes(Bias-8*Every16+p1+a3)&^steep | p1&steep) << shift
		r[2] |= np0 << shift
		r[3] |= nq0 << shift
		r[4] |= (ClampLanes(Bias+8*Every16+q1-a3)&^steep | q1&steep) << shift
	}
	if e.Outer {
		s[1] ^= (p2 ^ r[0]) & mask
		s[6] ^= (q2 ^ r[5]) & mask
	}
	s[2] ^= (p1 ^ r[1]) & mask
	s[3] ^= (p0 ^ r[2]) & mask
	s[4] ^= (q0 ^ r[3]) & mask
	s[5] ^= (q1 ^ r[4]) & mask
	return true
}

// filterRow8 filters a horizontal edge that is eight samples long. The slice starts
// four rows above the edge.
func filterRow8(p []byte, stride int, e Edge) {
	var s [8]uint64
	for i := range s {
		s[i] = binary.LittleEndian.Uint64(p[i*stride:])
	}
	if !filterWords(&s, e) {
		return
	}
	first, last := 2, 5
	if e.Outer {
		first, last = 1, 6
	}
	for i := first; i <= last; i++ {
		binary.LittleEndian.PutUint64(p[i*stride:], s[i])
	}
}

// filterColumn8 filters a vertical edge that is eight samples long. The slice starts
// four samples to the left of the edge.
func filterColumn8(p []byte, stride int, e Edge) {
	var s [8]uint64
	for i := range s {
		s[i] = binary.LittleEndian.Uint64(p[i*stride:])
	}
	transpose(&s)
	if !filterWords(&s, e) {
		return
	}
	transpose(&s)
	for i, v := range s {
		binary.LittleEndian.PutUint64(p[i*stride:], v)
	}
}

// transpose swaps the rows and columns of 8x8 bytes.
func transpose(s *[8]uint64) {
	const pairs, quads = 0x0000ffff0000ffff, 0x00000000ffffffff
	a0, a1, a2, a3, a4, a5, a6, a7 := s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]
	a0, a4 = a0&quads|a4<<32, a0>>32|a4&^quads
	a1, a5 = a1&quads|a5<<32, a1>>32|a5&^quads
	a2, a6 = a2&quads|a6<<32, a2>>32|a6&^quads
	a3, a7 = a3&quads|a7<<32, a3>>32|a7&^quads
	a0, a2 = a0&pairs|a2&pairs<<16, a0>>16&pairs|a2&^pairs
	a1, a3 = a1&pairs|a3&pairs<<16, a1>>16&pairs|a3&^pairs
	a4, a6 = a4&pairs|a6&pairs<<16, a4>>16&pairs|a6&^pairs
	a5, a7 = a5&pairs|a7&pairs<<16, a5>>16&pairs|a7&^pairs
	s[0], s[1] = a0&LowBytes|a1&LowBytes<<8, a0>>8&LowBytes|a1&^LowBytes
	s[2], s[3] = a2&LowBytes|a3&LowBytes<<8, a2>>8&LowBytes|a3&^LowBytes
	s[4], s[5] = a4&LowBytes|a5&LowBytes<<8, a4>>8&LowBytes|a5&^LowBytes
	s[6], s[7] = a6&LowBytes|a7&LowBytes<<8, a6>>8&LowBytes|a7&^LowBytes
}
