package vp8

import "github.com/akazwz/webp/internal/dsp"

var zigzag = [16]uint8{0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15}

// Weights of the squared errors of the coefficients in the trellis.
var trellisWeights = [16]int64{30, 27, 19, 11, 27, 24, 17, 10, 19, 17, 12, 8, 11, 10, 8, 6}

// trellis quantizes a block like dsp.Quantize, but searches the levels with
// the best balance of rate and distortion. For each coefficient it considers
// the levels just below and above the exact quotient. The result is the
// mask of non-zero levels.
func (e *mbEncoder) trellis(in, out *block, ctx, typ int, m *dsp.Matrix, lambda int64) uint16 {
	first := 0
	if typ == typeI16AC {
		first = 1
	}
	byPos := &e.byPos[typ]

	// Small trailing coefficients are not worth coding.
	// v*v > (Q*Q)/4 is exact for integer Q>=0 as |v| > Q/2, i.e. uint32(v+half) > 2*half.
	half := int32(m.Q[1]) >> 1
	lim := uint32(half << 1)
	last := first - 1
	switch {
	case uint32(int32(in[15])+half) > lim:
		last = 15
	case uint32(int32(in[14])+half) > lim:
		last = 14
	case uint32(int32(in[11])+half) > lim:
		last = 13
	case uint32(int32(in[7])+half) > lim:
		last = 12
	case uint32(int32(in[10])+half) > lim:
		last = 11
	case uint32(int32(in[13])+half) > lim:
		last = 10
	case uint32(int32(in[12])+half) > lim:
		last = 9
	case uint32(int32(in[9])+half) > lim:
		last = 8
	case uint32(int32(in[6])+half) > lim:
		last = 7
	case uint32(int32(in[3])+half) > lim:
		last = 6
	case uint32(int32(in[2])+half) > lim:
		last = 5
	case uint32(int32(in[5])+half) > lim:
		last = 4
	case uint32(int32(in[8])+half) > lim:
		last = 3
	case uint32(int32(in[4])+half) > lim:
		last = 2
	case uint32(int32(in[1])+half) > lim:
		last = 1
	case first == 0 && uint32(int32(in[0])+half) > lim:
		last = 0
	}
	last = min(last+1, 15)
	// Trailing coefficients whose maximum feasible level (high) is 0 can never
	// be the last non-zero coefficient, so trimming them is mathematically exact.
	for last >= first {
		j := zigzag[last&15] & 15
		v := int(in[j])
		if (max(v, -v)+int(m.Sharpen[j]))*int(m.IQ[j])+0x80<<9 >= 1<<17 {
			break
		}
		last--
	}
	if last < first {
		dc := in[0]
		*in, *out = block{}, block{}
		if first == 1 {
			in[0] = dc
		}
		return 0
	}

	type node struct {
		prev  uint8
		level int16
	}
	var nodes [16][2]node
	table := &byPos[first&15][ctx]
	best := int64(table.eob) * lambda
	bestN, bestM, bestPrev := -1, 0, uint8(0)
	start := int64(0)
	if ctx == 0 {
		start = int64(table.notEob) * lambda
	}
	cur0Score, cur1Score := start, int64(maxScore)
	cur0Table, cur1Table := table, table

	for n := first; n <= last; n++ {
		j := zigzag[n&15] & 15
		q, iq := int(m.Q[j]), int(m.IQ[j])
		v := int(in[j])
		mag := max(v, -v) + int(m.Sharpen[j])
		prod := mag * iq
		low := min(prod>>17, 2047)
		high := min((prod+0x80<<9)>>17, 2047)
		p0Score, p1Score := cur0Score, cur1Score
		p0Table, p1Table := cur0Table, cur1Table

		// Fast path 1 (~70% of coefficients): only level 0 is feasible.
		if high == 0 {
			score := p0Score + int64(p0Table.level[0])*lambda
			from := uint8(0)
			if p1Score < maxScore {
				if s := p1Score + int64(p1Table.level[0])*lambda; s < score {
					score, from = s, 1
				}
				cur1Score = maxScore
			}
			cur0Score = score
			if n < 15 {
				cur0Table = &byPos[n+1][0]
			}
			nodes[n&15][0] = node{from, 0}
			continue
		}

		hasP1 := p1Score < maxScore

		// Fast path 2 (~20% of coefficients): low == 0, high == 1.
		if low == 0 && high == 1 {
			// k = 0 (level = 0)
			from0 := uint8(0)
			score0 := p0Score + int64(p0Table.level[0])*lambda
			if hasP1 {
				if s := p1Score + int64(p1Table.level[0])*lambda; s < score0 {
					score0, from0 = s, 1
				}
			}
			cur0Score = score0
			if n < 15 {
				cur0Table = &byPos[n+1][0]
			}
			nodes[n&15][0] = node{from0, 0}

			// k = 1 (level = 1)
			from1 := uint8(0)
			score1 := p0Score + int64(p0Table.level[1])*lambda
			if hasP1 {
				if s := p1Score + int64(p1Table.level[1])*lambda; s < score1 {
					score1, from1 = s, 1
				}
			}
			score1 += 256 * trellisWeights[j] * int64(q) * int64(q-2*mag)
			cur1Score = score1
			if n < 15 {
				cur1Table = &byPos[n+1][1]
			}
			nodes[n&15][1] = node{from1, 1}
			if score1 < best {
				if n < 15 {
					score1 += int64(cur1Table.eob) * lambda
				}
				if score1 < best {
					best = score1
					bestN, bestM, bestPrev = n, 1, from1
				}
			}
			continue
		}

		mag2 := int64(mag) * int64(mag)
		w := 256 * trellisWeights[j]

		// k = 0 (level = low, always <= high)
		{
			level := low
			from := uint8(0)
			var c0 int
			if level <= maxDirectLevel {
				c0 = int(p0Table.level[level])
			} else {
				c0 = p0Table.largeCost(level)
			}
			score := p0Score + int64(c0)*lambda
			if hasP1 {
				var c1 int
				if level <= maxDirectLevel {
					c1 = int(p1Table.level[level])
				} else {
					c1 = p1Table.largeCost(level)
				}
				if s := p1Score + int64(c1)*lambda; s < score {
					score, from = s, 1
				}
			}
			if level != 0 {
				err := int64(mag - level*q)
				score += w * (err*err - mag2)
			}
			cur0Score = score
			if n < 15 {
				cur0Table = &byPos[n+1][min(level, 2)]
			}
			nodes[n&15][0] = node{from, int16(level)}
			if level != 0 && score < best {
				if n < 15 {
					score += int64(cur0Table.eob) * lambda
				}
				if score < best {
					best = score
					bestN, bestM, bestPrev = n, 0, from
				}
			}
		}

		// k = 1 (level = low + 1)
		if level := low + 1; level <= high {
			from := uint8(0)
			var c0 int
			if level <= maxDirectLevel {
				c0 = int(p0Table.level[level])
			} else {
				c0 = p0Table.largeCost(level)
			}
			score := p0Score + int64(c0)*lambda
			if hasP1 {
				var c1 int
				if level <= maxDirectLevel {
					c1 = int(p1Table.level[level])
				} else {
					c1 = p1Table.largeCost(level)
				}
				if s := p1Score + int64(c1)*lambda; s < score {
					score, from = s, 1
				}
			}
			err := int64(mag - level*q)
			score += w * (err*err - mag2)
			cur1Score = score
			if n < 15 {
				cur1Table = &byPos[n+1][min(level, 2)]
			}
			nodes[n&15][1] = node{from, int16(level)}
			if score < best {
				if n < 15 {
					score += int64(cur1Table.eob) * lambda
				}
				if score < best {
					best = score
					bestN, bestM, bestPrev = n, 1, from
				}
			}
		} else {
			cur1Score = maxScore
		}
	}

	if bestN < 0 {
		dc := in[0]
		*in, *out = block{}, block{}
		if first == 1 {
			in[0] = dc
		}
		return 0
	}
	src := *in
	dc := in[0]
	*in, *out = block{}, block{}
	if first == 1 {
		in[0] = dc
	}
	nodes[bestN][bestM].prev = bestPrev
	mask := uint16(0)
	for n, k := bestN, uint8(bestM); n >= first; n-- {
		nd := nodes[n][k&1]
		j := zigzag[n]
		level := nd.level
		if level != 0 {
			mask |= 1 << n
		}
		if src[j] < 0 {
			level = -level
		}
		out[n] = level
		in[j] = level * int16(m.Q[j])
		k = nd.prev
	}
	return mask
}
