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
	probs, costs := &e.probs[typ], &e.costs[typ]

	// Small trailing coefficients are not worth coding.
	last := first - 1
	threshold := int(m.Q[1]) * int(m.Q[1]) / 4
	for n := 15; n >= first; n-- {
		if v := int(in[zigzag[n]&15]); v*v > threshold {
			last = n
			break
		}
	}
	last = min(last+1, 15)

	type state struct {
		score int64
		table *levelCosts
	}
	type node struct {
		prev  uint8
		level int16
	}
	var nodes [16][2]node
	p0 := probs[bands[first]][ctx][0]
	best := int64(bitCost(false, p0)) * lambda
	bestN, bestM, bestPrev := -1, 0, uint8(0)
	start := int64(0)
	if ctx == 0 {
		start = int64(bitCost(true, p0)) * lambda
	}
	table := &costs[bands[first]&7][ctx]
	cur := [2]state{{start, table}, {start, table}}

	for n := first; n <= last; n++ {
		j := zigzag[n&15] & 15
		q, iq := int(m.Q[j]), int(m.IQ[j])
		v := int(in[j])
		mag := max(v, -v) + int(m.Sharpen[j])
		low := min(mag*iq>>17, 2047)
		high := min((mag*iq+0x80<<9)>>17, 2047)
		prev := cur
		for k := range cur {
			level := low + k
			next := min(level, 2)
			if n < 15 {
				cur[k].table = &costs[bands[n+1]&7][next]
			}
			if level > high {
				cur[k].score = maxScore
				continue
			}
			from := uint8(0)
			score := prev[0].score + int64(prev[0].table.cost(level))*lambda
			if s := prev[1].score + int64(prev[1].table.cost(level))*lambda; s < score {
				score, from = s, 1
			}
			err := int64(mag - level*q)
			score += 256 * trellisWeights[j] * (err*err - int64(mag)*int64(mag))
			cur[k].score = score
			nodes[n&15][k] = node{from, int16(level)}
			if level != 0 && score < best {
				if n < 15 {
					score += int64(bitCost(false, probs[bands[n+1]][next][0])) * lambda
				}
				if score < best {
					best = score
					bestN, bestM, bestPrev = n, k, from
				}
			}
		}
	}

	src := *in
	dc := in[0]
	*in, *out = block{}, block{}
	if first == 1 {
		in[0] = dc
	}
	if bestN < 0 {
		return 0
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
