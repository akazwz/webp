package vp8l

import (
	"math"
	"math/bits"
)

// On some processors, Go fuses a product and a sum into one operation, which
// rounds differently. The conversions of products to float32 below prevent that,
// so that the output does not depend on the processor.

// xlogx returns v*log2(v).
func xlogx(v uint32) float32 {
	if v < uint32(len(xlogxTable)) {
		return xlogxTable[v]
	}
	return xlogxSlow(v)
}

//go:noinline
func xlogxSlow(v uint32) float32 {
	// Interpolate the logarithm of the upper twelve bits.
	shift := bits.Len32(v) - 12
	m := v >> shift
	rest := float32(v&(1<<shift-1)) / float32(v)
	return float32(float32(v) * (float32(shift) + xlogxTable[m&4095]/float32(m) + float32(rest*float32(math.Log2E*(1+rest/2)))))
}

var xlogxTable = func() (t [4096]float32) {
	for i := 2; i < len(t); i++ {
		t[i] = float32(float64(i) * math.Log2(float64(i)))
	}
	return
}()

// entropy returns the bits needed to code the counted symbols, without the
// code itself.
func entropy(counts []uint32) float32 {
	var total uint32
	var sum float32
	for _, v := range counts {
		if v != 0 {
			total += v
			sum += xlogx(v)
		}
	}
	return xlogx(total) - sum
}

// A runningCounts accumulates the counts of tiles. It keeps the terms of its
// entropy, so that the effect of adding a tile is quick to tell.
type runningCounts struct {
	counts [256]uint32
	terms  [256]float32
	total  uint32
	sum    float32
}

func (r *runningCounts) add(c *[256]uint32) {
	for i, v := range c {
		if v != 0 {
			r.counts[i] += v
			r.total += v
			x := xlogx(r.counts[i])
			r.sum += x - r.terms[i]
			r.terms[i] = x
		}
	}
}

// addMask is like add but visits only the bins set in mask, in ascending order.
func (r *runningCounts) addMask(c *[256]uint32, mask *[4]uint64) {
	for w := range 4 {
		m := mask[w]
		base := w * 64
		for m != 0 {
			i := base + bits.TrailingZeros64(m)
			m &= m - 1
			v := c[i]
			r.counts[i] += v
			r.total += v
			x := xlogx(r.counts[i])
			r.sum += x - r.terms[i]
			r.terms[i] = x
		}
	}
}

// combinedEntropyMask returns the exact same float32 sum as combinedEntropy
// while visiting only the non-zero bins marked in mask, in ascending order.
func (r *runningCounts) combinedEntropyMask(c *[256]uint32, mask *[4]uint64) float32 {
	var total uint32
	sum := r.sum
	for w := range 4 {
		m := mask[w]
		base := w * 64
		for m != 0 {
			i := base + bits.TrailingZeros64(m)
			m &= m - 1
			v := c[i]
			total += v
			sum += xlogx(v) + xlogx(v+r.counts[i]) - r.terms[i]
		}
	}
	return xlogx(total) + xlogx(total+r.total) - sum
}

// combinedEntropy returns the entropy of c plus that of r with c added.
func (r *runningCounts) combinedEntropy(c *[256]uint32) float32 {
	var total uint32
	sum := r.sum
	for i := 0; i < len(c); i += 4 {
		// Most counts of a tile are zero.
		g := (*[4]uint32)(c[i:])
		if g[0]|g[1]|g[2]|g[3] == 0 {
			continue
		}
		counts, terms := (*[4]uint32)(r.counts[i:]), (*[4]float32)(r.terms[i:])
		for k, v := range g {
			if v != 0 {
				total += v
				sum += xlogx(v) + xlogx(v+counts[k]) - terms[k]
			}
		}
	}
	return xlogx(total) + xlogx(total+r.total) - sum
}

// A summary tells what is needed to estimate the bits of coding the symbols of
// a histogram's part, including the prefix code.
type summary struct {
	total, peak uint32
	entropy     float32 // the sum of xlogx of all counts
	used        int32   // symbols with a count
	changes     int32   // between symbols with and without a count, in order
}

func (s *summary) cost() float32 {
	switch s.used {
	case 0, 1:
		return 12
	case 2:
		return 20 + float32(s.total)
	}
	bits := xlogx(s.total) - s.entropy
	if 2*s.peak > s.total {
		// The most frequent symbol takes one bit, not less. The other ones
		// take one bit on top of a code of their own.
		bits = float32(s.total) + xlogx(s.total-s.peak) - (s.entropy - xlogx(s.peak))
	}
	return bits + 40 + float32(3.2*float32(s.used)) + float32(2.5*float32(s.changes))
}

type symbolCount struct {
	symbol int32 // within its part
	count  uint32
}

// add returns the summary after adding symbols, given in ascending order, to
// counts, which s summarizes. It leaves counts unchanged.
func (s summary) add(counts []uint32, symbols []symbolCount, otherTotal uint32) summary {
	// Variables stay in registers, but the fields of a struct of this size do not.
	total, peak, used, changes := s.total, s.peak, s.used, s.changes
	gain := float32(0)
	before := int32(-1) // the last symbol that is new
	n := len(counts)
	if total+otherTotal < uint32(len(xlogxTable)) {
		tbl := &xlogxTable
		for _, c := range symbols {
			i := int(c.symbol)
			old := counts[i]
			sum := old + c.count
			total += c.count
			peak = max(peak, sum)
			if old != 0 {
				gain += tbl[sum&4095] - tbl[old&4095]
				continue
			}
			gain += tbl[sum&4095]
			used++
			if i > 0 && (counts[i-1] != 0 || before == c.symbol-1) {
				changes--
			} else {
				changes++
			}
			if i+1 < n {
				if counts[i+1] != 0 {
					changes--
				} else {
					changes++
				}
			}
			before = c.symbol
		}
		return summary{total, peak, s.entropy + gain, used, changes}
	}
	for _, c := range symbols {
		i := int(c.symbol)
		old := counts[i]
		sum := old + c.count
		total += c.count
		peak = max(peak, sum)
		if old != 0 {
			if sum < uint32(len(xlogxTable)) {
				gain += xlogxTable[sum] - xlogxTable[old]
			} else {
				gain += xlogx(sum) - xlogx(old)
			}
			continue
		}
		gain += xlogx(sum)
		used++
		// Each neighbor without a count makes for another change. Between
		// other neighbors and this symbol, there no longer is one.
		if i > 0 && (counts[i-1] != 0 || before == c.symbol-1) {
			changes--
		} else {
			changes++
		}
		if i+1 < n {
			if counts[i+1] != 0 {
				changes--
			} else {
				changes++
			}
		}
		before = c.symbol
	}
	return summary{total, peak, s.entropy + gain, used, changes}
}

// A histogram counts the symbols of the five prefix codes. The green code
// comes last because the color cache extends it.
type histogram struct {
	counts []uint32

	// What updateCost sets.
	cost      float32
	parts     [5]float32
	summaries [5]summary
	symbols   []symbolCount // those with a count, by part
	ends      [6]int32      // where the symbols of each part end, after a zero
}

const (
	histRed   = 0
	histBlue  = 256
	histAlpha = 512
	histDist  = 768
	histGreen = histDist + numDistanceCodes
	histCache = histGreen + numLiterals + numLengthCodes
)

func histogramSize(cacheBits int) int {
	if cacheBits == 0 {
		return histCache
	}
	return histCache + 1<<cacheBits
}

func newHistogram(cacheBits int) *histogram {
	return &histogram{counts: make([]uint32, histogramSize(cacheBits))}
}

var histogramParts = [5][2]int{
	{histRed, histBlue}, {histBlue, histAlpha}, {histAlpha, histDist}, {histDist, histGreen}, {histGreen, 0},
}

func (h *histogram) part(i int) []uint32 {
	r := histogramParts[i]
	if r[1] == 0 {
		return h.counts[r[0]:]
	}
	return h.counts[r[0]:r[1]]
}

func (h *histogram) updateCost() {
	h.cost = 0
	h.symbols = h.symbols[:0]
	for i := range h.parts {
		p := h.part(i)
		start := len(h.symbols)
		for k := 0; k < len(p); k += 4 {
			// Most counts are zero.
			if k+4 <= len(p) {
				if q := (*[4]uint32)(p[k:]); q[0]|q[1]|q[2]|q[3] == 0 {
					continue
				}
			}
			for j, v := range p[k:min(k+4, len(p))] {
				if v != 0 {
					h.symbols = append(h.symbols, symbolCount{int32(k + j), v})
				}
			}
		}
		h.ends[i+1] = int32(len(h.symbols))
		// Variables stay in registers, but the fields of a struct of this size do not.
		total, peak, entropy, used, changes := uint32(0), uint32(0), float32(0), int32(0), int32(0)
		last := int32(-2)
		for _, c := range h.symbols[start:] {
			total += c.count
			peak = max(peak, c.count)
			entropy += xlogx(c.count)
			used++
			if c.symbol != last+1 {
				changes += 2
			}
			last = c.symbol
		}
		if int(last) == len(p)-1 {
			changes-- // nothing follows
		}
		s := summary{total, peak, entropy, used, changes}
		h.summaries[i] = s
		h.parts[i] = s.cost()
		h.cost += h.parts[i]
	}
}

// empty reports whether nothing was counted before the last updateCost.
func (h *histogram) empty() bool { return len(h.symbols) == 0 }

// mergedCost returns the cost of h and o together, or something larger than
// limit once that is certain. The costs of both must be up to date.
func (h *histogram) mergedCost(o *histogram, limit float32) float32 {
	var lower [5]float32
	cost := float32(0)
	for i := range h.parts {
		// Merging never makes a part cheaper than its costlier half.
		l := float32(max(h.parts[i], o.parts[i]) * 0.99)
		lower[i] = l
		cost += l
	}
	// Evaluate the largest and most discriminative parts (Green, Red, Blue)
	// first so pairs exceeding limit bail out before touching remaining parts.
	for _, i := range [5]int{4, 0, 1, 3, 2} {
		if cost > limit {
			return cost
		}
		// Add the part with fewer symbols to the other one.
		a, b := h, o
		if a.summaries[i].used < b.summaries[i].used {
			a, b = b, a
		}
		var partCost float32
		if b.summaries[i].used == 0 {
			partCost = a.parts[i]
		} else if a.summaries[i].used == 1 && b.summaries[i].used == 1 && a.symbols[a.ends[i]].symbol == b.symbols[b.ends[i]].symbol {
			partCost = 12
		} else {
			s := a.summaries[i].add(a.part(i), b.symbols[b.ends[i]:b.ends[i+1]], b.summaries[i].total)
			partCost = s.cost()
		}
		cost += partCost - lower[i]
	}
	return cost
}

func (h *histogram) merge(o *histogram) {
	for i, v := range o.counts {
		h.counts[i] += v
	}
}

// add counts a token.
func (h *histogram) add(t token) {
	c := h.counts
	switch {
	case t.n == 0:
		_ = c[histCache-1]
		c[histRed+t.v>>16&255]++
		c[histBlue+t.v&255]++
		c[histAlpha+t.v>>24]++
		c[histGreen+t.v>>8&255]++
	case t.n < 0:
		c[histCache+t.v]++
	default:
		c[histGreen+numLiterals+int(prefixSym[(t.n-1)&(maxMatch-1)])]++
		c[histDist+prefixSymbol(int(t.v))]++
	}
}
