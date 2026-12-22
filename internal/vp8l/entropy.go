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

// codeCost estimates the bits of coding symbols with counts a+b, including
// the prefix code. b may be nil.
func codeCost(a, b []uint32) float32 {
	var total, peak uint32
	var sum float32
	used, changes := 0, 0
	previous := false
	add := func(v uint32) {
		if v == 0 {
			if previous {
				changes++
			}
			previous = false
			return
		}
		if !previous {
			changes++
		}
		previous = true
		used++
		total += v
		peak = max(peak, v)
		sum += xlogx(v)
	}
	if b == nil {
		for _, v := range a {
			add(v)
		}
	} else {
		b = b[:len(a)]
		i := 0
		for ; i+4 <= len(a); i += 4 {
			v, w := (*[4]uint32)(a[i:]), (*[4]uint32)(b[i:])
			if !previous && v[0]|v[1]|v[2]|v[3]|w[0]|w[1]|w[2]|w[3] == 0 {
				continue // most counts are zero
			}
			add(v[0] + w[0])
			add(v[1] + w[1])
			add(v[2] + w[2])
			add(v[3] + w[3])
		}
		for ; i < len(a); i++ {
			add(a[i] + b[i])
		}
	}
	switch used {
	case 0, 1:
		return 12
	case 2:
		return 20 + float32(total)
	}
	bits := xlogx(total) - sum
	if 2*peak > total {
		// The most frequent symbol takes one bit, not less. The other ones
		// take one bit on top of a code of their own.
		bits = float32(total) + xlogx(total-peak) - (sum - xlogx(peak))
	}
	return bits + 40 + float32(3.2*float32(used)) + float32(2.5*float32(changes))
}

// A histogram counts the symbols of the five prefix codes. The green code
// comes last because the color cache extends it.
type histogram struct {
	counts []uint32
	cost   float32
	parts  [5]float32
	extent [5]extent
}

// An extent tells where the counts of a part are not zero.
type extent struct {
	end    int // after the last one
	single bool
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
	for i := range h.parts {
		p := h.part(i)
		h.parts[i] = codeCost(p, nil)
		h.cost += h.parts[i]
		end := len(p)
		for end > 0 && p[end-1] == 0 {
			end--
		}
		first := 0
		for first < end && p[first] == 0 {
			first++
		}
		h.extent[i] = extent{end, first == end-1}
	}
}

// empty reports whether nothing was counted before the last updateCost.
func (h *histogram) empty() bool {
	for _, e := range h.extent {
		if e.end > 0 {
			return false
		}
	}
	return true
}

// mergedCost returns the cost of h and o together, or something larger than
// limit once that is certain. The costs of both must be up to date.
func (h *histogram) mergedCost(o *histogram, limit float32) float32 {
	cost := float32(0)
	for i := range h.parts {
		// Merging never makes a part cheaper than its costlier half.
		cost += float32(max(h.parts[i], o.parts[i]) * 0.99)
	}
	for i := range h.parts {
		if cost > limit {
			return cost
		}
		least := max(h.parts[i], o.parts[i])
		c := least
		// Often there is only one symbol, the same in both.
		if e, f := h.extent[i], o.extent[i]; !e.single || e != f {
			p, q := h.part(i), o.part(i)
			// Beyond the last count is at most one more run of zeros.
			end := min(max(e.end, f.end)+1, len(p))
			c = codeCost(p[:end], q[:end])
		}
		cost += c - float32(least*0.99)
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
		c[histRed+t.v>>16&255]++
		c[histBlue+t.v&255]++
		c[histAlpha+t.v>>24]++
		c[histGreen+t.v>>8&255]++
	case t.n < 0:
		c[histCache+t.v]++
	default:
		s, _, _ := prefixCode(int(t.n))
		c[histGreen+numLiterals+s]++
		s, _, _ = prefixCode(int(t.v))
		c[histDist+s]++
	}
}
