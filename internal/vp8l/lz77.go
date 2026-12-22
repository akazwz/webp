package vp8l

import (
	"math"
	"math/bits"
	"slices"

	"github.com/akazwz/webp/internal/par"
)

// A token is a literal pixel (n is zero), a color cache index (n is negative),
// or a copy of n pixels from distance code v.
type token struct {
	n int32
	v uint32
}

// matches holds the best earlier occurrence of the pixels at each position.
type matches struct {
	dist, length []int32
}

const (
	maxHashBits = 18
	maxDistance = 1<<20 - 120
	niceLength  = 256 // stop searching after a match this long
	longMatch   = 64
)

// chunkSize is the number of pixels that goroutines handle at a time. Some
// results depend on it, but not on the number of goroutines.
const chunkSize = 1 << 16

// forEachChunk calls f for the chunks of n pixels.
func forEachChunk(n int, f func(chunk, from, to int)) {
	chunks := (n + chunkSize - 1) / chunkSize
	par.Do(par.Workers(chunks), chunks, func(i int) { f(i, i*chunkSize, min((i+1)*chunkSize, n)) })
}

func matchLength(a, b []uint32) int {
	b = b[:len(a)]
	for i, v := range a {
		if b[i] != v {
			return i
		}
	}
	return len(a)
}

// findMatches follows up to depth candidates per position.
func findMatches(pix []uint32, width, depth int) *matches {
	n := len(pix)
	m := &matches{make([]int32, n), make([]int32, n)}
	if n < 3 {
		return m
	}
	// Chain the positions whose next two pixels have the same hash.
	chain := make([]int32, n)
	hashBits := min(bits.Len(uint(n))+1, maxHashBits)
	heads := make([]int32, 1<<hashBits) // plus one
	for i := 0; i+1 < n; i++ {
		h := (pix[i]*0xc6a4a793 + pix[i+1]*0x5bd1e996) >> (32 - hashBits)
		chain[i] = heads[h] - 1
		heads[h] = int32(i) + 1
	}

	forEachChunk(n, func(_, from, to int) {
		m.search(pix, chain, width, depth, max(from, 1), min(to, n-1))
	})
	return m
}

// search finds the matches of pix[from:to].
func (m *matches) search(pix []uint32, chain []int32, width, depth, from, to int) {
	n := len(pix)
	for i := to - 1; i >= from; {
		longest := min(n-i, maxMatch)
		cur := pix[i : i+longest]
		best, bestDist := 0, 0
		try := func(j int) {
			if pix[j+best] == cur[best] {
				if l := matchLength(cur, pix[j:j+longest]); l > best {
					best, bestDist = l, i-j
				}
			}
		}
		// The nearest pixels have the shortest codes.
		if i >= width {
			try(i - width)
		}
		if best < longest {
			try(i - 1)
		}
		oldest := max(i-maxDistance, 0)
		for j, k := int(chain[i]), depth; j >= oldest && k > 0 && best < min(longest, niceLength); k-- {
			try(j)
			j = int(chain[j])
		}
		// The match usually continues to the left.
		for {
			m.length[i], m.dist[i] = int32(best), int32(bestDist)
			i--
			if best == 0 || i < bestDist || i < from || pix[i] != pix[i-bestDist] {
				break
			}
			best = min(best+1, maxMatch)
		}
	}
}

// greedyTokens takes long matches where they are found, looking ahead a bit.
func greedyTokens(pix []uint32, width int, m *matches) []token {
	tokens := make([]token, 0, len(pix)/4+16)
	for i := 0; i < len(pix); {
		n := int(m.length[i])
		if n >= 4 {
			// Shorten the match if a much longer one starts inside it.
			reach := i + n
			best := n
			for k := 1; k < min(n, 64); k++ {
				if e := i + k + int(m.length[i+k]); e > reach+k {
					reach, best = e, k
				}
			}
			n = best
		}
		if n < 4 {
			tokens = append(tokens, token{0, pix[i]})
			i++
			continue
		}
		tokens = append(tokens, token{int32(n), uint32(distanceToCode(int(m.dist[i]), width))})
		i += n
	}
	return tokens
}

// rowTokens copies only from the pixel to the left and the one above, whose
// distance codes stay cheap.
func rowTokens(pix []uint32, width int) []token {
	tokens := make([]token, 0, len(pix)/4+16)
	for i := 0; i < len(pix); {
		longest := min(len(pix)-i, maxMatch)
		left, above := 0, 0
		if i > 0 && pix[i] == pix[i-1] {
			left = matchLength(pix[i:i+longest], pix[i-1:])
		}
		if i >= width && pix[i] == pix[i-width] {
			above = matchLength(pix[i:i+longest], pix[i-width:])
		}
		n, dist := left, 1
		if above >= left {
			n, dist = above, width
		}
		if n < 4 {
			tokens = append(tokens, token{0, pix[i]})
			i++
			continue
		}
		tokens = append(tokens, token{int32(n), uint32(distanceToCode(dist, width))})
		i += n
	}
	return tokens
}

func countTokens(tokens []token, cacheBits int) *histogram {
	h := newHistogram(cacheBits)
	for _, t := range tokens {
		h.add(t)
	}
	return h
}

// extraBitsCost returns the bits that follow the length and distance symbols.
func extraBitsCost(h *histogram) float32 {
	n := 0
	for s := 4; s < numLengthCodes; s++ {
		n += (s - 2) >> 1 * int(h.counts[histGreen+numLiterals+s])
	}
	for s := 4; s < numDistanceCodes; s++ {
		n += (s - 2) >> 1 * int(h.counts[histDist+s])
	}
	return float32(n)
}

// cacheHits returns which pixels are in the color cache when they are coded.
// That does not depend on how the pixels before them are coded.
func cacheHits(pix []uint32, bits int) []bool {
	hits := make([]bool, len(pix))
	cache := make([]uint32, 1<<bits)
	for i, p := range pix {
		slot := &cache[cacheIndex(p, bits)&uint32(len(cache)-1)]
		hits[i] = *slot == p
		*slot = p
	}
	return hits
}

// useCache replaces literals by color cache indices.
func useCache(tokens []token, pix []uint32, hits []bool, bits int) []token {
	out := make([]token, len(tokens))
	i := 0
	for k, t := range tokens {
		out[k] = t
		if t.n == 0 {
			if hits[i] {
				out[k] = token{-1, cacheIndex(pix[i], bits)}
			}
			i++
		} else {
			i += int(t.n)
		}
	}
	return out
}

// chooseCache returns the size of the color cache that suits the tokens best,
// with the tokens and the cache hits for it.
func chooseCache(tokens []token, pix []uint32, limit int) (int, []token, []bool) {
	if limit == 0 {
		return 0, tokens, nil
	}
	// Try all sizes at once. The index in a smaller cache is a prefix of the
	// one in a larger cache.
	histograms := make([]*histogram, limit+1)
	caches := make([][]uint32, limit+1)
	for b := range histograms {
		histograms[b] = newHistogram(b)
		caches[b] = make([]uint32, 1<<b)
	}
	// Goroutines share the sizes evenly, by the time they take.
	groups := par.Workers(min(limit, len(pix)/(chunkSize/2)))
	par.Do(groups, groups, func(k int) {
		tryCaches(tokens, pix, histograms, caches, k*limit/groups, (k+1)*limit/groups)
	})
	bits := 0
	for b, h := range histograms {
		h.updateCost()
		if h.cost < histograms[bits].cost {
			bits = b
		}
	}
	if bits == 0 {
		return 0, tokens, nil
	}
	hits := cacheHits(pix, bits)
	return bits, useCache(tokens, pix, hits, bits), hits
}

// tryCaches fills the histograms for the cache sizes above lo and up to hi, and
// the one without a cache if lo is zero.
func tryCaches(tokens []token, pix []uint32, histograms []*histogram, caches [][]uint32, lo, hi int) {
	none := histograms[0]
	copied := histograms[lo+1 : hi+1] // those that count every copy
	if lo == 0 {
		copied = histograms[:hi+1]
	}
	i := 0
	for _, t := range tokens {
		if t.n == 0 {
			if lo == 0 {
				none.add(t)
			}
			key := cacheIndex(t.v, hi)
			for b := hi; b > lo; b-- {
				if slot := &caches[b][key]; *slot == t.v {
					histograms[b].counts[histCache+key]++
				} else {
					*slot = t.v
					histograms[b].add(t)
				}
				key >>= 1
			}
			i++
			continue
		}
		for _, h := range copied {
			h.add(t)
		}
		end := i + int(t.n)
		for last := ^pix[i]; i < end; i++ {
			if p := pix[i]; p != last {
				last = p
				key := cacheIndex(p, hi)
				for b := hi; b > lo; b-- {
					caches[b][key] = p
					key >>= 1
				}
			}
		}
	}
}

// costModel estimates the bits of tokens from their frequencies.
type costModel struct {
	red, blue, alpha, green [256]float32
	cache                   []float32
	length                  [numLengthCodes]float32 // including extra bits
	dist                    [numDistanceCodes]float32
}

func newCostModel(h *histogram) *costModel {
	m := new(costModel)
	for i, out := range [4][]float32{m.red[:], m.blue[:], m.alpha[:], m.dist[:]} {
		symbolCosts(out, h.part(i))
	}
	green := make([]float32, len(h.part(4)))
	symbolCosts(green, h.part(4))
	copy(m.green[:], green)
	copy(m.length[:], green[numLiterals:])
	m.cache = green[numLiterals+numLengthCodes:]
	for s := 4; s < numLengthCodes; s++ {
		m.length[s] += float32((s - 2) >> 1)
	}
	for s := 4; s < numDistanceCodes; s++ {
		m.dist[s] += float32((s - 2) >> 1)
	}
	return m
}

// symbolCosts estimates the length of each symbol's code, like summary.cost.
func symbolCosts(out []float32, counts []uint32) {
	total, peak, used := uint32(0), uint32(0), 0
	for _, c := range counts {
		total += c
		peak = max(peak, c)
		if c > 0 {
			used++
		}
	}
	if used == 1 {
		return // takes no bits
	}
	base := float32(math.Log2(float64(max(total, 1))))
	skewed := 2*peak > total
	if skewed {
		base = 1 + float32(math.Log2(float64(max(total-peak, 1))))
	}
	for i, c := range counts {
		switch {
		case c == 0:
			out[i] = base
		case skewed && c == peak:
			out[i] = 1
		default:
			out[i] = base - xlogx(c)/float32(c)
		}
	}
}

func (m *costModel) literal(p uint32) float32 {
	return m.alpha[p>>24] + m.red[p>>16&255] + m.green[p>>8&255] + m.blue[p&255]
}

// longestOf holds the greatest length of each length symbol.
var longestOf = func() (t [numLengthCodes]int32) {
	for n := 1; n <= maxMatch; n++ {
		s, _, _ := prefixCode(n)
		t[s] = int32(n)
	}
	return
}()

// optimalTokens finds the cheapest sequence of tokens under a cost model.
//
// All lengths with the same symbol cost the same, and whatever can be coded
// from some position can be coded at no greater cost from a later one. So only
// the longest match per symbol needs to be considered, except for long matches.
//
// Chunks are handled separately, so no match goes beyond the end of one.
func optimalTokens(pix []uint32, width int, m *matches, model *costModel, hits []bool, cacheBits int) []token {
	parts := make([][]token, (len(pix)+chunkSize-1)/chunkSize)
	par.Each(par.Workers(len(parts)), len(parts), func() func(int) {
		size := min(len(pix), chunkSize) + 1
		costs, steps := make([]float32, size), make([]token, size)
		return func(i int) {
			from, to := i*chunkSize, min((i+1)*chunkSize, len(pix))
			part := matches{m.dist[from:to], m.length[from:to]}
			var h []bool
			if hits != nil {
				h = hits[from:to]
			}
			parts[i] = optimalChunk(pix[from:to], width, &part, model, h, cacheBits, costs, steps)
		}
	})
	return slices.Concat(parts...)
}

// optimalChunk does this for a chunk. It uses costs and steps, which must have
// one more element than pix, for the cheapest way to each position: its cost and
// the last token.
func optimalChunk(pix []uint32, width int, m *matches, model *costModel, hits []bool, cacheBits int, costs []float32, steps []token) []token {
	n := len(pix)
	costs, steps = costs[:n+1], steps[:n+1]
	costs[0] = 0
	for i := 1; i <= n; i++ {
		costs[i] = math.MaxFloat32
	}
	lastDist, lastCode, lastCost := int32(0), uint32(0), float32(0)
	covered := 0 // the end of the last long match
	for i, p := range pix {
		cost := costs[i]
		t := token{0, p}
		c := cost
		if hits != nil && hits[i] {
			t = token{-1, cacheIndex(p, cacheBits)}
			c += model.cache[t.v]
		} else {
			c += model.literal(p)
		}
		if c < costs[i+1] {
			costs[i+1], steps[i+1] = c, t
		}
		length := min(m.length[i], int32(n-i))
		end := i + int(length)
		if length < 2 {
			continue
		}
		if d := m.dist[i]; d != lastDist {
			lastDist = d
			lastCode = uint32(distanceToCode(int(d), width))
			s, _, _ := prefixCode(int(lastCode))
			lastCost = model.dist[s]
		}
		cost += lastCost
		if end <= covered {
			// Inside a long match, try this one only if it gets to its end at
			// a lower cost.
			if s, _, _ := prefixCode(int(length)); cost+model.length[s] >= costs[end] {
				continue
			}
		} else if length >= longMatch {
			from := max(i, covered) + 1
			s, _, _ := prefixCode(from - i)
			// Matches of all lengths from here on spare looking at each pixel
			// inside. That matters in flat areas.
			covered = end
			for ; from <= end; s++ {
				to := i + int(min(longestOf[s], length))
				c := cost + model.length[s]
				t := token{int32(from - i), lastCode}
				for e := from; e <= to; e++ {
					if c < costs[e] {
						costs[e], steps[e] = c, t
					}
					t.n++
				}
				from = to + 1
			}
			continue
		}
		for s, l := range longestOf {
			l = min(l, length)
			if c := cost + model.length[s]; c < costs[i+int(l)] {
				costs[i+int(l)], steps[i+int(l)] = c, token{l, lastCode}
			}
			if l == length {
				break
			}
		}
	}
	count := 0
	for i := n; i > 0; count++ {
		i -= int(max(steps[i].n, 1))
	}
	tokens := make([]token, count)
	for i := n; i > 0; {
		count--
		tokens[count] = steps[i]
		i -= int(max(steps[i].n, 1))
	}
	return tokens
}
