package vp8l

import (
	"slices"

	"github.com/akazwz/webp/internal/par"
)

// Effort selects how much work the encoder does to shrink the output.
type Effort int

const (
	EffortFast Effort = iota
	EffortDefault
	EffortBest
)

// Encode returns the bitstream of an image. The pixels are left unchanged.
func Encode(pix []uint32, width, height int, effort Effort) []byte {
	alpha := uint32(0)
	for _, p := range pix {
		alpha |= ^p >> 24
	}
	v := uint32(width-1) | uint32(height-1)<<14
	if alpha != 0 {
		v |= 1 << 28
	}
	header := []byte{signature, byte(v), byte(v >> 8), byte(v >> 16), byte(v >> 24)}
	return append(header, EncodeRaw(pix, width, height, effort)...)
}

// EncodeRaw is Encode without the header.
func EncodeRaw(pix []uint32, width, height int, effort Effort) []byte {
	e := &encoder{pix, width, height, effort}
	colors := palette(pix)
	plans := e.plans(colors)
	results := make([][]byte, len(plans))
	par.Do(par.Workers(len(plans)), len(plans), func(i int) { results[i] = e.encode(plans[i]) })
	return slices.MinFunc(results, func(a, b []byte) int { return len(a) - len(b) })
}

// EstimateRaw returns about how many bytes EncodeRaw makes, which is good enough
// to compare variants of an image.
func EstimateRaw(pix []uint32, width, height int) int {
	e := (&encoder{pix, width, height, EffortDefault}).sample()
	return e.trialSize(e.plans(palette(e.pix))[0])
}

type encoder struct {
	pix           []uint32
	width, height int
	effort        Effort
}

// A plan is a choice of transforms.
type plan struct {
	colors        []uint32 // the palette, if not nil
	subtractGreen bool
	predict       bool
	tileBits      int
	regionBits    int
}

// plans returns the transforms worth trying, judging by how well they
// concentrate the values of the channels.
func (e *encoder) plans(colors []uint32) []plan {
	n := len(e.pix)
	regionBits := 3
	if colors != nil {
		regionBits = 5
	}
	if e.effort == EffortFast {
		regionBits += 2
	}
	for tiles(e.width, regionBits)*tiles(e.height, regionBits) > 2600 && regionBits < 9 {
		regionBits++
	}
	tileBits := 4
	if e.effort == EffortFast {
		tileBits = 5
	}
	for tiles(e.width, tileBits)*tiles(e.height, tileBits) > 1<<16 {
		tileBits++
	}
	spatial := plan{subtractGreen: true, predict: true, tileBits: tileBits, regionBits: regionBits}
	indexed := plan{colors: colors, regionBits: regionBits}
	if colors != nil {
		indexed.colors = chainPalette(colors)
		if n < 64 || len(colors) <= 16 {
			return []plan{indexed}
		}
	}

	// Pixels equal to a neighbor are cheap with any transform.
	var direct, directGreen, diff, diffGreen channelCounts
	var indices [256]uint32
	for i := e.width; i < n; i++ {
		p := e.pix[i]
		d := subPixels(p, e.pix[i-1])
		if d == 0 || p == e.pix[i-e.width] {
			continue
		}
		direct.addPixel(p)
		directGreen.addPixel(withoutGreen(p))
		diff.addPixel(d)
		diffGreen.addPixel(withoutGreen(d))
		if colors != nil {
			k, _ := slices.BinarySearch(colors, p)
			indices[k]++
		}
	}
	cost := func(c *channelCounts) (sum float32) {
		for k := range c {
			sum += entropy(c[k][:])
		}
		return
	}
	plain := plan{regionBits: regionBits}
	plainGreen := plan{subtractGreen: true, regionBits: regionBits}
	spatialOnly := spatial
	spatialOnly.subtractGreen = false
	// Tiles have to be stored as well.
	overhead := float32(tiles(e.width, tileBits)*tiles(e.height, tileBits)) * 8
	type candidate struct {
		plan
		cost float32
	}
	candidates := []candidate{
		{spatial, cost(&diffGreen) + overhead},
		{spatialOnly, cost(&diff) + overhead},
		{plain, cost(&direct)},
		{plainGreen, cost(&directGreen)},
	}
	if colors != nil {
		candidates = append(candidates, candidate{indexed, entropy(indices[:]) + 8*float32(len(colors))})
	}
	slices.SortStableFunc(candidates, func(a, b candidate) int {
		switch {
		case a.cost < b.cost:
			return -1
		case a.cost > b.cost:
			return 1
		}
		return 0
	})
	// The estimate ignores repetitions, so it does not tell well whether to
	// predict pixels or to rely on finding them again.
	first := candidates[0]
	k := slices.IndexFunc(candidates, func(c candidate) bool { return c.predict != first.predict })
	other := candidates[k]
	switch e.effort {
	case EffortFast:
		return []plan{first.plan}
	case EffortDefault:
		// Photos and images with few colors are clear cases.
		if first.colors == nil && first.cost < 4*float32(n) && other.cost < 2*first.cost {
			s := e.sample()
			trials := [2]plan{first.plan, other.plan}
			var sizes [2]int
			par.Do(par.Workers(2), 2, func(i int) {
				p := trials[i]
				p.tileBits++
				sizes[i] = s.trialSize(p)
			})
			if sizes[1] < sizes[0] {
				first = other
			}
		}
		return []plan{first.plan}
	}
	best := []plan{first.plan, other.plan}
	if k > 1 {
		best = append(best, candidates[1].plan)
	}
	for _, p := range best {
		if p.predict {
			p.tileBits = max(tileBits-1, 2)
			best = append(best, p)
		}
	}
	if colors != nil {
		if !slices.ContainsFunc(best, func(p plan) bool { return p.colors != nil }) {
			best = append(best, indexed)
		}
		indexed.predict, indexed.tileBits = true, max(tileBits-1, 2)
		best = append(best, indexed)
	}
	return best
}

// sample returns an encoder that quickly tells how plans compare. For large
// images, it takes only every fourth band of rows.
func (e *encoder) sample() *encoder {
	const band = 32
	s := *e
	s.effort = EffortFast
	if len(e.pix) < 1<<18 || e.height < 8*band {
		return &s
	}
	s.pix, s.height = nil, 0
	for y := band; y+band <= e.height; y += 4 * band {
		s.pix = append(s.pix, e.pix[y*e.width:(y+band)*e.width]...)
		s.height += band
	}
	return &s
}

// trialSize returns the size with large regions. That hardly affects how plans
// compare, but saves clustering.
func (e *encoder) trialSize(p plan) int {
	p.regionBits = 9
	return len(e.encode(p))
}

func (e *encoder) encode(p plan) []byte {
	w := new(bitWriter)
	pix, width := e.pix, e.width
	if p.colors != nil {
		w.put(1|transformPalette<<1, 3)
		w.put(uint32(len(p.colors)-1), 8)
		deltas := slices.Clone(p.colors)
		for i := len(deltas) - 1; i > 0; i-- {
			deltas[i] = subPixels(deltas[i], deltas[i-1])
		}
		e.putImage(w, deltas, len(deltas), 1)
		pix, width = applyPalette(pix, width, e.height, p.colors)
	} else {
		pix = slices.Clone(pix)
	}
	if p.subtractGreen {
		w.put(1|transformSubtractGreen<<1, 3)
		subtractGreen(pix)
	}
	if p.predict {
		tw, th := tiles(width, p.tileBits), tiles(e.height, p.tileBits)
		modes, steps := allPredictors, 5
		if e.effort == EffortFast {
			modes, steps = fastPredictors, 3
		}
		var tileModes []uint32
		pix, tileModes = predict(pix, width, e.height, p.tileBits, modes)
		w.put(1|transformPredictor<<1, 3)
		w.put(uint32(p.tileBits-2), 3)
		e.putImage(w, tileModes, tw, th)

		if hasRedOrBlue(pix) {
			multipliers := decorrelate(pix, width, e.height, p.tileBits, steps)
			w.put(1|transformCrossColor<<1, 3)
			w.put(uint32(p.tileBits-2), 3)
			e.putImage(w, multipliers, tw, th)
		}
	}
	w.put(0, 1)
	e.putMainImage(w, pix, width, p.regionBits)
	return w.finish()
}

func hasRedOrBlue(pix []uint32) bool {
	for _, p := range pix {
		if p&oddBytes != 0 {
			return true
		}
	}
	return false
}

// tokenize parses an image into tokens.
func (e *encoder) tokenize(pix []uint32, width, maxCache int) ([]token, int) {
	depth, rounds := 24, 2
	switch e.effort {
	case EffortFast:
		depth, rounds = 8, 0
	case EffortBest:
		depth, rounds = 256, 3
	}
	var m *matches
	var tokens, alt []token
	par.Do(par.Workers(1+len(pix)/chunkSize), 2, func(i int) {
		if i == 0 {
			m = findMatches(pix, width, depth)
			tokens = greedyTokens(pix, width, m)
		} else {
			alt = rowTokens(pix, width)
		}
	})
	cost := func(ts []token, cacheBits int) float32 {
		h := countTokens(ts, cacheBits)
		h.updateCost()
		return h.cost + extraBitsCost(h)
	}
	if cost(alt, 0) < cost(tokens, 0) {
		tokens = alt
	}
	cacheBits, tokens, hits := chooseCache(tokens, pix, maxCache)
	best := cost(tokens, cacheBits)
	for range rounds {
		model := newCostModel(countTokens(tokens, cacheBits))
		ts := optimalTokens(pix, width, m, model, hits, cacheBits)
		c := cost(ts, cacheBits)
		if c >= best {
			break
		}
		tokens, best = ts, c
	}
	return tokens, cacheBits
}

// putImage writes an auxiliary image.
func (e *encoder) putImage(w *bitWriter, pix []uint32, width, height int) {
	tokens, _ := e.tokenize(pix, width, 0)
	w.put(0, 1) // no color cache
	codes := putCodes(w, countTokens(tokens, 0))
	for _, t := range tokens {
		codes.put(w, t)
	}
}

func (e *encoder) putMainImage(w *bitWriter, pix []uint32, width, regionBits int) {
	maxCache := 10
	if e.effort == EffortFast {
		maxCache = 6
	}
	tokens, cacheBits := e.tokenize(pix, width, maxCache)
	w.putBool(cacheBits > 0)
	if cacheBits > 0 {
		w.put(uint32(cacheBits), 4)
	}

	perRow := tiles(width, regionBits)
	regions := make([]*histogram, perRow*tiles(e.height, regionBits))
	for i := range regions {
		regions[i] = newHistogram(cacheBits)
	}
	forEachRegion(tokens, width, regionBits, func(region int, t token) {
		regions[region].add(t)
	})
	groups, index := cluster(regions, cacheBits)

	// Regions must save more than their map costs.
	all := countTokens(tokens, cacheBits)
	if len(groups) > 1 {
		divided := new(bitWriter)
		all.updateCost()
		image := make([]uint32, len(index))
		for i, k := range index {
			image[i] = black | k<<8
		}
		divided.put(uint32(regionBits-2), 3)
		e.putImage(divided, image, perRow, len(image)/perRow)
		sum := float32(divided.size())
		for _, g := range groups {
			g.updateCost()
			sum += g.cost
		}
		if sum < all.cost {
			w.put(1, 1)
			w.put(uint32(regionBits-2), 3)
			e.putImage(w, image, perRow, len(image)/perRow)
			codes := make([]*codeSet, len(groups))
			for i, g := range groups {
				codes[i] = putCodes(w, g)
			}
			forEachRegion(tokens, width, regionBits, func(region int, t token) {
				codes[index[region]].put(w, t)
			})
			return
		}
	}
	w.put(0, 1)
	codes := putCodes(w, all)
	for _, t := range tokens {
		codes.put(w, t)
	}
}

// forEachRegion calls f for each token with the region where it starts.
func forEachRegion(tokens []token, width, bits int, f func(region int, t token)) {
	perRow := tiles(width, bits)
	x, y := 0, 0
	for _, t := range tokens {
		f(y>>bits*perRow+x>>bits, t)
		x += int(max(t.n, 1))
		for x >= width {
			x -= width
			y++
		}
	}
}

// A codeSet holds the prefix codes in the order of a histogram's parts.
type codeSet [5]codeWords

func putCodes(w *bitWriter, h *histogram) *codeSet {
	c := new(codeSet)
	for _, i := range [5]int{4, 0, 1, 2, 3} { // green, red, blue, alpha, distance
		c[i] = putCode(w, h.part(i))
	}
	return c
}

func (c *codeSet) put(w *bitWriter, t token) {
	switch {
	case t.n == 0:
		c[4].put(w, int(t.v>>8&255))
		c[0].put(w, int(t.v>>16&255))
		c[1].put(w, int(t.v&255))
		c[2].put(w, int(t.v>>24))
	case t.n < 0:
		c[4].put(w, numLiterals+numLengthCodes+int(t.v))
	default:
		s, bits, extra := prefixCode(int(t.n))
		c[4].put(w, numLiterals+s)
		w.put(extra, bits)
		s, bits, extra = prefixCode(int(t.v))
		c[3].put(w, s)
		w.put(extra, bits)
	}
}
