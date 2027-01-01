package vp8l

import (
	"encoding/binary"
	"runtime"
	"slices"
	"sync"

	"github.com/akazwz/webp/internal/par"
)

// Effort selects how much work the encoder does to shrink the output.
type Effort int

const (
	EffortFast Effort = iota
	EffortDefault
	EffortBest
)

// AcquirePixels returns a pooled pixel slice of length n.
func AcquirePixels(n int) *[]uint32 { return acquireUint32s(n) }

// ReleasePixels returns a slice acquired from AcquirePixels to the pool.
func ReleasePixels(bp *[]uint32) { releaseUint32s(bp) }

// Encode returns the bitstream of an image. The pixels are left unchanged.
func Encode(pix []uint32, width, height int, effort Effort) []byte {
	hasAlpha := false
	for _, p := range pix {
		if p < 0xff000000 {
			hasAlpha = true
			break
		}
	}
	return encodeWithHeader(pix, width, height, hasAlpha, effort, false)
}

// EncodeOwned is like Encode when the caller already knows hasAlpha and allows
// EncodeOwned to reuse or mutate pix in place.
func EncodeOwned(pix []uint32, width, height int, hasAlpha bool, effort Effort) []byte {
	return encodeWithHeader(pix, width, height, hasAlpha, effort, true)
}

func encodeWithHeader(pix []uint32, width, height int, hasAlpha bool, effort Effort, owned bool) []byte {
	v := uint32(width-1) | uint32(height-1)<<14
	if hasAlpha {
		v |= 1 << 28
	}
	header := [5]byte{signature, byte(v), byte(v >> 8), byte(v >> 16), byte(v >> 24)}
	return encodeRaw(pix, width, height, effort, owned, header[:])
}

// EncodeRaw is Encode without the header.
func EncodeRaw(pix []uint32, width, height int, effort Effort) []byte {
	return encodeRaw(pix, width, height, effort, false, nil)
}

func encodeRaw(pix []uint32, width, height int, effort Effort, owned bool, prefix []byte) []byte {
	e := &encoder{pix: pix, width: width, height: height, effort: effort}
	colors := palette(pix)
	plans := e.plans(colors)
	if len(plans) == 1 {
		return e.encodeInPlace(plans[0], owned, prefix)
	}
	if effort == EffortBest && len(plans) > 1 && len(pix) >= 1<<14 {
		// Two-stage tournament: rank all candidate plans on a 1/4 sample using
		// lightweight tournament mode (predict prefilter=2, decorrelateFast,
		// depth=8 greedy LZ77 without Viterbi DP, coarse regionBits>=6
		// clustering), then run full EffortBest on the winner (and runner-up
		// only if within 0.2%).
		trial := e.sample()
		trial.effort = EffortDefault
		trial.tournament = true
		sizes := make([]int, len(plans))
		for i, p := range plans {
			tp := p
			tp.regionBits = max(tp.regionBits, 6)
			sizes[i] = len(trial.encode(tp))
		}
		order := make([]int, len(plans))
		for i := range order {
			order[i] = i
		}
		slices.SortStableFunc(order, func(a, b int) int { return sizes[a] - sizes[b] })
		bestSize := sizes[order[0]]
		selected := []plan{plans[order[0]]}
		if len(order) > 1 && sizes[order[1]] <= bestSize+bestSize/500+64 {
			selected = append(selected, plans[order[1]])
		}
		var bestOut []byte
		canOwn := owned && len(selected) == 1
		for _, p := range selected {
			out := e.encodeInPlace(p, canOwn, prefix)
			if bestOut == nil || len(out) < len(bestOut) {
				bestOut = out
			}
		}
		return bestOut
	}
	results := make([][]byte, len(plans))
	par.Do(par.Workers(len(plans)), len(plans), func(i int) { results[i] = e.encodeInPlace(plans[i], false, prefix) })
	return slices.MinFunc(results, func(a, b []byte) int { return len(a) - len(b) })
}

// EstimateRaw returns about how many bytes EncodeRaw makes from an image where only
// green varies, which is good enough to compare variants of it.
func EstimateRaw(pix []uint32, width, height int) int {
	e := (&encoder{pix: pix, width: width, height: height, effort: EffortDefault}).sample()
	colors := palette(e.pix)
	if len(pix) <= 1<<14 {
		return e.trialSize(plan{colors: colors}) // choosing would take longer
	}
	return e.trialSize(e.plans(colors)[0])
}

type encoder struct {
	pix           []uint32
	width, height int
	effort        Effort
	tournament    bool
}

// A plan is a choice of transforms.
type plan struct {
	colors        []uint32 // the palette, if not nil
	subtractGreen bool
	predict       bool
	tileBits      int
	regionBits    int
}

// smallPalette is the number of pixels up to which images with a palette may be
// textures or icons. Larger ones tend to be screenshots, which consist of
// repetitions.
const smallPalette = 1 << 17

const minRegionTokens = 16

// plans returns the transforms worth trying, judging by how well they
// concentrate the values of the channels.
func (e *encoder) plans(colors []uint32) []plan {
	n := len(e.pix)
	regionBits := 3
	if colors != nil {
		regionBits = 5
	}
	if colors != nil && n <= smallPalette && (n > 1<<15 || e.effort == EffortBest) {
		regionBits = 4
		if e.effort == EffortBest {
			regionBits = 3
		}
	}
	if e.effort == EffortFast {
		regionBits = 6
	}
	maxRegions := 2600
	if e.effort == EffortBest {
		maxRegions = 4100
	}
	for tiles(e.width, regionBits)*tiles(e.height, regionBits) > maxRegions && regionBits < 9 {
		regionBits++
	}
	tileBits := 4
	switch {
	case colors == nil && n <= 1<<16: // icons change more from pixel to pixel
		tileBits = 3
	case e.effort == EffortFast:
		tileBits = 5
	}
	for tiles(e.width, tileBits)*tiles(e.height, tileBits) > 1<<16 {
		tileBits++
	}
	spatial := plan{subtractGreen: true, predict: true, tileBits: tileBits, regionBits: regionBits}
	indexed := plan{colors: colors, regionBits: regionBits}
	if colors != nil {
		indexed.colors = chainPalette(colors)
		if n < 64 || len(colors) <= 16 || (e.effort != EffortBest && len(colors) <= 64 && n <= 1<<14) {
			return []plan{indexed}
		}
	}

	// Pixels equal to a neighbor are cheap with any transform.
	// Green and alpha channels are identical before and after subtractGreen,
	// so only red and blue need separate subtractGreen histograms.
	var direct, diff channelCounts
	var directGreenRB, diffGreenRB [2][256]uint32
	var indices [256]uint32
	var lookup *colorIndex
	if colors != nil {
		lookup = newColorIndex(colors)
	}
	sampleScale := float32(1)
	if e.effort == EffortFast && n >= 1<<14 && colors == nil && e.height >= 32 {
		// Sample every 16th row for fast transform selection on large images.
		sampleScale = 16
		pix := e.pix
		w := e.width
		for y := 1; y < e.height; y += 16 {
			base := y * w
			prev := pix[base]
			for x := 1; x < w; x++ {
				i := base + x
				p := pix[i]
				if p == prev || p == pix[i-w] {
					prev = p
					continue
				}
				d := subPixels(p, prev)
				prev = p
				pb, pg, pr, pa := p&255, p>>8&255, p>>16&255, p>>24
				direct[0][pb]++
				direct[1][pg]++
				direct[2][pr]++
				direct[3][pa]++
				directGreenRB[0][(pb-pg)&255]++
				directGreenRB[1][(pr-pg)&255]++
				db, dg, dr, da := d&255, d>>8&255, d>>16&255, d>>24
				diff[0][db]++
				diff[1][dg]++
				diff[2][dr]++
				diff[3][da]++
				diffGreenRB[0][(db-dg)&255]++
				diffGreenRB[1][(dr-dg)&255]++
			}
		}
	} else if span := n - e.width; span >= chunkSize && par.Workers((span+chunkSize-1)/chunkSize) > 1 {
		chunks := (span + chunkSize - 1) / chunkSize
		var mu sync.Mutex
		par.Each(par.Workers(chunks), chunks, func() func(int) {
			return func(ci int) {
				var lDirect, lDiff channelCounts
				var lDirectGreenRB, lDiffGreenRB [2][256]uint32
				var lIndices [256]uint32
				from := e.width + ci*chunkSize
				to := min(from+chunkSize, n)
				pix := e.pix
				w := e.width
				prev := pix[from-1]
				for i := from; i < to; i++ {
					p := pix[i]
					if p == prev || p == pix[i-w] {
						prev = p
						continue
					}
					d := subPixels(p, prev)
					prev = p
					pb, pg, pr, pa := p&255, p>>8&255, p>>16&255, p>>24
					lDirect[0][pb]++
					lDirect[1][pg]++
					lDirect[2][pr]++
					lDirect[3][pa]++
					lDirectGreenRB[0][(pb-pg)&255]++
					lDirectGreenRB[1][(pr-pg)&255]++
					db, dg, dr, da := d&255, d>>8&255, d>>16&255, d>>24
					lDiff[0][db]++
					lDiff[1][dg]++
					lDiff[2][dr]++
					lDiff[3][da]++
					lDiffGreenRB[0][(db-dg)&255]++
					lDiffGreenRB[1][(dr-dg)&255]++
					if colors != nil {
						lIndices[lookup.of(p)]++
					}
				}
				mu.Lock()
				for ch := range 4 {
					for v := range 256 {
						direct[ch][v] += lDirect[ch][v]
						diff[ch][v] += lDiff[ch][v]
					}
				}
				for ch := range 2 {
					for v := range 256 {
						directGreenRB[ch][v] += lDirectGreenRB[ch][v]
						diffGreenRB[ch][v] += lDiffGreenRB[ch][v]
					}
				}
				if colors != nil {
					for v := range 256 {
						indices[v] += lIndices[v]
					}
				}
				mu.Unlock()
			}
		})
	} else if e.width < n {
		pix := e.pix[:n]
		w := e.width
		prev := pix[w-1]
		for i := w; i < n; i++ {
			p := pix[i]
			if p == prev || p == pix[i-w] {
				prev = p
				continue
			}
			d := subPixels(p, prev)
			prev = p
			pb, pg, pr, pa := p&255, p>>8&255, p>>16&255, p>>24
			direct[0][pb]++
			direct[1][pg]++
			direct[2][pr]++
			direct[3][pa]++
			directGreenRB[0][(pb-pg)&255]++
			directGreenRB[1][(pr-pg)&255]++
			db, dg, dr, da := d&255, d>>8&255, d>>16&255, d>>24
			diff[0][db]++
			diff[1][dg]++
			diff[2][dr]++
			diff[3][da]++
			diffGreenRB[0][(db-dg)&255]++
			diffGreenRB[1][(dr-dg)&255]++
			if colors != nil {
				indices[lookup.of(p)]++
			}
		}
	}
	directB, directG, directR, directA := entropy(direct[0][:]), entropy(direct[1][:]), entropy(direct[2][:]), entropy(direct[3][:])
	diffB, diffG, diffR, diffA := entropy(diff[0][:]), entropy(diff[1][:]), entropy(diff[2][:]), entropy(diff[3][:])
	directCost := directB + directG + directR + directA
	directGreenCost := entropy(directGreenRB[0][:]) + directG + entropy(directGreenRB[1][:]) + directA
	diffCost := diffB + diffG + diffR + diffA
	diffGreenCost := entropy(diffGreenRB[0][:]) + diffG + entropy(diffGreenRB[1][:]) + diffA
	plain := plan{regionBits: regionBits}
	plainGreen := plan{subtractGreen: true, regionBits: regionBits}
	spatialOnly := spatial
	spatialOnly.subtractGreen = false
	// Tiles have to be stored as well.
	overhead := float32(tiles(e.width, tileBits)*tiles(e.height, tileBits)) * 8 / sampleScale
	type candidate struct {
		plan
		cost float32
	}
	candidates := []candidate{
		{spatial, diffGreenCost + overhead},
		{spatialOnly, diffCost + overhead},
		{plain, directCost},
		{plainGreen, directGreenCost},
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
		if first.colors != nil && n <= smallPalette {
			// Textures are smaller if their indices are predicted.
			byLuma := indexed
			byLuma.colors, byLuma.predict, byLuma.tileBits = lumaPalette(colors), true, tileBits
			// Flat ones hardly have anything to predict.
			distinct := 0
			for _, k := range direct[1] {
				distinct += int(k)
			}
			if distinct < n/16 {
				return []plan{indexed}
			}
			s := e.sampleTexture()
			trials := [2]plan{indexed, byLuma}
			var sizes [2]int
			par.Do(par.Workers(2), 2, func(i int) { sizes[i] = s.trialSize(trials[i]) })
			if sizes[1] < sizes[0] {
				return []plan{byLuma}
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
			p1 := p
			p1.tileBits = max(tileBits-1, 2)
			best = append(best, p1)
			if tileBits < 6 {
				p2 := p
				p2.tileBits = tileBits + 1
				best = append(best, p2)
			}
		}
	}
	if colors != nil {
		if !slices.ContainsFunc(best, func(p plan) bool { return p.colors != nil }) {
			best = append(best, indexed)
		}
		indexed.predict, indexed.tileBits = true, max(tileBits-1, 2)
		best = append(best, indexed)
		if byLuma := lumaPalette(colors); !slices.Equal(byLuma, indexed.colors) {
			indexed.colors = byLuma
			best = append(best, indexed)
		}
	}
	return best
}

// sample returns an encoder that quickly tells how plans compare. For large
// images, it takes only every fourth band of rows.
func (e *encoder) sample() *encoder {
	const band = 32
	if len(e.pix) < 1<<18 || e.height < 8*band {
		return e.sampleBands(e.height, 1)
	}
	return e.sampleBands(band, 4)
}

// sampleTexture is sample for small images with a palette.
func (e *encoder) sampleTexture() *encoder {
	switch n := len(e.pix); {
	case n >= 1<<15 && e.height >= 128:
		return e.sampleBands(32, 2)
	case n >= 1<<14 && e.height >= 64:
		return e.sampleBands(16, 2)
	}
	return e.sampleBands(e.height, 1)
}

func (e *encoder) sampleBands(band, every int) *encoder {
	s := *e
	s.effort = EffortFast
	if every == 1 {
		return &s
	}
	s.pix, s.height = nil, 0
	for y := band; y+band <= e.height; y += every * band {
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
	return e.encodeInPlace(p, false, nil)
}

func (e *encoder) encodeInPlace(p plan, owned bool, prefix []byte) []byte {
	initCap := max(len(e.pix)+len(e.pix)/2+64, 256)
	buf := make([]byte, len(prefix), initCap+len(prefix))
	copy(buf, prefix)
	w := &bitWriter{buf: buf}
	pix, width := e.pix, e.width
	var pixBuf *[]uint32
	defer func() { releaseUint32s(pixBuf) }()
	if p.colors != nil {
		w.put(1|transformPalette<<1, 3)
		w.put(uint32(len(p.colors)-1), 8)
		deltas := slices.Clone(p.colors)
		for i := len(deltas) - 1; i > 0; i-- {
			deltas[i] = subPixels(deltas[i], deltas[i-1])
		}
		e.putImage(w, deltas, len(deltas), 1)
		pix, width = applyPalette(pix, width, e.height, p.colors)
	} else if !owned {
		pixBuf = acquireUint32s(len(pix))
		copy(*pixBuf, pix)
		pix = *pixBuf
	}
	if p.subtractGreen {
		w.put(1|transformSubtractGreen<<1, 3)
		subtractGreen(pix)
	}
	if p.predict {
		tw, th := tiles(width, p.tileBits), tiles(e.height, p.tileBits)
		var res []uint32
		var resBuf *[]uint32
		var tileModes []uint32
		if e.effort == EffortFast {
			res, resBuf, tileModes = predictFast(pix, width, e.height, p.tileBits, fastPredictors)
		} else {
			modes, prefilter := allPredictors, 2
			if e.effort == EffortBest {
				prefilter = 5
			}
			res, resBuf, tileModes = predict(pix, width, e.height, p.tileBits, modes, prefilter)
		}
		releaseUint32s(pixBuf)
		pix, pixBuf = res, resBuf
		w.put(1|transformPredictor<<1, 3)
		w.put(uint32(p.tileBits-2), 3)
		e.putImage(w, tileModes, tw, th)

		if hasRedOrBlue(pix) {
			var multipliers []uint32
			if e.effort == EffortFast || e.tournament {
				multipliers = decorrelateFast(pix, width, e.height, p.tileBits)
			} else {
				steps := 5
				if e.effort == EffortBest {
					steps = 6
				}
				multipliers = decorrelate(pix, width, e.height, p.tileBits, steps)
			}
			w.put(1|transformCrossColor<<1, 3)
			w.put(uint32(p.tileBits-2), 3)
			e.putImage(w, multipliers, tw, th)
		}
	}
	w.put(0, 1)
	e.putMainImage(w, pix, width, p.regionBits, p.predict)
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

// tokenize parses an image into tokens backed by a pooled buffer.
// When keepMatches is true (EffortBest main image), it also returns the
// matches and cache hits so putMainImage can run per-region refinement after
// clustering; the caller must release m and hitsBuf.
func (e *encoder) tokenize(pix []uint32, width, maxCache int, skipRow, keepMatches bool) ([]token, *[]token, int, *matches, []bool, *[]bool) {
	if e.effort == EffortFast {
		tokens, tokBuf, hTok := fastGreedyTokens(pix, width)
		if maxCache <= 0 {
			return tokens, tokBuf, 0, nil, nil, nil
		}
		hTok.updateCost()
		cacheBits, tokens, _, hitsBuf := chooseCache(tokens, pix, hTok, maxCache, false)
		releaseBools(hitsBuf)
		return tokens, tokBuf, cacheBits, nil, nil, nil
	}
	depth, rounds := 16, 1
	best := e.effort == EffortBest
	if best {
		rounds = 2
	} else if e.tournament {
		depth, rounds = 8, 0
	}
	var m *matches
	var tokens, alt []token
	var tokBuf, altBuf *[]token
	if skipRow {
		if best {
			m = findMatchesBest(pix, width)
		} else {
			m = findMatches(pix, width, depth)
		}
		tokens, tokBuf = greedyTokens(pix, width, m)
	} else {
		par.Do(par.Workers(1+len(pix)/chunkSize), 2, func(i int) {
			if i == 0 {
				if best {
					m = findMatchesBest(pix, width)
				} else {
					m = findMatches(pix, width, depth)
				}
				tokens, tokBuf = greedyTokens(pix, width, m)
			} else {
				alt, altBuf = rowTokens(pix, width)
			}
		})
	}
	if !keepMatches {
		defer m.release()
	}
	histOf := func(ts []token, cacheBits int) (*histogram, float32) {
		h := countTokens(ts, cacheBits)
		h.updateCost()
		return h, h.cost + extraBitsCost(h)
	}
	hTok, cTok := histOf(tokens, 0)
	if !skipRow {
		hAlt, cAlt := histOf(alt, 0)
		if cAlt < cTok {
			releaseTokens(tokBuf)
			tokens, tokBuf, hTok = alt, altBuf, hAlt
		} else {
			releaseTokens(altBuf)
		}
	}
	cacheBits, tokens, hits, hitsBuf := chooseCache(tokens, pix, hTok, maxCache, best)
	if !keepMatches {
		defer releaseBools(hitsBuf)
	}
	bestCost := float32(0)
	few := len(pix) / 32
	if !best && len(tokens) > len(pix)-2*few && (len(tokens) > len(pix)-few || greenLiterals(hTok)) {
		rounds = 0 // hardly any matches to choose from
	}
	if rounds > 0 {
		var h *histogram
		h, bestCost = histOf(tokens, cacheBits)
		for range rounds {
			model := newCostModel(h)
			ts, tsBuf := optimalTokens(pix, width, m, model, hits, cacheBits)
			hn, c := histOf(ts, cacheBits)
			if c >= bestCost {
				releaseTokens(tsBuf)
				break
			}
			releaseTokens(tokBuf)
			tokens, tokBuf, h, bestCost = ts, tsBuf, hn, c
		}
	}
	if keepMatches {
		return tokens, tokBuf, cacheBits, m, hits, hitsBuf
	}
	return tokens, tokBuf, cacheBits, nil, nil, nil
}

// putImage writes an auxiliary image.
func (e *encoder) putImage(w *bitWriter, pix []uint32, width, height int) {
	if e.effort == EffortFast {
		tokens, tokBuf, hTok := fastGreedyTokens(pix, width)
		defer releaseTokens(tokBuf)
		w.put(0, 1) // no color cache
		codes := putCodesFast(w, hTok)
		for _, t := range tokens {
			codes.put(w, t)
		}
		return
	}
	tokens, tokBuf, _, _, _, _ := e.tokenize(pix, width, 0, false, false)
	defer releaseTokens(tokBuf)
	w.put(0, 1) // no color cache
	codes := putCodes(w, countTokens(tokens, 0))
	for _, t := range tokens {
		codes.put(w, t)
	}
}

func (e *encoder) putMainImage(w *bitWriter, pix []uint32, width, regionBits int, predicted bool) {
	if e.effort == EffortFast {
		fastRegionBits := 6
		for fastRegionBits < 9 && tiles(width, fastRegionBits)*tiles(e.height, fastRegionBits) > 16 {
			fastRegionBits++
		}
		perRow := tiles(width, fastRegionBits)
		regionRows := tiles(e.height, fastRegionBits)
		numRegions := perRow * regionRows
		if predicted && numRegions > 1 && numRegions <= 16 && len(pix) >= 4096 {
			tokens, tokBuf, countsArena, countsArenaBuf, spans := fastGreedyTokensRegions(pix, width, fastRegionBits, perRow, numRegions)
			defer releaseTokens(tokBuf)
			defer releaseUint32s(countsArenaBuf)
			w.putBool(false) // no color cache
			e.putMainImageFastFused(w, tokens, countsArena, spans, width, fastRegionBits, perRow, regionRows)
			return
		}
		tokens, tokBuf, hTok := fastGreedyTokens(pix, width)
		defer releaseTokens(tokBuf)
		cacheBits := 0
		if !predicted {
			hTok.updateCost()
			var hitsBuf *[]bool
			cacheBits, tokens, _, hitsBuf = chooseCache(tokens, pix, hTok, 6, false)
			releaseBools(hitsBuf)
		}
		w.putBool(cacheBits > 0)
		if cacheBits > 0 {
			w.put(uint32(cacheBits), 4)
		}
		e.putMainImageFast(w, tokens, width, cacheBits)
		return
	}
	maxCache := 10
	keepMatches := e.effort == EffortBest && len(pix) >= 1<<12
	tokens, tokBuf, cacheBits, m, hits, hitsBuf := e.tokenize(pix, width, maxCache, predicted && len(pix) >= 1<<14, keepMatches)
	defer func() {
		releaseTokens(tokBuf)
		if m != nil {
			m.release()
		}
		releaseBools(hitsBuf)
	}()
	w.putBool(cacheBits > 0)
	if cacheBits > 0 {
		w.put(uint32(cacheBits), 4)
	}

	// Regions with few symbols do not pay for codes of their own.
	for e.effort != EffortBest && regionBits < 9 && tiles(width, regionBits)*tiles(e.height, regionBits) > max(len(tokens)/minRegionTokens, 1) {
		regionBits++
	}
	perRow := tiles(width, regionBits)
	regionRows := tiles(e.height, regionBits)
	numRegions := perRow * regionRows
	hsize := histogramSize(cacheBits)
	countsArenaBuf := acquireUint32s(numRegions * hsize)
	defer releaseUint32s(countsArenaBuf)
	countsArena := *countsArenaBuf
	clear(countsArena)
	symPerRegion := min(hsize, 512)
	symArenaBuf := acquireSymbols(numRegions * symPerRegion)
	defer releaseSymbols(symArenaBuf)
	symArena := *symArenaBuf
	regionArenaBuf := acquireHistograms(numRegions)
	defer releaseHistograms(regionArenaBuf)
	regionBuf := *regionArenaBuf
	regions := make([]*histogram, numRegions)
	for i := range regions {
		regionBuf[i].counts = countsArena[i*hsize : (i+1)*hsize]
		regionBuf[i].symbols = symArena[i*symPerRegion : i*symPerRegion : (i+1)*symPerRegion]
		regions[i] = &regionBuf[i]
	}

	// Find the token span for each band of region rows so both histogram
	// accumulation and bitstream writing execute in parallel across cores.
	type bandSpan struct {
		start, end int
		x, y       int
	}
	buildSpans := func(ts []token) []bandSpan {
		spans := make([]bandSpan, regionRows)
		for i := range spans {
			spans[i].start = -1
		}
		x, y := 0, 0
		curBand := -1
		for idx, t := range ts {
			band := y >> regionBits
			if band != curBand {
				if curBand >= 0 {
					spans[curBand].end = idx
				}
				spans[band] = bandSpan{start: idx, end: len(ts), x: x, y: y}
				curBand = band
			}
			x += int(max(t.n, 1))
			for x >= width {
				x -= width
				y++
			}
		}
		if curBand >= 0 {
			spans[curBand].end = len(ts)
		}
		return spans
	}
	var spans []bandSpan
	if par.Workers(regionRows) <= 1 {
		regionSize := 1 << regionBits
		regionMask := regionSize - 1
		x, y := 0, 0
		var c []uint32
		regEnd := -1
		a0 := uint32(0)
		if len(pix) > 0 {
			a0 = pix[0] >> 24
		}
		var a0Count uint32
		for _, t := range tokens {
			if x >= regEnd {
				if a0Count != 0 {
					c[histAlpha+a0] += a0Count
					a0Count = 0
				}
				for x >= width {
					x -= width
					y++
				}
				c = regions[(y>>regionBits)*perRow+(x>>regionBits)].counts
				_ = c[histCache-1]
				regEnd = min((x&^regionMask)+regionSize, width)
			}
			switch {
			case t.n == 0:
				c[histRed+t.v>>16&255]++
				c[histBlue+t.v&255]++
				c[histGreen+t.v>>8&255]++
				if t.v>>24 == a0 {
					a0Count++
				} else {
					c[histAlpha+t.v>>24]++
				}
				x++
			case t.n < 0:
				c[histCache+t.v]++
				x++
			default:
				c[histGreen+numLiterals+int(prefixSym[(t.n-1)&(maxMatch-1)])]++
				c[histDist+prefixSymbol(int(t.v))]++
				x += int(t.n)
			}
		}
		if a0Count != 0 {
			c[histAlpha+a0] += a0Count
		}
	} else {
		spans = buildSpans(tokens)
		par.Do(par.Workers(regionRows), regionRows, func(band int) {
			sp := spans[band]
			if sp.start < 0 {
				return
			}
			x, y := sp.x, sp.y
			for _, t := range tokens[sp.start:sp.end] {
				regions[y>>regionBits*perRow+x>>regionBits].add(t)
				x += int(max(t.n, 1))
				for x >= width {
					x -= width
					y++
				}
			}
		})
	}

	maxGroups := 32
	switch e.effort {
	case EffortFast:
		maxGroups = 8
	case EffortBest:
		maxGroups = 48
	}
	groups, index := cluster(regions, cacheBits, maxGroups, e.effort == EffortFast, e.effort == EffortBest)

	// Per-region optimal re-parsing for EffortBest: once regions are clustered
	// into distinct Huffman groups, re-run Viterbi DP using each region's own
	// group costModel so smooth and textured regions pick locally optimal matches.
	if m != nil && len(groups) > 1 {
		forEachBatch(len(groups), func(from, to int) {
			for _, g := range groups[from:to] {
				g.updateCost()
			}
		})
		oldTotal := float32(0)
		models := make([]*costModel, len(groups))
		for i, g := range groups {
			oldTotal += g.cost + extraBitsCost(g)
			models[i] = newCostModel(g)
		}
		ts2, ts2Buf := optimalTokensRegional(pix, width, m, models, index, regionBits, perRow, hits, cacheBits)
		var spans2 []bandSpan
		groups2 := make([]*histogram, len(groups))
		for i := range groups2 {
			groups2[i] = newHistogram(cacheBits)
		}
		if par.Workers(regionRows) <= 1 {
			regionSize := 1 << regionBits
			regionMask := regionSize - 1
			x, y := 0, 0
			var c []uint32
			regEnd := -1
			a0 := uint32(0)
			if len(pix) > 0 {
				a0 = pix[0] >> 24
			}
			var a0Count uint32
			for _, t := range ts2 {
				if x >= regEnd {
					if a0Count != 0 {
						c[histAlpha+a0] += a0Count
						a0Count = 0
					}
					for x >= width {
						x -= width
						y++
					}
					c = groups2[index[(y>>regionBits)*perRow+(x>>regionBits)]].counts
					_ = c[histCache-1]
					regEnd = min((x&^regionMask)+regionSize, width)
				}
				switch {
				case t.n == 0:
					c[histRed+t.v>>16&255]++
					c[histBlue+t.v&255]++
					c[histGreen+t.v>>8&255]++
					if t.v>>24 == a0 {
						a0Count++
					} else {
						c[histAlpha+t.v>>24]++
					}
					x++
				case t.n < 0:
					c[histCache+t.v]++
					x++
				default:
					c[histGreen+numLiterals+int(prefixSym[(t.n-1)&(maxMatch-1)])]++
					c[histDist+prefixSymbol(int(t.v))]++
					x += int(t.n)
				}
			}
			if a0Count != 0 {
				c[histAlpha+a0] += a0Count
			}
		} else {
			spans2 = buildSpans(ts2)
			// Accumulate refined tokens per band, then merge into groups2.
			bandHists := make([][]*histogram, regionRows)
			par.Do(par.Workers(regionRows), regionRows, func(band int) {
				sp := spans2[band]
				if sp.start < 0 {
					return
				}
				local := make([]*histogram, len(groups))
				x, y := sp.x, sp.y
				for _, t := range ts2[sp.start:sp.end] {
					gi := index[y>>regionBits*perRow+x>>regionBits]
					h := local[gi]
					if h == nil {
						h = newHistogram(cacheBits)
						local[gi] = h
					}
					h.add(t)
					x += int(max(t.n, 1))
					for x >= width {
						x -= width
						y++
					}
				}
				bandHists[band] = local
			})
			for _, local := range bandHists {
				for gi, h := range local {
					if h != nil {
						groups2[gi].merge(h)
					}
				}
			}
		}
		forEachBatch(len(groups2), func(from, to int) {
			for _, g := range groups2[from:to] {
				g.updateCost()
			}
		})
		newTotal := float32(0)
		for _, g := range groups2 {
			newTotal += g.cost + extraBitsCost(g)
		}
		if newTotal < oldTotal {
			releaseTokens(tokBuf)
			tokens, tokBuf = ts2, ts2Buf
			spans = spans2
			groups = groups2
		} else {
			releaseTokens(ts2Buf)
		}
	}

	// Regions must save more than their map costs. Compute the total histogram
	// by merging the clustered groups instead of rescanning all tokens.
	all := newHistogram(cacheBits)
	for _, g := range groups {
		all.merge(g)
	}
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
			prepared := make([][5]preparedCode, len(groups))
			par.Do(par.Workers(len(groups)), len(groups), func(i int) {
				g := groups[i]
				for k, part := range [5]int{4, 0, 1, 2, 3} {
					prepared[i][k] = prepareCode(g.part(part))
				}
			})
			codes := make([]*codeSet, len(groups))
			for i := range groups {
				c := new(codeSet)
				for k, part := range [5]int{4, 0, 1, 2, 3} {
					c[part] = prepared[i][k].write(w)
				}
				codes[i] = c
			}
			// Encode token bands in parallel into pre-allocated flat buffers, then splice.
			workers := par.Workers(min(regionRows, max(len(tokens)/16384, 1)))
			if workers <= 1 {
				writeTokensMultiFlat(w, codes, index, tokens, width, regionBits, perRow, 0, 0)
				return
			}
			partWriters := make([]bitWriter, workers)
			par.Do(workers, workers, func(wi int) {
				b0 := wi * regionRows / workers
				b1 := (wi + 1) * regionRows / workers
				pw := &partWriters[wi]
				totalTok := 0
				for band := b0; band < b1; band++ {
					if sp := spans[band]; sp.start >= 0 {
						totalTok += sp.end - sp.start
					}
				}
				if totalTok == 0 {
					return
				}
				dst := make([]byte, max(totalTok*2+64, 256))
				off := 0
				limit := len(dst) - 16
				var bits uint64
				var n uint
				for band := b0; band < b1; band++ {
					sp := spans[band]
					if sp.start < 0 {
						continue
					}
					x, y := sp.x, sp.y
					for _, t := range tokens[sp.start:sp.end] {
						if off > limit {
							dst = growFlat(dst, off)
							limit = len(dst) - 16
						}
						off, bits, n = codes[index[y>>regionBits*perRow+x>>regionBits]].writeTokenFlat(dst, off, bits, n, t)
						x += int(max(t.n, 1))
						for x >= width {
							x -= width
							y++
						}
					}
				}
				pw.buf, pw.bits, pw.n = dst[:off], bits, n
			})
			totalBytes := 0
			for i := range partWriters {
				totalBytes += len(partWriters[i].buf)
			}
			if cap(w.buf)-len(w.buf) < totalBytes+32 {
				grown := make([]byte, len(w.buf), len(w.buf)+totalBytes+64)
				copy(grown, w.buf)
				w.buf = grown
			}
			for i := range partWriters {
				w.appendWriter(&partWriters[i])
			}
			return
		}
	}
	w.put(0, 1)
	codes := putCodes(w, all)
	writeTokensParallel(w, codes, tokens)
}

//go:noinline
func growFlat(dst []byte, off int) []byte {
	grown := make([]byte, max(len(dst)*2, off+256))
	copy(grown, dst[:off])
	return grown
}

// putMainImageFastFused finishes encoding EffortFast tokens whose 0-cache
// region histograms were already counted during fastGreedyTokensRegions.
func (e *encoder) putMainImageFastFused(w *bitWriter, tokens []token, countsArena []uint32, spans []fastChunkSpan, width, fastRegionBits, perRow, regionRows int) {
	numRegions := perRow * regionRows
	hsize := histCache
	regionBuf := make([]histogram, numRegions)
	for r := range numRegions {
		regionBuf[r].counts = countsArena[r*hsize : (r+1)*hsize]
	}
	all := newHistogram(0)
	for r := range numRegions {
		all.merge(&regionBuf[r])
	}
	par.Do(par.Workers(numRegions+1), numRegions+1, func(i int) {
		if i == numRegions {
			all.updateCost()
			return
		}
		regionBuf[i].updateCost()
	})
	groups := make([]*histogram, 0, numRegions)
	index := make([]uint32, numRegions)
	for r := range numRegions {
		if !regionBuf[r].empty() {
			index[r] = uint32(len(groups))
			groups = append(groups, &regionBuf[r])
		}
	}
	if len(groups) > 1 {
		sum := float32(numRegions)*8 + 64
		for _, g := range groups {
			sum += g.cost
		}
		if sum < all.cost {
			img := make([]uint32, numRegions)
			for i, k := range index {
				img[i] = black | k<<8
			}
			w.put(1, 1)
			w.put(uint32(fastRegionBits-2), 3)
			e.putImage(w, img, perRow, regionRows)
			prepared := make([][5]preparedCode, len(groups))
			par.Do(par.Workers(len(groups)), len(groups), func(i int) {
				g := groups[i]
				for k, part := range [5]int{4, 0, 1, 2, 3} {
					prepared[i][k] = prepareCodeFast(g.part(part))
				}
			})
			codes := make([]*codeSet, len(groups))
			for i := range groups {
				c := new(codeSet)
				for k, part := range [5]int{4, 0, 1, 2, 3} {
					c[part] = prepared[i][k].write(w)
				}
				codes[i] = c
			}
			if len(spans) <= 1 || par.Workers(len(spans)) <= 1 {
				writeTokensMultiFlat(w, codes, index, tokens, width, fastRegionBits, perRow, 0, 0)
				return
			}
			partWriters := make([]bitWriter, len(spans))
			par.Do(par.Workers(len(spans)), len(spans), func(ci int) {
				sp := spans[ci]
				if sp.from >= sp.to {
					return
				}
				pw := &partWriters[ci]
				pw.buf = make([]byte, 0, max((sp.to-sp.from)*2+64, 256))
				writeTokensMultiFlat(pw, codes, index, tokens[sp.from:sp.to], width, fastRegionBits, perRow, sp.x, sp.y)
			})
			totalBytes := 0
			for i := range partWriters {
				totalBytes += len(partWriters[i].buf)
			}
			if cap(w.buf)-len(w.buf) < totalBytes+32 {
				grown := make([]byte, len(w.buf), len(w.buf)+totalBytes+64)
				copy(grown, w.buf)
				w.buf = grown
			}
			for i := range partWriters {
				w.appendWriter(&partWriters[i])
			}
			return
		}
	}
	w.put(0, 1)
	codes := putCodesFast(w, all)
	writeTokensParallel(w, codes, tokens)
}

// putMainImageFast encodes EffortFast tokens using coarse 256x256 (or 512x512)
// direct regions without clustering, splitting tokens evenly across all cores
// for both histogram accumulation and flat bitstream writing.
func (e *encoder) putMainImageFast(w *bitWriter, tokens []token, width, cacheBits int) {
	fastRegionBits := 6
	for fastRegionBits < 9 && tiles(width, fastRegionBits)*tiles(e.height, fastRegionBits) > 16 {
		fastRegionBits++
	}
	perRow := tiles(width, fastRegionBits)
	regionRows := tiles(e.height, fastRegionBits)
	numRegions := perRow * regionRows
	if numRegions <= 1 || numRegions > 16 || len(tokens) < 4096 {
		all := countTokens(tokens, cacheBits)
		w.put(0, 1)
		codes := putCodes(w, all)
		writeTokensParallel(w, codes, tokens)
		return
	}

	workers := par.Workers(max(len(tokens)/16384, 1))
	type tokSlice struct {
		from, to int
		x, y     int
	}
	var slicesMeta []tokSlice
	hsize := histogramSize(cacheBits)
	countsArenaBuf := acquireUint32s(numRegions * hsize)
	defer releaseUint32s(countsArenaBuf)
	countsArena := *countsArenaBuf
	clear(countsArena)

	if workers <= 1 && par.Workers(regionRows) <= 1 {
		regionSize := 1 << fastRegionBits
		regionMask := regionSize - 1
		x, y := 0, 0
		var c []uint32
		regEnd := -1
		for _, t := range tokens {
			if x >= regEnd {
				for x >= width {
					x -= width
					y++
				}
				r := (y>>fastRegionBits)*perRow + (x >> fastRegionBits)
				c = countsArena[r*hsize : (r+1)*hsize]
				regEnd = min((x&^regionMask)+regionSize, width)
			}
			switch {
			case t.n == 0:
				_ = c[histCache-1]
				c[histRed+t.v>>16&255]++
				c[histBlue+t.v&255]++
				c[histAlpha+t.v>>24]++
				c[histGreen+t.v>>8&255]++
				x++
			case t.n < 0:
				c[histCache+t.v]++
				x++
			default:
				c[histGreen+numLiterals+int(prefixSym[(t.n-1)&(maxMatch-1)])]++
				c[histDist+prefixSymbol(int(t.v))]++
				x += int(t.n)
			}
		}
	} else {
		slicesMeta = make([]tokSlice, workers)
		for wi := range workers {
			slicesMeta[wi].from = wi * len(tokens) / workers
			slicesMeta[wi].to = (wi + 1) * len(tokens) / workers
		}
		bandSpans := make([]tokSlice, regionRows)
		for b := range bandSpans {
			bandSpans[b].from = -1
		}
		// Single linear pass records both band-row boundaries (for zero-merge
		// histogram counting) and worker-slice boundaries (for full-core coding).
		bandPixels := width << fastRegionBits
		nextBandPos := bandPixels
		curBand := 0
		bandSpans[0] = tokSlice{from: 0, to: len(tokens), x: 0, y: 0}
		pos := 0
		nextW := 1
		for idx, t := range tokens {
			for nextW < workers && idx == slicesMeta[nextW].from {
				y := pos / width
				slicesMeta[nextW].x = pos - y*width
				slicesMeta[nextW].y = y
				nextW++
			}
			if pos >= nextBandPos {
				band := pos / bandPixels
				bandSpans[curBand].to = idx
				y := pos / width
				bandSpans[band] = tokSlice{from: idx, to: len(tokens), x: pos - y*width, y: y}
				curBand = band
				nextBandPos = (band + 1) * bandPixels
			}
			if t.n <= 0 {
				pos++
			} else {
				pos += int(t.n)
			}
		}
		for ; nextW < workers; nextW++ {
			y := pos / width
			slicesMeta[nextW].x = pos - y*width
			slicesMeta[nextW].y = y
		}
		bandSpans[curBand].to = len(tokens)

		par.Do(par.Workers(regionRows), regionRows, func(band int) {
			sp := bandSpans[band]
			if sp.from < 0 || sp.from >= sp.to {
				return
			}
			rowBase := band * perRow
			x, y := sp.x, sp.y
			for _, t := range tokens[sp.from:sp.to] {
				r := rowBase + x>>fastRegionBits
				c := countsArena[r*hsize : (r+1)*hsize]
				switch {
				case t.n == 0:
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
				if t.n <= 0 {
					x++
					if x >= width {
						x -= width
						y++
						if y>>fastRegionBits != band {
							rowBase = (y >> fastRegionBits) * perRow
						}
					}
				} else {
					x += int(t.n)
					for x >= width {
						x -= width
						y++
					}
					if y>>fastRegionBits != band {
						rowBase = (y >> fastRegionBits) * perRow
					}
				}
			}
		})
	}

	regionBuf := make([]histogram, numRegions)
	for r := range numRegions {
		regionBuf[r].counts = countsArena[r*hsize : (r+1)*hsize]
	}

	all := newHistogram(cacheBits)
	for r := range numRegions {
		all.merge(&regionBuf[r])
	}
	par.Do(par.Workers(numRegions+1), numRegions+1, func(i int) {
		if i == numRegions {
			all.updateCost()
			return
		}
		regionBuf[i].updateCost()
	})

	groups := make([]*histogram, 0, numRegions)
	index := make([]uint32, numRegions)
	for r := range numRegions {
		if !regionBuf[r].empty() {
			index[r] = uint32(len(groups))
			groups = append(groups, &regionBuf[r])
		}
	}
	if len(groups) > 1 {
		sum := float32(numRegions)*8 + 64
		for _, g := range groups {
			sum += g.cost
		}
		if sum < all.cost {
			img := make([]uint32, numRegions)
			for i, k := range index {
				img[i] = black | k<<8
			}
			w.put(1, 1)
			w.put(uint32(fastRegionBits-2), 3)
			e.putImage(w, img, perRow, regionRows)
			prepared := make([][5]preparedCode, len(groups))
			par.Do(par.Workers(len(groups)), len(groups), func(i int) {
				g := groups[i]
				for k, part := range [5]int{4, 0, 1, 2, 3} {
					prepared[i][k] = prepareCodeFast(g.part(part))
				}
			})
			codes := make([]*codeSet, len(groups))
			for i := range groups {
				c := new(codeSet)
				for k, part := range [5]int{4, 0, 1, 2, 3} {
					c[part] = prepared[i][k].write(w)
				}
				codes[i] = c
			}
			if workers <= 1 {
				writeTokensMultiFlat(w, codes, index, tokens, width, fastRegionBits, perRow, 0, 0)
				return
			}
			partWriters := make([]bitWriter, workers)
			par.Do(workers, workers, func(wi int) {
				sm := slicesMeta[wi]
				if sm.from >= sm.to {
					return
				}
				dst := make([]byte, max((sm.to-sm.from)*2+64, 256))
				off, limit := 0, len(dst)-16
				var bits uint64
				var n uint
				x, y := sm.x, sm.y
				for _, t := range tokens[sm.from:sm.to] {
					if off > limit {
						dst = growFlat(dst, off)
						limit = len(dst) - 16
					}
					off, bits, n = codes[index[y>>fastRegionBits*perRow+x>>fastRegionBits]].writeTokenFlat(dst, off, bits, n, t)
					if t.n <= 0 {
						x++
						if x >= width {
							x -= width
							y++
						}
					} else {
						x += int(t.n)
						for x >= width {
							x -= width
							y++
						}
					}
				}
				partWriters[wi] = bitWriter{buf: dst[:off], bits: bits, n: n}
			})
			totalBytes := 0
			for i := range partWriters {
				totalBytes += len(partWriters[i].buf)
			}
			if cap(w.buf)-len(w.buf) < totalBytes+32 {
				grown := make([]byte, len(w.buf), len(w.buf)+totalBytes+64)
				copy(grown, w.buf)
				w.buf = grown
			}
			for i := range partWriters {
				w.appendWriter(&partWriters[i])
			}
			return
		}
	}

	w.put(0, 1)
	codes := putCodes(w, all)
	writeTokensParallel(w, codes, tokens)
}

func isZeroCode(c codeWords) bool {
	for _, v := range c {
		if v != 0 {
			return false
		}
	}
	return true
}

func writeTokensFlat(w *bitWriter, codes *codeSet, tokens []token) {
	off := len(w.buf)
	need := off + len(tokens) + 64
	if cap(w.buf) < need {
		grown := make([]byte, off, max(cap(w.buf)*2, need))
		copy(grown, w.buf)
		w.buf = grown
	}
	dst := w.buf[:cap(w.buf)]
	limit := len(dst) - 16
	bits, n := w.bits, w.n
	if n >= 8 {
		binary.LittleEndian.PutUint64(dst[off:], bits)
		b := n >> 3
		off += int(b)
		bits >>= (b << 3) & 63
		n &= 7
	}
	cGreen := codes[4]
	cGreen256 := (*[256]uint32)(cGreen[:256])
	cRed := (*[256]uint32)(codes[0][:256])
	cBlue := (*[256]uint32)(codes[1][:256])
	if isZeroCode(codes[2]) {
		for _, t := range tokens {
			if off > limit {
				dst = growFlat(dst, off)
				limit = len(dst) - 16
			}
			switch {
			case t.n == 0:
				v0 := cGreen256[t.v>>8&255]
				v1 := cRed[t.v>>16&255]
				v2 := cBlue[t.v&255]
				bits |= uint64(v0>>16) << (n & 63)
				n += uint(v0 & 0xffff)
				bits |= uint64(v1>>16) << (n & 63)
				n += uint(v1 & 0xffff)
				bits |= uint64(v2>>16) << (n & 63)
				n += uint(v2 & 0xffff)
				binary.LittleEndian.PutUint64(dst[off:], bits)
				b := n >> 3
				off += int(b)
				bits >>= (b << 3) & 63
				n &= 7
			case t.n < 0:
				v0 := cGreen[numLiterals+numLengthCodes+int(t.v)]
				bits |= uint64(v0>>16) << (n & 63)
				n += uint(v0 & 0xffff)
				binary.LittleEndian.PutUint64(dst[off:], bits)
				b := n >> 3
				off += int(b)
				bits >>= (b << 3) & 63
				n &= 7
			default:
				off, bits, n = codes.writeMatchFlat(dst, off, bits, n, t)
			}
		}
		w.buf, w.bits, w.n = dst[:off], bits, n
		return
	}
	cAlpha := (*[256]uint32)(codes[2][:256])
	for _, t := range tokens {
		if off > limit {
			dst = growFlat(dst, off)
			limit = len(dst) - 16
		}
		switch {
		case t.n == 0:
			v0 := cGreen256[t.v>>8&255]
			v1 := cRed[t.v>>16&255]
			bits |= uint64(v0>>16) << (n & 63)
			n += uint(v0 & 0xffff)
			bits |= uint64(v1>>16) << (n & 63)
			n += uint(v1 & 0xffff)
			binary.LittleEndian.PutUint64(dst[off:], bits)
			b := n >> 3
			off += int(b)
			bits >>= (b << 3) & 63
			n &= 7
			v2 := cBlue[t.v&255]
			v3 := cAlpha[t.v>>24]
			bits |= uint64(v2>>16) << (n & 63)
			n += uint(v2 & 0xffff)
			bits |= uint64(v3>>16) << (n & 63)
			n += uint(v3 & 0xffff)
			binary.LittleEndian.PutUint64(dst[off:], bits)
			b = n >> 3
			off += int(b)
			bits >>= (b << 3) & 63
			n &= 7
		case t.n < 0:
			v0 := cGreen[numLiterals+numLengthCodes+int(t.v)]
			bits |= uint64(v0>>16) << (n & 63)
			n += uint(v0 & 0xffff)
			binary.LittleEndian.PutUint64(dst[off:], bits)
			b := n >> 3
			off += int(b)
			bits >>= (b << 3) & 63
			n &= 7
		default:
			off, bits, n = codes.writeMatchFlat(dst, off, bits, n, t)
		}
	}
	w.buf, w.bits, w.n = dst[:off], bits, n
}

func writeTokensParallel(w *bitWriter, codes *codeSet, tokens []token) {
	workers := par.Workers(max(len(tokens)/16384, 1))
	if workers <= 1 {
		writeTokensFlat(w, codes, tokens)
		return
	}
	partWriters := make([]bitWriter, workers)
	par.Do(workers, workers, func(wi int) {
		from := wi * len(tokens) / workers
		to := (wi + 1) * len(tokens) / workers
		if from >= to {
			return
		}
		pw := &partWriters[wi]
		pw.buf = make([]byte, 0, max((to-from)*2+64, 256))
		writeTokensFlat(pw, codes, tokens[from:to])
	})
	totalBytes := 0
	for i := range partWriters {
		totalBytes += len(partWriters[i].buf)
	}
	if cap(w.buf)-len(w.buf) < totalBytes+32 {
		grown := make([]byte, len(w.buf), len(w.buf)+totalBytes+64)
		copy(grown, w.buf)
		w.buf = grown
	}
	for i := range partWriters {
		w.appendWriter(&partWriters[i])
	}
}

func writeTokensMultiFlat(w *bitWriter, codes []*codeSet, index []uint32, tokens []token, width, regionBits, perRow, x, y int) {
	off := len(w.buf)
	need := off + len(tokens) + 64
	if cap(w.buf) < need {
		grown := make([]byte, off, max(cap(w.buf)*2, need))
		copy(grown, w.buf)
		w.buf = grown
	}
	dst := w.buf[:cap(w.buf)]
	limit := len(dst) - 16
	bits, n := w.bits, w.n
	if n >= 8 {
		binary.LittleEndian.PutUint64(dst[off:], bits)
		b := n >> 3
		off += int(b)
		bits >>= (b << 3) & 63
		n &= 7
	}
	allOpaque := true
	for _, c := range codes {
		if !isZeroCode(c[2]) {
			allOpaque = false
			break
		}
	}
	regionSize := 1 << regionBits
	regionMask := regionSize - 1
	var cs *codeSet
	var cGreen codeWords
	var cGreen256, cRed, cBlue, cAlpha *[256]uint32
	csEnd := -1
	if allOpaque {
		for i := 0; i < len(tokens); i++ {
			t := tokens[i]
			if x >= csEnd {
				for x >= width {
					x -= width
					y++
				}
				cs = codes[index[(y>>regionBits)*perRow+(x>>regionBits)]]
				cGreen = cs[4]
				cGreen256 = (*[256]uint32)(cGreen[:256])
				cRed = (*[256]uint32)(cs[0][:256])
				cBlue = (*[256]uint32)(cs[1][:256])
				csEnd = min((x&^regionMask)+regionSize, width)
			}
			if off > limit {
				dst = growFlat(dst, off)
				limit = len(dst) - 16
			}
			switch {
			case t.n == 0:
				if fewRegisters && i+4 <= len(tokens) && tokens[i+1].n|tokens[i+2].n|tokens[i+3].n == 0 {
					var k int
					k, off, bits, n = writeLiterals(dst, tokens[i:min(len(tokens), i+csEnd-x)], cGreen256, cRed, cBlue, off, bits, n)
					x += k
					i += k - 1
					continue
				}
				v0 := cGreen256[t.v>>8&255]
				v1 := cRed[t.v>>16&255]
				v2 := cBlue[t.v&255]
				bits |= uint64(v0>>16) << (n & 63)
				n += uint(v0 & 0xffff)
				bits |= uint64(v1>>16) << (n & 63)
				n += uint(v1 & 0xffff)
				bits |= uint64(v2>>16) << (n & 63)
				n += uint(v2 & 0xffff)
				binary.LittleEndian.PutUint64(dst[off:], bits)
				b := n >> 3
				off += int(b)
				bits >>= (b << 3) & 63
				n &= 7
				x++
			case t.n < 0:
				v0 := cGreen[numLiterals+numLengthCodes+int(t.v)]
				bits |= uint64(v0>>16) << (n & 63)
				n += uint(v0 & 0xffff)
				binary.LittleEndian.PutUint64(dst[off:], bits)
				b := n >> 3
				off += int(b)
				bits >>= (b << 3) & 63
				n &= 7
				x++
			default:
				off, bits, n = cs.writeMatchFlat(dst, off, bits, n, t)
				x += int(t.n)
			}
		}
		w.buf, w.bits, w.n = dst[:off], bits, n
		return
	}
	for i := 0; i < len(tokens); i++ {
		t := tokens[i]
		if x >= csEnd {
			for x >= width {
				x -= width
				y++
			}
			cs = codes[index[(y>>regionBits)*perRow+(x>>regionBits)]]
			cGreen = cs[4]
			cGreen256 = (*[256]uint32)(cGreen[:256])
			cRed = (*[256]uint32)(cs[0][:256])
			cBlue = (*[256]uint32)(cs[1][:256])
			cAlpha = (*[256]uint32)(cs[2][:256])
			csEnd = min((x&^regionMask)+regionSize, width)
		}
		if off > limit {
			dst = growFlat(dst, off)
			limit = len(dst) - 16
		}
		switch {
		case t.n == 0:
			if fewRegisters && i+4 <= len(tokens) && tokens[i+1].n|tokens[i+2].n|tokens[i+3].n == 0 {
				var k int
				k, off, bits, n = writeLiteralsAlpha(dst, tokens[i:min(len(tokens), i+csEnd-x)], cGreen256, cRed, cBlue, cAlpha, off, bits, n)
				x += k
				i += k - 1
				continue
			}
			v0 := cGreen256[t.v>>8&255]
			v1 := cRed[t.v>>16&255]
			bits |= uint64(v0>>16) << (n & 63)
			n += uint(v0 & 0xffff)
			bits |= uint64(v1>>16) << (n & 63)
			n += uint(v1 & 0xffff)
			binary.LittleEndian.PutUint64(dst[off:], bits)
			b := n >> 3
			off += int(b)
			bits >>= (b << 3) & 63
			n &= 7
			v2 := cBlue[t.v&255]
			v3 := cAlpha[t.v>>24]
			bits |= uint64(v2>>16) << (n & 63)
			n += uint(v2 & 0xffff)
			bits |= uint64(v3>>16) << (n & 63)
			n += uint(v3 & 0xffff)
			binary.LittleEndian.PutUint64(dst[off:], bits)
			b = n >> 3
			off += int(b)
			bits >>= (b << 3) & 63
			n &= 7
			x++
		case t.n < 0:
			v0 := cGreen[numLiterals+numLengthCodes+int(t.v)]
			bits |= uint64(v0>>16) << (n & 63)
			n += uint(v0 & 0xffff)
			binary.LittleEndian.PutUint64(dst[off:], bits)
			b := n >> 3
			off += int(b)
			bits >>= (b << 3) & 63
			n &= 7
			x++
		default:
			off, bits, n = cs.writeMatchFlat(dst, off, bits, n, t)
			x += int(t.n)
		}
	}
	w.buf, w.bits, w.n = dst[:off], bits, n
}

// fewRegisters is whether the loop for all tokens keeps many variables in memory.
// Elsewhere, calls for short runs of literals take longer than they save.
const fewRegisters = runtime.GOARCH == "amd64" || runtime.GOARCH == "386"

// writeLiterals writes the opaque pixels before the first other token, or fewer if
// the buffer is almost full, and returns how many. It is apart from the loop for all
// tokens so that its variables stay in registers.
//
//go:noinline
func writeLiterals(dst []byte, tokens []token, green, red, blue *[256]uint32, off int, bits uint64, n uint) (int, int, uint64, uint) {
	for i, t := range tokens {
		if t.n != 0 || off+8 > len(dst) {
			return i, off, bits, n
		}
		v := green[t.v>>8&255]
		bits |= uint64(v>>16) << (n & 63)
		n += uint(v & 0xffff)
		v = red[t.v>>16&255]
		bits |= uint64(v>>16) << (n & 63)
		n += uint(v & 0xffff)
		v = blue[t.v&255]
		bits |= uint64(v>>16) << (n & 63)
		n += uint(v & 0xffff)
		binary.LittleEndian.PutUint64(dst[off:], bits)
		off += int(n >> 3)
		bits >>= n & 56
		n &= 7
	}
	return len(tokens), off, bits, n
}

// writeLiteralsAlpha is writeLiterals for pixels that are not all opaque.
//
//go:noinline
func writeLiteralsAlpha(dst []byte, tokens []token, green, red, blue, alpha *[256]uint32, off int, bits uint64, n uint) (int, int, uint64, uint) {
	for i, t := range tokens {
		if t.n != 0 || off+16 > len(dst) {
			return i, off, bits, n
		}
		v := green[t.v>>8&255]
		bits |= uint64(v>>16) << (n & 63)
		n += uint(v & 0xffff)
		v = red[t.v>>16&255]
		bits |= uint64(v>>16) << (n & 63)
		n += uint(v & 0xffff)
		binary.LittleEndian.PutUint64(dst[off:], bits)
		off += int(n >> 3)
		bits >>= n & 56
		n &= 7
		v = blue[t.v&255]
		bits |= uint64(v>>16) << (n & 63)
		n += uint(v & 0xffff)
		v = alpha[t.v>>24]
		bits |= uint64(v>>16) << (n & 63)
		n += uint(v & 0xffff)
		binary.LittleEndian.PutUint64(dst[off:], bits)
		off += int(n >> 3)
		bits >>= n & 56
		n &= 7
	}
	return len(tokens), off, bits, n
}

func (c *codeSet) writeMatchFlat(dst []byte, off int, bits uint64, n uint, t token) (int, uint64, uint) {
	pl := prefixPacked[(t.n-1)&(maxMatch-1)]
	v0 := c[4][numLiterals+int(pl&0xff)]
	bits |= uint64(v0>>16) << (n & 63)
	n += uint(v0 & 0xffff)
	bits |= uint64(pl>>16) << (n & 63)
	n += uint((pl >> 8) & 0xff)
	binary.LittleEndian.PutUint64(dst[off:], bits)
	b := n >> 3
	off += int(b)
	bits >>= (b << 3) & 63
	n &= 7
	var ds, deb int
	var dextra uint32
	if uint(t.v-1) < maxMatch {
		pd := prefixPacked[t.v-1]
		ds, deb, dextra = int(pd&0xff), int((pd>>8)&0xff), pd>>16
	} else {
		ds, deb, dextra = prefixCode(int(t.v))
	}
	v1 := c[3][ds]
	bits |= uint64(v1>>16) << (n & 63)
	n += uint(v1 & 0xffff)
	bits |= uint64(dextra) << (n & 63)
	n += uint(deb)
	binary.LittleEndian.PutUint64(dst[off:], bits)
	b = n >> 3
	off += int(b)
	bits >>= (b << 3) & 63
	n &= 7
	return off, bits, n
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

func putCodesFast(w *bitWriter, h *histogram) *codeSet {
	c := new(codeSet)
	for _, i := range [5]int{4, 0, 1, 2, 3} {
		p := prepareCodeFast(h.part(i))
		c[i] = p.write(w)
	}
	return c
}

func (c *codeSet) put(w *bitWriter, t token) {
	w.buf, w.bits, w.n = c.writeToken(w.buf, w.bits, w.n, t)
}

// writeTokenFlat writes one token into dst starting at off, assuming at least
// 16 bytes remain in dst[off:].
func (c *codeSet) writeTokenFlat(dst []byte, off int, bits uint64, n uint, t token) (int, uint64, uint) {
	switch {
	case t.n == 0:
		v0 := c[4][t.v>>8&255]
		bits |= uint64(v0>>16) << (n & 63)
		n += uint(v0 & 0xffff)
		v1 := c[0][t.v>>16&255]
		bits |= uint64(v1>>16) << (n & 63)
		n += uint(v1 & 0xffff)
		if n >= 32 {
			binary.LittleEndian.PutUint32(dst[off:], uint32(bits))
			off += 4
			bits >>= 32
			n -= 32
		}
		v2 := c[1][t.v&255]
		bits |= uint64(v2>>16) << (n & 63)
		n += uint(v2 & 0xffff)
		v3 := c[2][t.v>>24]
		bits |= uint64(v3>>16) << (n & 63)
		n += uint(v3 & 0xffff)
		if n >= 32 {
			binary.LittleEndian.PutUint32(dst[off:], uint32(bits))
			off += 4
			bits >>= 32
			n -= 32
		}
	case t.n < 0:
		v0 := c[4][numLiterals+numLengthCodes+int(t.v)]
		bits |= uint64(v0>>16) << (n & 63)
		n += uint(v0 & 0xffff)
		if n >= 32 {
			binary.LittleEndian.PutUint32(dst[off:], uint32(bits))
			off += 4
			bits >>= 32
			n -= 32
		}
	default:
		pl := prefixPacked[(t.n-1)&(maxMatch-1)]
		v0 := c[4][numLiterals+int(pl&0xff)]
		bits |= uint64(v0>>16) << (n & 63)
		n += uint(v0 & 0xffff)
		bits |= uint64(pl>>16) << (n & 63)
		n += uint((pl >> 8) & 0xff)
		if n >= 32 {
			binary.LittleEndian.PutUint32(dst[off:], uint32(bits))
			off += 4
			bits >>= 32
			n -= 32
		}
		var ds, deb int
		var dextra uint32
		if uint(t.v-1) < maxMatch {
			pd := prefixPacked[t.v-1]
			ds, deb, dextra = int(pd&0xff), int((pd>>8)&0xff), pd>>16
		} else {
			ds, deb, dextra = prefixCode(int(t.v))
		}
		v1 := c[3][ds]
		bits |= uint64(v1>>16) << (n & 63)
		n += uint(v1 & 0xffff)
		if n >= 32 {
			binary.LittleEndian.PutUint32(dst[off:], uint32(bits))
			off += 4
			bits >>= 32
			n -= 32
		}
		bits |= uint64(dextra) << (n & 63)
		n += uint(deb)
		if n >= 32 {
			binary.LittleEndian.PutUint32(dst[off:], uint32(bits))
			off += 4
			bits >>= 32
			n -= 32
		}
	}
	return off, bits, n
}

func (c *codeSet) writeToken(buf []byte, bits uint64, n uint, t token) ([]byte, uint64, uint) {
	switch {
	case t.n == 0:
		v0 := c[4][t.v>>8&255]
		bits |= uint64(v0>>16) << n
		n += uint(v0 & 0xffff)
		v1 := c[0][t.v>>16&255]
		bits |= uint64(v1>>16) << n
		n += uint(v1 & 0xffff)
		if n >= 32 {
			buf = binary.LittleEndian.AppendUint32(buf, uint32(bits))
			bits >>= 32
			n -= 32
		}
		v2 := c[1][t.v&255]
		bits |= uint64(v2>>16) << n
		n += uint(v2 & 0xffff)
		v3 := c[2][t.v>>24]
		bits |= uint64(v3>>16) << n
		n += uint(v3 & 0xffff)
		if n >= 32 {
			buf = binary.LittleEndian.AppendUint32(buf, uint32(bits))
			bits >>= 32
			n -= 32
		}
	case t.n < 0:
		v0 := c[4][numLiterals+numLengthCodes+int(t.v)]
		bits |= uint64(v0>>16) << n
		n += uint(v0 & 0xffff)
		if n >= 32 {
			buf = binary.LittleEndian.AppendUint32(buf, uint32(bits))
			bits >>= 32
			n -= 32
		}
	default:
		s, eb, extra := prefixCode(int(t.n))
		v0 := c[4][numLiterals+s]
		bits |= uint64(v0>>16) << n
		n += uint(v0 & 0xffff)
		bits |= uint64(extra) << n
		n += uint(eb)
		if n >= 32 {
			buf = binary.LittleEndian.AppendUint32(buf, uint32(bits))
			bits >>= 32
			n -= 32
		}
		s, eb, extra = prefixCode(int(t.v))
		v1 := c[3][s]
		bits |= uint64(v1>>16) << n
		n += uint(v1 & 0xffff)
		if n >= 32 {
			buf = binary.LittleEndian.AppendUint32(buf, uint32(bits))
			bits >>= 32
			n -= 32
		}
		bits |= uint64(extra) << n
		n += uint(eb)
		if n >= 32 {
			buf = binary.LittleEndian.AppendUint32(buf, uint32(bits))
			bits >>= 32
			n -= 32
		}
	}
	return buf, bits, n
}
