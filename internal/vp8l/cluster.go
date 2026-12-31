package vp8l

import (
	"github.com/akazwz/webp/internal/par"
)

// cluster groups the histograms of image regions so that sharing prefix codes
// saves more than it costs. It returns the merged histograms and the index of
// the one for each region.
func cluster(regions []*histogram, cacheBits, maxGroups int, skipMergeBest, refine bool) ([]*histogram, []uint32) {
	used := make([]*histogram, 0, len(regions))
	forEachBatch(len(regions), func(from, to int) {
		for _, h := range regions[from:to] {
			h.updateCost()
		}
	})
	for _, h := range regions {
		if !h.empty() {
			used = append(used, h)
		}
	}
	if len(used) == 0 {
		used = regions[:1]
	}
	groups, coarseBuf, coarseHistBuf, coarseSymBuf := coarse(used)
	defer func() {
		releaseUint32s(coarseBuf)
		releaseHistograms(coarseHistBuf)
		releaseSymbols(coarseSymBuf)
	}()
	groups = mergeRandomly(groups, maxGroups)
	if !skipMergeBest {
		groups = mergeBest(groups, maxGroups)
	}

	assign := func(centroids []*histogram, hint []uint32) ([]*histogram, []uint32) {
		index := make([]uint32, len(regions))
		merged := make([]*histogram, len(centroids))
		for i := range merged {
			merged[i] = newHistogram(cacheBits)
		}
		forEachBatch(len(regions), func(from, to int) {
			for i := from; i < to; i++ {
				h := regions[i]
				best := float32(maxCost)
				skip := -1
				if hint != nil {
					prev := hint[i]
					index[i] = prev
					if h.empty() {
						continue
					}
					g := centroids[prev]
					best = h.mergedCost(g, maxCost) - g.cost
					skip = int(prev)
				} else if i > from { // likely the same as its neighbor
					prev := index[i-1]
					index[i] = prev
					if h.empty() {
						continue
					}
					g := centroids[prev]
					best = h.mergedCost(g, maxCost) - g.cost
					skip = int(prev)
				}
				for k, g := range centroids {
					if k == skip {
						continue
					}
					if c := h.mergedCost(g, best+g.cost) - g.cost; c < best {
						best = c
						index[i] = uint32(k)
					}
				}
			}
		})
		for i, h := range regions {
			merged[index[i]].merge(h)
		}
		// Drop groups that lost all their regions.
		members := make([]int, len(centroids))
		for _, k := range index {
			members[k]++
		}
		kept := merged[:0]
		for k, n := range members {
			if n > 0 {
				members[k] = len(kept)
				kept = append(kept, merged[k])
			}
		}
		for i, k := range index {
			index[i] = uint32(members[k])
		}
		return kept, index
	}

	kept, index := assign(groups, nil)
	if refine && len(kept) > 1 {
		forEachBatch(len(kept), func(from, to int) {
			for _, g := range kept[from:to] {
				g.updateCost()
			}
		})
		oldCost := float32(0)
		for _, g := range kept {
			oldCost += g.cost
		}
		// One k-means reassignment pass on updated centroids.
		kept2, index2 := assign(kept, index)
		forEachBatch(len(kept2), func(from, to int) {
			for _, g := range kept2[from:to] {
				g.updateCost()
			}
		})
		newCost := float32(0)
		for _, g := range kept2 {
			newCost += g.cost
		}
		if newCost < oldCost {
			return kept2, index2
		}
	}
	return kept, index
}

const maxCost = 1e30

// forEachBatch calls f for batches of n histograms. Their size is fixed, so that
// results do not depend on the number of goroutines.
func forEachBatch(n int, f func(from, to int)) {
	const size = 64
	batches := (n + size - 1) / size
	par.Do(par.Workers(batches), batches, func(i int) { f(i*size, min((i+1)*size, n)) })
}

// coarse merges regions with similar costs per channel. The input histograms
// stay intact. Returned histograms share pooled counts, histogram, and symbol arenas.
func coarse(regions []*histogram) ([]*histogram, *[]uint32, *[]histogram, *[]symbolCount) {
	hsize := len(regions[0].counts)
	arenaBuf := acquireUint32s(len(regions) * hsize)
	countsArena := *arenaBuf
	histArenaBuf := acquireHistograms(len(regions))
	histBuf := *histArenaBuf
	symPerGroup := min(hsize, 512)
	symArenaBuf := acquireSymbols(len(regions) * symPerGroup)
	symArena := *symArenaBuf
	nextHist := 0
	clone := func(h *histogram) *histogram {
		c := &histBuf[nextHist]
		*c = *h
		dst := countsArena[nextHist*hsize : (nextHist+1)*hsize]
		copy(dst, h.counts)
		c.counts = dst
		ns := len(h.symbols)
		if ns <= symPerGroup {
			sdst := symArena[nextHist*symPerGroup : nextHist*symPerGroup+ns : (nextHist+1)*symPerGroup]
			copy(sdst, h.symbols)
			c.symbols = sdst
		} else {
			sdst := make([]symbolCount, ns, min(hsize, ns*2))
			copy(sdst, h.symbols)
			c.symbols = sdst
		}
		nextHist++
		return c
	}
	const bins = 4
	if len(regions) <= 2*bins*bins*bins {
		out := make([]*histogram, len(regions))
		for i, h := range regions {
			out[i] = clone(h)
		}
		return out, arenaBuf, histArenaBuf, symArenaBuf
	}
	channels := [3]int{0, 1, 4}
	var lo, hi [3]float32
	for k, c := range channels {
		lo[k] = maxCost
		for _, h := range regions {
			lo[k], hi[k] = min(lo[k], h.parts[c]), max(hi[k], h.parts[c])
		}
	}
	out := make([]*histogram, 0, len(regions))
	slots := make([]*histogram, bins*bins*bins)
	for _, h := range regions {
		bin := 0
		for k, c := range channels {
			b := 0
			if hi[k] > lo[k] {
				b = min(int((h.parts[c]-lo[k])/(hi[k]-lo[k])*bins), bins-1)
			}
			bin = bin*bins + b
		}
		g := slots[bin]
		if g != nil {
			// Merge if that costs little.
			limit := g.cost + h.cost
			if c := g.mergedCost(h, limit); c < limit {
				g.merge(h)
				g.updateCost()
				continue
			}
		}
		g = clone(h)
		slots[bin] = g
		out = append(out, g)
	}
	return out, arenaBuf, histArenaBuf, symArenaBuf
}

const maxTries = 32

// mergeRandomly reduces the number of groups by merging the best of a few
// randomly chosen pairs at a time.
func mergeRandomly(groups []*histogram, maxGroups int) []*histogram {
	seed := uint32(1)
	random := func(n int) int {
		seed = seed*48271 + 11
		return int(uint64(seed) * uint64(n) >> 32)
	}
	failures := 0
	for len(groups) > maxGroups && failures < len(groups)/2 {
		bestA, bestB, bestSaving := 0, 0, float32(0)
		for range min(len(groups)/2, maxTries) {
			a, b := random(len(groups)), random(len(groups)-1)
			if b >= a {
				b++
			}
			g, h := groups[a], groups[b]
			sum := g.cost + h.cost
			if s := sum - g.mergedCost(h, sum-bestSaving); s > bestSaving {
				bestA, bestB, bestSaving = a, b, s
			}
		}
		if bestSaving == 0 {
			failures++
			continue
		}
		failures = 0
		groups[bestA].merge(groups[bestB])
		groups[bestA].updateCost()
		groups[bestB] = groups[len(groups)-1]
		groups = groups[:len(groups)-1]
	}
	return groups
}

// mergeBest repeatedly merges the pair of groups that saves most.
func mergeBest(groups []*histogram, maxGroups int) []*histogram {
	n := len(groups)
	if n > min(4*maxGroups, 192) || n < 2 {
		return groups
	}
	savings := make([]float32, n*n) // for a < b
	bestPartner := make([]int, n)
	bestGain := make([]float32, n)
	compare := func(a, b int) float32 {
		if a > b {
			a, b = b, a
		}
		sum := groups[a].cost + groups[b].cost
		s := sum - groups[a].mergedCost(groups[b], sum)
		savings[a*n+b] = s
		return s
	}
	par.Do(par.Workers(n/8), n, func(a int) {
		bp, bg := -1, float32(0)
		for b := a + 1; b < n; b++ {
			if s := compare(a, b); s > bg {
				bp, bg = b, s
			}
		}
		bestPartner[a], bestGain[a] = bp, bg
	})
	recomputeRow := func(a int) {
		bp, bg := -1, float32(0)
		row := savings[a*n : (a+1)*n]
		for b := a + 1; b < n; b++ {
			if groups[b] != nil && row[b] > bg {
				bp, bg = b, row[b]
			}
		}
		bestPartner[a], bestGain[a] = bp, bg
	}
	for {
		bestA, bestB, best := 0, 0, float32(0)
		for a, g := range groups {
			if g != nil && bestGain[a] > best {
				bestA, bestB, best = a, bestPartner[a], bestGain[a]
			}
		}
		if best <= 0 {
			break
		}
		groups[bestA].merge(groups[bestB])
		groups[bestA].updateCost()
		groups[bestB] = nil
		bestGain[bestB] = 0
		for k, g := range groups {
			if g == nil || k == bestA {
				continue
			}
			s := compare(bestA, k)
			if k < bestA {
				if bestPartner[k] == bestA || bestPartner[k] == bestB {
					recomputeRow(k)
				} else if s > bestGain[k] {
					bestPartner[k], bestGain[k] = bestA, s
				}
			}
		}
		recomputeRow(bestA)
		for k := 0; k < bestB; k++ {
			if groups[k] != nil && bestPartner[k] == bestB {
				recomputeRow(k)
			}
		}
	}
	kept := groups[:0]
	for _, g := range groups {
		if g != nil {
			kept = append(kept, g)
		}
	}
	return kept
}
