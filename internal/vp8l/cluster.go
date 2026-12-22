package vp8l

import (
	"slices"

	"github.com/akazwz/webp/internal/par"
)

// cluster groups the histograms of image regions so that sharing prefix codes
// saves more than it costs. It returns the merged histograms and the index of
// the one for each region.
func cluster(regions []*histogram, cacheBits int) ([]*histogram, []uint32) {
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
	groups := coarse(used)
	groups = mergeRandomly(groups)
	groups = mergeBest(groups)

	// Assign each region to the group that suits it best.
	index := make([]uint32, len(regions))
	merged := make([]*histogram, len(groups))
	for i := range merged {
		merged[i] = newHistogram(cacheBits)
	}
	forEachBatch(len(regions), func(from, to int) {
		for i := from; i < to; i++ {
			h := regions[i]
			best := float32(maxCost)
			if i > from { // likely the same as its neighbor
				index[i] = index[i-1]
				if h.empty() {
					continue
				}
				g := groups[index[i]]
				best = h.mergedCost(g, maxCost) - g.cost
			}
			for k, g := range groups {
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
	members := make([]int, len(groups))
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

const maxCost = 1e30

// forEachBatch calls f for batches of n histograms. Their size is fixed, so that
// results do not depend on the number of goroutines.
func forEachBatch(n int, f func(from, to int)) {
	const size = 64
	batches := (n + size - 1) / size
	par.Do(par.Workers(batches), batches, func(i int) { f(i*size, min((i+1)*size, n)) })
}

// coarse merges regions with similar costs per channel. The input histograms
// stay intact.
func coarse(regions []*histogram) []*histogram {
	clone := func(h *histogram) *histogram {
		c := *h
		c.counts = slices.Clone(h.counts)
		c.symbols = slices.Clone(h.symbols)
		return &c
	}
	const bins = 4
	if len(regions) <= 2*bins*bins*bins {
		out := make([]*histogram, len(regions))
		for i, h := range regions {
			out[i] = clone(h)
		}
		return out
	}
	channels := [3]int{0, 1, 4}
	var lo, hi [3]float32
	for k, c := range channels {
		lo[k] = maxCost
		for _, h := range regions {
			lo[k], hi[k] = min(lo[k], h.parts[c]), max(hi[k], h.parts[c])
		}
	}
	var out []*histogram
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
	return out
}

const maxExhaustive = 100 // groups for which all pairs are compared

// mergeRandomly reduces the number of groups by merging the best of a few
// randomly chosen pairs at a time.
func mergeRandomly(groups []*histogram) []*histogram {
	seed := uint32(1)
	random := func(n int) int {
		seed = seed*48271 + 11
		return int(uint64(seed) * uint64(n) >> 32)
	}
	failures := 0
	for len(groups) > maxExhaustive && failures < len(groups)/2 {
		bestA, bestB, bestSaving := 0, 0, float32(0)
		for range len(groups) / 2 {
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
func mergeBest(groups []*histogram) []*histogram {
	n := len(groups)
	if n > 4*maxExhaustive {
		return groups
	}
	savings := make([]float32, n*n) // for a < b
	compare := func(a, b int) {
		if a > b {
			a, b = b, a
		}
		sum := groups[a].cost + groups[b].cost
		savings[a*n+b] = sum - groups[a].mergedCost(groups[b], sum)
	}
	par.Do(par.Workers(n/16), n, func(a int) {
		for b := a + 1; b < n; b++ {
			compare(a, b)
		}
	})
	for {
		bestA, bestB, best := 0, 0, float32(0)
		for a, g := range groups {
			if g == nil {
				continue
			}
			for b := a + 1; b < n; b++ {
				if groups[b] != nil && savings[a*n+b] > best {
					bestA, bestB, best = a, b, savings[a*n+b]
				}
			}
		}
		if best <= 0 {
			break
		}
		groups[bestA].merge(groups[bestB])
		groups[bestA].updateCost()
		groups[bestB] = nil
		for k, g := range groups {
			if g != nil && k != bestA {
				compare(bestA, k)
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
