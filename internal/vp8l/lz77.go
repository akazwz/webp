package vp8l

import (
	"math"
	"math/bits"
	"slices"
	"sync"

	"github.com/akazwz/webp/internal/par"
)

const (
	poolMinBucket = 12 // 4096 elements
	poolMaxBucket = 24 // 16M elements
	poolBuckets   = poolMaxBucket - poolMinBucket + 1
)

func poolBucket(n int) (int, int) {
	if n < 1<<poolMinBucket {
		return -1, n
	}
	b := bits.Len(uint(n - 1))
	if b > poolMaxBucket {
		return -1, n
	}
	return b - poolMinBucket, 1 << b
}

var (
	int32BufPools  [poolBuckets]sync.Pool
	uint32BufPools [poolBuckets]sync.Pool
	tokenBufPools  [poolBuckets]sync.Pool
	boolBufPools   [poolBuckets]sync.Pool
	symbolBufPools [poolBuckets]sync.Pool
	histBufPools   [poolBuckets]sync.Pool
)

func acquireSymbols(n int) *[]symbolCount {
	b, capNeed := poolBucket(n)
	if b >= 0 {
		if bp, ok := symbolBufPools[b].Get().(*[]symbolCount); ok && cap(*bp) >= n {
			*bp = (*bp)[:n]
			return bp
		}
	}
	s := make([]symbolCount, n, capNeed)
	return &s
}

func releaseSymbols(bp *[]symbolCount) {
	if bp == nil {
		return
	}
	b, capNeed := poolBucket(cap(*bp))
	if b >= 0 && cap(*bp) == capNeed {
		symbolBufPools[b].Put(bp)
	}
}

func acquireHistograms(n int) *[]histogram {
	b, capNeed := poolBucket(n)
	if b >= 0 {
		if bp, ok := histBufPools[b].Get().(*[]histogram); ok && cap(*bp) >= n {
			*bp = (*bp)[:n]
			return bp
		}
	}
	s := make([]histogram, n, capNeed)
	return &s
}

func releaseHistograms(bp *[]histogram) {
	if bp == nil {
		return
	}
	b, capNeed := poolBucket(cap(*bp))
	if b >= 0 && cap(*bp) == capNeed {
		clear(*bp)
		histBufPools[b].Put(bp)
	}
}

func acquireInt32s(n int) *[]int32 {
	b, capNeed := poolBucket(n)
	if b >= 0 {
		if bp, ok := int32BufPools[b].Get().(*[]int32); ok && cap(*bp) >= n {
			*bp = (*bp)[:n]
			return bp
		}
	}
	s := make([]int32, n, capNeed)
	return &s
}

func releaseInt32s(bp *[]int32) {
	if bp == nil {
		return
	}
	b, capNeed := poolBucket(cap(*bp))
	if b >= 0 && cap(*bp) == capNeed {
		int32BufPools[b].Put(bp)
	}
}

func acquireUint32s(n int) *[]uint32 {
	b, capNeed := poolBucket(n)
	if b >= 0 {
		if bp, ok := uint32BufPools[b].Get().(*[]uint32); ok && cap(*bp) >= n {
			*bp = (*bp)[:n]
			return bp
		}
	}
	s := make([]uint32, n, capNeed)
	return &s
}

func releaseUint32s(bp *[]uint32) {
	if bp == nil {
		return
	}
	b, capNeed := poolBucket(cap(*bp))
	if b >= 0 && cap(*bp) == capNeed {
		uint32BufPools[b].Put(bp)
	}
}

// tokenHint estimates how many tokens to make room for. Flat images have few.
func tokenHint(pix []uint32) int {
	n, changes := len(pix), 0
	for i := 1; i < n; i += 16 {
		if pix[i] != pix[i-1] {
			changes++
		}
	}
	if changes < n/256 {
		return n / 8
	}
	return n
}

func acquireTokens(capHint int) *[]token {
	b, capNeed := poolBucket(capHint)
	if b >= 0 {
		if bp, ok := tokenBufPools[b].Get().(*[]token); ok && cap(*bp) >= capHint {
			*bp = (*bp)[:0]
			return bp
		}
	}
	s := make([]token, 0, capNeed)
	return &s
}

func releaseTokens(bp *[]token) {
	if bp == nil {
		return
	}
	b, capNeed := poolBucket(cap(*bp))
	if b >= 0 && cap(*bp) == capNeed {
		*bp = (*bp)[:0]
		tokenBufPools[b].Put(bp)
	}
}

func acquireBools(n int) *[]bool {
	b, capNeed := poolBucket(n)
	if b >= 0 {
		if bp, ok := boolBufPools[b].Get().(*[]bool); ok && cap(*bp) >= n {
			*bp = (*bp)[:n]
			return bp
		}
	}
	s := make([]bool, n, capNeed)
	return &s
}

func releaseBools(bp *[]bool) {
	if bp == nil {
		return
	}
	b, capNeed := poolBucket(cap(*bp))
	if b >= 0 && cap(*bp) == capNeed {
		boolBufPools[b].Put(bp)
	}
}

type localHash struct {
	heads [1 << 15]int32
	chain [chunkSize]int32
}

var localHashPool sync.Pool

type fastHash struct {
	table [8192]int32
}

var fastHashPool sync.Pool

type optimalScratch struct {
	costs [chunkSize + 1]float32
	steps [chunkSize + 1]token
}

var optimalScratchPool sync.Pool

// A token is a literal pixel (n is zero), a color cache index (n is negative),
// or a copy of n pixels from distance code v.
type token struct {
	n int32
	v uint32
}

// matches holds the best earlier occurrence of the pixels at each position.
// In EffortBest, nearDist/nearLength additionally record the best cheap 2D
// spatial nearby match so optimal DP can trade off match length against
// distance cost.
type matches struct {
	dist, length               []int32
	distBuf, lengthBuf         *[]int32
	nearDist, nearLength       []int32
	nearDistBuf, nearLengthBuf *[]int32
}

func (m *matches) release() {
	releaseInt32s(m.distBuf)
	releaseInt32s(m.lengthBuf)
	releaseInt32s(m.nearDistBuf)
	releaseInt32s(m.nearLengthBuf)
	m.distBuf, m.lengthBuf = nil, nil
	m.nearDistBuf, m.nearLengthBuf = nil, nil
	m.dist, m.length = nil, nil
	m.nearDist, m.nearLength = nil, nil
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
	n := min(len(a), 32)
	s, t := a[:n], b[:n]
	i := 0
	for ; i+4 <= n; i += 4 {
		if s[i] != t[i] {
			return i
		}
		if s[i+1] != t[i+1] {
			return i + 1
		}
		if s[i+2] != t[i+2] {
			return i + 2
		}
		if s[i+3] != t[i+3] {
			return i + 3
		}
	}
	if i == 32 {
		return matchLong(a, b[:len(a)])
	}
	for ; i < n; i++ {
		if s[i] != t[i] {
			return i
		}
	}
	return n
}

// matchLong is matchLength where the first 32 pixels are equal.
func matchLong(a, b []uint32) int {
	i := 32
	for i+32 <= len(a) && *(*[32]uint32)(a[i:]) == *(*[32]uint32)(b[i:]) {
		i += 32
	}
	for i < len(a) && a[i] == b[i] {
		i++
	}
	return i
}

// findMatches follows up to depth candidates per position. For non-exhaustive
// searches on large images, each chunk builds its own L2-resident hash chain in
// parallel so hash construction scales across all cores.
func findMatches(pix []uint32, width, depth int) *matches {
	n := len(pix)
	db, lb := acquireInt32s(n), acquireInt32s(n)
	m := &matches{dist: *db, length: *lb, distBuf: db, lengthBuf: lb}
	if n < 3 {
		clear(m.dist)
		clear(m.length)
		return m
	}
	m.dist[0], m.length[0] = 0, 0
	m.dist[n-1], m.length[n-1] = 0, 0

	if depth <= 24 && n > chunkSize {
		const localHashBits = 15 // 32K entries = 128 KB, fits in per-core L2 cache
		const shift = uint(32 - localHashBits)
		chunks := (n + chunkSize - 1) / chunkSize
		workers := par.Workers(chunks)
		var mu sync.Mutex
		borrowed := make([]*localHash, 0, workers)
		par.Each(workers, chunks, func() func(int) {
			lh, _ := localHashPool.Get().(*localHash)
			if lh == nil {
				lh = new(localHash)
			}
			mu.Lock()
			borrowed = append(borrowed, lh)
			mu.Unlock()
			heads, chain := lh.heads[:], lh.chain[:]
			return func(ci int) {
				from := ci * chunkSize
				to := min((ci+1)*chunkSize, n)
				clear(heads)
				cEnd := min(to, n-1)
				if from < cEnd {
					p := pix[from : cEnd+1]
					mLen := cEnd - from
					p0, p1 := p[0], p[1]
					h0 := (p0*0xc6a4a793 + p1*0x5bd1e996) >> shift
					chain[0] = heads[h0] - 1
					heads[h0] = 1
					if mLen > 1 {
						pPrev1 := p0
						p0, p1 = p1, p[2]
						h1 := (p0*0xc6a4a793 + p1*0x5bd1e996) >> shift
						chain[1] = heads[h1] - 1
						heads[h1] = 2
						pPrev2 := pPrev1
						pPrev1 = p0
						for rel := 2; rel < mLen; rel++ {
							p0 = p1
							p1 = p[rel+1]
							if p0 == pPrev1 && p0 == pPrev2 && p0 == p1 {
								chain[rel] = -1
							} else {
								h := (p0*0xc6a4a793 + p1*0x5bd1e996) >> shift
								chain[rel] = heads[h] - 1
								heads[h] = int32(rel) + 1
							}
							pPrev2 = pPrev1
							pPrev1 = p0
						}
					}
				}
				m.searchLocal(pix, chain, width, depth, max(from, 1), cEnd, from)
			}
		})
		for _, lh := range borrowed {
			localHashPool.Put(lh)
		}
		return m
	}

	// Global chain for small images or exhaustive EffortBest.
	cb := acquireInt32s(n)
	defer releaseInt32s(cb)
	chain := *cb
	hashBits := min(bits.Len(uint(n)), maxHashBits)
	heads := make([]int32, 1<<hashBits) // plus one
	shift := uint(32 - hashBits)
	// Matches of two pixels do not pay if only green varies, but there are many.
	three := depth <= 24 && !slices.ContainsFunc(pix, func(p uint32) bool { return (p^pix[0])&^0xff00 != 0 })
	for i := 0; i+1 < n; i++ {
		p0 := pix[i]
		if i >= 2 && p0 == pix[i-1] && p0 == pix[i-2] && p0 == pix[i+1] {
			chain[i] = -1
			continue
		}
		h := p0*0xc6a4a793 + pix[i+1]*0x5bd1e996
		if three {
			h += pix[min(i+2, n-1)] * 0x2c1b3c6d
		}
		h >>= shift
		chain[i] = heads[h] - 1
		heads[h] = int32(i) + 1
	}

	forEachChunk(n, func(_, from, to int) {
		if n <= chunkSize {
			m.searchLocal(pix, chain, width, depth, max(from, 1), min(to, n-1), 0)
			return
		}
		m.search(pix, chain, width, depth, max(from, 1), min(to, n-1))
	})
	return m
}

// findMatchesBest builds a dual-track match set for EffortBest:
//  1. A near track probing the 16 cheapest 2D spatial offsets (distance codes
//     1..16), preserving short-distance matches of length >= 2.
//  2. A far track using a 3-pixel hash chain (eliminating 2-pixel collision
//     noise) with cost-aware scoring so deeper real matches are found much
//     faster than with a 2-pixel chain.
func findMatchesBest(pix []uint32, width int) *matches {
	n := len(pix)
	db, lb := acquireInt32s(n), acquireInt32s(n)
	ndb, nlb := acquireInt32s(n), acquireInt32s(n)
	m := &matches{
		dist: *db, length: *lb, distBuf: db, lengthBuf: lb,
		nearDist: *ndb, nearLength: *nlb, nearDistBuf: ndb, nearLengthBuf: nlb,
	}
	if n < 3 {
		clear(m.dist)
		clear(m.length)
		clear(m.nearDist)
		clear(m.nearLength)
		return m
	}
	m.dist[0], m.length[0], m.nearDist[0], m.nearLength[0] = 0, 0, 0, 0
	m.dist[n-1], m.length[n-1], m.nearDist[n-1], m.nearLength[n-1] = 0, 0, 0, 0

	// Build 3-pixel hash chain for far matches (length >= 3).
	cb := acquireInt32s(n)
	defer releaseInt32s(cb)
	chain := *cb
	hashBits := min(bits.Len(uint(n))+1, maxHashBits)
	hb := acquireInt32s(1 << hashBits)
	defer releaseInt32s(hb)
	heads := *hb
	clear(heads)
	shift := uint(32 - hashBits)
	if n > 2 {
		p0, p1, p2 := pix[0], pix[1], pix[2]
		h0 := (p0*0xc6a4a793 + p1*0x5bd1e996 + p2*0x1b873593) >> shift
		chain[0] = heads[h0] - 1
		heads[h0] = 1
		if n > 3 {
			pPrev1 := p0
			p0, p1, p2 = p1, p2, pix[3]
			h1 := (p0*0xc6a4a793 + p1*0x5bd1e996 + p2*0x1b873593) >> shift
			chain[1] = heads[h1] - 1
			heads[h1] = 2
			pPrev2 := pPrev1
			pPrev1 = p0
			for i := 2; i+2 < n; i++ {
				p0, p1, p2 = p1, p2, pix[i+2]
				if p0 == pPrev1 && p0 == pPrev2 && p0 == p1 {
					chain[i] = -1
				} else {
					h := (p0*0xc6a4a793 + p1*0x5bd1e996 + p2*0x1b873593) >> shift
					chain[i] = heads[h] - 1
					heads[h] = int32(i) + 1
				}
				pPrev2 = pPrev1
				pPrev1 = p0
			}
		}
	}
	chain[n-2] = -1
	chain[n-1] = -1

	// Unique 2D spatial nearby distances ordered by distance code (cheapest first).
	var nearDists [8]int
	nNear := 0
	for k := range 8 {
		d := distanceFromCode(k+1, width)
		dup := false
		for _, prev := range nearDists[:nNear] {
			if prev == d {
				dup = true
				break
			}
		}
		if !dup && d > 0 {
			nearDists[nNear] = d
			nNear++
		}
	}

	const bestDepth = 48
	forEachChunk(n, func(_, from, to int) {
		m.searchBest(pix, chain, width, bestDepth, nearDists[:nNear], max(from, 1), min(to, n-1))
	})
	return m
}

func (m *matches) searchBest(pix []uint32, chain []int32, width, depth int, nearDists []int, from, to int) {
	n := len(pix)
	maxNear := 0
	for _, d := range nearDists {
		if d > maxNear {
			maxNear = d
		}
	}
	for i := to - 1; i >= from; {
		longest := min(n-i, maxMatch)
		cur := pix[i : i+longest]
		p0, p1 := cur[0], cur[1]

		// Track 1: cheapest 2D nearby spatial matches (length >= 2).
		nearBest, nearDist := 0, 0
		var curNear uint32
		if i >= maxNear {
			for _, d := range nearDists {
				j := i - d
				if pix[j] == p0 && pix[j+1] == p1 {
					if nearBest < 2 || (nearBest < longest && pix[j+nearBest] == curNear) {
						if l := 2 + matchLength(cur[2:], pix[j+2:j+longest]); l > nearBest {
							nearBest, nearDist = l, d
							if nearBest >= niceLength {
								break
							}
							if nearBest < longest {
								curNear = cur[nearBest]
							}
						}
					}
				}
			}
		} else {
			for _, d := range nearDists {
				j := i - d
				if j < 0 {
					continue
				}
				if pix[j] == p0 && pix[j+1] == p1 {
					if nearBest < 2 || (nearBest < longest && pix[j+nearBest] == curNear) {
						if l := 2 + matchLength(cur[2:], pix[j+2:j+longest]); l > nearBest {
							nearBest, nearDist = l, d
							if nearBest >= niceLength {
								break
							}
							if nearBest < longest {
								curNear = cur[nearBest]
							}
						}
					}
				}
			}
		}

		// Track 2: 3-pixel hash chain for longer/farther matches.
		best, bestDist := nearBest, nearDist
		bestScore := best*10 - bits.Len(uint(max(bestDist, 1)))
		if longest >= 3 && best < niceLength {
			p2 := cur[2]
			oldest := max(i-maxDistance, 0)
			limit := depth
			if best >= 64 {
				limit = min(limit, 8)
			} else if best >= 32 {
				limit >>= 1
			}
			stop := min(longest, niceLength)
			curBest := cur[min(best, longest-1)]
			missLimit := 0
			if best < 4 {
				missLimit = 10
			}
			probes := 0
			for j, k := int(chain[i]), limit; j >= oldest && k > 0 && best < stop; k-- {
				if (best < 3 || pix[j+best] == curBest) && pix[j] == p0 && pix[j+1] == p1 && pix[j+2] == p2 {
					l := 3 + matchLength(cur[3:], pix[j+3:j+longest])
					if l >= 3 {
						d := i - j
						sc := l*10 - bits.Len(uint(d))
						if sc > bestScore || (l > best && l >= 6) {
							best, bestDist, bestScore = l, d, sc
							if best < longest {
								curBest = cur[best]
							}
							if best >= 32 && k > 8 {
								k >>= 1
							}
						}
					}
				}
				probes++
				if missLimit > 0 && probes >= missLimit && best < 4 {
					break
				}
				j = int(chain[j])
			}
		}

		// Continue both tracks to the left while matches hold.
		for {
			m.length[i], m.dist[i] = int32(best), int32(bestDist)
			if nearBest >= 2 && nearDist != bestDist {
				m.nearLength[i], m.nearDist[i] = int32(nearBest), int32(nearDist)
			} else {
				m.nearLength[i], m.nearDist[i] = 0, 0
			}
			i--
			if best == 0 || i < bestDist || i < from || pix[i] != pix[i-bestDist] {
				break
			}
			best = min(best+1, maxMatch)
			if nearBest > 0 && i >= nearDist && pix[i] == pix[i-nearDist] {
				nearBest = min(nearBest+1, maxMatch)
			} else {
				nearBest, nearDist = 0, 0
			}
		}
	}
}

// searchLocal searches matches inside a chunk whose local hash chain is indexed
// relative to chunkBase. Immediate left and above neighbors still cross chunks.
func (m *matches) searchLocal(pix []uint32, chain []int32, width, depth, from, to, chunkBase int) {
	n := len(pix)
	mlen := m.length[:to]
	mdist := m.dist[:to]
	pixLocal := pix[chunkBase:]
	misses := 0 // the number of searches since the last useful match
	for i := to - 1; i >= from; {
		longest := min(n-i, maxMatch)
		cur := pix[i : i+longest]
		cur0 := cur[0]
		best, bestDist := 0, 0
		curBest := cur0
		if i >= width {
			j := i - width
			if pix[j] == cur0 {
				if l := 1 + matchLength(cur[1:], pix[j+1:j+longest]); l > best {
					best, bestDist = l, width
					if best < longest {
						curBest = cur[best]
					}
				}
			}
		}
		if best < longest {
			j := i - 1
			if pix[j+best] == curBest && pix[j] == cur0 {
				if l := 1 + matchLength(cur[1:], pix[j+1:j+longest]); l > best {
					best, bestDist = l, 1
					if best < longest {
						curBest = cur[best]
					}
				}
			}
		}
		limit := depth
		if best >= 64 {
			limit = min(limit, 4)
		} else if best >= 32 {
			limit >>= 1
		}
		if misses >= 128 {
			limit = min(limit, 4)
		}
		stop := min(longest, niceLength)
		for rel, k := int(chain[i-chunkBase]), limit; rel >= 0 && k > 0 && best < stop; k-- {
			if pixLocal[rel+best] == curBest && (best == 0 || pixLocal[rel] == cur0) {
				if l := 1 + matchLength(cur[1:], pixLocal[rel+1:rel+longest]); l > best {
					best, bestDist = l, i-(chunkBase+rel)
					if best < longest {
						curBest = cur[best]
					}
				}
			}
			if best >= 32 {
				if k > 4 {
					k >>= 1
				}
			} else if k <= limit-5 && best < 3 {
				break // nothing useful in six places
			}
			rel = int(chain[rel])
		}
		misses++
		if best >= 4 {
			misses = 0
		}
		mlen[i], mdist[i] = int32(best), int32(bestDist)
		i--
		if best == 0 {
			continue
		}
		for first := max(bestDist, from); i >= first && pix[i] == pix[i-bestDist]; i-- {
			best = min(best+1, maxMatch)
			mlen[i], mdist[i] = int32(best), int32(bestDist)
		}
	}
}

// search finds the matches of pix[from:to].
func (m *matches) search(pix []uint32, chain []int32, width, depth, from, to int) {
	n := len(pix)
	for i := to - 1; i >= from; {
		longest := min(n-i, maxMatch)
		cur := pix[i : i+longest]
		best, bestDist := 0, 0
		try := func(j int) {
			if pix[j+best] == cur[best] && pix[j] == cur[0] {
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
		limit := depth
		if best >= 64 {
			limit = min(limit, 4)
		} else if best >= 32 {
			limit >>= 1
		}
		stop := min(longest, niceLength)
		// For moderate search depths, give up early when no candidate produces
		// a useful match in the first few chain probes.
		missLimit := 0
		if depth <= 24 && best < 3 {
			missLimit = 6
		}
		probes := 0
		for j, k := int(chain[i]), limit; j >= oldest && k > 0 && best < stop; k-- {
			try(j)
			probes++
			if best >= 32 && k > 4 {
				k >>= 1
			} else if missLimit > 0 && probes >= missLimit && best < 3 {
				break
			}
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

type fastChunkSpan struct {
	from, to int
	x, y     int
}

// fastGreedyTokensRegions runs fastGreedyTokens while simultaneously counting
// tokens into coarse (1<<regionBits)x(1<<regionBits) regions in one pass,
// eliminating the second 786K-token histogram scan in EffortFast.
func fastGreedyTokensRegions(pix []uint32, width, regionBits, perRow, numRegions int) ([]token, *[]token, []uint32, *[]uint32, []fastChunkSpan) {
	n := len(pix)
	hsize := histCache
	arenaBuf := acquireUint32s(numRegions * hsize)
	arena := *arenaBuf
	clear(arena)
	if n == 0 {
		bp := acquireTokens(0)
		return *bp, bp, arena, arenaBuf, nil
	}
	numParts := (n + chunkSize - 1) / chunkSize
	workers := par.Workers(numParts)
	a0 := pix[0] >> 24
	regionSize := 1 << regionBits
	regionMask := regionSize - 1

	if workers <= 1 {
		fh, _ := fastHashPool.Get().(*fastHash)
		if fh == nil {
			fh = new(fastHash)
		}
		defer fastHashPool.Put(fh)
		table := &fh.table
		outBuf := acquireTokens(n)
		tok := (*outBuf)[:n]
		nt := 0
		x, y := 0, 0
		regEnd := -1
		var c []uint32
		var a0Count uint32
		for ci := range numParts {
			from := ci * chunkSize
			to := min(from+chunkSize, n)
			clear(table[:])
			i := from
			end4 := to - 4
			for i <= end4 {
				if x >= regEnd {
					if a0Count != 0 {
						c[histAlpha+a0] += a0Count
						a0Count = 0
					}
					for x >= width {
						x -= width
						y++
					}
					r := (y>>regionBits)*perRow + (x >> regionBits)
					c = arena[r*hsize : (r+1)*hsize]
					_ = c[histCache-1]
					regEnd = min((x&^regionMask)+regionSize, width)
				}
				p0, p1, p2, p3 := pix[i], pix[i+1], pix[i+2], pix[i+3]
				h4 := p0*0xc6a4a793 ^ p1*0x5bd1e996 ^ p2*0x1b873593 ^ p3*0x85ebca6b
				slot := (h4 >> 19) & 8191
				tag := (h4 << 16) | 0x10000
				entry := uint32(table[slot])
				table[slot] = int32(tag | uint32(i-from))

				aboveHit := i >= width && pix[i-width] == p0 && pix[i-width+3] == p3
				leftHit := p0 == p1 && p0 == p2 && p0 == p3 && i > 0 && pix[i-1] == p0
				hashHit := entry&0xffff0000 == tag
				if !aboveHit && !leftHit && !hashHit {
					tok[nt] = token{0, p0}
					nt++
					c[histRed+p0>>16&255]++
					c[histBlue+p0&255]++
					c[histGreen+p0>>8&255]++
					if p0>>24 == a0 {
						a0Count++
					} else {
						c[histAlpha+p0>>24]++
					}
					i++
					x++
					continue
				}
				longest := min(to-i, maxMatch)
				best, bestDist := 0, 0
				if aboveHit {
					j := i - width
					if l := 1 + matchLength(pix[i+1:i+longest], pix[j+1:j+longest]); l >= 4 {
						best, bestDist = l, width
					}
				}
				if leftHit && best < longest {
					j := i - 1
					chk := max(best, 3)
					if pix[j+chk] == pix[i+chk] {
						if l := 1 + matchLength(pix[i+1:i+longest], pix[j+1:j+longest]); l >= 4 && l > best {
							best, bestDist = l, 1
						}
					}
				}
				if hashHit && best < niceLength {
					cand := from + int(entry&0xffff)
					minWant := max(best+1, 4)
					if cand < i && minWant <= longest && pix[cand] == p0 && pix[cand+minWant-1] == pix[i+minWant-1] {
						if l := 1 + matchLength(pix[i+1:i+longest], pix[cand+1:cand+longest]); l >= minWant {
							best, bestDist = l, i-cand
						}
					}
				}
				if best >= 4 {
					dc := distanceToCode(bestDist, width)
					tok[nt] = token{int32(best), uint32(dc)}
					nt++
					c[histGreen+numLiterals+int(prefixSym[(best-1)&(maxMatch-1)])]++
					c[histDist+prefixSymbol(dc)]++
					i += best
					x += best
					continue
				}
				tok[nt] = token{0, p0}
				nt++
				c[histRed+p0>>16&255]++
				c[histBlue+p0&255]++
				c[histGreen+p0>>8&255]++
				if p0>>24 == a0 {
					a0Count++
				} else {
					c[histAlpha+p0>>24]++
				}
				i++
				x++
			}
			for ; i < to; i++ {
				if x >= regEnd {
					if a0Count != 0 {
						c[histAlpha+a0] += a0Count
						a0Count = 0
					}
					for x >= width {
						x -= width
						y++
					}
					r := (y>>regionBits)*perRow + (x >> regionBits)
					c = arena[r*hsize : (r+1)*hsize]
					_ = c[histCache-1]
					regEnd = min((x&^regionMask)+regionSize, width)
				}
				p0 := pix[i]
				tok[nt] = token{0, p0}
				nt++
				c[histRed+p0>>16&255]++
				c[histBlue+p0&255]++
				c[histGreen+p0>>8&255]++
				if p0>>24 == a0 {
					a0Count++
				} else {
					c[histAlpha+p0>>24]++
				}
				x++
			}
		}
		if a0Count != 0 {
			c[histAlpha+a0] += a0Count
		}
		tok = tok[:nt]
		*outBuf = tok
		return tok, outBuf, arena, arenaBuf, nil
	}

	partBufs := make([]*[]token, numParts)
	var mu sync.Mutex
	borrowed := make([]*fastHash, 0, workers)
	workerArenas := make([][]uint32, 0, workers)
	par.Each(workers, numParts, func() func(int) {
		fh, _ := fastHashPool.Get().(*fastHash)
		if fh == nil {
			fh = new(fastHash)
		}
		la := make([]uint32, numRegions*hsize)
		mu.Lock()
		borrowed = append(borrowed, fh)
		workerArenas = append(workerArenas, la)
		mu.Unlock()
		table := &fh.table
		return func(ci int) {
			from := ci * chunkSize
			to := min(from+chunkSize, n)
			clear(table[:])
			bp := acquireTokens(to - from)
			tok := (*bp)[:to-from]
			nt := 0
			y := from / width
			x := from - y*width
			regEnd := -1
			var c []uint32
			var a0Count uint32
			i := from
			end4 := to - 4
			for i <= end4 {
				if x >= regEnd {
					if a0Count != 0 {
						c[histAlpha+a0] += a0Count
						a0Count = 0
					}
					for x >= width {
						x -= width
						y++
					}
					r := (y>>regionBits)*perRow + (x >> regionBits)
					c = la[r*hsize : (r+1)*hsize]
					_ = c[histCache-1]
					regEnd = min((x&^regionMask)+regionSize, width)
				}
				p0, p1, p2, p3 := pix[i], pix[i+1], pix[i+2], pix[i+3]
				h4 := p0*0xc6a4a793 ^ p1*0x5bd1e996 ^ p2*0x1b873593 ^ p3*0x85ebca6b
				slot := (h4 >> 19) & 8191
				tag := (h4 << 16) | 0x10000
				entry := uint32(table[slot])
				table[slot] = int32(tag | uint32(i-from))

				aboveHit := i >= width && pix[i-width] == p0 && pix[i-width+3] == p3
				leftHit := p0 == p1 && p0 == p2 && p0 == p3 && i > 0 && pix[i-1] == p0
				hashHit := entry&0xffff0000 == tag
				if !aboveHit && !leftHit && !hashHit {
					tok[nt] = token{0, p0}
					nt++
					c[histRed+p0>>16&255]++
					c[histBlue+p0&255]++
					c[histGreen+p0>>8&255]++
					if p0>>24 == a0 {
						a0Count++
					} else {
						c[histAlpha+p0>>24]++
					}
					i++
					x++
					continue
				}
				longest := min(to-i, maxMatch)
				best, bestDist := 0, 0
				if aboveHit {
					j := i - width
					if l := 1 + matchLength(pix[i+1:i+longest], pix[j+1:j+longest]); l >= 4 {
						best, bestDist = l, width
					}
				}
				if leftHit && best < longest {
					j := i - 1
					chk := max(best, 3)
					if pix[j+chk] == pix[i+chk] {
						if l := 1 + matchLength(pix[i+1:i+longest], pix[j+1:j+longest]); l >= 4 && l > best {
							best, bestDist = l, 1
						}
					}
				}
				if hashHit && best < niceLength {
					cand := from + int(entry&0xffff)
					minWant := max(best+1, 4)
					if cand < i && minWant <= longest && pix[cand] == p0 && pix[cand+minWant-1] == pix[i+minWant-1] {
						if l := 1 + matchLength(pix[i+1:i+longest], pix[cand+1:cand+longest]); l >= minWant {
							best, bestDist = l, i-cand
						}
					}
				}
				if best >= 4 {
					dc := distanceToCode(bestDist, width)
					tok[nt] = token{int32(best), uint32(dc)}
					nt++
					c[histGreen+numLiterals+int(prefixSym[(best-1)&(maxMatch-1)])]++
					c[histDist+prefixSymbol(dc)]++
					i += best
					x += best
					continue
				}
				tok[nt] = token{0, p0}
				nt++
				c[histRed+p0>>16&255]++
				c[histBlue+p0&255]++
				c[histGreen+p0>>8&255]++
				if p0>>24 == a0 {
					a0Count++
				} else {
					c[histAlpha+p0>>24]++
				}
				i++
				x++
			}
			for ; i < to; i++ {
				if x >= regEnd {
					if a0Count != 0 {
						c[histAlpha+a0] += a0Count
						a0Count = 0
					}
					for x >= width {
						x -= width
						y++
					}
					r := (y>>regionBits)*perRow + (x >> regionBits)
					c = la[r*hsize : (r+1)*hsize]
					_ = c[histCache-1]
					regEnd = min((x&^regionMask)+regionSize, width)
				}
				p0 := pix[i]
				tok[nt] = token{0, p0}
				nt++
				c[histRed+p0>>16&255]++
				c[histBlue+p0&255]++
				c[histGreen+p0>>8&255]++
				if p0>>24 == a0 {
					a0Count++
				} else {
					c[histAlpha+p0>>24]++
				}
				x++
			}
			if a0Count != 0 {
				c[histAlpha+a0] += a0Count
			}
			*bp = tok[:nt]
			partBufs[ci] = bp
		}
	})
	for _, fh := range borrowed {
		fastHashPool.Put(fh)
	}
	for _, la := range workerArenas {
		for i, v := range la {
			arena[i] += v
		}
	}
	spans := make([]fastChunkSpan, numParts)
	total := 0
	for ci, bp := range partBufs {
		from := ci * chunkSize
		y := from / width
		spans[ci] = fastChunkSpan{from: total, to: total + len(*bp), x: from - y*width, y: y}
		total += len(*bp)
	}
	if numParts == 1 {
		return *partBufs[0], partBufs[0], arena, arenaBuf, spans
	}
	outBuf := acquireTokens(total)
	out := (*outBuf)[:total]
	off := 0
	for _, bp := range partBufs {
		p := *bp
		copy(out[off:], p)
		off += len(p)
		releaseTokens(bp)
	}
	*outBuf = out
	return out, outBuf, arena, arenaBuf, spans
}

// fastGreedyTokens performs single-pass L1-resident direct-mapped LZ77
// matching per chunk in parallel with zero chain or matches allocation,
// simultaneously accumulating the global 0-cache histogram so EffortFast
// avoids a second scan over the tokens.
func fastGreedyTokens(pix []uint32, width int) ([]token, *[]token, *histogram) {
	n := len(pix)
	h := newHistogram(0)
	if n == 0 {
		bp := acquireTokens(0)
		return *bp, bp, h
	}
	numParts := (n + chunkSize - 1) / chunkSize
	workers := par.Workers(numParts)
	a0 := pix[0] >> 24
	if workers <= 1 {
		fh, _ := fastHashPool.Get().(*fastHash)
		if fh == nil {
			fh = new(fastHash)
		}
		defer fastHashPool.Put(fh)
		table := &fh.table
		outBuf := acquireTokens(n)
		tok := (*outBuf)[:n]
		nt := 0
		c := h.counts[:histCache]
		_ = c[histCache-1]
		var a0Count uint32
		for ci := range numParts {
			from := ci * chunkSize
			to := min(from+chunkSize, n)
			for i := range table {
				table[i] = -1
			}
			i := from
			end4 := to - 4
			for i <= end4 {
				p0, p1 := pix[i], pix[i+1]
				hash := ((p0*0xc6a4a793 + p1*0x5bd1e996) >> 19) & 8191
				cand := int(table[hash])
				table[hash] = int32(i)
				longest := min(to-i, maxMatch)
				p3 := pix[i+3]
				best, bestDist := 0, 0
				if i >= width {
					j := i - width
					if pix[j] == p0 && pix[j+3] == p3 {
						if l := 1 + matchLength(pix[i+1:i+longest], pix[j+1:j+longest]); l >= 4 {
							best, bestDist = l, width
						}
					}
				}
				if i > 0 && best < longest {
					j := i - 1
					chk := max(best, 3)
					if pix[j] == p0 && pix[j+chk] == pix[i+chk] {
						if l := 1 + matchLength(pix[i+1:i+longest], pix[j+1:j+longest]); l >= 4 && l > best {
							best, bestDist = l, 1
						}
					}
				}
				if cand >= from && cand < i && best < niceLength {
					minWant := max(best+1, 4)
					if minWant <= longest && pix[cand] == p0 && pix[cand+minWant-1] == pix[i+minWant-1] {
						if l := 1 + matchLength(pix[i+1:i+longest], pix[cand+1:cand+longest]); l >= minWant {
							best, bestDist = l, i-cand
						}
					}
				}
				if best >= 4 {
					dc := distanceToCode(bestDist, width)
					tok[nt] = token{int32(best), uint32(dc)}
					nt++
					c[histGreen+numLiterals+int(prefixSym[(best-1)&(maxMatch-1)])]++
					c[histDist+prefixSymbol(dc)]++
					i += best
					continue
				}
				tok[nt] = token{0, p0}
				nt++
				c[histRed+p0>>16&255]++
				c[histBlue+p0&255]++
				c[histGreen+p0>>8&255]++
				if p0>>24 == a0 {
					a0Count++
				} else {
					c[histAlpha+p0>>24]++
				}
				i++
			}
			for ; i < to; i++ {
				p0 := pix[i]
				tok[nt] = token{0, p0}
				nt++
				c[histRed+p0>>16&255]++
				c[histBlue+p0&255]++
				c[histGreen+p0>>8&255]++
				if p0>>24 == a0 {
					a0Count++
				} else {
					c[histAlpha+p0>>24]++
				}
			}
		}
		c[histAlpha+a0] += a0Count
		tok = tok[:nt]
		*outBuf = tok
		return tok, outBuf, h
	}
	partBufs := make([]*[]token, numParts)
	partHists := make([]*histogram, numParts)
	var mu sync.Mutex
	borrowed := make([]*fastHash, 0, workers)
	par.Each(workers, numParts, func() func(int) {
		fh, _ := fastHashPool.Get().(*fastHash)
		if fh == nil {
			fh = new(fastHash)
		}
		mu.Lock()
		borrowed = append(borrowed, fh)
		mu.Unlock()
		table := &fh.table
		return func(ci int) {
			from := ci * chunkSize
			to := min(from+chunkSize, n)
			for i := range table {
				table[i] = -1
			}
			bp := acquireTokens(to - from)
			tok := (*bp)[:to-from]
			nt := 0
			lh := newHistogram(0)
			c := lh.counts[:histCache]
			_ = c[histCache-1]
			var a0Count uint32
			i := from
			end4 := to - 4
			for i <= end4 {
				p0, p1 := pix[i], pix[i+1]
				hash := ((p0*0xc6a4a793 + p1*0x5bd1e996) >> 19) & 8191
				cand := int(table[hash])
				table[hash] = int32(i)
				longest := min(to-i, maxMatch)
				cur := pix[i : i+longest]
				best, bestDist := 0, 0
				if i >= width {
					j := i - width
					if pix[j] == p0 && pix[j+3] == cur[3] {
						if l := matchLength(cur, pix[j:j+longest]); l >= 4 {
							best, bestDist = l, width
						}
					}
				}
				if i > 0 && best < longest {
					j := i - 1
					if pix[j] == p0 && pix[j+max(best, 3)] == cur[max(best, 3)] {
						if l := matchLength(cur, pix[j:j+longest]); l >= 4 && l > best {
							best, bestDist = l, 1
						}
					}
				}
				if cand >= from && cand < i && best < niceLength {
					minWant := max(best+1, 4)
					if minWant <= longest && pix[cand] == p0 && pix[cand+minWant-1] == cur[minWant-1] {
						if l := matchLength(cur, pix[cand:cand+longest]); l >= minWant {
							best, bestDist = l, i-cand
						}
					}
				}
				if best >= 4 {
					dc := distanceToCode(bestDist, width)
					tok[nt] = token{int32(best), uint32(dc)}
					nt++
					c[histGreen+numLiterals+int(prefixSym[(best-1)&(maxMatch-1)])]++
					c[histDist+prefixSymbol(dc)]++
					i += best
					continue
				}
				tok[nt] = token{0, p0}
				nt++
				c[histRed+p0>>16&255]++
				c[histBlue+p0&255]++
				c[histGreen+p0>>8&255]++
				if p0>>24 == a0 {
					a0Count++
				} else {
					c[histAlpha+p0>>24]++
				}
				i++
			}
			for ; i < to; i++ {
				p0 := pix[i]
				tok[nt] = token{0, p0}
				nt++
				c[histRed+p0>>16&255]++
				c[histBlue+p0&255]++
				c[histGreen+p0>>8&255]++
				if p0>>24 == a0 {
					a0Count++
				} else {
					c[histAlpha+p0>>24]++
				}
			}
			c[histAlpha+a0] += a0Count
			*bp = tok[:nt]
			partBufs[ci] = bp
			partHists[ci] = lh
		}
	})
	for _, fh := range borrowed {
		fastHashPool.Put(fh)
	}
	if numParts == 1 {
		return *partBufs[0], partBufs[0], partHists[0]
	}
	total := 0
	for i, bp := range partBufs {
		total += len(*bp)
		h.merge(partHists[i])
	}
	outBuf := acquireTokens(total)
	out := (*outBuf)[:total]
	off := 0
	for _, bp := range partBufs {
		p := *bp
		copy(out[off:], p)
		off += len(p)
		releaseTokens(bp)
	}
	*outBuf = out
	return out, outBuf, h
}

// greedyTokens takes long matches where they are found, looking ahead a bit.
func greedyTokens(pix []uint32, width int, m *matches) ([]token, *[]token) {
	bp := acquireTokens(tokenHint(pix))
	tokens := *bp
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
	*bp = tokens
	return tokens, bp
}

// rowTokens copies only from the pixel to the left and the one above, whose
// distance codes stay cheap.
func rowTokens(pix []uint32, width int) ([]token, *[]token) {
	bp := acquireTokens(tokenHint(pix))
	tokens := *bp
	for i := 0; i < len(pix); {
		longest := min(len(pix)-i, maxMatch)
		left, above := 0, 0
		if i >= width && pix[i] == pix[i-width] {
			above = matchLength(pix[i:i+longest], pix[i-width:])
		}
		if above < longest && i > 0 && pix[i] == pix[i-1] {
			left = matchLength(pix[i:i+longest], pix[i-1:])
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
	*bp = tokens
	return tokens, bp
}

func countTokens(tokens []token, cacheBits int) *histogram {
	workers := par.Workers(len(tokens) / 65536)
	if workers <= 1 {
		h := newHistogram(cacheBits)
		for _, t := range tokens {
			h.add(t)
		}
		return h
	}
	parts := make([]*histogram, workers)
	par.Do(workers, workers, func(wi int) {
		from := wi * len(tokens) / workers
		to := (wi + 1) * len(tokens) / workers
		lh := newHistogram(cacheBits)
		for _, t := range tokens[from:to] {
			lh.add(t)
		}
		parts[wi] = lh
	})
	h := parts[0]
	for _, lh := range parts[1:] {
		h.merge(lh)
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
func cacheHits(pix []uint32, bits int) ([]bool, *[]bool) {
	bp := acquireBools(len(pix))
	hits := *bp
	cache := make([]uint32, 1<<bits)
	mask := uint32(len(cache) - 1)
	for i, p := range pix {
		slot := &cache[cacheIndex(p, bits)&mask]
		hits[i] = *slot == p
		*slot = p
	}
	return hits, bp
}

// useCache replaces literals by color cache indices in place.
func useCache(tokens []token, pix []uint32, hits []bool, bits int) []token {
	i := 0
	for k, t := range tokens {
		if t.n == 0 {
			if hits[i] {
				tokens[k] = token{-1, cacheIndex(pix[i], bits)}
			}
			i++
		} else {
			i += int(t.n)
		}
	}
	return tokens
}

// greenLiterals reports whether the other channels of all literals are the same, as in
// images with a palette. A cache does not help there: it has two symbols for a color
// that needs only one.
func greenLiterals(h *histogram) bool {
	for _, base := range [3]int{histRed, histBlue, histAlpha} {
		used := 0
		for _, n := range h.counts[base : base+256] {
			if n != 0 {
				used++
			}
		}
		if used > 1 {
			return false
		}
	}
	return true
}

// chooseCache returns the size of the color cache that suits the tokens best,
// with the tokens and the cache hits for it. none must be the up-to-date
// no-cache histogram of tokens.
func chooseCache(tokens []token, pix []uint32, none *histogram, limit int, refine bool) (int, []token, []bool, *[]bool) {
	limit = min(limit, max(bits.Len(uint(len(pix)))-2, 0))
	if limit <= 0 || greenLiterals(none) {
		return 0, tokens, nil, nil
	}
	var coarseBits [12]int
	nc := 0
	startBit := 4
	if refine || limit < 4 {
		startBit = 2
	}
	for b := startBit; b <= limit; b += 2 {
		coarseBits[nc] = b
		nc++
	}
	if nc == 0 || coarseBits[nc-1] != limit {
		coarseBits[nc] = limit
		nc++
	}
	cand := coarseBits[:nc]

	hists := make([]*histogram, limit+1)
	hists[0] = none
	for _, b := range cand {
		hists[b] = newHistogram(b)
	}

	// Detect single-valued alpha (common in opaque images) so hit decrements
	// can adjust the alpha bin once after the loop.
	fixedAlpha := false
	alphaSym := uint32(0)
	alphaUsed := 0
	for a := range uint32(256) {
		if none.counts[histAlpha+a] != 0 {
			alphaSym = a
			alphaUsed++
			if alphaUsed > 1 {
				break
			}
		}
	}
	if alphaUsed == 1 {
		fixedAlpha = true
	}

	evalCache := func(b int, h *histogram) {
		counts := h.counts[:histCache+1<<uint(b)]
		copy(counts[:histCache], none.counts[:histCache])
		var cacheBuf [1 << maxCacheBits]uint32
		shift := uint(32-b) & 31
		var alphaHits uint32
		i := 0
		for _, t := range tokens {
			if t.n == 0 {
				p := t.v
				key := (p * cacheMul) >> shift
				if cacheBuf[key&(1<<maxCacheBits-1)] == p {
					counts[histCache+key]++
					counts[histRed+p>>16&255]--
					counts[histBlue+p&255]--
					counts[histGreen+p>>8&255]--
					if fixedAlpha {
						alphaHits++
					} else {
						counts[histAlpha+p>>24]--
					}
				} else {
					cacheBuf[key&(1<<maxCacheBits-1)] = p
				}
				i++
				continue
			}
			end := i + int(t.n)
			for last := ^pix[i]; i < end; i++ {
				if p := pix[i]; p != last {
					last = p
					cacheBuf[((p*cacheMul)>>shift)&(1<<maxCacheBits-1)] = p
				}
			}
		}
		if fixedAlpha {
			counts[histAlpha+alphaSym] -= alphaHits
		}
		h.updateCost()
	}

	// Single-pass nested evaluation for 4 strictly ascending cache sizes on 1 core:
	// since key(b_small) is a prefix of key(b_large), a miss in a larger cache
	// mathematically guarantees a miss in every smaller cache. Channel hit
	// decrements are recorded differentially at the smallest matching level and
	// folded into all four histograms once after the scan.
	evalCache4 := func(b0, b1, b2, b3 int, h0, h1, h2, h3 *histogram) {
		cnt0 := h0.counts[:histCache+1<<uint(b0)]
		cnt1 := h1.counts[:histCache+1<<uint(b1)]
		cnt2 := h2.counts[:histCache+1<<uint(b2)]
		cnt3 := h3.counts[:histCache+1<<uint(b3)]
		var c0 [1 << 4]uint32
		var c1 [1 << 6]uint32
		var c2 [1 << 8]uint32
		var c3 [1 << 10]uint32
		var d0, d1, d2, d3 [4][256]uint32
		s0, s1, s2, s3 := uint(32-b0)&31, uint(32-b1)&31, uint(32-b2)&31, uint(32-b3)&31
		var a0, a1, a2, a3 uint32
		i := 0
		for _, t := range tokens {
			if t.n == 0 {
				p := t.v
				hv := p * cacheMul
				k3 := (hv >> s3) & (1<<10 - 1)
				if c3[k3] == p {
					cnt3[histCache+k3]++
					k2 := (hv >> s2) & (1<<8 - 1)
					if c2[k2] == p {
						cnt2[histCache+k2]++
						k1 := (hv >> s1) & (1<<6 - 1)
						if c1[k1] == p {
							cnt1[histCache+k1]++
							k0 := (hv >> s0) & (1<<4 - 1)
							if c0[k0] == p {
								cnt0[histCache+k0]++
								d0[0][p>>16&255]++
								d0[1][p&255]++
								d0[2][p>>8&255]++
								if fixedAlpha {
									a0++
								} else {
									d0[3][p>>24]++
								}
							} else {
								c0[k0] = p
								d1[0][p>>16&255]++
								d1[1][p&255]++
								d1[2][p>>8&255]++
								if fixedAlpha {
									a1++
								} else {
									d1[3][p>>24]++
								}
							}
						} else {
							c1[k1] = p
							c0[(hv>>s0)&(1<<4-1)] = p
							d2[0][p>>16&255]++
							d2[1][p&255]++
							d2[2][p>>8&255]++
							if fixedAlpha {
								a2++
							} else {
								d2[3][p>>24]++
							}
						}
					} else {
						c2[k2] = p
						c1[(hv>>s1)&(1<<6-1)] = p
						c0[(hv>>s0)&(1<<4-1)] = p
						d3[0][p>>16&255]++
						d3[1][p&255]++
						d3[2][p>>8&255]++
						if fixedAlpha {
							a3++
						} else {
							d3[3][p>>24]++
						}
					}
				} else {
					c3[k3] = p
					c2[(hv>>s2)&(1<<8-1)] = p
					c1[(hv>>s1)&(1<<6-1)] = p
					c0[(hv>>s0)&(1<<4-1)] = p
				}
				i++
				continue
			}
			end := i + int(t.n)
			for last := ^pix[i]; i < end; i++ {
				if p := pix[i]; p != last {
					last = p
					hv := p * cacheMul
					c3[(hv>>s3)&(1<<10-1)] = p
					c2[(hv>>s2)&(1<<8-1)] = p
					c1[(hv>>s1)&(1<<6-1)] = p
					c0[(hv>>s0)&(1<<4-1)] = p
				}
			}
		}
		// Copy distance + length bins and fold differential channel hit counts.
		copy(cnt0[histDist:histGreen], none.counts[histDist:histGreen])
		copy(cnt1[histDist:histGreen], none.counts[histDist:histGreen])
		copy(cnt2[histDist:histGreen], none.counts[histDist:histGreen])
		copy(cnt3[histDist:histGreen], none.counts[histDist:histGreen])
		copy(cnt0[histGreen+numLiterals:histCache], none.counts[histGreen+numLiterals:histCache])
		copy(cnt1[histGreen+numLiterals:histCache], none.counts[histGreen+numLiterals:histCache])
		copy(cnt2[histGreen+numLiterals:histCache], none.counts[histGreen+numLiterals:histCache])
		copy(cnt3[histGreen+numLiterals:histCache], none.counts[histGreen+numLiterals:histCache])
		for ch, base := range [3]int{histRed, histBlue, histGreen} {
			for v := range 256 {
				n0 := none.counts[base+v] - d0[ch][v]
				cnt0[base+v] = n0
				n1 := n0 - d1[ch][v]
				cnt1[base+v] = n1
				n2 := n1 - d2[ch][v]
				cnt2[base+v] = n2
				cnt3[base+v] = n2 - d3[ch][v]
			}
		}
		if fixedAlpha {
			n0 := none.counts[histAlpha+alphaSym] - a0
			cnt0[histAlpha+alphaSym] = n0
			n1 := n0 - a1
			cnt1[histAlpha+alphaSym] = n1
			n2 := n1 - a2
			cnt2[histAlpha+alphaSym] = n2
			cnt3[histAlpha+alphaSym] = n2 - a3
		} else {
			for v := range 256 {
				n0 := none.counts[histAlpha+v] - d0[3][v]
				cnt0[histAlpha+v] = n0
				n1 := n0 - d1[3][v]
				cnt1[histAlpha+v] = n1
				n2 := n1 - d2[3][v]
				cnt2[histAlpha+v] = n2
				cnt3[histAlpha+v] = n2 - d3[3][v]
			}
		}
		h0.updateCost()
		h1.updateCost()
		h2.updateCost()
		h3.updateCost()
	}

	evalCache5 := func(b0, b1, b2, b3, b4 int, h0, h1, h2, h3, h4 *histogram) {
		cnt0 := h0.counts[:histCache+1<<uint(b0)]
		cnt1 := h1.counts[:histCache+1<<uint(b1)]
		cnt2 := h2.counts[:histCache+1<<uint(b2)]
		cnt3 := h3.counts[:histCache+1<<uint(b3)]
		cnt4 := h4.counts[:histCache+1<<uint(b4)]
		var c0 [1 << 2]uint32
		var c1 [1 << 4]uint32
		var c2 [1 << 6]uint32
		var c3 [1 << 8]uint32
		var c4 [1 << 10]uint32
		var d0, d1, d2, d3, d4 [4][256]uint32
		s0, s1, s2, s3, s4 := uint(32-b0)&31, uint(32-b1)&31, uint(32-b2)&31, uint(32-b3)&31, uint(32-b4)&31
		var a0, a1, a2, a3, a4 uint32
		i := 0
		for _, t := range tokens {
			if t.n == 0 {
				p := t.v
				hv := p * cacheMul
				k4 := (hv >> s4) & (1<<10 - 1)
				if c4[k4] == p {
					cnt4[histCache+k4]++
					k3 := (hv >> s3) & (1<<8 - 1)
					if c3[k3] == p {
						cnt3[histCache+k3]++
						k2 := (hv >> s2) & (1<<6 - 1)
						if c2[k2] == p {
							cnt2[histCache+k2]++
							k1 := (hv >> s1) & (1<<4 - 1)
							if c1[k1] == p {
								cnt1[histCache+k1]++
								k0 := (hv >> s0) & (1<<2 - 1)
								if c0[k0] == p {
									cnt0[histCache+k0]++
									d0[0][p>>16&255]++
									d0[1][p&255]++
									d0[2][p>>8&255]++
									if fixedAlpha {
										a0++
									} else {
										d0[3][p>>24]++
									}
								} else {
									c0[k0] = p
									d1[0][p>>16&255]++
									d1[1][p&255]++
									d1[2][p>>8&255]++
									if fixedAlpha {
										a1++
									} else {
										d1[3][p>>24]++
									}
								}
							} else {
								c1[k1] = p
								c0[(hv>>s0)&(1<<2-1)] = p
								d2[0][p>>16&255]++
								d2[1][p&255]++
								d2[2][p>>8&255]++
								if fixedAlpha {
									a2++
								} else {
									d2[3][p>>24]++
								}
							}
						} else {
							c2[k2] = p
							c1[(hv>>s1)&(1<<4-1)] = p
							c0[(hv>>s0)&(1<<2-1)] = p
							d3[0][p>>16&255]++
							d3[1][p&255]++
							d3[2][p>>8&255]++
							if fixedAlpha {
								a3++
							} else {
								d3[3][p>>24]++
							}
						}
					} else {
						c3[k3] = p
						c2[(hv>>s2)&(1<<6-1)] = p
						c1[(hv>>s1)&(1<<4-1)] = p
						c0[(hv>>s0)&(1<<2-1)] = p
						d4[0][p>>16&255]++
						d4[1][p&255]++
						d4[2][p>>8&255]++
						if fixedAlpha {
							a4++
						} else {
							d4[3][p>>24]++
						}
					}
				} else {
					c4[k4] = p
					c3[(hv>>s3)&(1<<8-1)] = p
					c2[(hv>>s2)&(1<<6-1)] = p
					c1[(hv>>s1)&(1<<4-1)] = p
					c0[(hv>>s0)&(1<<2-1)] = p
				}
				i++
				continue
			}
			end := i + int(t.n)
			for last := ^pix[i]; i < end; i++ {
				if p := pix[i]; p != last {
					last = p
					hv := p * cacheMul
					c4[(hv>>s4)&(1<<10-1)] = p
					c3[(hv>>s3)&(1<<8-1)] = p
					c2[(hv>>s2)&(1<<6-1)] = p
					c1[(hv>>s1)&(1<<4-1)] = p
					c0[(hv>>s0)&(1<<2-1)] = p
				}
			}
		}
		copy(cnt0[histDist:histGreen], none.counts[histDist:histGreen])
		copy(cnt1[histDist:histGreen], none.counts[histDist:histGreen])
		copy(cnt2[histDist:histGreen], none.counts[histDist:histGreen])
		copy(cnt3[histDist:histGreen], none.counts[histDist:histGreen])
		copy(cnt4[histDist:histGreen], none.counts[histDist:histGreen])
		copy(cnt0[histGreen+numLiterals:histCache], none.counts[histGreen+numLiterals:histCache])
		copy(cnt1[histGreen+numLiterals:histCache], none.counts[histGreen+numLiterals:histCache])
		copy(cnt2[histGreen+numLiterals:histCache], none.counts[histGreen+numLiterals:histCache])
		copy(cnt3[histGreen+numLiterals:histCache], none.counts[histGreen+numLiterals:histCache])
		copy(cnt4[histGreen+numLiterals:histCache], none.counts[histGreen+numLiterals:histCache])
		for ch, base := range [3]int{histRed, histBlue, histGreen} {
			for v := range 256 {
				n0 := none.counts[base+v] - d0[ch][v]
				cnt0[base+v] = n0
				n1 := n0 - d1[ch][v]
				cnt1[base+v] = n1
				n2 := n1 - d2[ch][v]
				cnt2[base+v] = n2
				n3 := n2 - d3[ch][v]
				cnt3[base+v] = n3
				cnt4[base+v] = n3 - d4[ch][v]
			}
		}
		if fixedAlpha {
			n0 := none.counts[histAlpha+alphaSym] - a0
			cnt0[histAlpha+alphaSym] = n0
			n1 := n0 - a1
			cnt1[histAlpha+alphaSym] = n1
			n2 := n1 - a2
			cnt2[histAlpha+alphaSym] = n2
			n3 := n2 - a3
			cnt3[histAlpha+alphaSym] = n3
			cnt4[histAlpha+alphaSym] = n3 - a4
		} else {
			for v := range 256 {
				n0 := none.counts[histAlpha+v] - d0[3][v]
				cnt0[histAlpha+v] = n0
				n1 := n0 - d1[3][v]
				cnt1[histAlpha+v] = n1
				n2 := n1 - d2[3][v]
				cnt2[histAlpha+v] = n2
				n3 := n2 - d3[3][v]
				cnt3[histAlpha+v] = n3
				cnt4[histAlpha+v] = n3 - d4[3][v]
			}
		}
		h0.updateCost()
		h1.updateCost()
		h2.updateCost()
		h3.updateCost()
		h4.updateCost()
	}

	evalCache2 := func(b0, b1 int, h0, h1 *histogram) {
		cnt0 := h0.counts[:histCache+1<<uint(b0)]
		cnt1 := h1.counts[:histCache+1<<uint(b1)]
		var c0, c1 [1 << maxCacheBits]uint32
		var d0, d1 [4][256]uint32
		s0, s1 := uint(32-b0)&31, uint(32-b1)&31
		var a0, a1 uint32
		i := 0
		for _, t := range tokens {
			if t.n == 0 {
				p := t.v
				hv := p * cacheMul
				k1 := (hv >> s1) & (1<<maxCacheBits - 1)
				if c1[k1] == p {
					cnt1[histCache+k1]++
					k0 := (hv >> s0) & (1<<maxCacheBits - 1)
					if c0[k0] == p {
						cnt0[histCache+k0]++
						d0[0][p>>16&255]++
						d0[1][p&255]++
						d0[2][p>>8&255]++
						if fixedAlpha {
							a0++
						} else {
							d0[3][p>>24]++
						}
					} else {
						c0[k0] = p
						d1[0][p>>16&255]++
						d1[1][p&255]++
						d1[2][p>>8&255]++
						if fixedAlpha {
							a1++
						} else {
							d1[3][p>>24]++
						}
					}
				} else {
					c1[k1] = p
					c0[(hv>>s0)&(1<<maxCacheBits-1)] = p
				}
				i++
				continue
			}
			end := i + int(t.n)
			for last := ^pix[i]; i < end; i++ {
				if p := pix[i]; p != last {
					last = p
					hv := p * cacheMul
					c1[(hv>>s1)&(1<<maxCacheBits-1)] = p
					c0[(hv>>s0)&(1<<maxCacheBits-1)] = p
				}
			}
		}
		copy(cnt0[histDist:histGreen], none.counts[histDist:histGreen])
		copy(cnt1[histDist:histGreen], none.counts[histDist:histGreen])
		copy(cnt0[histGreen+numLiterals:histCache], none.counts[histGreen+numLiterals:histCache])
		copy(cnt1[histGreen+numLiterals:histCache], none.counts[histGreen+numLiterals:histCache])
		for ch, base := range [3]int{histRed, histBlue, histGreen} {
			for v := range 256 {
				n0 := none.counts[base+v] - d0[ch][v]
				cnt0[base+v] = n0
				cnt1[base+v] = n0 - d1[ch][v]
			}
		}
		if fixedAlpha {
			n0 := none.counts[histAlpha+alphaSym] - a0
			cnt0[histAlpha+alphaSym] = n0
			cnt1[histAlpha+alphaSym] = n0 - a1
		} else {
			for v := range 256 {
				n0 := none.counts[histAlpha+v] - d0[3][v]
				cnt0[histAlpha+v] = n0
				cnt1[histAlpha+v] = n0 - d1[3][v]
			}
		}
		h0.updateCost()
		h1.updateCost()
	}

	if par.Workers(nc) <= 1 && nc == 5 && cand[0] <= 2 && cand[1] <= 4 && cand[2] <= 6 && cand[3] <= 8 && cand[4] <= 10 {
		evalCache5(cand[0], cand[1], cand[2], cand[3], cand[4], hists[cand[0]], hists[cand[1]], hists[cand[2]], hists[cand[3]], hists[cand[4]])
	} else if par.Workers(nc) <= 1 && nc >= 4 && cand[nc-4] <= 4 && cand[nc-3] <= 6 && cand[nc-2] <= 8 && cand[nc-1] <= 10 {
		for _, b := range cand[:nc-4] {
			evalCache(b, hists[b])
		}
		b0, b1, b2, b3 := cand[nc-4], cand[nc-3], cand[nc-2], cand[nc-1]
		evalCache4(b0, b1, b2, b3, hists[b0], hists[b1], hists[b2], hists[b3])
	} else {
		par.Do(par.Workers(nc), nc, func(idx int) {
			b := cand[idx]
			evalCache(b, hists[b])
		})
	}

	bestBits := 0
	bestCost := none.cost
	for _, b := range cand {
		if hists[b].cost < bestCost {
			bestCost = hists[b].cost
			bestBits = b
		}
	}

	// Refine around the winning cache size by testing its immediate neighbors.
	if refine {
		var neighbors [2]int
		nn := 0
		for _, nb := range [2]int{bestBits - 1, bestBits + 1} {
			if nb >= 1 && nb <= limit && hists[nb] == nil {
				hists[nb] = newHistogram(nb)
				neighbors[nn] = nb
				nn++
			}
		}
		if nn > 0 {
			if par.Workers(nn) <= 1 && nn == 2 {
				evalCache2(neighbors[0], neighbors[1], hists[neighbors[0]], hists[neighbors[1]])
			} else {
				par.Do(par.Workers(nn), nn, func(idx int) {
					b := neighbors[idx]
					evalCache(b, hists[b])
				})
			}
			for _, b := range neighbors[:nn] {
				if hists[b].cost < bestCost {
					bestCost = hists[b].cost
					bestBits = b
				}
			}
		}
	}

	if bestBits == 0 {
		return 0, tokens, nil, nil
	}
	hits, hitsBuf := cacheHits(pix, bestBits)
	return bestBits, useCache(tokens, pix, hits, bestBits), hits, hitsBuf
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
func optimalTokens(pix []uint32, width int, m *matches, model *costModel, hits []bool, cacheBits int) ([]token, *[]token) {
	return optimalTokensGuided(pix, width, m, model, nil, nil, 0, 0, hits, cacheBits)
}

// optimalTokensRegional re-parses pixels using each region's clustered Huffman
// group cost model so smooth and textured regions choose matches according to
// their own local symbol costs.
func optimalTokensRegional(pix []uint32, width int, m *matches, models []*costModel, index []uint32, regionBits, perRow int, hits []bool, cacheBits int) ([]token, *[]token) {
	return optimalTokensGuided(pix, width, m, models[0], models, index, regionBits, perRow, hits, cacheBits)
}

func optimalTokensGuided(pix []uint32, width int, m *matches, defaultModel *costModel, models []*costModel, index []uint32, regionBits, perRow int, hits []bool, cacheBits int) ([]token, *[]token) {
	numParts := (len(pix) + chunkSize - 1) / chunkSize
	workers := par.Workers(numParts)
	if workers <= 1 {
		sc, _ := optimalScratchPool.Get().(*optimalScratch)
		if sc == nil {
			sc = new(optimalScratch)
		}
		defer optimalScratchPool.Put(sc)
		outBuf := acquireTokens(tokenHint(pix))
		out := *outBuf
		for i := range numParts {
			from, to := i*chunkSize, min((i+1)*chunkSize, len(pix))
			part := matches{dist: m.dist[from:to], length: m.length[from:to]}
			if m.nearLength != nil {
				part.nearDist, part.nearLength = m.nearDist[from:to], m.nearLength[from:to]
			}
			var h []bool
			if hits != nil {
				h = hits[from:to]
			}
			out = optimalChunkAppend(out, pix[from:to], width, from, &part, defaultModel, models, index, regionBits, perRow, h, cacheBits, sc.costs[:], sc.steps[:])
		}
		*outBuf = out
		return out, outBuf
	}
	partBufs := make([]*[]token, numParts)
	var mu sync.Mutex
	borrowed := make([]*optimalScratch, 0, workers)
	par.Each(workers, numParts, func() func(int) {
		sc, _ := optimalScratchPool.Get().(*optimalScratch)
		if sc == nil {
			sc = new(optimalScratch)
		}
		mu.Lock()
		borrowed = append(borrowed, sc)
		mu.Unlock()
		return func(i int) {
			from, to := i*chunkSize, min((i+1)*chunkSize, len(pix))
			part := matches{dist: m.dist[from:to], length: m.length[from:to]}
			if m.nearLength != nil {
				part.nearDist, part.nearLength = m.nearDist[from:to], m.nearLength[from:to]
			}
			var h []bool
			if hits != nil {
				h = hits[from:to]
			}
			partBufs[i] = optimalChunk(pix[from:to], width, from, &part, defaultModel, models, index, regionBits, perRow, h, cacheBits, sc.costs[:], sc.steps[:])
		}
	})
	for _, sc := range borrowed {
		optimalScratchPool.Put(sc)
	}
	if numParts == 1 {
		return *partBufs[0], partBufs[0]
	}
	total := 0
	for _, bp := range partBufs {
		total += len(*bp)
	}
	outBuf := acquireTokens(total)
	out := (*outBuf)[:total]
	off := 0
	for _, bp := range partBufs {
		p := *bp
		copy(out[off:], p)
		off += len(p)
		releaseTokens(bp)
	}
	*outBuf = out
	return out, outBuf
}

// optimalChunk does this for a chunk. It uses costs and steps, which must have
// one more element than pix, for the cheapest way to each position: its cost and
// the last token. When models is non-nil, the cost model tracks the pixel's
// clustered region group.
func optimalChunk(pix []uint32, width, basePos int, m *matches, model *costModel, models []*costModel, index []uint32, regionBits, perRow int, hits []bool, cacheBits int, costs []float32, steps []token) *[]token {
	count := optimalChunkDP(pix, width, basePos, m, model, models, index, regionBits, perRow, hits, cacheBits, costs, steps)
	bp := acquireTokens(count)
	tokens := (*bp)[:count]
	for i := len(pix); i > 0; {
		count--
		tokens[count] = steps[i]
		i -= int(max(steps[i].n, 1))
	}
	*bp = tokens
	return bp
}

func optimalChunkAppend(dst []token, pix []uint32, width, basePos int, m *matches, model *costModel, models []*costModel, index []uint32, regionBits, perRow int, hits []bool, cacheBits int, costs []float32, steps []token) []token {
	count := optimalChunkDP(pix, width, basePos, m, model, models, index, regionBits, perRow, hits, cacheBits, costs, steps)
	base := len(dst)
	if cap(dst)-base < count {
		grown := make([]token, base, max(cap(dst)*2, base+count))
		copy(grown, dst)
		dst = grown
	}
	dst = dst[:base+count]
	pos := base + count
	for i := len(pix); i > 0; {
		pos--
		dst[pos] = steps[i]
		i -= int(max(steps[i].n, 1))
	}
	return dst
}

func optimalChunkDP(pix []uint32, width, basePos int, m *matches, model *costModel, models []*costModel, index []uint32, regionBits, perRow int, hits []bool, cacheBits int, costs []float32, steps []token) int {
	n := len(pix)
	costs, steps = costs[:n+1], steps[:n+1]
	costs[0] = 0
	for i := range costs[1:] {
		costs[1+i] = math.MaxFloat32
	}
	lastDist, lastCode, lastDistSym := int32(0), uint32(0), 0
	lastNearDist, lastNearCode, lastNearSym := int32(0), uint32(0), 0
	covered := 0 // the end of the last long match
	mLen := m.length[:n]
	mDist := m.dist[:n]
	nearLen := m.nearLength
	nearDist := m.nearDist
	hasNear := nearLen != nil
	if hasNear {
		nearLen = nearLen[:n]
		nearDist = nearDist[:n]
	}
	hasHits := hits != nil
	if hasHits {
		hits = hits[:n]
	}
	regional := models != nil
	cacheShift := uint(32-cacheBits) & 31
	x, y := 0, 0
	regionMask := 0
	if regional {
		y = basePos / width
		x = basePos - y*width
		regionMask = (1 << regionBits) - 1
		model = models[index[y>>regionBits*perRow+x>>regionBits]]
	}
	// The last literal, as neighbors are often equal.
	litPixel, litCost, litModel := uint32(0), float32(0), (*costModel)(nil)
	for i := 0; i < n; i++ {
		p := pix[i]
		if regional {
			if x&regionMask == 0 {
				model = models[index[y>>regionBits*perRow+x>>regionBits]]
			}
			x++
			if x == width {
				x = 0
				y++
			}
		}
		cost := costs[i]
		t := token{0, p}
		c := cost
		if hasHits && hits[i] {
			idx := (p * cacheMul) >> cacheShift
			t = token{-1, idx}
			c += model.cache[idx]
		} else {
			if p != litPixel || model != litModel {
				litPixel, litModel = p, model
				litCost = model.alpha[p>>24] + model.red[p>>16&255] + model.green[p>>8&255] + model.blue[p&255]
			}
			c += litCost
		}
		if c < costs[i+1] {
			costs[i+1], steps[i+1] = c, t
		}
		if hasNear {
			if rawNL := nearLen[i]; rawNL >= 2 {
				nl := min(rawNL, int32(n-i))
				if nl >= 2 {
					if d := nearDist[i]; d != lastNearDist {
						lastNearDist = d
						lastNearCode = uint32(distanceToCode(int(d), width))
						lastNearSym = prefixSymbol(int(lastNearCode))
					}
					nc := cost + model.dist[lastNearSym]
					for s, l := range longestOf {
						l = min(l, nl)
						if c := nc + model.length[s]; c < costs[i+int(l)] {
							costs[i+int(l)], steps[i+int(l)] = c, token{l, lastNearCode}
						}
						if l == nl {
							break
						}
					}
				}
			}
		}
		rawL := mLen[i]
		if rawL < 2 {
			continue
		}
		length := min(rawL, int32(n-i))
		if length < 2 {
			continue
		}
		end := i + int(length)
		if d := mDist[i]; d != lastDist {
			lastDist = d
			lastCode = uint32(distanceToCode(int(d), width))
			lastDistSym = prefixSymbol(int(lastCode))
		}
		cost += model.dist[lastDistSym]
		if end <= covered {
			// Inside a long match, try this one only if it gets to its end at
			// a lower cost.
			sym := prefixSym[(length-1)&(maxMatch-1)]
			if cost+model.length[sym] >= costs[end] {
				if regional || hasNear || length < 8 {
					continue
				}
				// The next pixels have the same outcome while the costs up to
				// them, the match, and the symbol of its length are the same.
				same, d, raw := costs[i], mDist[i], i+int(rawL)
				for last := end - int(longestOf[sym-1]) - 1; i < last; i++ {
					if costs[i+1] != same || costs[i+2] > same || mDist[i+1] != d || i+1+int(mLen[i+1]) != raw {
						break
					}
				}
				continue
			}
		} else if length >= longMatch {
			from := max(i, covered) + 1
			s := int(prefixSym[(from-i-1)&(maxMatch-1)])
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
			if length == maxMatch && !regional && !hasNear {
				// In larger flat areas, one match follows the other.
				for d := mDist[i]; i+2 < end && mLen[i+2] == maxMatch && mDist[i+2] == d; {
					i++
				}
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
	return count
}
