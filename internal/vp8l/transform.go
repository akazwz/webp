package vp8l

import (
	"cmp"
	"math/bits"
	"slices"

	"github.com/akazwz/webp/internal/dsp"
	"github.com/akazwz/webp/internal/par"
)

// predictRow writes the residuals of row[from:to] under a predictor mode.
// Both from and the row number must be positive.
func predictRow(out, row, top []uint32, from, to, mode int) {
	n := to - from
	out = out[:n]
	cur, left := row[from:to], row[from-1:to-1]
	// top may extend into the current row, by one pixel.
	t, tl, tr := top[from:to], top[from-1:to-1], top[from+1:to+1]
	if done := dsp.PixelResiduals(out, cur, left, t, tl, tr, mode); done > 0 {
		if done == n {
			return
		}
		out, cur, left, t, tl, tr = out[done:], cur[done:], left[done:], t[done:], tl[done:], tr[done:]
		n -= done
	}
	cur, left, t, tl, tr = cur[:n], left[:n], t[:n], tl[:n], tr[:n]
	switch mode {
	case 0:
		for i, p := range cur {
			out[i] = subPixels(p, black)
		}
	case 1:
		for i, p := range cur {
			out[i] = subPixels(p, left[i])
		}
	case 2:
		for i, p := range cur {
			out[i] = subPixels(p, t[i])
		}
	case 3:
		for i, p := range cur {
			out[i] = subPixels(p, tr[i])
		}
	case 4:
		for i, p := range cur {
			out[i] = subPixels(p, tl[i])
		}
	case 5:
		for i, p := range cur {
			out[i] = subPixels(p, average(average(left[i], tr[i]), t[i]))
		}
	case 6:
		for i, p := range cur {
			out[i] = subPixels(p, average(left[i], tl[i]))
		}
	case 7:
		for i, p := range cur {
			out[i] = subPixels(p, average(left[i], t[i]))
		}
	case 8:
		for i, p := range cur {
			out[i] = subPixels(p, average(tl[i], t[i]))
		}
	case 9:
		for i, p := range cur {
			out[i] = subPixels(p, average(t[i], tr[i]))
		}
	case 10:
		for i, p := range cur {
			out[i] = subPixels(p, average(average(left[i], tl[i]), average(t[i], tr[i])))
		}
	case 11:
		for i, p := range cur {
			out[i] = subPixels(p, selectPixel(left[i], t[i], tl[i]))
		}
	case 12:
		for i, p := range cur {
			out[i] = subPixels(p, clampedGradient(left[i], t[i], tl[i]))
		}
	case 13:
		for i, p := range cur {
			out[i] = subPixels(p, clampedHalf(left[i], t[i], tl[i]))
		}
	}
}

// predictRowL1 returns the L1 energy of row[from:to] under a predictor mode
// without writing residuals to memory.
func predictRowL1(row, top []uint32, from, to, mode int) uint32 {
	n := to - from
	cur, left := row[from:to], row[from-1:to-1]
	t, tl, tr := top[from:to], top[from-1:to-1], top[from+1:to+1]
	done, sum := dsp.PixelResidualsL1(cur, left, t, tl, tr, mode)
	if done == n {
		return sum
	}
	cur, left, t, tl, tr = cur[done:], left[done:], t[done:], tl[done:], tr[done:]
	addL1 := func(r uint32) {
		b0 := byte(r)
		b1 := byte(r >> 8)
		b2 := byte(r >> 16)
		b3 := byte(r >> 24)
		sum += uint32(min(b0, -b0)) + uint32(min(b1, -b1)) + uint32(min(b2, -b2)) + uint32(min(b3, -b3))
	}
	switch mode {
	case 0:
		for _, p := range cur {
			addL1(subPixels(p, black))
		}
	case 1:
		for i, p := range cur {
			addL1(subPixels(p, left[i]))
		}
	case 2:
		for i, p := range cur {
			addL1(subPixels(p, t[i]))
		}
	case 3:
		for i, p := range cur {
			addL1(subPixels(p, tr[i]))
		}
	case 4:
		for i, p := range cur {
			addL1(subPixels(p, tl[i]))
		}
	case 5:
		for i, p := range cur {
			addL1(subPixels(p, average(average(left[i], tr[i]), t[i])))
		}
	case 6:
		for i, p := range cur {
			addL1(subPixels(p, average(left[i], tl[i])))
		}
	case 7:
		for i, p := range cur {
			addL1(subPixels(p, average(left[i], t[i])))
		}
	case 8:
		for i, p := range cur {
			addL1(subPixels(p, average(tl[i], t[i])))
		}
	case 9:
		for i, p := range cur {
			addL1(subPixels(p, average(t[i], tr[i])))
		}
	case 10:
		for i, p := range cur {
			addL1(subPixels(p, average(average(left[i], tl[i]), average(t[i], tr[i]))))
		}
	case 11:
		for i, p := range cur {
			addL1(subPixels(p, selectPixel(left[i], t[i], tl[i])))
		}
	case 12:
		for i, p := range cur {
			addL1(subPixels(p, clampedGradient(left[i], t[i], tl[i])))
		}
	case 13:
		for i, p := range cur {
			addL1(subPixels(p, clampedHalf(left[i], t[i], tl[i])))
		}
	}
	return sum
}

// channelCounts counts the values of blue, green, red and alpha.
type channelCounts [4][256]uint32

func (c *channelCounts) add(pix []uint32) {
	for _, p := range pix {
		c.addPixel(p)
	}
}

func (c *channelCounts) addPixel(p uint32) {
	c[0][p&255]++
	c[1][p>>8&255]++
	c[2][p>>16&255]++
	c[3][p>>24]++
}

// varyingChannels returns which channels have more than one value, in the
// order of channelCounts. Others cost nothing with any transform.
func varyingChannels(pix []uint32) []int {
	first := pix[0]
	diff := uint32(0)
	for _, p := range pix {
		diff |= p ^ first
		if diff == 0xffffffff {
			break
		}
	}
	var channels []int
	for k := range 4 {
		if diff>>(8*k)&255 != 0 {
			channels = append(channels, k)
		}
	}
	return channels
}

// smallBonus rewards values close to zero, which later stages like.
func smallBonus(c *[256]uint32, zeroWeight float32) float32 {
	sum := float32(zeroWeight * float32(c[0]))
	w := float32(0.94)
	for i := 1; i < 16; i++ {
		sum += float32(w * float32(c[i]+c[256-i]))
		w *= 0.6
	}
	return sum / 10
}

// Predictors tried per tile.
var (
	allPredictors  = []int{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13}
	fastPredictors = []int{1, 2, 7, 12}
)

// A tileGroup is a number of rows of tiles that are handled with the same counts
// of what is above, so that they can be handled at the same time.
type tileGroup struct{ from, to int }

// tileGroups divides rows into groups large enough to utilize multiple cores
// right from the start while still warming up global counts early.
func tileGroups(rows int) []tileGroup {
	var groups []tileGroup
	for from, step := 0, 4; from < rows; step = min(step*2, 16) {
		to := min(from+step, rows)
		groups = append(groups, tileGroup{from, to})
		from = to
	}
	return groups
}

// tileWorkers returns how many goroutines to use for a group.
func (g tileGroup) workers(perRow, bits int) int {
	return min(g.to-g.from, max((g.to-g.from)*perRow<<(2*bits)/2048, 1))
}

const tileSyncBatch = 4

// predictFast chooses each tile's predictor purely by register-only SIMD L1
// residual energy with zero cross-row synchronization or histogram overhead.
func predictFast(pix []uint32, width, height, bits int, modes []int) (residuals []uint32, resBuf *[]uint32, tileModes []uint32) {
	resBuf = acquireUint32s(len(pix))
	residuals = *resBuf
	residuals[0] = subPixels(pix[0], black)
	for x := 1; x < width; x++ {
		residuals[x] = subPixels(pix[x], pix[x-1])
	}
	for o := width; o < len(pix); o += width {
		residuals[o] = subPixels(pix[o], pix[o-width])
	}
	perRow := tiles(width, bits)
	tileRows := tiles(height, bits)
	tileModes = make([]uint32, perRow*tileRows)
	size := 1 << bits
	par.Do(par.Workers(tileRows), tileRows, func(ty int) {
		y0 := max(ty<<bits, 1)
		y1 := min((ty+1)<<bits, height)
		base := ty * perRow
		if y1 <= y0 {
			for tx := range perRow {
				tileModes[base+tx] = black
			}
			return
		}
		for tx := range perRow {
			x0 := max(tx<<bits, 1)
			x1 := min((tx+1)<<bits, width)
			if x1 <= x0 {
				tileModes[base+tx] = black
				continue
			}
			bestMode := modes[0]
			bestL1 := ^uint32(0)
			rowStep := 1
			if y1-y0 >= 8 {
				rowStep = 2
			}
			for _, mode := range modes {
				var l1 uint32
				for y := y0; y < y1; y += rowStep {
					l1 += predictRowL1(pix[y*width:], pix[(y-1)*width:], x0, x1, mode)
					if l1 >= bestL1 {
						break
					}
				}
				if l1 < bestL1 {
					bestL1, bestMode = l1, mode
					if l1 == 0 {
						break
					}
				}
			}
			tileModes[base+tx] = black | uint32(bestMode)<<8
			for y := y0; y < y1; y++ {
				predictRow(residuals[y*width+x0:], pix[y*width:], pix[(y-1)*width:], x0, x1, bestMode)
			}
		}
	})
	_ = size
	return residuals, resBuf, tileModes
}

// predict chooses a predictor for each tile and returns the residuals (backed
// by a pooled slice), its pool handle, and the image of modes.
func predict(pix []uint32, width, height, bits int, modes []int, prefilter int) (residuals []uint32, resBuf *[]uint32, tileModes []uint32) {
	resBuf = acquireUint32s(len(pix))
	residuals = *resBuf
	residuals[0] = subPixels(pix[0], black)
	for x := 1; x < width; x++ {
		residuals[x] = subPixels(pix[x], pix[x-1])
	}
	for o := width; o < len(pix); o += width {
		residuals[o] = subPixels(pix[o], pix[o-width])
	}

	perRow := tiles(width, bits)
	batches := (perRow + tileSyncBatch - 1) / tileSyncBatch
	tileModes = make([]uint32, perRow*tiles(height, bits))
	channels := varyingChannels(pix)
	var total [4]runningCounts
	var counts channelCounts
	counts.add(residuals[:width])
	for _, k := range channels {
		total[k].add(&counts[k])
	}
	p := &predictor{pix: pix, residuals: residuals, tileModes: tileModes, width: width, height: height, bits: bits, modes: modes, channels: channels, prefilter: prefilter}
	groups := tileGroups(len(tileModes) / perRow)
	if par.Workers(len(tileModes)/perRow) <= 1 {
		w := p.newWorker()
		var added [16][4][256]uint32
		for _, g := range groups {
			gn := g.to - g.from
			for i := range gn {
				added[i] = [4][256]uint32{}
				w.total = total
				w.added = &added[i]
				base := (g.from + i) * perRow
				for x := range perRow {
					w.predictTile(base + x)
				}
			}
			for i := range gn {
				for _, k := range channels {
					total[k].add(&added[i][k])
				}
			}
		}
		return residuals, resBuf, tileModes
	}
	for _, g := range groups {
		added := make([][4][256]uint32, g.to-g.from)
		par.Grid(g.workers(perRow, bits), g.to-g.from, batches, func() func(int, func()) {
			w := p.newWorker()
			return func(row int, wait func()) {
				w.total = total
				w.added = &added[row]
				base := (g.from + row) * perRow
				for bx := 0; bx < perRow; bx += tileSyncBatch {
					wait()
					end := min(bx+tileSyncBatch, perRow)
					for x := bx; x < end; x++ {
						w.predictTile(base + x)
					}
				}
			}
		})
		for i := range added {
			for _, k := range channels {
				total[k].add(&added[i][k])
			}
		}
	}
	return residuals, resBuf, tileModes
}

type predictor struct {
	pix, residuals, tileModes []uint32
	width, height, bits       int
	modes, channels           []int
	prefilter                 int
}

// tileHist tracks a 256-bin histogram alongside a 256-bit non-zero mask so
// clearing, entropy scoring, and accumulation touch only populated bins.
type tileHist struct {
	counts [256]uint32
	mask   [4]uint64
}

func (h *tileHist) clear() {
	for w := range 4 {
		m := h.mask[w]
		if m == 0 {
			continue
		}
		base := w * 64
		for m != 0 {
			h.counts[base+bits.TrailingZeros64(m)] = 0
			m &= m - 1
		}
		h.mask[w] = 0
	}
}

type predictWorker struct {
	*predictor
	total              [4]runningCounts // of the groups above, and of this row
	added              *[4][256]uint32  // by this row
	counts, bestCounts *[4]tileHist
	histBuf            [2][4]tileHist
	trial, best        []uint32
}

func (p *predictor) newWorker() *predictWorker {
	n := 1 << (2 * p.bits)
	w := &predictWorker{predictor: p, trial: make([]uint32, n), best: make([]uint32, n)}
	w.counts = &w.histBuf[0]
	w.bestCounts = &w.histBuf[1]
	return w
}

// predictTile chooses the mode of tile i and stores the residuals.
func (w *predictWorker) predictTile(i int) {
	pix, tileModes, width, height, tileBits, channels := w.pix, w.tileModes, w.width, w.height, w.bits, w.channels
	total, counts, bestCounts := &w.total, w.counts, w.bestCounts
	trial, best := w.trial, w.best
	perRow, size := tiles(width, tileBits), 1<<tileBits
	x0, y0 := i%perRow<<tileBits, i/perRow<<tileBits
	x1, y1 := min(x0+size, width), min(y0+size, height)
	x0, y0 = max(x0, 1), max(y0, 1)
	n := x1 - x0
	if n <= 0 || y1 <= y0 {
		tileModes[i] = black
		return
	}
	tried := w.modes
	var filtered [8]int
	if uniform(pix, width, x0, y0, x1, y1) {
		// All modes but the first predict perfectly.
		nearby := 1
		if i%perRow > 0 && tileModes[i-1] != black {
			nearby = int(tileModes[i-1] >> 8 & 15)
		} else if i >= perRow && tileModes[i-perRow] != black {
			nearby = int(tileModes[i-perRow] >> 8 & 15)
		}
		filtered[0] = nearby
		tried = filtered[:1]
	} else if w.prefilter > 0 && len(tried) > w.prefilter {
		// Prefilter modes with register-only SIMD L1 energy before full entropy.
		var keys [14]uint64
		zeroMode := -1
		for idx, mode := range tried {
			var l1 uint32
			for y := y0; y < y1; y++ {
				l1 += predictRowL1(pix[y*width:], pix[(y-1)*width:], x0, x1, mode)
			}
			if l1 == 0 && mode != 0 {
				zeroMode = mode
				break
			}
			keys[idx] = uint64(l1)<<4 | uint64(mode)
		}
		if zeroMode >= 0 {
			filtered[0] = zeroMode
			tried = filtered[:1]
		} else {
			keep := min(w.prefilter, len(tried))
			// Partial selection sort for the smallest keep keys.
			for a := range keep {
				minIdx := a
				for b := a + 1; b < len(tried); b++ {
					if keys[b] < keys[minIdx] {
						minIdx = b
					}
				}
				keys[a], keys[minIdx] = keys[minIdx], keys[a]
				filtered[a] = int(keys[a] & 15)
			}
			nf := keep
			addUnique := func(m int) {
				for _, e := range filtered[:nf] {
					if e == m {
						return
					}
				}
				if nf < len(filtered) {
					filtered[nf] = m
					nf++
				}
			}
			if i%perRow > 0 && tileModes[i-1] != black {
				addUnique(int(tileModes[i-1] >> 8 & 15))
			}
			if i >= perRow && tileModes[i-perRow] != black {
				addUnique(int(tileModes[i-perRow] >> 8 & 15))
			}
			tried = filtered[:nf]
		}
	}
	bestMode, bestCost := 0, float32(maxCost)
	for _, mode := range tried {
		for _, k := range channels {
			counts[k].clear()
		}
		for y := y0; y < y1; y++ {
			out := trial[(y-y0)*n:][:n]
			predictRow(out, pix[y*width:], pix[(y-1)*width:], x0, x1, mode)
			if len(channels) == 1 {
				c, shift := &counts[channels[0]].counts, uint(8*channels[0])&31
				for _, p := range out {
					c[p>>shift&255]++
				}
			} else if len(channels) == 3 && channels[0] == 0 && channels[1] == 1 && channels[2] == 2 {
				c0, c1, c2 := &counts[0].counts, &counts[1].counts, &counts[2].counts
				for _, p := range out {
					c0[p&255]++
					c1[p>>8&255]++
					c2[p>>16&255]++
				}
			} else {
				c0, c1, c2, c3 := &counts[0].counts, &counts[1].counts, &counts[2].counts, &counts[3].counts
				for _, p := range out {
					c0[p&255]++
					c1[p>>8&255]++
					c2[p>>16&255]++
					c3[p>>24]++
				}
			}
		}
		cost := float32(0)
		for _, k := range channels {
			dsp.NonZeroMask256(&counts[k].counts, &counts[k].mask)
			cost += total[k].combinedEntropyMask(&counts[k].counts, &counts[k].mask) - smallBonus(&counts[k].counts, 1)
		}
		m := black | uint32(mode)<<8
		if i >= perRow && tileModes[i-perRow] == m {
			cost -= 15
		}
		if i%perRow > 0 && tileModes[i-1] == m {
			cost -= 15
		}
		if cost < bestCost {
			bestCost, bestMode = cost, mode
			trial, best = best, trial
			counts, bestCounts = bestCounts, counts
		}
	}
	w.counts, w.bestCounts = counts, bestCounts
	tileModes[i] = black | uint32(bestMode)<<8
	for _, k := range channels {
		h := &bestCounts[k]
		total[k].addMask(&h.counts, &h.mask)
		dst := &w.added[k]
		for word := range 4 {
			m := h.mask[word]
			base := word * 64
			for m != 0 {
				v := base + bits.TrailingZeros64(m)
				m &= m - 1
				dst[v] += h.counts[v]
			}
		}
	}
	for y := y0; y < y1; y++ {
		copy(w.residuals[y*width+x0:], best[(y-y0)*n:][:n])
	}
}

// uniform reports whether a tile and all pixels that predict it are the same.
func uniform(pix []uint32, width, x0, y0, x1, y1 int) bool {
	color := pix[y0*width+x0]
	for y := y0 - 1; y < y1; y++ {
		// The pixel above right of the last column may be in the next row.
		for _, p := range pix[y*width+x0-1 : min(y*width+x1+1, y1*width)] {
			if p != color {
				return false
			}
		}
	}
	return true
}

func allEqual(pix []uint32, color uint32, width, x0, y0, x1, y1 int) bool {
	for y := y0; y < y1; y++ {
		for _, p := range pix[y*width+x0 : y*width+x1] {
			if p != color {
				return false
			}
		}
	}
	return true
}

// decorrelateFast estimates each tile's cross-color multipliers directly via
// closed-form integer least squares with zero search loop or cross-row sync.
func decorrelateFast(pix []uint32, width, height, bits int) []uint32 {
	perRow := tiles(width, bits)
	tileRows := tiles(height, bits)
	multipliers := make([]uint32, perRow*tileRows)
	size := 1 << bits
	divRound := func(num, den int64) int {
		if den <= 0 {
			return 0
		}
		var q int64
		if num >= 0 {
			q = (num + den/2) / den
		} else {
			q = -((-num + den/2) / den)
		}
		return min(max(int(q), -128), 127)
	}
	snap := func(m int) int {
		if m >= -3 && m <= 3 {
			return 0
		}
		if m > 0 {
			return min((m+2)&^3, 124)
		}
		return max(-((-m + 2) &^ 3), -128)
	}
	par.Do(par.Workers(tileRows), tileRows, func(ty int) {
		y0 := ty << bits
		y1 := min(y0+size, height)
		base := ty * perRow
		for tx := range perRow {
			x0 := tx << bits
			x1 := min(x0+size, width)
			sGG, sRG, sBG, sRR, sBR := dsp.CrossColorStats(pix, width, x0, y0, x1, y1)
			g2r := snap(divRound(32*int64(sRG), int64(sGG)))
			gGG, gRR, gRG, gBG, gBR := int64(sGG), int64(sRR), int64(sRG), int64(sBG), int64(sBR)
			if gGG > 1<<20 || gRR > 1<<20 {
				gGG >>= 4
				gRR >>= 4
				gRG >>= 4
				gBG >>= 4
				gBR >>= 4
			}
			var g2b, r2b int
			if det := gGG*gRR - gRG*gRG; det > 0 {
				g2b = snap(divRound(32*(gBG*gRR-gBR*gRG), det))
				r2b = snap(divRound(32*(gBR*gGG-gBG*gRG), det))
			} else {
				g2b = snap(divRound(32*int64(sBG), int64(sGG)))
			}
			if g2r == 0 && g2b == 0 && r2b == 0 {
				multipliers[base+tx] = black
				continue
			}
			multipliers[base+tx] = black | uint32(uint8(r2b))<<16 | uint32(uint8(g2b))<<8 | uint32(uint8(g2r))
			dsp.SubScaledTile(pix, width, x0, y0, x1, y1, int8(g2r), int8(g2b), int8(r2b))
		}
	})
	return multipliers
}

// decorrelate replaces red and blue in pix by their difference from what the
// other channels suggest, and returns the image of multipliers.
func decorrelate(pix []uint32, width, height, bits, steps int) []uint32 {
	perRow := tiles(width, bits)
	batches := (perRow + tileSyncBatch - 1) / tileSyncBatch
	multipliers := make([]uint32, perRow*tiles(height, bits))
	var totalRed, totalBlue runningCounts
	groups := tileGroups(len(multipliers) / perRow)
	if par.Workers(len(multipliers)/perRow) <= 1 {
		w := newDecorrelator(pix, multipliers, width, height, bits, steps)
		var added [16][2][256]uint32
		for _, g := range groups {
			gn := g.to - g.from
			for i := range gn {
				added[i] = [2][256]uint32{}
				w.totalRed, w.totalBlue = totalRed, totalBlue
				w.added = [2]*[256]uint32{&added[i][0], &added[i][1]}
				base := (g.from + i) * perRow
				for x := range perRow {
					w.decorrelateTile(base + x)
				}
			}
			for i := range gn {
				totalRed.add(&added[i][0])
				totalBlue.add(&added[i][1])
			}
		}
		return multipliers
	}
	for _, g := range groups {
		type counts struct{ red, blue [256]uint32 }
		added := make([]counts, g.to-g.from)
		par.Grid(g.workers(perRow, bits), g.to-g.from, batches, func() func(int, func()) {
			w := newDecorrelator(pix, multipliers, width, height, bits, steps)
			return func(row int, wait func()) {
				w.totalRed, w.totalBlue = totalRed, totalBlue
				w.added = [2]*[256]uint32{&added[row].red, &added[row].blue}
				base := (g.from + row) * perRow
				for bx := 0; bx < perRow; bx += tileSyncBatch {
					wait()
					end := min(bx+tileSyncBatch, perRow)
					for x := bx; x < end; x++ {
						w.decorrelateTile(base + x)
					}
				}
			}
		})
		for i := range added {
			totalRed.add(&added[i].red)
			totalBlue.add(&added[i].blue)
		}
	}
	return multipliers
}

type decorrelator struct {
	pix, multipliers           []uint32
	width, height, bits, steps int
	totalRed, totalBlue        runningCounts   // of the groups above, and of this row
	added                      [2]*[256]uint32 // red and blue, by this row
	planes                     []int16
	counts, reds, blues        *tileHist
	histBuf                    [3]tileHist
}

func newDecorrelator(pix, multipliers []uint32, width, height, bits, steps int) *decorrelator {
	d := &decorrelator{pix: pix, multipliers: multipliers, width: width, height: height, bits: bits, steps: steps,
		planes: make([]int16, 7<<(2*bits))}
	d.counts = &d.histBuf[0]
	d.reds = &d.histBuf[1]
	d.blues = &d.histBuf[2]
	return d
}

func (w *decorrelator) add(reds, blues *tileHist) {
	w.totalRed.addMask(&reds.counts, &reds.mask)
	w.totalBlue.addMask(&blues.counts, &blues.mask)
	dstR, dstB := w.added[0], w.added[1]
	for word := range 4 {
		base := word * 64
		for m := reds.mask[word]; m != 0; m &= m - 1 {
			v := base + bits.TrailingZeros64(m)
			dstR[v] += reds.counts[v]
		}
		for m := blues.mask[word]; m != 0; m &= m - 1 {
			v := base + bits.TrailingZeros64(m)
			dstB[v] += blues.counts[v]
		}
	}
}

// decorrelateTile chooses the multipliers of tile i and applies them.
func (w *decorrelator) decorrelateTile(i int) {
	pix, multipliers, width, height, bits := w.pix, w.multipliers, w.width, w.height, w.bits
	totalRed, totalBlue := &w.totalRed, &w.totalBlue
	perRow, size := tiles(width, bits), 1<<bits
	// The channels of a tile. Those that predict others are signed.
	planes := w.planes
	area := size * size
	red, blue := planes[:area], planes[area:2*area]
	signedRed, signedGreen := planes[2*area:3*area], planes[3*area:4*area]
	out := planes[4*area : 5*area]
	bestRed, bestBlue := planes[5*area:6*area], planes[6*area:7*area]
	// countInto sets out for the n pixels of a tile and fills dst with histogram counts.
	countInto := func(dst *tileHist, n int, v []int16, green, red int) {
		dst.clear()
		var s []int16
		if green == 0 && red == 0 {
			s = v[:n]
			copy(out[:n], s)
		} else {
			dsp.SubtractScaled(out[:(n+7)&^7], v, signedGreen, signedRed, int8(green), int8(red))
			s = out[:n]
		}
		c := &dst.counts
		j := 0
		for ; j+4 <= len(s); j += 4 {
			c[uint8(s[j])]++
			c[uint8(s[j+1])]++
			c[uint8(s[j+2])]++
			c[uint8(s[j+3])]++
		}
		for ; j < len(s); j++ {
			c[uint8(s[j])]++
		}
		dsp.NonZeroMask256(c, &dst.mask)
	}
	x0, y0 := i%perRow<<bits, i/perRow<<bits
	x1, y1 := min(x0+size, width), min(y0+size, height)
	if color := pix[y0*width+x0]; allEqual(pix, color, width, x0, y0, x1, y1) {
		// There is nothing to gain.
		multipliers[i] = black
		w.reds.clear()
		w.blues.clear()
		cnt := uint32((x1 - x0) * (y1 - y0))
		rv, bv := color>>16&255, color&255
		w.reds.counts[rv] = cnt
		w.reds.mask[rv>>6] = 1 << (rv & 63)
		w.blues.counts[bv] = cnt
		w.blues.mask[bv>>6] = 1 << (bv & 63)
		w.add(w.reds, w.blues)
		return
	}
	n := 0
	var sGG, sRG, sBG, sRR, sBR int32
	for y := y0; y < y1; y++ {
		for _, p := range pix[y*width+x0 : y*width+x1] {
			r8, g8, b8 := int8(p>>16), int8(p>>8), int8(p)
			red[n], blue[n] = int16(uint8(r8)), int16(uint8(b8))
			signedRed[n], signedGreen[n] = int16(r8), int16(g8)
			g, r, b := int32(g8), int32(r8), int32(b8)
			sGG += g * g
			sRG += r * g
			sBG += b * g
			sRR += r * r
			sBR += b * r
			n++
		}
	}
	left, above := uint32(0), uint32(0)
	if i%perRow > 0 {
		left = multipliers[i-1]
	}
	if i >= perRow {
		above = multipliers[i-perRow]
	}
	// bonus favors multipliers that are zero or occur nearby.
	bonus := func(m int, shift uint) (b float32) {
		if m == 0 {
			b += 3
		}
		if uint8(m) == uint8(left>>shift) {
			b += 3
		}
		if uint8(m) == uint8(above>>shift) {
			b += 3
		}
		return
	}
	divRound := func(num, den int64) int {
		if den <= 0 {
			return 0
		}
		var q int64
		if num >= 0 {
			q = (num + den/2) / den
		} else {
			q = -((-num + den/2) / den)
		}
		return min(max(int(q), -128), 127)
	}
	g2r0 := divRound(32*int64(sRG), int64(sGG))
	gGG, gRR, gRG, gBG, gBR := int64(sGG), int64(sRR), int64(sRG), int64(sBG), int64(sBR)
	if gGG > 1<<20 || gRR > 1<<20 {
		gGG >>= 4
		gRR >>= 4
		gRG >>= 4
		gBG >>= 4
		gBR >>= 4
	}
	var g2b0, r2b0 int
	if det := gGG*gRR - gRG*gRG; det > 0 {
		g2b0 = divRound(32*(gBG*gRR-gBR*gRG), det)
		r2b0 = divRound(32*(gBR*gGG-gBG*gRG), det)
	} else {
		g2b0 = divRound(32*int64(sBG), int64(sGG))
	}

	redCost := func(greenToRed int) float32 {
		countInto(w.counts, n, red, greenToRed, 0)
		return totalRed.combinedEntropyMask(&w.counts.counts, &w.counts.mask) - smallBonus(&w.counts.counts, 3) - bonus(greenToRed, 0)
	}
	blueCost := func(greenToBlue, redToBlue int) float32 {
		countInto(w.counts, n, blue, greenToBlue, redToBlue)
		return totalBlue.combinedEntropyMask(&w.counts.counts, &w.counts.mask) - smallBonus(&w.counts.counts, 3) - bonus(greenToBlue, 8) - bonus(redToBlue, 16)
	}

	// Evaluate closed-form regression guess plus zero and neighbors, then refine locally.
	// Save the winning residuals and histograms as we go to avoid recomputing at the end.
	greenToRed, best := 0, redCost(0)
	w.counts, w.reds = w.reds, w.counts
	copy(bestRed[:n], out[:n])
	tryRed := func(cand int) {
		if cost := redCost(cand); cost < best {
			greenToRed, best = cand, cost
			w.counts, w.reds = w.reds, w.counts
			copy(bestRed[:n], out[:n])
		}
	}
	var seenR [4]int
	seenR[0] = 0
	nr := 1
	for _, cand := range [3]int{g2r0, int(int8(left)), int(int8(above))} {
		dup := false
		for _, s := range seenR[:nr] {
			if s == cand {
				dup = true
				break
			}
		}
		if dup {
			continue
		}
		seenR[nr] = cand
		nr++
		tryRed(cand)
	}
	var redSteps []int
	switch {
	case w.steps <= 3:
		if greenToRed != 0 {
			redSteps = []int{4}
		}
	case w.steps >= 6:
		redSteps = []int{2, 1}
	default:
		if greenToRed != 0 || g2r0 != 0 {
			redSteps = []int{3}
		}
	}
	for _, d := range redSteps {
		center := greenToRed
		for _, off := range [2]int{-d, d} {
			if m := center + off; m >= -128 && m < 128 {
				tryRed(m)
			}
		}
	}

	greenToBlue, redToBlue := 0, 0
	best = blueCost(0, 0)
	w.counts, w.blues = w.blues, w.counts
	copy(bestBlue[:n], out[:n])
	tryBlue := func(g, r int) {
		if cost := blueCost(g, r); cost < best {
			greenToBlue, redToBlue, best = g, r, cost
			w.counts, w.blues = w.blues, w.counts
			copy(bestBlue[:n], out[:n])
		}
	}
	var seenB [4][2]int
	seenB[0] = [2]int{0, 0}
	nb := 1
	for _, cand := range [3][2]int{
		{g2b0, r2b0},
		{int(int8(left >> 8)), int(int8(left >> 16))},
		{int(int8(above >> 8)), int(int8(above >> 16))},
	} {
		dup := false
		for _, s := range seenB[:nb] {
			if s == cand {
				dup = true
				break
			}
		}
		if dup {
			continue
		}
		seenB[nb] = cand
		nb++
		tryBlue(cand[0], cand[1])
	}
	var blueSteps []int
	switch {
	case w.steps <= 3:
		if greenToBlue != 0 || redToBlue != 0 {
			blueSteps = []int{4}
		}
	case w.steps >= 6:
		blueSteps = []int{2, 1}
	default:
		if greenToBlue != 0 || redToBlue != 0 || g2b0 != 0 || r2b0 != 0 {
			blueSteps = []int{3}
		}
	}
	for idx, d := range blueSteps {
		g, r := greenToBlue, redToBlue
		for _, o := range [4][2]int{{0, -1}, {0, 1}, {-1, 0}, {1, 0}} {
			a, b := g+o[0]*d, r+o[1]*d
			if min(a, b) < -128 || max(a, b) > 127 {
				continue
			}
			tryBlue(a, b)
		}
		if greenToBlue == 0 && redToBlue == 0 && idx >= 1 {
			break
		}
	}

	multipliers[i] = black | uint32(uint8(redToBlue))<<16 | uint32(uint8(greenToBlue))<<8 | uint32(uint8(greenToRed))
	k := 0
	for y := y0; y < y1; y++ {
		row := pix[y*width+x0 : y*width+x1]
		for x, p := range row {
			row[x] = p&^oddBytes | uint32(uint8(bestRed[k]))<<16 | uint32(uint8(bestBlue[k]))
			k++
		}
	}
	w.add(w.reds, w.blues)
}

func subtractGreen(pix []uint32) {
	dsp.SubtractGreen(pix)
}

// withoutGreen subtracts green from red and blue.
func withoutGreen(p uint32) uint32 {
	g := p >> 8 & 255
	return p&^oddBytes | (p|^uint32(oddBytes)-(g<<16|g))&oddBytes
}

// A colorIndex tells the positions of up to 256 colors. It is a hash table with
// linear probing that is at most a quarter full.
type colorIndex struct {
	colors  [1 << colorIndexBits]uint32
	indices [1 << colorIndexBits]uint16 // plus one; zero if the slot is free
}

const colorIndexBits = 10

func newColorIndex(colors []uint32) *colorIndex {
	t := new(colorIndex)
	for i, c := range colors {
		h := cacheIndex(c, colorIndexBits) & (1<<colorIndexBits - 1)
		for t.indices[h] != 0 {
			h = (h + 1) & (1<<colorIndexBits - 1)
		}
		t.colors[h], t.indices[h] = c, uint16(i+1)
	}
	return t
}

// of returns the position of a color that must be among them.
func (t *colorIndex) of(c uint32) uint32 {
	h := cacheIndex(c, colorIndexBits) & (1<<colorIndexBits - 1)
	for t.colors[h] != c || t.indices[h] == 0 {
		h = (h + 1) & (1<<colorIndexBits - 1)
	}
	return uint32(t.indices[h] - 1)
}

// palette returns the colors of an image in ascending order, or nil if there
// are more than 256.
func palette(pix []uint32) []uint32 {
	var table [1024]uint32
	var taken [1024]bool
	var colors []uint32
	last := ^pix[0]
	for _, p := range pix {
		if p == last {
			continue
		}
		last = p
		h := cacheIndex(p, 10)
		for taken[h&1023] && table[h&1023] != p {
			h++
		}
		if !taken[h&1023] {
			if len(colors) == 256 {
				return nil
			}
			taken[h&1023], table[h&1023] = true, p
			colors = append(colors, p)
		}
	}
	slices.Sort(colors)
	return colors
}

// lumaPalette orders colors by opacity and brightness, which makes predicting
// indices work about as well as predicting a gray image.
func lumaPalette(colors []uint32) []uint32 {
	key := func(c uint32) uint32 { return c>>24<<16 | (2*(c>>16&255) + 5*(c>>8&255) + c&255) }
	out := slices.Clone(colors)
	slices.SortFunc(out, func(a, b uint32) int { return cmp.Or(cmp.Compare(key(a), key(b)), cmp.Compare(a, b)) })
	return out
}

// chainPalette orders colors so that each is followed by the closest one left.
// Similar colors then have close indices, which makes indices predictable.
func chainPalette(colors []uint32) []uint32 {
	varying := uint32(0)
	for _, c := range colors {
		varying |= c ^ colors[0]
	}
	if varying&^0xff00 == 0 {
		return colors // sorted by the only channel
	}
	out := slices.Clone(colors)
	last := uint32(0)
	for i := range out {
		best, least := i, int32(1<<30)
		for k, c := range out[i:] {
			d := subPixels(c, last)
			sum := abs(int32(int8(d))) + abs(int32(int8(d>>8))) + abs(int32(int8(d>>16)))
			if sum = 9*sum + abs(int32(int8(d>>24))); sum < least {
				best, least = i+k, sum
			}
		}
		out[i], out[best] = out[best], out[i]
		last = out[i]
	}
	return out
}

// applyPalette replaces colors by indices, packing several into a pixel if
// the palette is small.
func applyPalette(pix []uint32, width, height int, colors []uint32) (packed []uint32, packedWidth int) {
	bits := paletteBits(len(colors))
	packedWidth = tiles(width, bits)
	packed = make([]uint32, packedWidth*height)
	lookup := newColorIndex(colors)
	last, index := colors[0], uint32(0)
	if bits == 0 {
		v := uint32(black)
		for i, p := range pix[:len(packed)] {
			if p != last {
				last = p
				v = black | lookup.of(p)<<8
			}
			packed[i] = v
		}
		return packed, packedWidth
	}
	for y := range height {
		out := packed[y*packedWidth:][:packedWidth]
		for x, p := range pix[y*width:][:width] {
			if p != last {
				last = p
				index = lookup.of(p)
			}
			shift := 8 + (x&(1<<bits-1))*(8>>bits)
			out[x>>bits] |= black | index<<shift
		}
	}
	return packed, packedWidth
}
