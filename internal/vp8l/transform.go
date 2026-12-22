package vp8l

import (
	"cmp"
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
	diff := uint32(0)
	for _, p := range pix {
		diff |= p ^ pix[0]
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
	fastPredictors = []int{1, 2, 7, 11, 12}
)

// A tileGroup is a number of rows of tiles that are handled with the same counts
// of what is above, so that they can be handled at the same time.
type tileGroup struct{ from, to int }

// tileGroups divides rows into groups. The first ones are small, so that good
// counts are available soon.
func tileGroups(rows int) []tileGroup {
	var groups []tileGroup
	for from := 0; from < rows; {
		to := min(from+min(max(from, 1), 16), rows)
		groups = append(groups, tileGroup{from, to})
		from = to
	}
	return groups
}

// tileWorkers returns how many goroutines to use for a group.
func (g tileGroup) workers(perRow, bits int) int {
	return min(g.to-g.from, (g.to-g.from)*perRow<<(2*bits)/4096)
}

// predict chooses a predictor for each tile and returns the residuals and the
// image of modes.
func predict(pix []uint32, width, height, bits int, modes []int) (residuals, tileModes []uint32) {
	residuals = make([]uint32, len(pix))
	residuals[0] = subPixels(pix[0], black)
	for x := 1; x < width; x++ {
		residuals[x] = subPixels(pix[x], pix[x-1])
	}
	for o := width; o < len(pix); o += width {
		residuals[o] = subPixels(pix[o], pix[o-width])
	}

	perRow := tiles(width, bits)
	tileModes = make([]uint32, perRow*tiles(height, bits))
	channels := varyingChannels(pix)
	var total [4]runningCounts
	var counts channelCounts
	counts.add(residuals[:width])
	for _, k := range channels {
		total[k].add(&counts[k])
	}
	p := &predictor{pix: pix, residuals: residuals, tileModes: tileModes, width: width, height: height, bits: bits, modes: modes, channels: channels}
	for _, g := range tileGroups(len(tileModes) / perRow) {
		added := make([][4][256]uint32, g.to-g.from)
		par.Grid(g.workers(perRow, bits), g.to-g.from, perRow, func() func(int, func()) {
			w := p.newWorker()
			return func(row int, wait func()) {
				w.total = total
				w.added = &added[row]
				for x := range perRow {
					wait()
					w.predictTile((g.from+row)*perRow + x)
				}
			}
		})
		for i := range added {
			for _, k := range channels {
				total[k].add(&added[i][k])
			}
		}
	}
	return residuals, tileModes
}

type predictor struct {
	pix, residuals, tileModes []uint32
	width, height, bits       int
	modes, channels           []int
}

type predictWorker struct {
	*predictor
	total              [4]runningCounts // of the groups above, and of this row
	added              *[4][256]uint32  // by this row
	counts, bestCounts channelCounts
	trial, best        []uint32
}

func (p *predictor) newWorker() *predictWorker {
	n := 1 << (2 * p.bits)
	return &predictWorker{predictor: p, trial: make([]uint32, n), best: make([]uint32, n)}
}

// predictTile chooses the mode of tile i and stores the residuals.
func (w *predictWorker) predictTile(i int) {
	pix, tileModes, width, height, bits, channels := w.pix, w.tileModes, w.width, w.height, w.bits, w.channels
	total, counts, bestCounts := &w.total, &w.counts, &w.bestCounts
	trial, best := w.trial, w.best
	perRow, size := tiles(width, bits), 1<<bits
	x0, y0 := i%perRow<<bits, i/perRow<<bits
	x1, y1 := min(x0+size, width), min(y0+size, height)
	x0, y0 = max(x0, 1), max(y0, 1)
	n := x1 - x0
	if n <= 0 || y1 <= y0 {
		tileModes[i] = black
		return
	}
	tried := w.modes
	if uniform(pix, width, x0, y0, x1, y1) {
		// All modes but the first predict perfectly.
		nearby := 1
		if i%perRow > 0 && tileModes[i-1] != black {
			nearby = int(tileModes[i-1] >> 8 & 15)
		} else if i >= perRow && tileModes[i-perRow] != black {
			nearby = int(tileModes[i-perRow] >> 8 & 15)
		}
		tried = []int{nearby}
	}
	bestMode, bestCost := 0, float32(maxCost)
	for _, mode := range tried {
		for _, k := range channels {
			counts[k] = [256]uint32{}
		}
		for y := y0; y < y1; y++ {
			out := trial[(y-y0)*n:][:n]
			predictRow(out, pix[y*width:], pix[(y-1)*width:], x0, x1, mode)
			if len(channels) == 1 {
				c, shift := &counts[channels[0]], 8*channels[0]
				for _, p := range out {
					c[p>>shift&255]++
				}
			} else {
				counts.add(out)
			}
		}
		cost := float32(0)
		for _, k := range channels {
			cost += total[k].combinedEntropy(&counts[k]) - smallBonus(&counts[k], 1)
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
			for _, k := range channels {
				bestCounts[k] = counts[k]
			}
		}
	}
	tileModes[i] = black | uint32(bestMode)<<8
	for _, k := range channels {
		total[k].add(&bestCounts[k])
		for v, n := range &bestCounts[k] {
			w.added[k][v] += n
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

// decorrelate replaces red and blue in pix by their difference from what the
// other channels suggest, and returns the image of multipliers.
func decorrelate(pix []uint32, width, height, bits, steps int) []uint32 {
	perRow := tiles(width, bits)
	multipliers := make([]uint32, perRow*tiles(height, bits))
	var totalRed, totalBlue runningCounts
	for _, g := range tileGroups(len(multipliers) / perRow) {
		type counts struct{ red, blue [256]uint32 }
		added := make([]counts, g.to-g.from)
		par.Grid(g.workers(perRow, bits), g.to-g.from, perRow, func() func(int, func()) {
			w := newDecorrelator(pix, multipliers, width, height, bits, steps)
			return func(row int, wait func()) {
				w.totalRed, w.totalBlue = totalRed, totalBlue
				w.added = [2]*[256]uint32{&added[row].red, &added[row].blue}
				for x := range perRow {
					wait()
					w.decorrelateTile((g.from+row)*perRow + x)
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
}

func newDecorrelator(pix, multipliers []uint32, width, height, bits, steps int) *decorrelator {
	return &decorrelator{pix: pix, multipliers: multipliers, width: width, height: height, bits: bits, steps: steps,
		planes: make([]int16, 5<<(2*bits))}
}

func (w *decorrelator) add(reds, blues *[256]uint32) {
	w.totalRed.add(reds)
	w.totalBlue.add(blues)
	for i := range reds {
		w.added[0][i] += reds[i]
		w.added[1][i] += blues[i]
	}
}

// decorrelateTile chooses the multipliers of tile i and applies them.
func (w *decorrelator) decorrelateTile(i int) {
	pix, multipliers, width, height, bits := w.pix, w.multipliers, w.width, w.height, w.bits
	totalRed, totalBlue := &w.totalRed, &w.totalBlue
	perRow, size := tiles(width, bits), 1<<bits
	// The channels of a tile. Those that predict others are signed.
	planes := w.planes
	red, blue := planes[:size*size], planes[size*size:][:size*size]
	signedRed, signedGreen := planes[2*size*size:][:size*size], planes[3*size*size:][:size*size]
	out := planes[4*size*size:]
	// count sets out for the n pixels of a tile and counts the values.
	count := func(n int, v []int16, green, red int) (c [256]uint32) {
		dsp.SubtractScaled(out[:(n+7)&^7], v, signedGreen, signedRed, int8(green), int8(red))
		for _, r := range out[:n] {
			c[uint8(r)]++
		}
		return
	}
	x0, y0 := i%perRow<<bits, i/perRow<<bits
	x1, y1 := min(x0+size, width), min(y0+size, height)
	if color := pix[y0*width+x0]; allEqual(pix, color, width, x0, y0, x1, y1) {
		// There is nothing to gain.
		multipliers[i] = black
		var reds, blues [256]uint32
		reds[color>>16&255] = uint32((x1 - x0) * (y1 - y0))
		blues[color&255] = reds[color>>16&255]
		w.add(&reds, &blues)
		return
	}
	n := 0
	for y := y0; y < y1; y++ {
		for _, p := range pix[y*width+x0 : y*width+x1] {
			red[n], blue[n] = int16(uint8(p>>16)), int16(uint8(p))
			signedRed[n], signedGreen[n] = int16(int8(p>>16)), int16(int8(p>>8))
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
	redCost := func(greenToRed int) float32 {
		c := count(n, red, greenToRed, 0)
		return totalRed.combinedEntropy(&c) - smallBonus(&c, 3) - bonus(greenToRed, 0)
	}
	blueCost := func(greenToBlue, redToBlue int) float32 {
		c := count(n, blue, greenToBlue, redToBlue)
		return totalBlue.combinedEntropy(&c) - smallBonus(&c, 3) - bonus(greenToBlue, 8) - bonus(redToBlue, 16)
	}

	greenToRed, best := 0, redCost(0)
	for k := range w.steps {
		center := greenToRed
		for _, d := range [2]int{-32 >> k, 32 >> k} {
			if m := center + d; m >= -128 && m < 128 {
				if c := redCost(m); c < best {
					greenToRed, best = m, c
				}
			}
		}
	}
	greenToBlue, redToBlue := 0, 0
	best = blueCost(0, 0)
	for k := range w.steps {
		d := 32 >> k
		g, r := greenToBlue, redToBlue
		for _, o := range [8][2]int{{0, -1}, {0, 1}, {-1, 0}, {1, 0}, {-1, -1}, {-1, 1}, {1, -1}, {1, 1}} {
			a, b := g+o[0]*d, r+o[1]*d
			if min(a, b) < -128 || max(a, b) > 127 {
				continue
			}
			if c := blueCost(a, b); c < best {
				greenToBlue, redToBlue, best = a, b, c
			}
		}
		if greenToBlue == 0 && redToBlue == 0 && k >= 2 {
			break
		}
	}

	multipliers[i] = black | uint32(uint8(redToBlue))<<16 | uint32(uint8(greenToBlue))<<8 | uint32(uint8(greenToRed))
	reds := count(n, red, greenToRed, 0)
	copy(red, out[:n])
	blues := count(n, blue, greenToBlue, redToBlue)
	k := 0
	for y := y0; y < y1; y++ {
		row := pix[y*width+x0 : y*width+x1]
		for x, p := range row {
			row[x] = p&^oddBytes | uint32(uint8(red[k]))<<16 | uint32(uint8(out[k]))
			k++
		}
	}
	w.add(&reds, &blues)
}

func subtractGreen(pix []uint32) {
	for i, p := range pix {
		pix[i] = withoutGreen(p)
	}
}

// withoutGreen subtracts green from red and blue.
func withoutGreen(p uint32) uint32 {
	g := p >> 8 & 255
	return p&^oddBytes | (p|^uint32(oddBytes)-(g<<16|g))&oddBytes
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

// chainPalette orders colors so that each is followed by the closest one left.
// Similar colors then have close indices, which makes indices predictable.
func chainPalette(colors []uint32) []uint32 {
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
	type entry struct{ color, index uint32 }
	lookup := make([]entry, len(colors))
	for i, c := range colors {
		lookup[i] = entry{c, uint32(i)}
	}
	slices.SortFunc(lookup, func(a, b entry) int { return cmp.Compare(a.color, b.color) })
	last, index := lookup[0].color, lookup[0].index
	for y := range height {
		out := packed[y*packedWidth:][:packedWidth]
		for x, p := range pix[y*width:][:width] {
			if p != last {
				last = p
				i, _ := slices.BinarySearchFunc(lookup, p, func(e entry, p uint32) int { return cmp.Compare(e.color, p) })
				index = lookup[i&255].index
			}
			shift := 8 + (x&(1<<bits-1))*(8>>bits)
			out[x>>bits] |= black | index<<shift
		}
	}
	return packed, packedWidth
}
