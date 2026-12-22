package vp8l

import (
	"cmp"
	"slices"
)

// predictRow writes the residuals of row[from:to] under a predictor mode.
// Both from and the row number must be positive.
func predictRow(out, row, top []uint32, from, to, mode int) {
	n := to - from
	out = out[:n]
	cur, left := row[from:to], row[from-1:to-1]
	// top may extend into the current row, by one pixel.
	t, tl, tr := top[from:to], top[from-1:to-1], top[from+1:to+1]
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
		c[0][p&255]++
		c[1][p>>8&255]++
		c[2][p>>16&255]++
		c[3][p>>24]++
	}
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
	sum := zeroWeight * float32(c[0])
	w := float32(0.94)
	for i := 1; i < 16; i++ {
		sum += w * float32(c[i]+c[256-i])
		w *= 0.6
	}
	return sum / 10
}

// Predictors tried per tile.
var (
	allPredictors  = []int{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13}
	fastPredictors = []int{1, 2, 7, 11, 12}
)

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
	var counts, bestCounts channelCounts
	counts.add(residuals[:width])
	for _, k := range channels {
		total[k].add(&counts[k])
	}
	size := 1 << bits
	trial, best := make([]uint32, size*size), make([]uint32, size*size)
	for i := range tileModes {
		x0, y0 := i%perRow<<bits, i/perRow<<bits
		x1, y1 := min(x0+size, width), min(y0+size, height)
		x0, y0 = max(x0, 1), max(y0, 1)
		n := x1 - x0
		if n <= 0 || y1 <= y0 {
			tileModes[i] = black
			continue
		}
		bestMode, bestCost := 0, float32(maxCost)
		for _, mode := range modes {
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
			m := uint32(black | mode<<8)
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
		tileModes[i] = uint32(black | bestMode<<8)
		for _, k := range channels {
			total[k].add(&bestCounts[k])
		}
		for y := y0; y < y1; y++ {
			copy(residuals[y*width+x0:], best[(y-y0)*n:][:n])
		}
	}
	return residuals, tileModes
}

// decorrelate replaces red and blue in pix by their difference from what the
// other channels suggest, and returns the image of multipliers.
func decorrelate(pix []uint32, width, height, bits, steps int) []uint32 {
	perRow := tiles(width, bits)
	multipliers := make([]uint32, perRow*tiles(height, bits))
	var totalRed, totalBlue runningCounts
	size := 1 << bits
	tile := make([]uint32, 0, size*size)
	for i := range multipliers {
		x0, y0 := i%perRow<<bits, i/perRow<<bits
		x1, y1 := min(x0+size, width), min(y0+size, height)
		tile = tile[:0]
		for y := y0; y < y1; y++ {
			tile = append(tile, pix[y*width+x0:y*width+x1]...)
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
			var c [256]uint32
			m := int8(greenToRed)
			for _, p := range tile {
				c[uint8(int32(p>>16)-colorDelta(m, uint8(p>>8)))]++
			}
			return totalRed.combinedEntropy(&c) - smallBonus(&c, 3) - bonus(greenToRed, 0)
		}
		blueCost := func(greenToBlue, redToBlue int) float32 {
			var c [256]uint32
			g, r := int8(greenToBlue), int8(redToBlue)
			for _, p := range tile {
				c[uint8(int32(p)-colorDelta(g, uint8(p>>8))-colorDelta(r, uint8(p>>16)))]++
			}
			return totalBlue.combinedEntropy(&c) - smallBonus(&c, 3) - bonus(greenToBlue, 8) - bonus(redToBlue, 16)
		}

		greenToRed, best := 0, redCost(0)
		for k := range steps {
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
		for k := range steps {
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
		var reds, blues [256]uint32
		for y := y0; y < y1; y++ {
			for x, p := range pix[y*width+x0 : y*width+x1] {
				green, red := uint8(p>>8), uint8(p>>16)
				r := uint8(int32(red) - colorDelta(int8(greenToRed), green))
				b := uint8(int32(p) - colorDelta(int8(greenToBlue), green) - colorDelta(int8(redToBlue), red))
				reds[r]++
				blues[b]++
				pix[y*width+x0+x] = p&^oddBytes | uint32(r)<<16 | uint32(b)
			}
		}
		totalRed.add(&reds)
		totalBlue.add(&blues)
	}
	return multipliers
}

func subtractGreen(pix []uint32) {
	for i, p := range pix {
		g := p >> 8 & 255
		pix[i] = p&^oddBytes | (p|^uint32(oddBytes)-(g<<16|g))&oddBytes
	}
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
