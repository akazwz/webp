package vp8l

import (
	"encoding/binary"
	"errors"

	"github.com/akazwz/webp/internal/dsp"
)

var (
	errFormat    = errors.New("vp8l: invalid format")
	errTruncated = errors.New("vp8l: unexpected end of data")
)

// Config holds the header of a bitstream.
type Config struct {
	Width, Height int
	Alpha         bool // whether the alpha channel is meaningful
}

// DecodeConfig reads the header.
func DecodeConfig(data []byte) (Config, error) {
	if len(data) < headerSize {
		return Config{}, errTruncated
	}
	v := binary.LittleEndian.Uint32(data[1:])
	if data[0] != signature || v>>29 != 0 {
		return Config{}, errFormat
	}
	return Config{int(v&0x3fff) + 1, int(v>>14&0x3fff) + 1, v>>28&1 != 0}, nil
}

// Decode returns the pixels of an image.
func Decode(data []byte) ([]uint32, Config, error) {
	c, err := DecodeConfig(data)
	if err != nil {
		return nil, c, err
	}
	// The header also tells whether there is transparency, but that must not
	// influence decoding.
	pix, err := DecodeRaw(data[headerSize:], c.Width, c.Height)
	return pix, c, err
}

// DecodeRaw decodes a bitstream without header.
func DecodeRaw(data []byte, width, height int) ([]uint32, error) {
	d := &decoder{r: bitReader{data: data}}
	type transform struct {
		kind, bits, width int
		data              []uint32
	}
	var transforms []transform
	seen := 0
	w := width
	for d.r.read(1) != 0 {
		t := transform{kind: d.r.read(2), width: w}
		if seen>>t.kind&1 != 0 {
			return nil, errFormat
		}
		seen |= 1 << t.kind
		var err error
		switch t.kind {
		case transformPredictor, transformCrossColor:
			t.bits = d.r.read(3) + 2
			t.data, err = d.image(tiles(w, t.bits), tiles(height, t.bits), false)
		case transformPalette:
			n := d.r.read(8) + 1
			t.data, err = d.image(n, 1, false)
			for i := 1; i < len(t.data); i++ {
				t.data[i] = addPixels(t.data[i], t.data[i-1])
			}
			t.bits = paletteBits(n)
			w = tiles(w, t.bits)
		}
		if err != nil {
			return nil, err
		}
		transforms = append(transforms, t)
	}
	pix, err := d.image(w, height, true)
	if err != nil {
		return nil, err
	}
	for i := len(transforms) - 1; i >= 0; i-- {
		t := transforms[i]
		switch t.kind {
		case transformPredictor:
			undoPredictor(pix, t.width, t.bits, t.data)
		case transformCrossColor:
			undoCrossColor(pix, t.width, t.bits, t.data)
		case transformSubtractGreen:
			for i, p := range pix {
				g := p >> 8 & 255
				pix[i] = p&^oddBytes | (p&oddBytes+(g<<16|g))&oddBytes
			}
		case transformPalette:
			pix = undoPalette(pix, t.width, height, t.bits, t.data)
		}
	}
	return pix, nil
}

type decoder struct {
	r bitReader
}

// A group holds the five prefix codes used for a region of the image.
type group struct {
	green, red, blue, alpha, dist codeTable
	// If red, blue and alpha have just one value, literal holds them.
	fixed   bool
	literal uint32
}

// image decodes an entropy coded image. Only the main image may be divided
// into regions.
func (d *decoder) image(width, height int, isMain bool) ([]uint32, error) {
	cacheBits := 0
	if d.r.read(1) != 0 {
		cacheBits = d.r.read(4)
		if cacheBits < 1 || cacheBits > maxCacheBits {
			return nil, errFormat
		}
	}
	var regions []uint32
	regionBits, numGroups := 0, 1
	var used []bool
	if isMain && d.r.read(1) != 0 {
		regionBits = d.r.read(3) + 2
		var err error
		regions, err = d.image(tiles(width, regionBits), tiles(height, regionBits), false)
		if err != nil {
			return nil, err
		}
		for i, p := range regions {
			regions[i] = p >> 8 & 0xffff
			numGroups = max(numGroups, int(regions[i])+1)
		}
		used = make([]bool, numGroups)
		for _, i := range regions {
			used[i] = true
		}
	}

	groups := make([]*group, numGroups)
	lengths := make([]uint8, numLiterals+numLengthCodes+1<<maxCacheBits)
	for i := range groups {
		g := new(group)
		n := numLiterals + numLengthCodes
		if cacheBits > 0 {
			n += 1 << cacheBits
		}
		for _, c := range [5]struct {
			table *codeTable
			size  int
		}{{&g.green, n}, {&g.red, 256}, {&g.blue, 256}, {&g.alpha, 256}, {&g.dist, numDistanceCodes}} {
			if err := d.readCode(c.table, lengths[:c.size]); err != nil {
				return nil, err
			}
		}
		if used != nil && !used[i] {
			continue
		}
		if len(g.red) == 1 && len(g.blue) == 1 && len(g.alpha) == 1 {
			g.fixed = true
			g.literal = g.alpha[0]>>8<<24 | g.red[0]>>8<<16 | g.blue[0]>>8
		}
		groups[i] = g
	}
	if d.r.overrun() {
		return nil, errTruncated
	}

	pix := make([]uint32, width*height)
	if err := d.pixels(pix, width, cacheBits, regionBits, regions, groups); err != nil {
		return nil, err
	}
	return pix, nil
}

func (d *decoder) pixels(pix []uint32, width, cacheBits, regionBits int, regions []uint32, groups []*group) error {
	r := d.r
	var cache []uint32
	if cacheBits > 0 {
		cache = make([]uint32, 1<<cacheBits)
	}
	cached := 0       // pixels before this one are in the cache
	last := uint32(0) // the latest of them; the cache starts out with zeros
	g := groups[0]
	regionMask := -1 // never matches a column
	if regions != nil {
		regionMask = 1<<regionBits - 1
	}
	regionsPerRow := tiles(width, regionBits)
	x, y := 0, 0
	for i := 0; i < len(pix); {
		if x&regionMask == 0 && regions != nil {
			g = groups[regions[y>>regionBits*regionsPerRow+x>>regionBits]]
		}
		r.fill()
		s := g.green.next(&r)
		if s < numLiterals {
			if g.fixed {
				pix[i] = g.literal | s<<8
			} else {
				red := g.red.next(&r)
				blue := g.blue.next(&r) // at most 45 bits so far
				if r.n < maxCodeLength {
					r.fill()
				}
				pix[i] = g.alpha.next(&r)<<24 | red<<16 | s<<8 | blue
			}
			i++
			x++
			if x == width {
				x = 0
				y++
				if r.overrun() {
					return errTruncated
				}
			}
			continue
		}
		if s >= numLiterals+numLengthCodes {
			for ; cached < i; cached++ {
				if p := pix[cached]; p != last {
					last = p
					cache[cacheIndex(p, cacheBits)&uint32(len(cache)-1)] = p
				}
			}
			pix[i] = cache[s-numLiterals-numLengthCodes]
			i++
			x++
			if x == width {
				x = 0
				y++
				if r.overrun() {
					return errTruncated
				}
			}
			continue
		}

		n := readPrefixed(&r, s-numLiterals)
		r.fill()
		dist := distanceFromCode(readPrefixed(&r, g.dist.next(&r)), width)
		if dist > i || n > len(pix)-i || r.overrun() {
			return errFormat
		}
		if dist >= n {
			copy(pix[i:i+n], pix[i-dist:])
		} else {
			// The copy repeats itself, so what is done can serve as the source.
			dst := pix[i-dist : i+n]
			for k := dist; k < len(dst); k *= 2 {
				copy(dst[k:], dst[:k])
			}
		}
		i += n
		x += n
		for x >= width {
			x -= width
			y++
		}
		if x&regionMask != 0 && regions != nil && i < len(pix) {
			g = groups[regions[y>>regionBits*regionsPerRow+x>>regionBits]]
		}
	}
	d.r = r
	if r.overrun() {
		return errTruncated
	}
	return nil
}

func readPrefixed(r *bitReader, symbol uint32) int {
	if symbol < 4 {
		return int(symbol) + 1
	}
	n := int(symbol-2) >> 1
	return int(2+symbol&1)<<n + int(r.take(n)) + 1
}

// readCode reads the lengths of a prefix code and builds its table.
func (d *decoder) readCode(t *codeTable, lengths []uint8) error {
	r := &d.r
	clear(lengths)
	if r.read(1) != 0 { // one or two symbols
		two := r.read(1) != 0
		s := r.read(1 + 7*r.read(1))
		if s >= len(lengths) {
			return errFormat
		}
		lengths[s] = 1
		if two {
			s = r.read(8)
			if s >= len(lengths) {
				return errFormat
			}
			lengths[s] = 1
		}
		return t.build(lengths)
	}

	var meta [19]uint8
	for _, i := range codeLengthOrder[:r.read(4)+4] {
		meta[i] = uint8(r.read(3))
	}
	var mt codeTable
	if err := mt.build(meta[:]); err != nil {
		return err
	}
	symbols := len(lengths)
	if r.read(1) != 0 {
		symbols = 2 + r.read(2+2*r.read(3))
		if symbols > len(lengths) {
			return errFormat
		}
	}
	previous := uint8(8)
	for i := 0; i < len(lengths) && symbols > 0; symbols-- {
		r.fill()
		s := mt.next(r)
		if s < 16 {
			lengths[i] = uint8(s)
			i++
			if s != 0 {
				previous = uint8(s)
			}
			continue
		}
		n, v := 0, uint8(0)
		switch s {
		case 16:
			n, v = 3+r.read(2), previous
		case 17:
			n = 3 + r.read(3)
		case 18:
			n = 11 + r.read(7)
		}
		if n > len(lengths)-i {
			return errFormat
		}
		for ; n > 0; n-- {
			lengths[i] = v
			i++
		}
	}
	if r.overrun() {
		return errTruncated
	}
	return t.build(lengths)
}

// A codeTable decodes a prefix code. Its first entries are indexed by up to
// rootBits bits of input. An entry holds the symbol in its upper 24 bits and
// the code length below. For longer codes it holds the position of a second
// table, and subTable plus the number of bits that index it.
type codeTable []uint32

const (
	rootBits = 8
	subTable = 0x80
)

// next decodes a symbol. The reader must have maxCodeLength bits available.
func (t codeTable) next(r *bitReader) uint32 {
	e := t[r.bits&uint64(min(len(t), 1<<rootBits)-1)]
	if e&subTable != 0 {
		r.bits >>= rootBits
		r.n -= rootBits
		e = t[uint64(e>>8)+r.bits&(1<<(e&15)-1)]
	}
	r.bits >>= e & 15
	r.n -= uint(e & 15)
	return e >> 8
}

func (t *codeTable) build(lengths []uint8) error {
	var count [maxCodeLength + 1]int
	for _, n := range lengths {
		count[n&15]++
	}
	count[0] = 0
	longest, total, space := 0, 0, 0
	for n, c := range count {
		if c > 0 {
			longest = n
		}
		total += c
		space += c << (maxCodeLength - n)
	}
	if total == 1 {
		for s, n := range lengths {
			if n > 0 {
				*t = codeTable{uint32(s) << 8}
			}
		}
		return nil
	}
	if space != 1<<maxCodeLength {
		return errFormat
	}

	// Sort symbols by code.
	var offset [maxCodeLength + 2]int
	for n := 1; n <= maxCodeLength; n++ {
		offset[n+1] = offset[n] + count[n]
	}
	sorted := make([]uint16, total)
	for s, n := range lengths {
		if n > 0 {
			sorted[offset[n]] = uint16(s)
			offset[n]++
		}
	}

	root := min(longest, rootBits)
	table := make(codeTable, 1<<root)
	code, k := uint32(0), 0 // code is bit-reversed
	sub, subBits, prefix := 0, 0, uint32(1<<rootBits)
	for n := 1; n <= longest; n++ {
		for ; count[n] > 0; count[n]-- {
			entry := uint32(sorted[k]) << 8
			k++
			if n <= root {
				for i := code; i < 1<<root; i += 1 << n {
					table[i] = entry | uint32(n)
				}
			} else {
				if p := code & (1<<root - 1); p != prefix {
					// Size the table for all codes with this prefix.
					prefix = p
					subBits = n - root
					left := 1 << subBits
					for m := n; m < longest; {
						left -= count[m]
						if left <= 0 {
							break
						}
						m++
						subBits++
						left <<= 1
					}
					sub = len(table)
					table = append(table, make(codeTable, 1<<subBits)...)
					table[p] = uint32(sub)<<8 | subTable | uint32(subBits)
				}
				for i := code >> root; i < 1<<subBits; i += 1 << (n - root) {
					table[sub+int(i)] = entry | uint32(n-root)
				}
			}
			// Increment the reversed code.
			bit := uint32(1) << (n - 1)
			for code&bit != 0 {
				code &^= bit
				bit >>= 1
			}
			code |= bit
		}
	}
	*t = table
	return nil
}

func undoPredictor(pix []uint32, width, bits int, modes []uint32) {
	pix[0] = addPixels(pix[0], black)
	for x := 1; x < width; x++ {
		pix[x] = addPixels(pix[x], pix[x-1])
	}
	perRow := tiles(width, bits)
	for y := 1; y*width < len(pix); y++ {
		// The row above, one pixel to the left. For the last pixel, the one
		// above to the right is the first one of the current row.
		o := y * width
		pix[o] = addPixels(pix[o], pix[o-width])
		rowModes := modes[y>>bits*perRow:][:perRow]
		for x := 1; x < width; {
			end := min((x>>bits+1)<<bits, width)
			mode := rowModes[x>>bits] >> 8 & 15
			undoPredictorRun(pix[o+x-1:o+end], pix[o-width+x-1:o-width+end+1], int(mode))
			x = end
		}
	}
}

// undoPredictorRun restores row[1:]. The row above has one more pixel.
func undoPredictorRun(row, top []uint32, mode int) {
	n := len(row)
	top = top[:n+1]
	if done := dsp.AddPrediction(row[1:], top[1:], top, top[2:], mode); done > 0 {
		row, top = row[done:], top[done:]
		n -= done
	}
	left := row[0]
	switch mode {
	case 1:
		for i := 1; i < n; i++ {
			left = addPixels(row[i], left)
			row[i] = left
		}
	case 2:
		for i := 1; i < n; i++ {
			row[i] = addPixels(row[i], top[i])
		}
	case 3:
		for i := 1; i < n; i++ {
			row[i] = addPixels(row[i], top[i+1])
		}
	case 4:
		for i := 1; i < n; i++ {
			row[i] = addPixels(row[i], top[i-1])
		}
	case 5:
		for i := 1; i < n; i++ {
			left = addPixels(row[i], average(average(left, top[i+1]), top[i]))
			row[i] = left
		}
	case 6:
		for i := 1; i < n; i++ {
			left = addPixels(row[i], average(left, top[i-1]))
			row[i] = left
		}
	case 7:
		for i := 1; i < n; i++ {
			left = addPixels(row[i], average(left, top[i]))
			row[i] = left
		}
	case 8:
		for i := 1; i < n; i++ {
			row[i] = addPixels(row[i], average(top[i-1], top[i]))
		}
	case 9:
		for i := 1; i < n; i++ {
			row[i] = addPixels(row[i], average(top[i], top[i+1]))
		}
	case 10:
		for i := 1; i < n; i++ {
			left = addPixels(row[i], average(average(left, top[i-1]), average(top[i], top[i+1])))
			row[i] = left
		}
	case 11:
		for i := 1; i < n; i++ {
			left = addPixels(row[i], selectPixel(left, top[i], top[i-1]))
			row[i] = left
		}
	case 12:
		for i := 1; i < n; i++ {
			left = addPixels(row[i], clampedGradient(left, top[i], top[i-1]))
			row[i] = left
		}
	case 13:
		for i := 1; i < n; i++ {
			left = addPixels(row[i], clampedHalf(left, top[i], top[i-1]))
			row[i] = left
		}
	default:
		for i := 1; i < n; i++ {
			row[i] = addPixels(row[i], black)
		}
	}
}

func undoCrossColor(pix []uint32, width, bits int, multipliers []uint32) {
	perRow := tiles(width, bits)
	for y := 0; y*width < len(pix); y++ {
		row := pix[y*width:][:width]
		ms := multipliers[y>>bits*perRow:][:perRow]
		for x := 0; x < width; {
			end := min(x+1<<bits, width)
			m := ms[x>>bits]
			if m&^black == 0 {
				x = end
				continue
			}
			greenToRed, greenToBlue, redToBlue := int8(m), int8(m>>8), int8(m>>16)
			x += dsp.AddScaled(row[x:end], greenToRed, greenToBlue, redToBlue)
			for i, p := range row[x:end] {
				green := uint8(p >> 8)
				red := uint8(int32(p>>16) + colorDelta(greenToRed, green))
				blue := uint8(int32(p) + colorDelta(greenToBlue, green) + colorDelta(redToBlue, red))
				row[x+i] = p&^oddBytes | uint32(red)<<16 | uint32(blue)
			}
			x = end
		}
	}
}

func undoPalette(packed []uint32, width, height, bits int, colors []uint32) []uint32 {
	var palette [256]uint32
	copy(palette[:], colors)
	if bits == 0 {
		for i, p := range packed {
			packed[i] = palette[p>>8&255]
		}
		return packed
	}
	pix := make([]uint32, width*height)
	packedWidth := tiles(width, bits)
	indexBits := 8 >> bits
	for y := range height {
		src := packed[y*packedWidth:][:packedWidth]
		p := uint32(0)
		for x := range pix[y*width:][:width] {
			if x&(1<<bits-1) == 0 {
				p = src[x>>bits] >> 8 & 255
			}
			pix[y*width+x] = palette[p&(1<<indexBits-1)]
			p >>= indexBits
		}
	}
	return pix
}
