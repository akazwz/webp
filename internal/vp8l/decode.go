package vp8l

import (
	"encoding/binary"
	"errors"
	"math/bits"
	"runtime"
	"sync"

	"github.com/akazwz/webp/internal/dsp"
	"github.com/akazwz/webp/internal/par"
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

// Decode decodes an image and passes the pixels to emit, some rows at a time and
// from top to bottom. With addGreen, green is yet to be added to red and blue, which
// is best done together with other conversions. Rows of some images go to emitIndexed instead, if not nil.
func Decode(data []byte, emit func(rows []uint32, addGreen bool), emitIndexed func(rows Indexed)) error {
	c, err := DecodeConfig(data)
	if err != nil {
		return err
	}
	// The header also tells whether there is transparency, but that must not
	// influence decoding.
	return DecodeRaw(data[headerSize:], c.Width, c.Height, emit, emitIndexed)
}

type transform struct {
	kind, bits, width int
	data              []uint32
}

// DecodeRaw decodes a bitstream without header.
func DecodeRaw(data []byte, width, height int, emit func(rows []uint32, addGreen bool), emitIndexed func(rows Indexed)) error {
	d := decoders.Get().(*decoder)
	d.r = bitReader{data: data}
	defer func() {
		// These refer to memory of the caller.
		d.r, d.progress, d.progressIndexed = bitReader{}, nil, nil
		if len(d.groups) > maxKeptGroups {
			d.groups, d.packed, d.sub = nil, nil, nil
		}
		decoders.Put(d)
	}()
	var transforms []transform
	seen := 0
	w := width
	for d.r.read(1) != 0 {
		t := transform{kind: d.r.read(2), width: w}
		if seen>>t.kind&1 != 0 {
			return errFormat
		}
		seen |= 1 << t.kind
		var err error
		switch t.kind {
		case transformPredictor, transformCrossColor:
			t.bits = d.r.read(3) + 2
			t.data, _, err = d.image(tiles(w, t.bits), tiles(height, t.bits), false)
		case transformPalette:
			n := d.r.read(8) + 1
			t.data, _, err = d.image(n, 1, false)
			for i := 1; i < len(t.data); i++ {
				t.data[i] = addPixels(t.data[i], t.data[i-1])
			}
			t.bits = paletteBits(n)
			w = tiles(w, t.bits)
		}
		if err != nil {
			return err
		}
		transforms = append(transforms, t)
	}
	// Undo all transforms for a few rows before going on to the next ones, so
	// that they stay in the processor's cache.
	var above, wide []uint32
	undo := func(rows []uint32, y int) {
		addGreen := false
		for i := len(transforms) - 1; i >= 0; i-- {
			t := &transforms[i]
			switch t.kind {
			case transformPredictor:
				if above == nil {
					above = make([]uint32, t.width+1)
				}
				t.undoPredictor(rows, y, above)
				copy(above, rows[len(rows)-t.width:])
			case transformCrossColor:
				t.undoCrossColor(rows, y)
			case transformSubtractGreen:
				if i == 0 {
					addGreen = true
					break
				}
				dsp.AddGreen(rows)
			case transformPalette:
				if t.bits > 0 && wide == nil {
					wide = make([]uint32, bandRows*t.width)
				}
				rows = t.undoPalette(rows, wide)
			}
		}
		emit(rows, addGreen)
	}

	// Predictors need all channels.
	d.wantIndexed = false
	var palette []uint32
	paletteBits := 0
	if len(transforms) == 0 || len(transforms) == 1 && transforms[0].kind == transformPalette {
		d.wantIndexed = emitIndexed != nil
		if len(transforms) == 1 {
			palette, paletteBits = transforms[0].data, transforms[0].bits
		}
	}
	var colors *colorTable
	emitBand := func(rows []byte) {
		if colors == nil {
			colors = newColorTable(palette, paletteBits, d.literal)
		}
		emitIndexed(Indexed{rows, width, colors})
	}

	if w*height < minParallelPixels || par.Workers(2) == 1 {
		pix, indices, err := d.image(w, height, true)
		if err != nil {
			return err
		}
		if indices != nil {
			emitBand(indices)
			indexBuffers.Put(&indices)
			return nil
		}
		defer buffers.Put(&pix)
		for y := 0; y < height; y += bandRows {
			undo(pix[y*w:min(y+bandRows, height)*w], y)
		}
		return nil
	}

	// Another goroutine undoes the transforms while the rows below are being
	// decoded. As those may copy from the rows above, it works on copies.
	type band struct {
		rows    []uint32
		indices []byte // instead of rows
		y       int
	}
	bands := make(chan band, height/bandRows+1) // never blocks
	var stage par.Group
	stage.Go(func() {
		var buf []uint32
		for b := range bands {
			if b.indices != nil {
				emitBand(b.indices)
				continue
			}
			if buf == nil {
				buf = make([]uint32, bandRows*w)
			}
			undo(buf[:copy(buf, b.rows)], b.y)
		}
	})
	next := 0 // the first row not handed over
	d.progress = func(pix []uint32, y int) {
		for next < height && min(next+bandRows, height) <= y {
			end := min(next+bandRows, height)
			bands <- band{rows: pix[next*w : end*w], y: next}
			next = end
		}
	}
	d.progressIndexed = func(pix []byte, y int) {
		for next < height && min(next+bandRows, height) <= y {
			end := min(next+bandRows, height)
			bands <- band{indices: pix[next*w : end*w]}
			next = end
		}
	}
	pix, indices, err := d.image(w, height, true)
	close(bands)
	stage.Wait()
	if err != nil {
		return err
	}
	if indices != nil {
		indexBuffers.Put(&indices)
	} else {
		buffers.Put(&pix)
	}
	return nil
}

const (
	bandRows = 16
	// Smaller images are decoded by a single goroutine, as starting another one
	// takes longer than it saves.
	minParallelPixels = 1 << 15
	// A group takes more than 10 KB, and files can have thousands of them.
	maxKeptGroups = 256
)

// buffers has the memory of former images. Using it again saves clearing it,
// as pixels are written before anything reads them.
var buffers sync.Pool

func newBuffer(n int) []uint32 {
	if b, ok := buffers.Get().(*[]uint32); ok && cap(*b) >= n {
		return (*b)[:n]
	}
	return make([]uint32, n)
}

// decoders saves clearing the tables, and small images stay in the first level of
// the processor's cache.
var decoders = sync.Pool{New: func() any { return new(decoder) }}

type decoder struct {
	r    bitReader
	sub  []uint32 // the second level of all code tables
	code codeSymbols

	// Memory for the current image. Those that others depend on come first.
	groups []group
	packed []packedCode
	unused group // for codes that no pixel uses
	cache  [1 << maxCacheBits]uint32

	// progress and progressIndexed, if not nil, are told how many rows of the main
	// image are done.
	progress        func(pix []uint32, rows int)
	progressIndexed func(pix []byte, rows int)

	// Whether the main image can have green only, and then, the other channels.
	wantIndexed bool
	literal     uint32
	indices     indexCache
}

// A group holds the five prefix codes used for a region of the image.
type group struct {
	green, red, blue, alpha, dist codeTable
	// If red, blue and alpha have just one value, literal holds them.
	fixed      bool
	literal    uint32
	fixedAlpha bool
	alphaBits  uint32
	// packed has what the next packedBits bits stand for, once they occurred.
	packed []packedCode
}

const (
	packUnknown   uint8 = iota // not looked up yet
	packPixel                  // complete literal pixel (G+R+B+A <= packedBits); value = ARGB
	packCache                  // color-cache index (<= packedBits); value = cache slot
	packGR                     // literal G+R (<= packedBits); value = red<<16 | green<<8
	packGreenOnly              // literal green (<= packedBits); value = green<<8
	packLength                 // LZ77 length symbol (<= packedBits); value = sym
	packLongGreen              // green code longer than packedBits; value holds root entry
)

// A packedCode holds the decoded outcome for a packedBits-wide bit prefix.
type packedCode struct {
	value  uint32
	length uint8
	kind   uint8
}

// prepare finds out which codes have just one value.
func (g *group) prepare(packed []packedCode) {
	g.packed = packed
	g.fixed, g.fixedAlpha = false, false
	if g.alpha.longest == 0 {
		g.fixedAlpha = true
		g.alphaBits = g.alpha.root[0] >> 8 << 24
		if g.red.longest+g.blue.longest == 0 {
			g.fixed = true
			g.literal = g.alphaBits | g.red.root[0]>>8<<16 | g.blue.root[0]>>8
		}
	}
}

// pack finds the longest part of a pixel that is in i, the next pBits bits, which
// are rootBits or more. Small images need only few of these.
func (g *group) pack(i uint32, sub []uint32, pBits int) packedCode {
	const rootMask = 1<<rootBits - 1
	ge := g.green.root[i&rootMask]
	s, ng := ge>>8, int(ge&15)
	if ge&subTable != 0 {
		se := sub[uint64(ge>>8)+uint64(i>>rootBits)&(1<<(ge&15)-1)]
		s, ng = se>>8, rootBits+int(se&15)
		if ng > pBits {
			return packedCode{value: ge, kind: packLongGreen}
		}
	}
	switch {
	case s >= numLiterals+numLengthCodes:
		return packedCode{value: s - numLiterals - numLengthCodes, length: uint8(ng), kind: packCache}
	case s >= numLiterals:
		return packedCode{value: s - numLiterals, length: uint8(ng), kind: packLength}
	case g.fixed:
		return packedCode{value: g.literal | s<<8, length: uint8(ng), kind: packPixel}
	}
	i >>= uint(ng)
	re := g.red.root[i&rootMask]
	n := ng + int(re&15)
	if re&subTable != 0 || n > pBits {
		return packedCode{value: s << 8, length: uint8(ng), kind: packGreenOnly}
	}
	p := re>>8<<16 | s<<8
	i >>= re & 15
	be := g.blue.root[i&rootMask]
	i >>= be & 15
	ae := g.alpha.root[i&rootMask]
	if all := n + int(be&15) + int(ae&15); (be|ae)&subTable == 0 && all <= pBits {
		return packedCode{value: ae>>8<<24 | p | be>>8, length: uint8(all), kind: packPixel}
	}
	return packedCode{value: p, length: uint8(n), kind: packGR}
}

func (d *decoder) image(width, height int, isMain bool) (pix []uint32, indices []byte, err error) {
	cacheBits := 0
	if d.r.read(1) != 0 {
		cacheBits = d.r.read(4)
		if cacheBits < 1 || cacheBits > maxCacheBits {
			return nil, nil, errFormat
		}
	}
	var regions []uint32
	regionBits, numGroups := 0, 1
	var used []bool
	if isMain && d.r.read(1) != 0 {
		regionBits = d.r.read(3) + 2
		regions, _, err = d.image(tiles(width, regionBits), tiles(height, regionBits), false)
		if err != nil {
			return nil, nil, err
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

	numUsed := 1
	if used != nil {
		numUsed = 0
		for _, u := range used {
			if u {
				numUsed++
			}
		}
	}
	pBits := rootBits
	if left := len(d.r.data) - d.r.pos; isMain && width*height >= 32768 && numUsed <= 128 && left >= max(1<<17, numUsed*28<<10) {
		// Larger tables need more cache, and time to fill them.
		pBits = 10
	}

	d.sub = d.sub[:0]
	groups := make([]*group, numGroups)
	if cap(d.groups) < numUsed {
		d.groups = make([]group, numUsed)
	}
	groupArena := d.groups[:numUsed]
	packedSize := 1 << pBits
	if cap(d.packed) < numUsed*packedSize {
		d.packed = make([]packedCode, numUsed*packedSize)
	}
	packedArena := d.packed[:numUsed*packedSize]
	// With enough data, most entries are needed. Filling them all at once is faster
	// then, as it is hard to predict which ones are missing.
	fillPacked := len(d.r.data)-d.r.pos >= 4*len(packedArena)
	if !fillPacked {
		clear(packedArena)
	}
	nextGroup := 0
	var greens [256]bool // in use
	for i := range groups {
		var g *group
		if used != nil && !used[i] {
			g = &d.unused
		} else {
			g = &groupArena[nextGroup]
		}
		n := numLiterals + numLengthCodes
		if cacheBits > 0 {
			n += 1 << cacheBits
		}
		for _, c := range [5]struct {
			table *codeTable
			size  int
		}{{&g.green, n}, {&g.red, 256}, {&g.blue, 256}, {&g.alpha, 256}, {&g.dist, numDistanceCodes}} {
			if err := d.readCode(c.table, c.size); err != nil {
				return nil, nil, err
			}
			if isMain && c.table == &g.green && (used == nil || used[i]) {
				for _, e := range d.code.used[:d.code.n] {
					if s := e >> 4; s < numLiterals {
						greens[s] = true
					}
				}
			}
		}
		if used != nil && !used[i] {
			continue
		}
		g.prepare(packedArena[nextGroup*packedSize : (nextGroup+1)*packedSize])
		if fillPacked {
			for i := range g.packed {
				g.packed[i] = g.pack(uint32(i), d.sub, pBits)
			}
		}
		groups[i] = g
		nextGroup++
	}
	if d.r.overrun() {
		return nil, nil, errTruncated
	}

	done := 0
	if literal, ok := onlyGreen(groups); ok && isMain && d.wantIndexed {
		d.literal = literal
		d.indices.init(cacheBits, literal, &greens)
		indices = newIndexBuffer(width * height)
		done, err = d.indexed(indices, width, regionBits, pBits, regions, groups, d.progressIndexed)
		if err != nil {
			return nil, nil, err
		}
		if done == len(indices) {
			return nil, indices, nil
		}
	}
	if isMain {
		pix = newBuffer(width * height)
		for i, v := range indices[:done] {
			pix[i] = d.literal | uint32(v)<<8
		}
	} else {
		pix = make([]uint32, width*height)
	}
	progress := d.progress
	if !isMain {
		progress = nil
	}
	if err := d.pixels(pix, done, width, cacheBits, regionBits, pBits, regions, groups, progress); err != nil {
		return nil, nil, err
	}
	return pix, nil, nil
}

func (d *decoder) pixels(pix []uint32, done, width, cacheBits, regionBits, pBits int, regions []uint32, groups []*group, progress func([]uint32, int)) error {
	if cacheBits > 0 {
		return d.pixelsWithCache(pix, done, width, cacheBits, regionBits, pBits, regions, groups, progress)
	}
	return d.pixelsNoCache(pix, width, regionBits, pBits, regions, groups, progress)
}

// alwaysFill tells whether to load bits for every pixel. Whether they are needed is
// hard to predict. On amd64 that costs more than the load, but not on arm64.
const alwaysFill = runtime.GOARCH == "amd64"

//go:noinline
func fillSlow(data []byte, pos int, bits uint64, n uint) (int, uint64, uint) {
	for ; n < 56; n += 8 {
		if pos < len(data) {
			bits |= uint64(data[pos]) << n
		}
		pos++
	}
	return pos, bits, n
}

func (d *decoder) pixelsNoCache(pix []uint32, width, regionBits, pBits int, regions []uint32, groups []*group, progress func([]uint32, int)) error {
	g := groups[0]
	regionSize := width
	if regions != nil {
		regionSize = 1 << regionBits
	}
	regionsPerRow := tiles(width, regionBits)

	data, pos, bits, n := d.r.data, d.r.pos, d.r.bits, d.r.n
	sub := d.sub
	dataLen := len(data)
	x, y := 0, 0
	packedMask := uint64(1)<<uint(pBits) - 1
	for i := 0; i < len(pix); {
		if regions != nil {
			g = groups[regions[y>>regionBits*regionsPerRow+x>>regionBits]]
		}
		packed := g.packed
		start := i
		end := i + width - x
		if regions != nil {
			end = i + min(regionSize-x&(regionSize-1), width-x)
		}
		for i < end {
			if alwaysFill || n < 26 {
				if pos+8 <= dataLen {
					bits |= binary.LittleEndian.Uint64(data[pos:]) << (n & 63)
					pos += int(63-n) >> 3
					n |= 56
				} else if n < 26 {
					pos, bits, n = fillSlow(data, pos, bits, n)
				}
			}

			c := packed[bits&packedMask]
			if c.kind == packPixel {
				bits >>= c.length & 63
				n -= uint(c.length)
				pix[i] = c.value
				i++
				continue
			}

			var sym uint32
			switch c.kind {
			case packUnknown:
				packed[bits&packedMask] = g.pack(uint32(bits&packedMask), sub, pBits)
				continue
			case packGR:
				bits >>= c.length & 63
				n -= uint(c.length)
				blue, k := g.blue.next(bits, sub)
				bits >>= k & 63
				n -= k
				if g.fixedAlpha {
					pix[i] = g.alphaBits | c.value | blue
					i++
					continue
				}
				if n < maxCodeLength {
					if pos+8 <= dataLen {
						bits |= binary.LittleEndian.Uint64(data[pos:]) << (n & 63)
						pos += int(63-n) >> 3
						n |= 56
					} else {
						pos, bits, n = fillSlow(data, pos, bits, n)
					}
				}
				alpha, k := g.alpha.next(bits, sub)
				bits >>= k & 63
				n -= k
				pix[i] = alpha<<24 | c.value | blue
				i++
				continue
			case packGreenOnly:
				bits >>= c.length & 63
				n -= uint(c.length)
				if n < 30 {
					if pos+8 <= dataLen {
						bits |= binary.LittleEndian.Uint64(data[pos:]) << (n & 63)
						pos += int(63-n) >> 3
						n |= 56
					} else {
						pos, bits, n = fillSlow(data, pos, bits, n)
					}
				}
				red, k := g.red.next(bits, sub)
				bits >>= k & 63
				n -= k
				blue, k := g.blue.next(bits, sub)
				bits >>= k & 63
				n -= k
				if g.fixedAlpha {
					pix[i] = g.alphaBits | red<<16 | c.value | blue
					i++
					continue
				}
				if n < maxCodeLength {
					if pos+8 <= dataLen {
						bits |= binary.LittleEndian.Uint64(data[pos:]) << (n & 63)
						pos += int(63-n) >> 3
						n |= 56
					} else {
						pos, bits, n = fillSlow(data, pos, bits, n)
					}
				}
				alpha, k := g.alpha.next(bits, sub)
				bits >>= k & 63
				n -= k
				pix[i] = alpha<<24 | red<<16 | c.value | blue
				i++
				continue
			case packLength:
				bits >>= c.length & 63
				n -= uint(c.length)
				sym = c.value
			default: // packLongGreen
				s, k := nextLong(bits, sub, c.value)
				bits >>= k & 63
				n -= k
				if s < numLiterals {
					if g.fixed {
						pix[i] = g.literal | s<<8
						i++
						continue
					}
					if n < 30 {
						if pos+8 <= dataLen {
							bits |= binary.LittleEndian.Uint64(data[pos:]) << (n & 63)
							pos += int(63-n) >> 3
							n |= 56
						} else {
							pos, bits, n = fillSlow(data, pos, bits, n)
						}
					}
					red, k := g.red.next(bits, sub)
					bits >>= k & 63
					n -= k
					blue, k := g.blue.next(bits, sub)
					bits >>= k & 63
					n -= k
					if g.fixedAlpha {
						pix[i] = g.alphaBits | red<<16 | s<<8 | blue
						i++
						continue
					}
					if n < maxCodeLength {
						if pos+8 <= dataLen {
							bits |= binary.LittleEndian.Uint64(data[pos:]) << (n & 63)
							pos += int(63-n) >> 3
							n |= 56
						} else {
							pos, bits, n = fillSlow(data, pos, bits, n)
						}
					}
					alpha, k := g.alpha.next(bits, sub)
					bits >>= k & 63
					n -= k
					pix[i] = alpha<<24 | red<<16 | s<<8 | blue
					i++
					continue
				}
				sym = s - numLiterals
			}

			// LZ77 back-reference.
			length := int(sym) + 1
			if sym >= 4 {
				extra := uint(sym-2) >> 1
				length = int(2+sym&1)<<extra + int(bits&(1<<extra-1)) + 1
				bits >>= extra & 63
				n -= extra
			}
			if n < maxCodeLength+18 {
				if pos+8 <= dataLen {
					bits |= binary.LittleEndian.Uint64(data[pos:]) << (n & 63)
					pos += int(63-n) >> 3
					n |= 56
				} else {
					pos, bits, n = fillSlow(data, pos, bits, n)
				}
			}
			dsym, dk := g.dist.next(bits, sub)
			bits >>= dk & 63
			n -= dk
			dcode := int(dsym) + 1
			if dsym >= 4 {
				extra := uint(dsym-2) >> 1
				dcode = int(2+dsym&1)<<extra + int(bits&(1<<extra-1)) + 1
				bits >>= extra & 63
				n -= extra
			}
			dist := distanceFromCode(dcode, width)
			if dist > i || length > len(pix)-i || pos-int(n>>3) > dataLen {
				return errFormat
			}
			copyPixels(pix, i, dist, length)
			i += length
			if !alwaysFill && pos+8 <= dataLen {
				// How many bits are left is hard to predict here.
				bits |= binary.LittleEndian.Uint64(data[pos:]) << (n & 63)
				pos += int(63-n) >> 3
				n |= 56
			}
		}
		x += i - start
		if x >= width {
			y += x / width
			x %= width
			if pos-int(n>>3) > dataLen {
				return errTruncated
			}
			if progress != nil {
				progress(pix, y)
			}
		}
	}
	d.r.pos, d.r.bits, d.r.n = pos, bits, n
	if d.r.overrun() {
		return errTruncated
	}
	return nil
}

func (d *decoder) pixelsWithCache(pix []uint32, done, width, cacheBits, regionBits, pBits int, regions []uint32, groups []*group, progress func([]uint32, int)) error {
	cache := &d.cache
	clear(cache[:1<<cacheBits])
	for _, p := range pix[:done] {
		cache[cacheIndex(p, cacheBits)&(1<<maxCacheBits-1)] = p
	}
	const cacheBufMask = 1<<maxCacheBits - 1
	cacheShift := uint(32-cacheBits) & 31
	g := groups[0]
	regionSize := width
	if regions != nil {
		regionSize = 1 << regionBits
	}
	regionsPerRow := tiles(width, regionBits)

	data, pos, bits, n := d.r.data, d.r.pos, d.r.bits, d.r.n
	sub := d.sub
	dataLen := len(data)
	// Copied pixels from here on are not in the cache yet, if not negative. They are
	// added only when something depends on them.
	copied := -1
	x, y := done%width, done/width
	packedMask := uint64(1)<<uint(pBits) - 1
	for i := done; i < len(pix); {
		if regions != nil {
			g = groups[regions[y>>regionBits*regionsPerRow+x>>regionBits]]
		}
		packed := g.packed
		start := i
		end := i + width - x
		if regions != nil {
			end = i + min(regionSize-x&(regionSize-1), width-x)
		}
		for i < end {
			if alwaysFill || n < 26 {
				if pos+8 <= dataLen {
					bits |= binary.LittleEndian.Uint64(data[pos:]) << (n & 63)
					pos += int(63-n) >> 3
					n |= 56
				} else if n < 26 {
					pos, bits, n = fillSlow(data, pos, bits, n)
				}
			}

			c := packed[bits&packedMask]
			if c.kind == packPixel {
				bits >>= c.length & 63
				n -= uint(c.length)
				p := c.value
				pix[i] = p
				cache[(p*cacheMul>>cacheShift)&cacheBufMask] = p
				i++
				continue
			}
			if c.kind == packCache {
				bits >>= c.length & 63
				n -= uint(c.length)
				p := uint32(0)
				if copied >= 0 {
					p, copied = d.cached(c.value, pix[:i], copied, cacheShift)
				} else {
					p = cache[c.value&cacheBufMask]
				}
				// It has its place already, unless it comes from an empty slot.
				cache[(p*cacheMul>>cacheShift)&cacheBufMask] = p
				pix[i] = p
				i++
				continue
			}

			var sym uint32
			switch c.kind {
			case packUnknown:
				packed[bits&packedMask] = g.pack(uint32(bits&packedMask), sub, pBits)
				continue
			case packGR:
				bits >>= c.length & 63
				n -= uint(c.length)
				blue, k := g.blue.next(bits, sub)
				bits >>= k & 63
				n -= k
				var p uint32
				if g.fixedAlpha {
					p = g.alphaBits | c.value | blue
				} else {
					if n < maxCodeLength {
						if pos+8 <= dataLen {
							bits |= binary.LittleEndian.Uint64(data[pos:]) << (n & 63)
							pos += int(63-n) >> 3
							n |= 56
						} else {
							pos, bits, n = fillSlow(data, pos, bits, n)
						}
					}
					alpha, k := g.alpha.next(bits, sub)
					bits >>= k & 63
					n -= k
					p = alpha<<24 | c.value | blue
				}
				pix[i] = p
				cache[(p*cacheMul>>cacheShift)&cacheBufMask] = p
				i++
				continue
			case packGreenOnly:
				bits >>= c.length & 63
				n -= uint(c.length)
				if n < 30 {
					if pos+8 <= dataLen {
						bits |= binary.LittleEndian.Uint64(data[pos:]) << (n & 63)
						pos += int(63-n) >> 3
						n |= 56
					} else {
						pos, bits, n = fillSlow(data, pos, bits, n)
					}
				}
				red, k := g.red.next(bits, sub)
				bits >>= k & 63
				n -= k
				blue, k := g.blue.next(bits, sub)
				bits >>= k & 63
				n -= k
				var p uint32
				if g.fixedAlpha {
					p = g.alphaBits | red<<16 | c.value | blue
				} else {
					if n < maxCodeLength {
						if pos+8 <= dataLen {
							bits |= binary.LittleEndian.Uint64(data[pos:]) << (n & 63)
							pos += int(63-n) >> 3
							n |= 56
						} else {
							pos, bits, n = fillSlow(data, pos, bits, n)
						}
					}
					alpha, k := g.alpha.next(bits, sub)
					bits >>= k & 63
					n -= k
					p = alpha<<24 | red<<16 | c.value | blue
				}
				pix[i] = p
				cache[(p*cacheMul>>cacheShift)&cacheBufMask] = p
				i++
				continue
			case packLength:
				bits >>= c.length & 63
				n -= uint(c.length)
				sym = c.value
			default: // packLongGreen
				s, k := nextLong(bits, sub, c.value)
				bits >>= k & 63
				n -= k
				if s < numLiterals {
					var p uint32
					if g.fixed {
						p = g.literal | s<<8
					} else {
						if n < 30 {
							if pos+8 <= dataLen {
								bits |= binary.LittleEndian.Uint64(data[pos:]) << (n & 63)
								pos += int(63-n) >> 3
								n |= 56
							} else {
								pos, bits, n = fillSlow(data, pos, bits, n)
							}
						}
						red, k := g.red.next(bits, sub)
						bits >>= k & 63
						n -= k
						blue, k := g.blue.next(bits, sub)
						bits >>= k & 63
						n -= k
						if g.fixedAlpha {
							p = g.alphaBits | red<<16 | s<<8 | blue
						} else {
							if n < maxCodeLength {
								if pos+8 <= dataLen {
									bits |= binary.LittleEndian.Uint64(data[pos:]) << (n & 63)
									pos += int(63-n) >> 3
									n |= 56
								} else {
									pos, bits, n = fillSlow(data, pos, bits, n)
								}
							}
							alpha, k := g.alpha.next(bits, sub)
							bits >>= k & 63
							n -= k
							p = alpha<<24 | red<<16 | s<<8 | blue
						}
					}
					pix[i] = p
					cache[(p*cacheMul>>cacheShift)&cacheBufMask] = p
					i++
					continue
				}
				if s >= numLiterals+numLengthCodes {
					slot := s - numLiterals - numLengthCodes
					p := uint32(0)
					if copied >= 0 {
						p, copied = d.cached(slot, pix[:i], copied, cacheShift)
					} else {
						p = cache[slot&cacheBufMask]
					}
					// It has its place already, unless it comes from an empty slot.
					cache[(p*cacheMul>>cacheShift)&cacheBufMask] = p
					pix[i] = p
					i++
					continue
				}
				sym = s - numLiterals
			}

			length := int(sym) + 1
			if sym >= 4 {
				extra := uint(sym-2) >> 1
				length = int(2+sym&1)<<extra + int(bits&(1<<extra-1)) + 1
				bits >>= extra & 63
				n -= extra
			}
			if n < maxCodeLength+18 {
				if pos+8 <= dataLen {
					bits |= binary.LittleEndian.Uint64(data[pos:]) << (n & 63)
					pos += int(63-n) >> 3
					n |= 56
				} else {
					pos, bits, n = fillSlow(data, pos, bits, n)
				}
			}
			dsym, dk := g.dist.next(bits, sub)
			bits >>= dk & 63
			n -= dk
			dcode := int(dsym) + 1
			if dsym >= 4 {
				extra := uint(dsym-2) >> 1
				dcode = int(2+dsym&1)<<extra + int(bits&(1<<extra-1)) + 1
				bits >>= extra & 63
				n -= extra
			}
			dist := distanceFromCode(dcode, width)
			if dist > i || length > len(pix)-i || pos-int(n>>3) > dataLen {
				return errFormat
			}
			copyPixels(pix, i, dist, length)
			if dist > 1 {
				repeated := max(length-dist, 0) // need not be added
				if copied >= 0 && repeated >= 64 {
					dsp.StoreHashed(cache, pix[copied:i], cacheMul, cacheShift)
					copied = -1
				}
				if copied < 0 {
					copied = i + repeated
					if length <= 256 { // the next pixel often comes from the cache
						dsp.StoreHashed(cache, pix[copied:i+length], cacheMul, cacheShift)
						copied = -1
					}
				}
			}
			i += length
			if !alwaysFill && pos+8 <= dataLen {
				// How many bits are left is hard to predict here.
				bits |= binary.LittleEndian.Uint64(data[pos:]) << (n & 63)
				pos += int(63-n) >> 3
				n |= 56
			}
		}
		x += i - start
		if x >= width {
			y += x / width
			x %= width
			if pos-int(n>>3) > dataLen {
				return errTruncated
			}
			if progress != nil {
				progress(pix, y)
			}
		}
	}
	d.r.pos, d.r.bits, d.r.n = pos, bits, n
	if d.r.overrun() {
		return errTruncated
	}
	return nil
}

// cached returns the content of a slot of the cache while the pixels from copied on
// may be missing there, and what copied becomes. Looking for the pixel among the last
// ones takes less time than adding all of them.
func (d *decoder) cached(slot uint32, pix []uint32, copied int, shift uint) (uint32, int) {
	// With so few slots, it is probably near. Adding a few pixels takes no longer.
	if shift >= 32-5 && len(pix)-copied > 512 {
		from := max(copied, len(pix)-1024)
		if i := dsp.LastHashed(pix[from:], cacheMul, shift, slot); i >= 0 {
			return pix[from+i], copied
		}
	}
	dsp.StoreHashed(&d.cache, pix[copied:], cacheMul, shift)
	return d.cache[slot&(1<<maxCacheBits-1)], -1
}

// copyPixels fills everything after the first dist pixels by repeating them.
// copyPixels copies count pixels from dist before i to i.
func copyPixels(pix []uint32, i, dist, count int) {
	if dist >= 16 && count <= 64 && i+count+16 <= len(pix) {
		src, dst := pix[i-dist:], pix[i:]
		for k := 0; k < count; k += 16 {
			*(*[16]uint32)(dst[k:]) = *(*[16]uint32)(src[k:])
		}
		return
	}
	if dist >= 4 && count <= 64 && i+count+4 <= len(pix) {
		// Whole vectors, which write beyond the end, where nothing is yet.
		src, dst := pix[i-dist:], pix[i:]
		for k := 0; k < count; k += 4 {
			*(*[4]uint32)(dst[k:]) = *(*[4]uint32)(src[k:])
		}
		return
	}
	if dist == 1 {
		p, dst := pix[i-1], pix[i:i+count]
		for k := range dst {
			dst[k] = p
		}
		return
	}
	// What is done can serve as the source.
	s := pix[i-dist : i+count]
	for k := dist; k < len(s); k *= 2 {
		copy(s[k:], s[:k])
	}
}

// codeSymbols has the symbols of a prefix code that are in use, in ascending
// order.
type codeSymbols struct {
	used    [numLiterals + numLengthCodes + 1<<maxCacheBits]uint16 // symbol<<4 | length
	n       int
	count   [maxCodeLength + 1]int                                 // of each length
	entries [numLiterals + numLengthCodes + 1<<maxCacheBits]uint16 // sorted by code
}

func (c *codeSymbols) reset() {
	c.n = 0
	c.count = [maxCodeLength + 1]int{}
}

// add adds a symbol with a length that is not zero.
func (c *codeSymbols) add(symbol int, length uint8) {
	c.used[c.n] = uint16(symbol)<<4 | uint16(length)
	c.n++
	c.count[length&15]++
}

// readCode reads the lengths of a prefix code and builds its table.
func (d *decoder) readCode(t *codeTable, symbols int) error {
	r, c := &d.r, &d.code
	c.reset()
	if r.read(1) != 0 { // one or two symbols
		two := r.read(1) != 0
		// Symbols outside the alphabet are ignored, as libwebp does. It is an
		// error only if none is left.
		a := r.read(1 + 7*r.read(1))
		b := a
		if two {
			b = r.read(8)
		}
		if first := min(a, b); first < symbols {
			c.add(first, 1)
		}
		if second := max(a, b); a != b && second < symbols {
			c.add(second, 1)
		}
		return d.build(t)
	}

	var meta [19]uint8
	for _, i := range codeLengthOrder[:r.read(4)+4] {
		meta[i] = uint8(r.read(3))
	}
	for s, n := range meta {
		if n > 0 {
			c.add(s, n)
		}
	}
	var table [1 << 7]uint32 // for lengths up to 7
	if _, err := d.fill(table[:]); err != nil {
		return err
	}
	c.reset()
	codes := symbols
	if r.read(1) != 0 {
		codes = 2 + r.read(2+2*r.read(3))
		if codes > symbols {
			return errFormat
		}
	}
	previous := uint8(8)
	for i := 0; i < symbols && codes > 0; codes-- {
		r.fill()
		e := table[r.bits%uint64(len(table))]
		r.take(int(e & 15))
		n := 0
		switch s := uint8(e >> 8); s {
		case 0:
			i++
			continue
		case 16:
			n = 3 + r.read(2)
		case 17:
			n = 3 + r.read(3)
		case 18:
			n = 11 + r.read(7)
		default:
			previous = s
			c.add(i, s)
			i++
			continue
		}
		if n > symbols-i {
			return errFormat
		}
		if e>>8 == 16 {
			for k := range n {
				c.add(i+k, previous)
			}
		}
		i += n
	}
	if r.overrun() {
		return errTruncated
	}
	return d.build(t)
}

// A codeTable decodes a prefix code. The next rootBits bits of input index the
// root table. An entry holds the symbol in its upper 24 bits and the code length
// below. For longer codes it holds the position of a second table in decoder.sub,
// and subTable plus the number of bits that index it.
type codeTable struct {
	root    [1 << rootBits]uint32
	longest int // code length
}

const (
	rootBits = 9
	subTable = 0x80
)

// next returns the symbol that bits start with, and its length. There must be
// maxCodeLength bits.
func (t *codeTable) next(bits uint64, sub []uint32) (symbol uint32, length uint) {
	e := t.root[bits&(1<<rootBits-1)]
	if e&subTable != 0 {
		return nextLong(bits, sub, e)
	}
	return e >> 8, uint(e & 15)
}

func nextLong(bits uint64, sub []uint32, e uint32) (symbol uint32, length uint) {
	e = sub[uint64(e>>8)+bits>>rootBits&(1<<(e&15)-1)]
	return e >> 8, rootBits + uint(e&15)
}

// build builds the table of the code in d.code.
func (d *decoder) build(t *codeTable) (err error) {
	t.longest, err = d.fill(t.root[:])
	return err
}

// fill sets the root table of the code in d.code, and adds tables for longer codes
// to d.sub. It returns the longest length, or zero for a single symbol.
func (d *decoder) fill(root []uint32) (longest int, err error) {
	c := &d.code
	if c.n == 1 {
		root[0] = uint32(c.used[0]) >> 4 << 8
		repeat(root, 1)
		return 0, nil
	}

	// Sort symbols by code.
	var offset [maxCodeLength + 1]int
	total, space := 0, 0
	for n, k := range c.count {
		offset[n] = total
		total += k
		space += k << (maxCodeLength - n)
		if k > 0 {
			longest = n
		}
	}
	if space != 1<<maxCodeLength {
		return 0, errFormat
	}
	for _, e := range c.used[:c.n] {
		k := &offset[e&15]
		c.entries[*k] = e
		*k++
	}

	// Codes are bit-reversed, so that the bits that follow a code come above it.
	// Tables double in size with each length, which repeats the shorter codes.
	rootBits := bits.Len(uint(len(root))) - 1
	entries := c.entries[:c.n]
	code := uint32(0)
	size := 1
	for n := 1; n <= min(longest, rootBits); n++ {
		copy(root[size:2*size], root[:size])
		size *= 2
		k := c.count[n]
		for _, e := range entries[:k] {
			root[code] = tableEntry(e)
			code = nextCode(code, n)
		}
		entries = entries[k:]
	}
	if longest <= rootBits {
		repeat(root, size)
		return longest, nil
	}

	sub, subBits, prefix := 0, 0, uint32(1<<rootBits)
	count := c.count
	for n := rootBits + 1; n <= longest; n++ {
		for ; count[n] > 0; count[n]-- {
			if p := code & (1<<rootBits - 1); p != prefix {
				// Size the table for all codes with this prefix.
				prefix = p
				subBits = n - rootBits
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
				sub = len(d.sub)
				d.sub = append(d.sub, make([]uint32, 1<<subBits)...)
				root[p] = uint32(sub)<<8 | subTable | uint32(subBits)
			}
			e := tableEntry(entries[0]) - uint32(rootBits)
			entries = entries[1:]
			for i := code >> rootBits; i < 1<<subBits; i += 1 << (n - rootBits) {
				d.sub[sub+int(i)] = e
			}
			code = nextCode(code, n)
		}
	}
	return longest, nil
}

// tableEntry converts from codeSymbols to codeTable.
func tableEntry(e uint16) uint32 { return uint32(e)>>4<<8 | uint32(e&15) }

// repeat fills s with copies of its first n elements.
func repeat(s []uint32, n int) {
	for ; n < len(s); n *= 2 {
		copy(s[n:], s[:n])
	}
}

// nextCode adds one to a bit-reversed code of n bits. That sets the highest zero
// and clears the ones above.
func nextCode(code uint32, n int) uint32 {
	bit := uint32(1) << bits.Len32(^code&(1<<n-1)) >> 1
	return code&(bit-1) | bit
}

// undoPredictor restores rows from row y on. The row before them is in above,
// which has room for one more pixel.
func (t *transform) undoPredictor(rows []uint32, y int, above []uint32) {
	width := t.width
	perRow := tiles(width, t.bits)
	flat, checked := false, -1 // whether all modes repeat a pixel that all neighbors equal
	for ; len(rows) > 0; rows = rows[width:] {
		if y == 0 {
			rows[0] = addPixels(rows[0], black)
			undoPredictorRun(rows[:width], above, 1)
		} else {
			// For the last pixel, the one above to the right is the first one
			// of the current row.
			rows[0] = addPixels(rows[0], above[0])
			above = above[:width+1]
			above[width] = rows[0]
			modes := t.data[y>>t.bits*perRow:][:perRow]
			if tileRow := y >> t.bits; tileRow != checked {
				flat, checked = true, tileRow
				for _, m := range modes {
					if mode := m >> 8 & 15; mode == 0 || mode > 13 {
						flat = false
					}
				}
			}
			for x := 1; x < width; {
				if left := rows[x-1]; flat && rows[x] == 0 && above[x] == left {
					n := dsp.FlatRun(rows[x:width], above[x-1:width+1], left)
					if n > 4 && x+n < width {
						n = (x+n)&^3 - x // whole vectors are left
					}
					if left != 0 {
						for i := range rows[x:][:n] {
							rows[x+i] = left
						}
					}
					if x += n; x == width {
						break
					}
				}
				tile := x >> t.bits
				mode := modes[tile] >> 8 & 15
				for tile++; tile < len(modes) && modes[tile]>>8&15 == mode; tile++ {
				}
				end := min(tile<<t.bits, width)
				undoPredictorRun(rows[x-1:end], above[x-1:end+1], int(mode))
				x = end
			}
		}
		above = rows
		y++
	}
}

// undoPredictorRun restores row[1:]. The row above has one more pixel.
func undoPredictorRun(row, top []uint32, mode int) {
	n := len(row)
	top = top[:n+1]
	if done := dsp.AddPrediction(row[1:], row[0], top[1:], top, top[2:], mode); done > 0 {
		if done == n-1 {
			return
		}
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
			left = addPixels(row[i], uint32(selectPair(uint64(left), uint64(top[i]), uint64(top[i-1]))))
			row[i] = left
		}
	case 12:
		left, topLeft := spread(left), spread(top[0])
		for i := 1; i < n; i++ {
			t := spread(top[i])
			left = (dsp.ClampLanes(left+(dsp.Bias+t-topLeft)) + spread(row[i])) & dsp.LowBytes
			row[i] = gather(left)
			topLeft = t
		}
	case 13:
		left, topLeft := spread(left), spread(top[0])
		for i := 1; i < n; i++ {
			t := spread(top[i])
			left = (clampedHalfLanes((left+t)>>1&dsp.LowBytes, topLeft) + spread(row[i])) & dsp.LowBytes
			row[i] = gather(left)
			topLeft = t
		}
	default:
		for i := 1; i < n; i++ {
			row[i] = addPixels(row[i], black)
		}
	}
}

// undoCrossColor restores rows from row y on.
func (t *transform) undoCrossColor(rows []uint32, y int) {
	width := t.width
	perRow := tiles(width, t.bits)
	for ; len(rows) > 0; rows = rows[width:] {
		row := rows[:width]
		multipliers := t.data[y>>t.bits*perRow:][:perRow]
		y++
		// Without red and green there is nothing to add. That is common in
		// graphics, where predictions are exact.
		x := dsp.ZeroRun(row, 0xffff00) >> t.bits << t.bits
		x += dsp.AddScaledTiles(row[x:], multipliers[min(x>>t.bits, perRow):], t.bits)
		for x < width {
			tile := x >> t.bits
			m := multipliers[tile] &^ black
			for tile++; tile < len(multipliers) && multipliers[tile]&^black == m; tile++ {
			}
			end := min(tile<<t.bits, width)
			if m == 0 {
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

// undoPalette returns the colors of rows of indices, in out if they were packed.
func (t *transform) undoPalette(rows, out []uint32) []uint32 {
	var palette [256]uint32
	copy(palette[:], t.data)
	if t.bits == 0 {
		for i, p := range rows {
			rows[i] = palette[p>>8&255]
		}
		return rows
	}
	packedWidth := tiles(t.width, t.bits)
	out = out[:len(rows)/packedWidth*t.width]
	indexBits := 8 >> t.bits
	perPixel := 1 << t.bits
	for dst := out; len(dst) > 0; dst, rows = dst[t.width:], rows[packedWidth:] {
		row := dst[:t.width]
		for _, p := range rows[:packedWidth] {
			p >>= 8
			group := row[:min(perPixel, len(row))]
			for i := range group {
				group[i] = palette[p&(1<<indexBits-1)]
				p >>= indexBits
			}
			row = row[len(group):]
		}
	}
	return out
}
