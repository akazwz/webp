package vp8l

import (
	"encoding/binary"
	"errors"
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
// from top to bottom.
func Decode(data []byte, emit func(rows []uint32)) error {
	c, err := DecodeConfig(data)
	if err != nil {
		return err
	}
	// The header also tells whether there is transparency, but that must not
	// influence decoding.
	return DecodeRaw(data[headerSize:], c.Width, c.Height, emit)
}

type transform struct {
	kind, bits, width int
	data              []uint32
}

// DecodeRaw decodes a bitstream without header.
func DecodeRaw(data []byte, width, height int, emit func(rows []uint32)) error {
	d := &decoder{r: bitReader{data: data}}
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
			return err
		}
		transforms = append(transforms, t)
	}
	// Undo all transforms for a few rows before going on to the next ones, so
	// that they stay in the processor's cache.
	var above, wide []uint32
	undo := func(rows []uint32, y int) {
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
				dsp.AddGreen(rows)
			case transformPalette:
				if t.bits > 0 && wide == nil {
					wide = make([]uint32, bandRows*t.width)
				}
				rows = t.undoPalette(rows, wide)
			}
		}
		emit(rows)
	}

	if w*height < minParallelPixels || par.Workers(2) == 1 {
		pix, err := d.image(w, height, true)
		if err != nil {
			return err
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
		rows []uint32
		y    int
	}
	bands := make(chan band, height/bandRows+1) // never blocks
	var stage par.Group
	stage.Go(func() {
		buf := make([]uint32, bandRows*w)
		for b := range bands {
			undo(buf[:copy(buf, b.rows)], b.y)
		}
	})
	next := 0 // the first row not handed over
	d.progress = func(pix []uint32, y int) {
		for next < height && min(next+bandRows, height) <= y {
			end := min(next+bandRows, height)
			bands <- band{pix[next*w : end*w], next}
			next = end
		}
	}
	pix, err := d.image(w, height, true)
	close(bands)
	stage.Wait()
	if err != nil {
		return err
	}
	buffers.Put(&pix)
	return nil
}

const (
	bandRows = 16
	// Smaller images are decoded by a single goroutine, as starting another one
	// takes longer than it saves.
	minParallelPixels = 1 << 15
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

type decoder struct {
	r       bitReader
	sub     []uint32 // the second level of all code tables
	symbols [numLiterals + numLengthCodes + 1<<maxCacheBits]uint16

	// progress, if not nil, is told how many rows of the main image are done.
	progress func(pix []uint32, rows int)
}

// A group holds the five prefix codes used for a region of the image.
type group struct {
	green, red, blue, alpha, dist codeTable
	// If red, blue and alpha have just one value, literal holds them.
	fixed      bool
	literal    uint32
	fixedAlpha bool
	alphaBits  uint32
	// packed accelerates decoding of the next packedBits bits for every group.
	packed []packedCode
}

const (
	packPixel     uint8 = iota // complete literal pixel (G+R+B+A <= packedBits); value = ARGB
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

// prepare builds the packed lookup table of width pBits (9 or 10) into dst
// for fast single-lookup decoding of whole pixels, cache hits, G+R pairs, and lengths.
func (g *group) prepare(sub []uint32, pBits int, dst []packedCode) {
	others := g.red.longest + g.blue.longest + g.alpha.longest
	if g.alpha.longest == 0 {
		g.fixedAlpha = true
		g.alphaBits = (g.alpha.root[0] >> 8) << 24
	}
	if others == 0 {
		g.fixed = true
		g.literal = g.alpha.root[0]>>8<<24 | g.red.root[0]>>8<<16 | g.blue.root[0]>>8
	}
	size := 1 << pBits
	g.packed = dst[:size]
	const rootMask = 1<<rootBits - 1
	for i := range size {
		ge := g.green.root[i&rootMask]
		var s uint32
		var ng int
		if ge&subTable != 0 {
			se := sub[uint64(ge>>8)+uint64(i>>rootBits)&(1<<(ge&15)-1)]
			ng = rootBits + int(se&15)
			if ng > pBits {
				g.packed[i] = packedCode{value: ge, kind: packLongGreen}
				continue
			}
			s = se >> 8
		} else {
			s = ge >> 8
			ng = int(ge & 15)
		}
		if s >= numLiterals+numLengthCodes {
			g.packed[i] = packedCode{value: s - numLiterals - numLengthCodes, length: uint8(ng), kind: packCache}
			continue
		}
		if s >= numLiterals {
			g.packed[i] = packedCode{value: s - numLiterals, length: uint8(ng), kind: packLength}
			continue
		}
		if g.fixed {
			g.packed[i] = packedCode{value: g.literal | s<<8, length: uint8(ng), kind: packPixel}
			continue
		}
		rem := uint32(i) >> uint(ng)
		re := g.red.root[rem&rootMask]
		if re&subTable == 0 {
			nr := int(re & 15)
			if ng+nr <= pBits {
				gr := (re>>8)<<16 | s<<8
				rem >>= uint(nr)
				be := g.blue.root[rem&rootMask]
				if be&subTable == 0 {
					nb := int(be & 15)
					if ng+nr+nb <= pBits {
						if g.fixedAlpha {
							g.packed[i] = packedCode{value: g.alphaBits | gr | (be >> 8), length: uint8(ng + nr + nb), kind: packPixel}
							continue
						}
						rem >>= uint(nb)
						ae := g.alpha.root[rem&rootMask]
						if ae&subTable == 0 {
							na := int(ae & 15)
							if ng+nr+nb+na <= pBits {
								g.packed[i] = packedCode{value: (ae>>8)<<24 | gr | (be >> 8), length: uint8(ng + nr + nb + na), kind: packPixel}
								continue
							}
						}
					}
				}
				g.packed[i] = packedCode{value: gr, length: uint8(ng + nr), kind: packGR}
				continue
			}
		}
		g.packed[i] = packedCode{value: s << 8, length: uint8(ng), kind: packGreenOnly}
	}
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
	if isMain && width*height >= 4096 && numUsed <= 128 {
		pBits = 10
	}

	d.sub = d.sub[:0]
	groups := make([]*group, numGroups)
	groupArena := make([]group, numUsed)
	packedSize := 1 << pBits
	packedArena := make([]packedCode, numUsed*packedSize)
	var scratchGroup group
	nextGroup := 0
	lengths := make([]uint8, numLiterals+numLengthCodes+1<<maxCacheBits)
	for i := range groups {
		var g *group
		if used != nil && !used[i] {
			scratchGroup = group{}
			g = &scratchGroup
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
			if err := d.readCode(c.table, lengths[:c.size]); err != nil {
				return nil, err
			}
		}
		if used != nil && !used[i] {
			continue
		}
		g.prepare(d.sub, pBits, packedArena[nextGroup*packedSize:(nextGroup+1)*packedSize])
		groups[i] = g
		nextGroup++
	}
	if d.r.overrun() {
		return nil, errTruncated
	}

	var pix []uint32
	if isMain {
		pix = newBuffer(width * height)
	} else {
		pix = make([]uint32, width*height)
	}
	progress := d.progress
	if !isMain {
		progress = nil
	}
	if err := d.pixels(pix, width, cacheBits, regionBits, pBits, regions, groups, progress); err != nil {
		return nil, err
	}
	return pix, nil
}

func (d *decoder) pixels(pix []uint32, width, cacheBits, regionBits, pBits int, regions []uint32, groups []*group, progress func([]uint32, int)) error {
	if cacheBits > 0 {
		return d.pixelsWithCache(pix, width, cacheBits, regionBits, pBits, regions, groups, progress)
	}
	return d.pixelsNoCache(pix, width, regionBits, pBits, regions, groups, progress)
}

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
			if n < 26 {
				if pos+8 <= dataLen {
					bits |= binary.LittleEndian.Uint64(data[pos:]) << (n & 63)
					pos += int(63-n) >> 3
					n |= 56
				} else {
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
			if dist == 1 {
				p := pix[i-1]
				dst := pix[i : i+length]
				for k := range dst {
					dst[k] = p
				}
			} else {
				copyPixels(pix[i-dist:i+length], dist)
			}
			i += length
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

func (d *decoder) pixelsWithCache(pix []uint32, width, cacheBits, regionBits, pBits int, regions []uint32, groups []*group, progress func([]uint32, int)) error {
	var cache [1 << maxCacheBits]uint32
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
			if n < 26 {
				if pos+8 <= dataLen {
					bits |= binary.LittleEndian.Uint64(data[pos:]) << (n & 63)
					pos += int(63-n) >> 3
					n |= 56
				} else {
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
				p := cache[c.value&cacheBufMask]
				if p == 0 {
					cache[0] = 0
				}
				pix[i] = p
				i++
				continue
			}

			var sym uint32
			switch c.kind {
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
					p := cache[(s-numLiterals-numLengthCodes)&cacheBufMask]
					if p == 0 {
						cache[0] = 0
					}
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
			if dist == 1 {
				p := pix[i-1]
				dst := pix[i : i+length]
				for k := range dst {
					dst[k] = p
				}
				cache[(p*cacheMul>>cacheShift)&cacheBufMask] = p
			} else {
				copyPixels(pix[i-dist:i+length], dist)
				last := ^pix[i]
				for _, p := range pix[i+max(length-dist, 0) : i+length] {
					if p != last {
						last = p
						cache[(p*cacheMul>>cacheShift)&cacheBufMask] = p
					}
				}
			}
			i += length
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

// copyPixels fills everything after the first dist pixels by repeating them.
func copyPixels(pix []uint32, dist int) {
	if n := len(pix) - dist; n <= 8 {
		for i, p := range pix[:n] {
			pix[dist+i] = p
		}
		return
	}
	// What is done can serve as the source.
	for k := dist; k < len(pix); k *= 2 {
		copy(pix[k:], pix[:k])
	}
}

// readCode reads the lengths of a prefix code and builds its table.
func (d *decoder) readCode(t *codeTable, lengths []uint8) error {
	r := &d.r
	clear(lengths)
	if r.read(1) != 0 { // one or two symbols
		two := r.read(1) != 0
		// Symbols outside the alphabet are ignored, as libwebp does. It is an
		// error only if none is left.
		if s := r.read(1 + 7*r.read(1)); s < len(lengths) {
			lengths[s] = 1
		}
		if two {
			if s := r.read(8); s < len(lengths) {
				lengths[s] = 1
			}
		}
		return d.build(t, lengths)
	}

	var meta [19]uint8
	for _, i := range codeLengthOrder[:r.read(4)+4] {
		meta[i] = uint8(r.read(3))
	}
	var mt codeTable
	if err := d.build(&mt, meta[:]); err != nil {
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
		s := mt.read(r, nil)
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
	return d.build(t, lengths)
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

// read takes a symbol from r, which must have maxCodeLength bits available.
func (t *codeTable) read(r *bitReader, sub []uint32) uint32 {
	s, n := t.next(r.bits, sub)
	r.take(int(n))
	return s
}

func (d *decoder) build(t *codeTable, lengths []uint8) error {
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
				for i := range t.root {
					t.root[i] = uint32(s) << 8
				}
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
	sorted := d.symbols[:total]
	for s, n := range lengths {
		if n > 0 {
			sorted[offset[n]] = uint16(s)
			offset[n]++
		}
	}

	t.longest = longest
	code, k := uint32(0), 0 // code is bit-reversed
	sub, subBits, prefix := 0, 0, uint32(1<<rootBits)
	for n := 1; n <= longest; n++ {
		for ; count[n] > 0; count[n]-- {
			entry := uint32(sorted[k]) << 8
			k++
			if n <= rootBits {
				for i := code; i < 1<<rootBits; i += 1 << n {
					t.root[i] = entry | uint32(n)
				}
			} else {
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
					t.root[p] = uint32(sub)<<8 | subTable | uint32(subBits)
				}
				for i := code >> rootBits; i < 1<<subBits; i += 1 << (n - rootBits) {
					d.sub[sub+int(i)] = entry | uint32(n-rootBits)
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
	return nil
}

// undoPredictor restores rows from row y on. The row before them is in above,
// which has room for one more pixel.
func (t *transform) undoPredictor(rows []uint32, y int, above []uint32) {
	width := t.width
	perRow := tiles(width, t.bits)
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
			for x := 1; x < width; {
				end := min((x>>t.bits+1)<<t.bits, width)
				undoPredictorRun(rows[x-1:end], above[x-1:end+1], int(modes[x>>t.bits]>>8&15))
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

// undoCrossColor restores rows from row y on.
func (t *transform) undoCrossColor(rows []uint32, y int) {
	width := t.width
	perRow := tiles(width, t.bits)
	for ; len(rows) > 0; rows = rows[width:] {
		row := rows[:width]
		multipliers := t.data[y>>t.bits*perRow:][:perRow]
		y++
		for x := 0; x < width; {
			end := min(x+1<<t.bits, width)
			m := multipliers[x>>t.bits]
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
