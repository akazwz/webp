package vp8l

import (
	"encoding/binary"
	"sync"
)

// Images with a palette, and alpha planes, often have pixels that differ in green
// only. Decoding just that byte takes a quarter of the memory.

// Indexed holds rows of an image whose pixels are given by bytes.
type Indexed struct {
	rows   []byte
	width  int // of the image
	colors *colorTable
}

// A colorTable has the colors that the bytes stand for. With few colors, a byte
// stands for 1<<bits pixels.
type colorTable struct {
	bits   int
	colors [256]uint32
	rgba   [256][8]uint32 // for each byte if bits > 0, stored with red first
	green  [256][8]byte
}

// newColorTable makes the table for a palette, or without one, for pixels that are
// the literal plus the byte as green.
func newColorTable(palette []uint32, bits int, literal uint32) *colorTable {
	t := &colorTable{bits: bits}
	if palette == nil {
		for i := range t.colors {
			t.colors[i] = literal | uint32(i)<<8
		}
		return t
	}
	copy(t.colors[:], palette)
	if bits > 0 {
		indexBits := 8 >> bits
		for i := range 256 {
			for k := range 1 << bits {
				p := t.colors[i>>(k*indexBits)&(1<<indexBits-1)]
				t.rgba[i][k], t.green[i][k] = swapRedBlue(p), byte(p>>8)
			}
		}
	}
	return t
}

func swapRedBlue(p uint32) uint32 { return p&0xff00ff00 | p>>16&255 | p&255<<16 }

// Pixels returns how many pixels there are.
func (m Indexed) Pixels() int {
	return len(m.rows) / tiles(m.width, m.colors.bits) * m.width
}

// StoreRGBA stores the pixels as bytes in the order red, green, blue, alpha.
func (m Indexed) StoreRGBA(dst []byte) {
	t := m.colors
	dst = dst[:4*m.Pixels()]
	if t.bits == 0 {
		var colors [256]uint32
		for i, p := range t.colors {
			colors[i] = swapRedBlue(p)
		}
		rows := m.rows
		// Flat areas are common.
		var flat [64]byte // 16 pixels of the color that same stands for
		same := ^uint64(0)
		for i := 0; i < len(flat); i += 4 {
			binary.LittleEndian.PutUint32(flat[i:], colors[255])
		}
		for ; len(rows) >= 8 && len(dst) >= 32; rows, dst = rows[8:], dst[32:] {
			v := binary.LittleEndian.Uint64(rows)
			for len(rows) >= 24 && len(dst) >= 96 && v == binary.LittleEndian.Uint64(rows[8:]) && v == v&255*0x0101010101010101 {
				if v != same {
					same = v
					for i := 0; i < len(flat); i += 4 {
						binary.LittleEndian.PutUint32(flat[i:], colors[v&255])
					}
				}
				*(*[64]byte)(dst) = flat
				rows, dst = rows[16:], dst[64:]
				v = binary.LittleEndian.Uint64(rows)
			}
			d := (*[32]byte)(dst)
			binary.LittleEndian.PutUint64(d[0:], uint64(colors[v&255])|uint64(colors[v>>8&255])<<32)
			binary.LittleEndian.PutUint64(d[8:], uint64(colors[v>>16&255])|uint64(colors[v>>24&255])<<32)
			binary.LittleEndian.PutUint64(d[16:], uint64(colors[v>>32&255])|uint64(colors[v>>40&255])<<32)
			binary.LittleEndian.PutUint64(d[24:], uint64(colors[v>>48&255])|uint64(colors[v>>56])<<32)
		}
		for i, v := range rows {
			binary.LittleEndian.PutUint32(dst[4*i:], colors[v])
		}
		return
	}
	packed := tiles(m.width, t.bits)
	for rows := m.rows; len(rows) > 0; rows, dst = rows[packed:], dst[4*m.width:] {
		row := dst[:4*m.width]
		for _, v := range rows[:packed] {
			group := &t.rgba[v]
			n := min(4<<t.bits, len(row))
			for i := 0; i+8 <= n; i += 8 {
				binary.LittleEndian.PutUint64(row[i:], uint64(group[i/4&7])|uint64(group[i/4&7|1])<<32)
			}
			if n&4 != 0 {
				binary.LittleEndian.PutUint32(row[n-4:], group[(n/4-1)&7])
			}
			row = row[n:]
		}
	}
}

// StoreGreen stores the green bytes of the pixels, which hold alpha planes.
func (m Indexed) StoreGreen(dst []byte) {
	t := m.colors
	dst = dst[:m.Pixels()]
	if t.bits == 0 {
		var green [256]byte
		same := true
		for i, p := range t.colors {
			green[i] = byte(p >> 8)
			same = same && int(green[i]) == i
		}
		if same {
			copy(dst, m.rows)
			return
		}
		for i, v := range m.rows[:len(dst)] {
			dst[i] = green[v]
		}
		return
	}
	packed := tiles(m.width, t.bits)
	for rows := m.rows; len(rows) > 0; rows, dst = rows[packed:], dst[m.width:] {
		row := dst[:m.width]
		for _, v := range rows[:packed] {
			row = row[copy(row, t.green[v][:1<<t.bits]):]
		}
	}
}

var indexBuffers sync.Pool

func newIndexBuffer(n int) []byte {
	if b, ok := indexBuffers.Get().(*[]byte); ok && cap(*b) >= n {
		return (*b)[:n]
	}
	return make([]byte, n)
}

// onlyGreen reports whether all pixels coded by the groups, some of which may be
// nil, are the literal plus green.
func onlyGreen(groups []*group) (literal uint32, ok bool) {
	first := true
	for _, g := range groups {
		if g == nil {
			continue
		}
		if !g.fixed || !first && g.literal != literal {
			return 0, false
		}
		first, literal = false, g.literal
	}
	return literal, true
}

// An indexCache is the color cache for pixels that differ in green only. As green
// tells the slot, a slot that a single one of the values in use belongs to keeps
// that value once it is set. So there is no need to update it when copying pixels,
// whose values have all been there before. Slots with more values are brought up to
// date when they are needed.
type indexCache struct {
	slots   [1 << maxCacheBits]uint16
	entries [256]uint32 // for each value the slot<<16, and what to store there
	copied  int         // copied pixels from here on may be missing, if not negative
}

const (
	cacheShared = 1 << 8    // the slot has more values
	cacheEmpty  = 1<<16 - 1 // includes cacheShared
)

func (c *indexCache) init(bits int, literal uint32, used *[256]bool) {
	c.copied = -1
	c.entries = [256]uint32{}
	if bits == 0 {
		return
	}
	slots := c.slots[:1<<bits]
	for i := range slots {
		slots[i] = cacheEmpty
	}
	for v, u := range used {
		if u {
			slot := cacheIndex(literal|uint32(v)<<8, bits)
			c.entries[v] = slot<<16 | uint32(v)
			if other := slots[slot]; other != cacheEmpty {
				c.entries[v] |= cacheShared
				c.entries[other] |= cacheShared
			}
			slots[slot] = uint16(v)
		}
	}
	for i := range slots {
		slots[i] = cacheEmpty
	}
}

// latest returns the content of a slot with several values. The pixels are those
// decoded so far.
func (c *indexCache) latest(pix []byte, slot uint32) uint16 {
	if c.copied < 0 {
		return c.slots[slot%uint32(len(c.slots))]
	}
	const near = 64
	if pending := pix[c.copied:]; len(pending) > 4*near {
		// The value is probably near, which takes less time to find out.
		for i := len(pix) - 1; i >= len(pix)-near; i-- {
			if e := c.entries[pix[i]]; e>>16 == slot {
				return uint16(e)
			}
		}
	}
	pending := pix[c.copied:]
	c.copied = -1
	var last uint64
	for first := true; len(pending) >= 8; pending = pending[8:] {
		// Storing the same values again, right after they were, changes nothing.
		w := binary.LittleEndian.Uint64(pending)
		if w == last && !first {
			continue
		}
		last, first = w, false
		for range 8 {
			e := c.entries[w&255]
			c.slots[e>>16%uint32(len(c.slots))] = uint16(e)
			w >>= 8
		}
	}
	for _, v := range pending {
		e := c.entries[v]
		c.slots[e>>16%uint32(len(c.slots))] = uint16(e)
	}
	return c.slots[slot%uint32(len(c.slots))]
}

// indexed is like pixels, but for the green bytes. It returns how many it decoded
// if the cache holds a pixel that is not one of those, as none was stored there. No
// encoder makes use of that.
func (d *decoder) indexed(pix []byte, width, regionBits, pBits int, regions []uint32, groups []*group, progress func([]byte, int)) (int, error) {
	c := &d.indices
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
		end := i + width - x
		if regions != nil {
			g = groups[regions[y>>regionBits*regionsPerRow+x>>regionBits]]
			end = i + min(regionSize-x&(regionSize-1), width-x)
		}
		packed := g.packed
		start := i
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

			p := packed[bits&packedMask]
			var sym uint32
			length := uint(p.length)
			switch p.kind {
			case packPixel:
				bits >>= length & 63
				n -= length
				v := uint8(p.value >> 8)
				pix[i] = v
				i++
				e := c.entries[v]
				c.slots[e>>16%uint32(len(c.slots))] = uint16(e)
				continue
			case packCache:
				sym = p.value + numLiterals + numLengthCodes
			case packLength:
				sym = p.value + numLiterals
			case packUnknown:
				packed[bits&packedMask] = g.pack(uint32(bits&packedMask), sub, pBits)
				continue
			default: // packLongGreen
				sym, length = nextLong(bits, sub, p.value)
				if sym < numLiterals {
					bits >>= length & 63
					n -= length
					pix[i] = uint8(sym)
					i++
					e := c.entries[uint8(sym)]
					c.slots[e>>16%uint32(len(c.slots))] = uint16(e)
					continue
				}
			}
			if sym >= numLiterals+numLengthCodes {
				slot := sym - numLiterals - numLengthCodes
				v := c.slots[slot%uint32(len(c.slots))]
				if v&cacheShared != 0 {
					if v = c.latest(pix[:i], slot); v == cacheEmpty {
						d.r.pos, d.r.bits, d.r.n = pos, bits, n
						return i, nil
					}
				}
				bits >>= length & 63
				n -= length
				pix[i] = uint8(v)
				i++
				continue
			}
			bits >>= length & 63
			n -= length
			sym -= numLiterals

			count := int(sym) + 1
			if sym >= 4 {
				extra := uint(sym-2) >> 1
				count = int(2+sym&1)<<extra + int(bits&(1<<extra-1)) + 1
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
			if dist > i || count > len(pix)-i || pos-int(n>>3) > dataLen {
				return 0, errFormat
			}
			if dist >= 16 && count <= 64 && i+count+16 <= len(pix) {
				// Whole vectors, which write beyond the end, where nothing is yet.
				src, dst := pix[i-dist:], pix[i:]
				for k := 0; k < count; k += 16 {
					*(*[16]byte)(dst[k:]) = *(*[16]byte)(src[k:])
				}
			} else {
				// What is done can serve as the source.
				s := pix[i-dist : i+count]
				for k := dist; k < len(s); k *= 2 {
					copy(s[k:], s[:k])
				}
			}
			if c.copied < 0 {
				c.copied = i
			}
			i += count
		}
		x += i - start
		if x >= width {
			y += x / width
			x %= width
			if pos-int(n>>3) > dataLen {
				return 0, errTruncated
			}
			if progress != nil {
				progress(pix, y)
			}
		}
	}
	d.r.pos, d.r.bits, d.r.n = pos, bits, n
	if d.r.overrun() {
		return 0, errTruncated
	}
	return len(pix), nil
}
