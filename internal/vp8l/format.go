// Package vp8l encodes and decodes VP8L bitstreams, the payload of lossless
// WebP. Pixels are non-premultiplied, packed as 0xAARRGGBB.
package vp8l

import "math/bits"

// MaxDimension is the largest width or height an image can have.
const MaxDimension = 1 << 14

const (
	signature  = 0x2f
	headerSize = 5
)

// Transform types.
const (
	transformPredictor = iota
	transformCrossColor
	transformSubtractGreen
	transformPalette
)

const (
	numLiterals      = 256
	numLengthCodes   = 24
	numDistanceCodes = 40
	maxCacheBits     = 11
	maxCodeLength    = 15
	maxMatch         = 4096
	black            = 0xff000000
)

// codeLengthOrder is the order in which code length code lengths are stored.
var codeLengthOrder = [19]uint8{17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}

const cacheMul = 0x1e35a7bd

func cacheIndex(pixel uint32, bits int) uint32 {
	return pixel * cacheMul >> (32 - uint(bits)&31)
}

// tiles returns the number of tiles of 1<<bits pixels that cover size pixels.
func tiles(size, bits int) int { return (size + 1<<bits - 1) >> bits }

// paletteBits returns the log2 of the pixels packed in one for a palette size.
func paletteBits(size int) int {
	switch {
	case size <= 2:
		return 3
	case size <= 4:
		return 2
	case size <= 16:
		return 1
	}
	return 0
}

// The first 120 distance codes stand for nearby pixels. The high nibble is the
// vertical distance, and the low one is eight minus the horizontal distance.
var nearby = [120]uint8{
	0x18, 0x07, 0x17, 0x19, 0x28, 0x06, 0x27, 0x29, 0x16, 0x1a,
	0x26, 0x2a, 0x38, 0x05, 0x37, 0x39, 0x15, 0x1b, 0x36, 0x3a,
	0x25, 0x2b, 0x48, 0x04, 0x47, 0x49, 0x14, 0x1c, 0x35, 0x3b,
	0x46, 0x4a, 0x24, 0x2c, 0x58, 0x45, 0x4b, 0x34, 0x3c, 0x03,
	0x57, 0x59, 0x13, 0x1d, 0x56, 0x5a, 0x23, 0x2d, 0x44, 0x4c,
	0x55, 0x5b, 0x33, 0x3d, 0x68, 0x02, 0x67, 0x69, 0x12, 0x1e,
	0x66, 0x6a, 0x22, 0x2e, 0x54, 0x5c, 0x43, 0x4d, 0x65, 0x6b,
	0x32, 0x3e, 0x78, 0x01, 0x77, 0x79, 0x53, 0x5d, 0x11, 0x1f,
	0x64, 0x6c, 0x42, 0x4e, 0x76, 0x7a, 0x21, 0x2f, 0x75, 0x7b,
	0x31, 0x3f, 0x63, 0x6d, 0x52, 0x5e, 0x00, 0x74, 0x7c, 0x41,
	0x4f, 0x10, 0x20, 0x62, 0x6e, 0x30, 0x73, 0x7d, 0x51, 0x5f,
	0x40, 0x72, 0x7e, 0x61, 0x6f, 0x50, 0x71, 0x7f, 0x60, 0x70,
}

// nearbyCodes inverts nearby.
var nearbyCodes = func() (t [128]uint8) {
	for i, v := range nearby {
		t[v] = uint8(i)
	}
	return
}()

// distanceFromCode maps a distance code, counted from one, to pixels.
func distanceFromCode(code, width int) int {
	if code > len(nearby) {
		return code - len(nearby)
	}
	v := int(nearby[code-1])
	return max(v>>4*width+8-v&15, 1)
}

func distanceToCode(dist, width int) int {
	if dist > 7*width+8 {
		return dist + len(nearby)
	}
	if dist < width {
		if dist <= 8 {
			return int(nearbyCodes[8-dist]) + 1
		}
		if dist > width-8 {
			return int(nearbyCodes[24+width-dist]) + 1
		}
		return dist + len(nearby)
	}
	if dist == width {
		return 1
	}
	y := dist / width
	x := dist - y*width
	if x <= 8 && y < 8 {
		return int(nearbyCodes[y<<4+8-x]) + 1
	}
	if x > width-8 && y < 7 {
		return int(nearbyCodes[(y+1)<<4+8+width-x]) + 1
	}
	return dist + len(nearby)
}

// prefixSym maps a length or small distance code (1..maxMatch, indexed by v-1)
// to its symbol. prefixPacked packs symbol | extraBits<<8 | extra<<16.
var (
	prefixSym    [maxMatch]uint8
	prefixPacked [maxMatch]uint32
)

func init() {
	for v := 1; v <= maxMatch; v++ {
		s, eb, extra := prefixCode(v)
		prefixSym[v-1] = uint8(s)
		prefixPacked[v-1] = uint32(s) | uint32(eb)<<8 | extra<<16
	}
}

func prefixSymbol(v int) int {
	if uint(v-1) < maxMatch {
		return int(prefixSym[v-1])
	}
	v--
	h := bits.Len32(uint32(v)) - 1
	return 2*h + v>>uint((h-1)&31)&1
}

// prefixCode splits a length or distance code into a symbol and extra bits.
func prefixCode(v int) (symbol, extraBits int, extra uint32) {
	v--
	if v < 4 {
		return v, 0, 0
	}
	h := bits.Len32(uint32(v)) - 1
	extraBits = h - 1
	return 2*h + v>>extraBits&1, extraBits, uint32(v) & (1<<extraBits - 1)
}

// Pixel arithmetic, on two pairs of channels at a time.

const oddBytes = 0x00ff00ff

func addPixels(a, b uint32) uint32 {
	return (a&^oddBytes+b&^oddBytes)&^oddBytes | (a&oddBytes+b&oddBytes)&oddBytes
}

func subPixels(a, b uint32) uint32 {
	return (a|oddBytes-b&^oddBytes)&^oddBytes | (a&oddBytes|^uint32(oddBytes)-b&oddBytes)&oddBytes
}

func average(a, b uint32) uint32 { return a&b + (a^b)&0xfefefefe>>1 }

func abs(v int32) int32 { return max(v, -v) }

// selectPixel returns the neighbor closer to left+top-topLeft.
func selectPixel(left, top, topLeft uint32) uint32 {
	d := int32(0)
	for s := uint(0); s < 32; s += 8 {
		tl := int32(topLeft >> s & 255)
		d += abs(int32(top>>s&255)-tl) - abs(int32(left>>s&255)-tl)
	}
	if d < 0 {
		return left
	}
	return top
}

func clamp255(v int32) uint32 { return uint32(min(max(v, 0), 255)) }

func clampedGradient(left, top, topLeft uint32) (p uint32) {
	for s := uint(0); s < 32; s += 8 {
		p |= clamp255(int32(left>>s&255)+int32(top>>s&255)-int32(topLeft>>s&255)) << s
	}
	return
}

func clampedHalf(left, top, topLeft uint32) (p uint32) {
	a := average(left, top)
	for s := uint(0); s < 32; s += 8 {
		c := int32(a >> s & 255)
		p |= clamp255(c+(c-int32(topLeft>>s&255))/2) << s
	}
	return
}

// colorDelta is the predicted part of a color given another channel.
func colorDelta(multiplier int8, c uint8) int32 {
	return int32(multiplier) * int32(int8(c)) >> 5
}
