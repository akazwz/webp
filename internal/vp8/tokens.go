package vp8

import "math/bits"

// Coefficient types, in the order of the probability tables.
const (
	typeI16AC  = 0
	typeI16DC  = 1
	typeChroma = 2
	typeI4     = 3
)

// A token is one boolean symbol of the coefficient partition: its probability
// slot times two, plus the bit. Slots below numAdaptive index the coefficient
// probabilities; slot numAdaptive+p has the fixed probability p. Counting,
// costing and writing tokens therefore need no case distinction.
const (
	probsPerContext = 11
	probsPerBand    = 3 * probsPerContext
	probsPerType    = 8 * probsPerBand
	numAdaptive     = 4 * probsPerType
	numTokenIDs     = 2048 // a power of two, to avoid bounds checks
)

// maxTokensPerBlock bounds the tokens of a block: at most 23 per coefficient,
// for a level in the largest category.
const maxTokensPerBlock = 1 + 16*23

// bands maps a coefficient position to its probability band. The extra entry
// simplifies looking up the band after the last coefficient.
var bands = [17]uint8{0, 1, 2, 3, 6, 4, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7, 0}

// Fixed probabilities of the extra bits of large levels.
var (
	extraBits3 = []uint8{173, 148, 140}
	extraBits4 = []uint8{176, 155, 140, 135}
	extraBits5 = []uint8{180, 157, 141, 134, 130}
	extraBits6 = []uint8{254, 254, 243, 230, 196, 177, 153, 140, 133, 130, 129}
)

type coeffProbs [4][8][3][probsPerContext]uint8

// tokenCounts counts the zeros and ones of each slot.
type tokenCounts [2 * numTokenIDs]uint32

func (c *tokenCounts) add(o *tokenCounts) {
	for i := range 2 * numAdaptive {
		c[i] += o[i]
	}
}

type tokenBuffer struct {
	tokens []uint16
	counts tokenCounts
}

func (b *tokenBuffer) reset() {
	b.tokens = b.tokens[:0]
	b.counts = tokenCounts{}
}

func (b *tokenBuffer) reserve(n int) {
	if cap(b.tokens)-len(b.tokens) < n {
		b.grow(n)
	}
}

//go:noinline
func (b *tokenBuffer) grow(n int) {
	grown := make([]uint16, len(b.tokens), max(2*cap(b.tokens), len(b.tokens)+n, 1024))
	copy(grown, b.tokens)
	b.tokens = grown
}

func token(slot int, bit bool) uint16 {
	t := uint16(slot) << 1
	if bit {
		t |= 1
	}
	return t
}

// addBlockNonEmpty appends the tokens of a non-empty block whose non-zero
// positions (at or above first) are given by rem != 0. The caller must have
// reserved maxTokensPerBlock.
func (b *tokenBuffer) addBlockNonEmpty(typ, first, ctx int, levels *[16]int16, rem uint16) {
	base := typ * probsPerType
	slot := base + int(bands[first])*probsPerBand + ctx*probsPerContext
	counts := &b.counts
	n := len(b.tokens)
	out := b.tokens[n : n+maxTokensPerBlock]
	t0 := uint16(slot)<<1 | 1
	out[0] = t0
	counts[t0&(2*numTokenIDs-1)]++
	k := 1
	pos := first
	for {
		nz := bits.TrailingZeros16(rem)
		for pos < nz {
			t := uint16(slot+1) << 1
			out[k] = t
			counts[t&(2*numTokenIDs-1)]++
			k++
			pos++
			slot = base + int(bands[pos&15])*probsPerBand
		}
		c := int(levels[nz&15])
		pos = nz + 1
		next := base + int(bands[pos])*probsPerBand
		v := c
		if v < 0 {
			v = -v
		}
		t := uint16(slot+1)<<1 | 1
		out[k] = t
		counts[t&(2*numTokenIDs-1)]++
		k++
		if v == 1 {
			t = uint16(slot+2) << 1
			out[k] = t
			counts[t&(2*numTokenIDs-1)]++
			k++
			next += probsPerContext
		} else {
			t = uint16(slot+2)<<1 | 1
			out[k] = t
			counts[t&(2*numTokenIDs-1)]++
			k++
			if v <= 4 {
				t3 := uint16(slot+3) << 1
				out[k] = t3
				counts[t3&(2*numTokenIDs-1)]++
				if v == 2 {
					t4 := uint16(slot+4) << 1
					out[k+1] = t4
					counts[t4&(2*numTokenIDs-1)]++
					k += 2
				} else {
					t4 := uint16(slot+4)<<1 | 1
					t5 := uint16(slot+5) << 1
					if v == 4 {
						t5 |= 1
					}
					out[k+1], out[k+2] = t4, t5
					counts[t4&(2*numTokenIDs-1)]++
					counts[t5&(2*numTokenIDs-1)]++
					k += 3
				}
			} else {
				m := addLarge(out[k:], slot, v)
				for _, lt := range out[k : k+m] {
					if lt < 2*numAdaptive {
						counts[lt]++
					}
				}
				k += m
			}
			next += 2 * probsPerContext
		}
		slot = next
		ts := uint16(numAdaptive+128) << 1
		if c < 0 {
			ts |= 1
		}
		out[k] = ts
		k++
		rem &= rem - 1
		if pos < 16 {
			te := uint16(slot) << 1
			if rem != 0 {
				te |= 1
			}
			out[k] = te
			counts[te&(2*numTokenIDs-1)]++
			k++
		}
		if rem == 0 {
			break
		}
	}
	b.tokens = b.tokens[:n+k]
}

// addLarge codes a level of at least two.
func addLarge(out []uint16, slot, v int) int {
	if v <= 4 {
		out[0] = uint16(slot+3) << 1
		if v == 2 {
			out[1] = uint16(slot+4) << 1
			return 2
		}
		out[1] = uint16(slot+4)<<1 | 1
		t := uint16(slot+5) << 1
		if v == 4 {
			t |= 1
		}
		out[2] = t
		return 3
	}
	out[0] = uint16(slot+3)<<1 | 1
	if v <= 10 {
		out[1] = uint16(slot+6) << 1
		if v <= 6 {
			out[2] = uint16(slot+7) << 1
			t := uint16(numAdaptive+159) << 1
			if v == 6 {
				t |= 1
			}
			out[3] = t
			return 4
		}
		out[2] = uint16(slot+7)<<1 | 1
		t3 := uint16(numAdaptive+165) << 1
		if v >= 9 {
			t3 |= 1
		}
		t4 := uint16(numAdaptive+145) << 1
		if v&1 == 0 {
			t4 |= 1
		}
		out[3], out[4] = t3, t4
		return 5
	}
	out[1] = uint16(slot+6)<<1 | 1
	var extra []uint8
	switch {
	case v < 3+8<<1:
		out[2] = uint16(slot+8) << 1
		out[3] = uint16(slot+9) << 1
		v, extra = v-(3+8), extraBits3
	case v < 3+8<<2:
		out[2] = uint16(slot+8) << 1
		out[3] = uint16(slot+9)<<1 | 1
		v, extra = v-(3+8<<1), extraBits4
	case v < 3+8<<3:
		out[2] = uint16(slot+8)<<1 | 1
		out[3] = uint16(slot+10) << 1
		v, extra = v-(3+8<<2), extraBits5
	default:
		out[2] = uint16(slot+8)<<1 | 1
		out[3] = uint16(slot+10)<<1 | 1
		v, extra = v-(3+8<<3), extraBits6
	}
	k := 4
	nExtra := len(extra) - 1
	for i, p := range extra {
		out[k] = uint16(numAdaptive+int(p))<<1 | uint16(v>>uint(nExtra-i)&1)
		k++
	}
	return k
}

// fillSlotProbs fills t with the probability of every token slot and returns t.
func fillSlotProbs(t *[numTokenIDs]uint8, p *coeffProbs) *[numTokenIDs]uint8 {
	i := 0
	for typ := range p {
		for b := range p[typ] {
			for c := range p[typ][b] {
				i += copy(t[i:], p[typ][b][c][:])
			}
		}
	}
	for p := range 256 {
		t[numAdaptive+p] = uint8(p)
	}
	return t
}

// optimizeProbs picks for each adaptive slot between the default probability
// and the measured one, counting the cost of transmitting the latter.
func (b *tokenCounts) optimizeProbs(p *coeffProbs) {
	i := 0
	for typ := range p {
		for band := range p[typ] {
			for c := range p[typ][band] {
				for k := range p[typ][band][c] {
					zeros, ones := int(b[2*i]), int(b[2*i+1])
					i++
					old := defaultCoeffProbs[typ][band][c][k]
					if zeros|ones == 0 {
						p[typ][band][c][k] = old
						continue
					}
					update := coeffUpdateProbs[typ][band][c][k]
					fresh := uint8(255)
					if ones > 0 {
						fresh = uint8(255 - ones*255/(zeros+ones))
					}
					oldCost := zeros*bitCost(false, old) + ones*bitCost(true, old) + bitCost(false, update)
					freshCost := zeros*bitCost(false, fresh) + ones*bitCost(true, fresh) + bitCost(true, update) + 8*256
					if freshCost < oldCost {
						old = fresh
					}
					p[typ][band][c][k] = old
				}
			}
		}
	}
}
