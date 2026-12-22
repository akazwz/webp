package vp8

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
	for i, n := range o {
		c[i] += n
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
		grown := make([]uint16, len(b.tokens), 2*cap(b.tokens)+n)
		copy(grown, b.tokens)
		b.tokens = grown
	}
}

func token(slot int, bit bool) uint16 {
	t := uint16(slot) << 1
	if bit {
		t |= 1
	}
	return t
}

// addBlock appends the tokens of a block whose last non-zero level is at
// position last, or -1. The caller must have reserved maxTokensPerBlock.
func (b *tokenBuffer) addBlock(typ, first, ctx int, levels *[16]int16, last int) {
	n := len(b.tokens)
	out := b.tokens[n : n+maxTokensPerBlock]
	k := 0
	add := func(slot int, bit bool) {
		out[k] = token(slot, bit)
		k++
	}
	base := typ * probsPerType
	slot := base + int(bands[first])*probsPerBand + ctx*probsPerContext
	add(slot, last >= first)
	for i := first; i <= last; {
		c := int(levels[i&15])
		i++
		next := base + int(bands[i])*probsPerBand
		if c == 0 {
			add(slot+1, false)
			slot = next
			continue
		}
		v := max(c, -c)
		add(slot+1, true)
		if v == 1 {
			add(slot+2, false)
			next += probsPerContext
		} else {
			add(slot+2, true)
			k += addLarge(out[k:], slot, v)
			next += 2 * probsPerContext
		}
		slot = next
		add(numAdaptive+128, c < 0)
		if i < 16 {
			add(slot, i <= last)
		}
	}
	for _, t := range out[:k] {
		b.counts[t&(2*numTokenIDs-1)]++
	}
	b.tokens = b.tokens[:n+k]
}

// addLarge codes a level of at least two.
func addLarge(out []uint16, slot, v int) int {
	k := 0
	add := func(slot int, bit bool) {
		out[k] = token(slot, bit)
		k++
	}
	add(slot+3, v > 4)
	if v <= 4 {
		add(slot+4, v != 2)
		if v != 2 {
			add(slot+5, v == 4)
		}
		return k
	}
	add(slot+6, v > 10)
	if v <= 10 {
		add(slot+7, v > 6)
		if v <= 6 {
			add(numAdaptive+159, v == 6)
		} else {
			add(numAdaptive+165, v >= 9)
			add(numAdaptive+145, v&1 == 0)
		}
		return k
	}
	var extra []uint8
	switch {
	case v < 3+8<<1:
		add(slot+8, false)
		add(slot+9, false)
		v, extra = v-(3+8), extraBits3
	case v < 3+8<<2:
		add(slot+8, false)
		add(slot+9, true)
		v, extra = v-(3+8<<1), extraBits4
	case v < 3+8<<3:
		add(slot+8, true)
		add(slot+10, false)
		v, extra = v-(3+8<<2), extraBits5
	default:
		add(slot+8, true)
		add(slot+10, true)
		v, extra = v-(3+8<<3), extraBits6
	}
	for i, p := range extra {
		add(numAdaptive+int(p), v>>(len(extra)-1-i)&1 != 0)
	}
	return k
}

// slotProbs returns the probability of every token slot.
func slotProbs(p *coeffProbs) *[numTokenIDs]uint8 {
	t := new([numTokenIDs]uint8)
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
