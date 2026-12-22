package vp8

import "math/bits"

// Costs are in units of 1/256 bit.

func bitCost(bit bool, prob uint8) int {
	if bit {
		return int(bitCosts[255-prob])
	}
	return int(bitCosts[prob])
}

// Levels from maxVariableLevel on share the same adaptive symbols.
const maxVariableLevel = 67

// A levelCosts table gives the cost of each level, including, for a
// context other than zero, the "not the end of the block" flag before it.
type levelCosts [maxVariableLevel + 1]uint16

type costTables [4][8][3]levelCosts

func (t *costTables) update(p *coeffProbs) {
	var tokens [maxTokensPerBlock]uint16
	for typ := range p {
		for band := range p[typ] {
			for ctx := range p[typ][band] {
				probs, table := &p[typ][band][ctx], &t[typ][band][ctx]
				base := 0
				if ctx > 0 {
					base = bitCost(true, probs[0])
				}
				table[0] = uint16(base + bitCost(false, probs[1]))
				base += bitCost(true, probs[1])
				table[1] = uint16(base + bitCost(false, probs[2]))
				base += bitCost(true, probs[2])
				for v := 2; v <= maxVariableLevel; v++ {
					cost := base
					for _, t := range tokens[:addLarge(tokens[:], 0, v)] {
						if slot := t >> 1; slot < probsPerContext {
							cost += bitCost(t&1 != 0, probs[slot])
						}
					}
					table[v] = uint16(cost)
				}
				for v := range table {
					table[v] += levelFixedCosts[v]
				}
			}
		}
	}
}

func (t *levelCosts) cost(level int) int {
	if level < maxVariableLevel {
		return int(t[level])
	}
	return int(t[maxVariableLevel]) + int(levelFixedCosts[level&2047]) - int(levelFixedCosts[maxVariableLevel])
}

// blockCost returns the cost of coding the levels from position first on, given
// the mask of the ones that are not zero. It may stop at a partial sum once that
// exceeds limit.
func (e *encoder) blockCost(typ, first, ctx int, levels *block, nonZero uint16, limit int) int {
	last := bits.Len16(nonZero) - 1
	p0 := e.probs[typ][bands[first&15]&7][ctx][0]
	if last < first {
		return bitCost(false, p0)
	}
	costs := &e.costs[typ]
	cost := 0
	if ctx == 0 {
		cost = bitCost(true, p0)
	}
	table := &costs[bands[first&15]&7][ctx]
	for n := first; n < last; n++ {
		v := int(levels[n&15])
		v = max(v, -v)
		cost += table.cost(v)
		if cost > limit {
			return cost
		}
		table = &costs[bands[(n+1)&15]&7][min(v, 2)]
	}
	v := int(levels[last&15])
	v = max(v, -v)
	cost += table.cost(v)
	if last < 15 {
		cost += bitCost(false, e.probs[typ][bands[(last+1)&15]&7][min(v, 2)][0])
	}
	return cost
}

const noLimit = 1 << 30

// Costs of the 16x16 luma and chroma prediction modes.
var (
	modeCosts16 = [4]int{663, 919, 872, 919}
	modeCostsUV = [4]int{302, 984, 439, 642}
)
