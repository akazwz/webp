package vp8

import "math/bits"

// Costs are in units of 1/256 bit.

func bitCost(bit bool, prob uint8) int {
	if bit {
		return int(bitCosts[255-prob])
	}
	return int(bitCosts[prob])
}

// Levels up to maxDirectLevel are stored directly in levelCosts.level; larger
// levels share four adaptive category bases plus levelFixedCosts.
const maxDirectLevel = 10

// A levelCosts table gives the cost of each level, including, for a
// context other than zero, the "not the end of the block" flag before it,
// as well as the end-of-block costs for the same context.
type levelCosts struct {
	eob    uint16
	notEob uint16
	level  [maxDirectLevel + 1]uint16
	cat    [4]uint16 // base costs for 11..18, 19..34, 35..66, 67..2047
}

type costTables [4][8][3]levelCosts

var defaultCostTables = func() (t costTables) {
	p := coeffProbs(defaultCoeffProbs)
	t.update(&p, nil)
	return
}()

func (t *costTables) update(p, prev *coeffProbs) {
	for typ := range p {
		for band := range p[typ] {
			for ctx := range p[typ][band] {
				probs := &p[typ][band][ctx]
				if prev != nil && *probs == prev[typ][band][ctx] {
					continue
				}
				table := &t[typ][band][ctx]
				eob := bitCost(false, probs[0])
				notEob := bitCost(true, probs[0])
				table.eob = uint16(eob)
				table.notEob = uint16(notEob)
				base := 0
				if ctx > 0 {
					base = notEob
				}
				table.level[0] = uint16(base + bitCost(false, probs[1]))
				b1 := base + bitCost(true, probs[1])
				table.level[1] = uint16(b1 + bitCost(false, probs[2]) + int(levelFixedCosts[1]))
				b2 := b1 + bitCost(true, probs[2])

				le4 := b2 + bitCost(false, probs[3])
				table.level[2] = uint16(le4 + bitCost(false, probs[4]) + int(levelFixedCosts[2]))
				v34 := le4 + bitCost(true, probs[4])
				table.level[3] = uint16(v34 + bitCost(false, probs[5]) + int(levelFixedCosts[3]))
				table.level[4] = uint16(v34 + bitCost(true, probs[5]) + int(levelFixedCosts[4]))

				gt4 := b2 + bitCost(true, probs[3])
				le10 := gt4 + bitCost(false, probs[6])
				c56 := le10 + bitCost(false, probs[7])
				table.level[5] = uint16(c56 + int(levelFixedCosts[5]))
				table.level[6] = uint16(c56 + int(levelFixedCosts[6]))
				c7 := le10 + bitCost(true, probs[7])
				table.level[7] = uint16(c7 + int(levelFixedCosts[7]))
				table.level[8] = uint16(c7 + int(levelFixedCosts[8]))
				table.level[9] = uint16(c7 + int(levelFixedCosts[9]))
				table.level[10] = uint16(c7 + int(levelFixedCosts[10]))

				gt10 := gt4 + bitCost(true, probs[6])
				lt35 := gt10 + bitCost(false, probs[8])
				table.cat[0] = uint16(lt35 + bitCost(false, probs[9]))
				table.cat[1] = uint16(lt35 + bitCost(true, probs[9]))
				ge35 := gt10 + bitCost(true, probs[8])
				table.cat[2] = uint16(ge35 + bitCost(false, probs[10]))
				table.cat[3] = uint16(ge35 + bitCost(true, probs[10]))
			}
		}
	}
}

func (t *levelCosts) largeCost(level int) int {
	var base uint16
	switch {
	case level <= 18:
		base = t.cat[0]
	case level <= 34:
		base = t.cat[1]
	case level <= 66:
		base = t.cat[2]
	default:
		base = t.cat[3]
	}
	return int(base) + int(levelFixedCosts[level&2047])
}

func (t *levelCosts) cost(level int) int {
	if level <= maxDirectLevel {
		return int(t.level[level])
	}
	return t.largeCost(level)
}

// blockCost returns the cost of coding the levels from position first on, given
// the mask of the ones that are not zero. It may stop at a partial sum once that
// exceeds limit.
func (e *mbEncoder) blockCost(typ, first, ctx int, levels *block, nonZero uint16, limit int) int {
	costs := &e.byPos[typ]
	rem := nonZero &^ uint16((1<<uint(first))-1)
	if rem == 0 {
		return int(costs[first&15][ctx].eob)
	}
	cost := 0
	if ctx == 0 {
		cost = int(costs[first&15][0].notEob)
	}
	zp := &e.zeroPrefix[typ]
	pos := first
	for {
		n := bits.TrailingZeros16(rem)
		if n > pos {
			cost += int(costs[pos&15][ctx].level[0]) + int(zp[n]-zp[pos+1])
			ctx = 0
		}
		v := int(levels[n&15])
		sign := v >> 31
		v = (v ^ sign) - sign
		table := &costs[n&15][ctx]
		if v <= maxDirectLevel {
			cost += int(table.level[v])
		} else {
			cost += table.largeCost(v)
		}
		ctx = min(v, 2)
		rem &= rem - 1
		pos = n + 1
		if rem == 0 {
			if pos < 16 {
				cost += int(costs[pos][ctx].eob)
			}
			return cost
		}
		if cost > limit {
			return cost
		}
	}
}

// blockCostFull is blockCost without an early-exit limit.
func (e *mbEncoder) blockCostFull(typ, first, ctx int, levels *block, nonZero uint16) int {
	costs := &e.byPos[typ]
	rem := nonZero &^ uint16((1<<uint(first))-1)
	if rem == 0 {
		return int(costs[first&15][ctx].eob)
	}
	cost := 0
	if ctx == 0 {
		cost = int(costs[first&15][0].notEob)
	}
	zp := &e.zeroPrefix[typ]
	pos := first
	for {
		n := bits.TrailingZeros16(rem)
		if n > pos {
			cost += int(costs[pos&15][ctx].level[0]) + int(zp[n]-zp[pos+1])
			ctx = 0
		}
		v := int(levels[n&15])
		sign := v >> 31
		v = (v ^ sign) - sign
		table := &costs[n&15][ctx]
		if v <= maxDirectLevel {
			cost += int(table.level[v])
		} else {
			cost += table.largeCost(v)
		}
		ctx = min(v, 2)
		rem &= rem - 1
		pos = n + 1
		if rem == 0 {
			if pos < 16 {
				cost += int(costs[pos][ctx].eob)
			}
			return cost
		}
	}
}

const noLimit = 1 << 30

// Costs of the 16x16 luma and chroma prediction modes.
var (
	modeCosts16 = [4]int{663, 919, 872, 919}
	modeCostsUV = [4]int{302, 984, 439, 642}
)
