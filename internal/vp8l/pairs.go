package vp8l

import "github.com/akazwz/webp/internal/dsp"

// Arithmetic on two pixels at a time, for processors without SIMD.

const highBits2 = 0x8080808080808080

func loadPair(s []uint32, i int) uint64 {
	s = s[i : i+2]
	return uint64(s[0]) | uint64(s[1])<<32
}

func storePair(s []uint32, i int, v uint64) {
	s = s[i : i+2]
	s[0], s[1] = uint32(v), uint32(v>>32)
}

func subPairs(a, b uint64) uint64 {
	return (a | highBits2) - b&^highBits2 ^ (a^^b)&highBits2
}

func averagePairs(a, b uint64) uint64 { return a&b + (a^b)&^(highBits2>>7)>>1 }

func clampedGradientPair(left, top, topLeft uint64) uint64 {
	even := dsp.ClampLanes(dsp.Bias + left&dsp.LowBytes + top&dsp.LowBytes - topLeft&dsp.LowBytes)
	odd := dsp.ClampLanes(dsp.Bias + left>>8&dsp.LowBytes + top>>8&dsp.LowBytes - topLeft>>8&dsp.LowBytes)
	return even | odd<<8
}

func clampedHalfPair(left, top, topLeft uint64) uint64 {
	a := averagePairs(left, top)
	return clampedHalfLanes(a&dsp.LowBytes, topLeft&dsp.LowBytes) | clampedHalfLanes(a>>8&dsp.LowBytes, topLeft>>8&dsp.LowBytes)<<8
}

// clampedHalfLanes returns a+(a-b)/2, limited to a byte. The division rounds
// toward zero.
func clampedHalfLanes(a, b uint64) uint64 {
	// 3*a-b, plus 1 if a < b, is twice the value, rounded down.
	less := (dsp.Bias + b - a - dsp.Every16) >> 15 & dsp.Every16
	// 0x200 keeps that positive. Halved, it is taken away again below.
	d := 0x200*dsp.Every16 + 3*a - b + less
	return dsp.ClampLanes(dsp.Bias - 0x100*dsp.Every16 + d>>1&(0x7fff*dsp.Every16))
}

func selectPair(left, top, topLeft uint64) uint64 {
	// The sums for the channels of a pixel, in 32 bits each.
	dt, dl := dsp.AbsDiffBytes(top, topLeft), dsp.AbsDiffBytes(left, topLeft)
	d := dt&dsp.LowBytes + dt>>8&dsp.LowBytes + 0x1000*dsp.Every16 - dl&dsp.LowBytes - dl>>8&dsp.LowBytes
	d = d&0x0000ffff0000ffff + d>>16&0x0000ffff0000ffff
	// Now 0x2000 stands for 0.
	useTop := (d + 0x6000*0x100000001) >> 15 & 0x100000001
	mask := useTop<<32 - useTop
	return top&mask | left&^mask
}

// spread puts the channels of a pixel into lanes of 16 bits, and gather undoes that.
func spread(p uint32) uint64 { return (uint64(p) | uint64(p)<<24) & dsp.LowBytes }

func gather(x uint64) uint32 { return uint32(x | x>>24) }

// pairEnergy returns the sum of min(b, 256-b) for all bytes, in four lanes.
func pairEnergy(r uint64) uint64 {
	negative := r & highBits2
	mask := negative - negative>>7 | negative
	a := r ^ mask + negative>>7
	return a&dsp.LowBytes + a>>8&dsp.LowBytes
}

// predictPair returns what a predictor mode predicts for two pixels, or for one.
func predictPair(left, top, topLeft, topRight uint64, mode int) uint64 {
	switch mode {
	case 1:
		return left
	case 2:
		return top
	case 3:
		return topRight
	case 4:
		return topLeft
	case 5:
		return averagePairs(averagePairs(left, topRight), top)
	case 6:
		return averagePairs(left, topLeft)
	case 7:
		return averagePairs(left, top)
	case 8:
		return averagePairs(topLeft, top)
	case 9:
		return averagePairs(top, topRight)
	case 10:
		return averagePairs(averagePairs(left, topLeft), averagePairs(top, topRight))
	case 11:
		return selectPair(left, top, topLeft)
	case 12:
		return clampedGradientPair(left, top, topLeft)
	case 13:
		return clampedHalfPair(left, top, topLeft)
	}
	return black<<32 | black
}
