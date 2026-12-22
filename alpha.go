package webp

import "github.com/akazwz/webp/internal/vp8l"

// Filters of the alpha plane, which predict a sample from its neighbors.
const (
	filterNone = iota
	filterHorizontal
	filterVertical
	filterGradient
	numFilters
)

// encodeAlpha returns the payload of an ALPH chunk.
func encodeAlpha(alpha []byte, width, height int, effort vp8l.Effort) []byte {
	best := append([]byte{0}, alpha...) // uncompressed
	pix := make([]uint32, len(alpha))
	compress := func(filter int, effort vp8l.Effort) []byte {
		src := alpha
		if filter != filterNone {
			src = filterAlpha(alpha, width, filter)
		}
		for i, a := range src {
			pix[i] = 0xff000000 | uint32(a)<<8
		}
		return vp8l.EncodeRaw(pix, width, height, effort)
	}

	filters := []int{filterNone}
	if countValues(alpha) > 16 { // fewer are packed by a palette
		if effort == vp8l.EffortBest {
			filters = []int{filterNone, filterHorizontal, filterVertical, filterGradient}
		} else if f := estimateFilter(alpha, width, height); f != filterNone {
			// The compression has predictors of its own, so filters help only
			// sometimes. A quick trial tells.
			if len(compress(f, vp8l.EffortFast)) < len(compress(filterNone, vp8l.EffortFast)) {
				filters[0] = f
			}
		}
	}
	for _, f := range filters {
		if data := compress(f, effort); len(data)+1 < len(best) {
			best = append([]byte{byte(1 | f<<2)}, data...)
		}
	}
	return best
}

func countValues(alpha []byte) int {
	var seen [256]bool
	n := 0
	for _, a := range alpha {
		if !seen[a] {
			seen[a] = true
			n++
		}
	}
	return n
}

// estimateFilter picks the filter whose residuals take the fewest values.
func estimateFilter(alpha []byte, width, height int) int {
	var seen [numFilters][256]bool
	for y := 2; y < height-1; y += 2 {
		row, top := alpha[y*width:][:width], alpha[(y-1)*width:][:width]
		mean := int(row[0])
		for x := 2; x < width-1; x += 2 {
			v := int(row[x])
			seen[filterNone][absInt(v-mean)>>4] = true
			seen[filterHorizontal][absInt(v-int(row[x-1]))>>4] = true
			seen[filterVertical][absInt(v-int(top[x]))>>4] = true
			seen[filterGradient][absInt(v-gradient(row[x-1], top[x], top[x-1]))>>4] = true
			mean = (3*mean + v + 2) >> 2
		}
	}
	best, least := filterNone, 1<<30
	for f := range seen {
		sum := 0
		for i, s := range seen[f] {
			if s {
				sum += i
			}
		}
		if sum < least {
			best, least = f, sum
		}
	}
	return best
}

func absInt(v int) int { return max(v, -v) }

func gradient(left, top, corner byte) int {
	return min(max(int(left)+int(top)-int(corner), 0), 255)
}

func filterAlpha(alpha []byte, width, filter int) []byte {
	out := make([]byte, len(alpha))
	for i, a := range alpha {
		out[i] = a - predictAlpha(alpha, i, width, filter)
	}
	return out
}

func unfilterAlpha(alpha []byte, width, filter int) {
	if filter == filterNone {
		return
	}
	for i := range alpha {
		alpha[i] += predictAlpha(alpha, i, width, filter)
	}
}

// predictAlpha predicts sample i from the ones before it. The first row and
// column know only one neighbor.
func predictAlpha(alpha []byte, i, width, filter int) byte {
	x := i % width
	switch {
	case i == 0:
		return 0
	case i < width:
		return alpha[i-1]
	case x == 0:
		return alpha[i-width]
	case filter == filterHorizontal:
		return alpha[i-1]
	case filter == filterVertical:
		return alpha[i-width]
	}
	return byte(gradient(alpha[i-1], alpha[i-width], alpha[i-width-1]))
}

// decodeAlpha decodes the payload of an ALPH chunk.
func decodeAlpha(data []byte, width, height int) ([]byte, error) {
	if len(data) == 0 {
		return nil, FormatError("empty alpha chunk")
	}
	header := data[0]
	data = data[1:]
	// Like libwebp, reject unknown preprocessing and the reserved bits.
	if header>>4 > 1 {
		return nil, FormatError("unknown alpha format")
	}
	alpha := make([]byte, width*height)
	switch header & 3 {
	case 0:
		if len(data) < len(alpha) {
			return nil, FormatError("alpha data too short")
		}
		copy(alpha, data)
	case 1:
		pix, err := vp8l.DecodeRaw(data, width, height)
		if err != nil {
			return nil, FormatError(err.Error())
		}
		for i, p := range pix {
			alpha[i] = byte(p >> 8)
		}
	default:
		return nil, FormatError("unknown alpha compression")
	}
	unfilterAlpha(alpha, width, int(header>>2&3))
	return alpha, nil
}
