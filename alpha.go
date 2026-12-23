package webp

import (
	"github.com/akazwz/webp/internal/par"
	"github.com/akazwz/webp/internal/vp8l"
)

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
	filtered := func(filter int) []uint32 {
		src := alpha
		if filter != filterNone {
			src = filterAlpha(alpha, width, filter)
		}
		pix := make([]uint32, len(src))
		for i, a := range src {
			pix[i] = 0xff000000 | uint32(a)<<8
		}
		return pix
	}

	filters := []int{filterNone}
	if countValues(alpha) > 16 { // fewer are packed by a palette
		if effort == vp8l.EffortBest {
			filters = []int{filterNone, filterHorizontal, filterVertical, filterGradient}
		} else if f := estimateFilter(alpha, width, height); f != filterNone {
			// The compression has predictors of its own, so filters help only
			// sometimes. A quick trial tells.
			trials := [2]int{filterNone, f}
			var sizes [2]int
			par.Do(par.Workers(2), 2, func(i int) {
				sizes[i] = vp8l.EstimateRaw(filtered(trials[i]), width, height)
			})
			if sizes[1] < sizes[0] {
				filters[0] = f
			}
		}
	}
	results := make([][]byte, len(filters))
	par.Do(par.Workers(len(filters)), len(filters), func(i int) {
		results[i] = vp8l.EncodeRaw(filtered(filters[i]), width, height, effort)
	})
	best := append([]byte{0}, alpha...) // uncompressed
	for i, data := range results {
		if len(data)+1 < len(best) {
			best = append([]byte{byte(1 | filters[i]<<2)}, data...)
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

// filterAlpha returns the differences between samples and their predictions.
func filterAlpha(alpha []byte, width, filter int) []byte {
	out := make([]byte, len(alpha))
	out[0] = alpha[0]
	for x := 1; x < width; x++ {
		out[x] = alpha[x] - alpha[x-1]
	}
	for y := width; y < len(alpha); y += width {
		dst, row, top := out[y:][:width], alpha[y:][:width], alpha[y-width:][:width]
		dst[0] = row[0] - top[0]
		switch filter {
		case filterHorizontal:
			for x := 1; x < len(row); x++ {
				dst[x] = row[x] - row[x-1]
			}
		case filterVertical:
			for x := 1; x < len(row); x++ {
				dst[x] = row[x] - top[x]
			}
		case filterGradient:
			for x := 1; x < len(row); x++ {
				dst[x] = row[x] - byte(gradient(row[x-1], top[x], top[x-1]))
			}
		}
	}
	return out
}

// unfilterAlpha undoes filterAlpha in place. The first row and column know only
// one neighbor.
func unfilterAlpha(alpha []byte, width, filter int) {
	if filter == filterNone {
		return
	}
	for x := 1; x < width; x++ {
		alpha[x] += alpha[x-1]
	}
	for y := width; y < len(alpha); y += width {
		row, top := alpha[y:][:width], alpha[y-width:][:width]
		left := row[0] + top[0]
		row[0] = left
		switch filter {
		case filterHorizontal:
			for x := 1; x < len(row); x++ {
				left += row[x]
				row[x] = left
			}
		case filterVertical:
			for x := 1; x < len(row); x++ {
				row[x] += top[x]
			}
		case filterGradient:
			for x := 1; x < len(row); x++ {
				left = row[x] + byte(gradient(left, top[x], top[x-1]))
				row[x] = left
			}
		}
	}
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
		rest := alpha
		err := vp8l.DecodeRaw(data, width, height, func(rows []uint32) {
			dst := rest[:len(rows)]
			for i, p := range rows {
				dst[i] = byte(p >> 8)
			}
			rest = rest[len(rows):]
		})
		if err != nil {
			return nil, FormatError(err.Error())
		}
	default:
		return nil, FormatError("unknown alpha compression")
	}
	unfilterAlpha(alpha, width, int(header>>2&3))
	return alpha, nil
}
