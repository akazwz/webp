package vp8

import "github.com/akazwz/webp/internal/dsp"

// analyze measures how well each macroblock compresses and groups them into
// segments, so that bits go where artifacts would be visible.
func (e *encoder) analyze() {
	var histogram [256]int
	sumUV := 0
	pic := e.pic
	stY, stC := pic.Stride(), pic.Stride()/2
	for e.y = 0; e.y < e.mbH; e.y++ {
		e.startRow()
		for e.x = 0; e.x < e.mbW; e.x++ {
			// Predict from the source, for lack of a reconstruction.
			e.load()
			if e.y > 0 {
				copy(e.topY[16*e.x:][:16], pic.Y[(16*e.y-1)*stY+16*e.x:])
				copy(e.topU[8*e.x:][:8], pic.U[(8*e.y-1)*stC+8*e.x:])
				copy(e.topV[8*e.x:][:8], pic.V[(8*e.y-1)*stC+8*e.x:])
			}
			e.predictLuma()
			e.predictChroma()

			luma, chroma := 0, 0
			for mode := modeDC; mode <= modeTM; mode++ {
				var h coeffHistogram
				for y := 0; y < 16; y += 4 {
					h.add(e.src[y*stride:], e.pred[pred16[mode]+y*stride:])
				}
				luma = max(luma, h.alpha())
				h = coeffHistogram{}
				for y := 0; y < 8; y += 4 {
					h.add(e.src[y*stride+offU:], e.pred[predC[mode]+y*stride:])
				}
				chroma = max(chroma, h.alpha())
			}
			alpha := clamp(255-(3*luma+chroma+2)>>2, 0, 255)
			e.mb.alpha = uint8(alpha)
			histogram[alpha]++
			sumUV += chroma

			for y := 0; y < 16; y++ {
				e.leftY[1+y] = e.src[y*stride+15]
			}
			for y := 0; y < 8; y++ {
				e.leftU[1+y] = e.src[y*stride+offU+7]
				e.leftV[1+y] = e.src[y*stride+offV+7]
			}
			e.leftY[0], e.leftU[0], e.leftV[0] = 127, 127, 127
			if e.y > 0 {
				e.leftY[0], e.leftU[0], e.leftV[0] = e.topY[16*e.x+15], e.topU[8*e.x+7], e.topV[8*e.x+7]
			}
		}
	}
	e.alphaUV = sumUV / len(e.mbs)
	e.assignSegments(&histogram)
}

type coeffHistogram [32]int

func (h *coeffHistogram) add(src, pred []byte) {
	var c [4]block
	dsp.ForwardDCT4(src, pred, &c)
	dsp.Bins4(&c)
	// Separate counters avoid waiting for the previous increment, as most
	// coefficients fall into the first bin.
	var n [4][32]uint8
	for i := range c {
		for k := 0; k < 16; k += 4 {
			v := (*[4]int16)(c[i][k:])
			n[0][v[0]&31]++
			n[1][v[1]&31]++
			n[2][v[2]&31]++
			n[3][v[3]&31]++
		}
	}
	for i := range h {
		h[i] += int(n[0][i]) + int(n[1][i]) + int(n[2][i]) + int(n[3][i])
	}
}

// alpha is high if coefficients spread far relative to their main peak.
func (h *coeffHistogram) alpha() int {
	peak, last := 0, 1
	for i, n := range h {
		if n > 0 {
			peak = max(peak, n)
			last = i
		}
	}
	if peak <= 1 {
		return 0
	}
	return 2 * 255 * last / peak
}

// assignSegments clusters the alpha values with k-means.
func (e *encoder) assignSegments(histogram *[256]int) {
	lo, hi := 0, 255
	for lo < hi && histogram[lo] == 0 {
		lo++
	}
	for hi > lo && histogram[hi] == 0 {
		hi--
	}
	n := e.numSegments
	var centers [4]int
	for i := range centers[:n] {
		centers[i] = lo + (2*i+1)*(hi-lo)/(2*n)
	}
	abs := func(v int) int { return max(v, -v) }
	var nearest [256]uint8
	average := 0
	for range 6 {
		var weight, sum [4]int
		c := 0
		for a := lo; a <= hi; a++ {
			if histogram[a] == 0 {
				continue
			}
			for c+1 < n && abs(a-centers[c+1]) < abs(a-centers[c]) {
				c++
			}
			nearest[a] = uint8(c)
			weight[c] += histogram[a]
			sum[c] += a * histogram[a]
		}
		moved, total := 0, 0
		average = 0
		for i, w := range weight[:n] {
			if w == 0 {
				continue
			}
			center := (sum[i] + w/2) / w
			moved += abs(centers[i] - center)
			centers[i] = center
			average += center * w
			total += w
		}
		average = (average + total/2) / total
		if moved < 5 {
			break
		}
	}
	for i := range e.mbs {
		e.mbs[i].segment = nearest[e.mbs[i].alpha]
	}

	first, last := centers[0], centers[0]
	for _, c := range centers[:n] {
		first, last = min(first, c), max(last, c)
	}
	last = max(last, first+1)
	for i, c := range centers[:n] {
		e.segments[i].alpha = clamp(255*(c-average)/(last-first), -127, 127)
		e.segments[i].beta = clamp(255*(c-first)/(last-first), 0, 255)
	}
}
