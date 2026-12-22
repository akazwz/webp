package vp8

import (
	"sync"

	"github.com/akazwz/webp/internal/dsp"
	"github.com/akazwz/webp/internal/par"
)

// analyze measures how well each macroblock compresses and groups them into
// segments, so that bits go where artifacts would be visible.
func (e *encoder) analyze() {
	var mu sync.Mutex
	var histogram [256]int
	sumUV := 0
	par.Each(par.Workers(len(e.mbs)/minMBsPerWorker), e.mbH, func() func(y int) {
		w := e.newMBEncoder()
		return func(y int) {
			chroma := w.analyzeRow(y)
			mu.Lock()
			defer mu.Unlock()
			sumUV += chroma
			for i := range e.mbs[y*e.mbW:][:e.mbW] {
				histogram[e.mbs[y*e.mbW+i].alpha]++
			}
		}
	})
	e.alphaUV = sumUV / len(e.mbs)
	e.assignSegments(&histogram)
}

// analyzeRow sets the alpha values of a row. It returns the sum of those of
// chroma alone.
func (e *mbEncoder) analyzeRow(y int) int {
	pic := e.pic
	stY, stC := pic.Stride(), pic.Stride()/2
	e.startRow(y)
	if y > 0 {
		// Predict from the source, for lack of a reconstruction.
		e.topY = pic.Y[(16*y-1)*stY:][:stY]
		e.topU, e.topV = pic.U[(8*y-1)*stC:][:stC], pic.V[(8*y-1)*stC:][:stC]
	}
	sumUV := 0
	for e.x = 0; e.x < e.mbW; e.x++ {
		e.load()
		const modes = modeTM + 1
		e.predictLuma(modes)
		e.predictChroma(modes)
		luma, chroma := 0, 0
		for mode := range modes {
			luma = max(luma, e.spread(e.src[:], e.pred[pred16[mode]:], 16))
			chroma = max(chroma, e.spread(e.src[offU:], e.pred[predC[mode]:], 8))
		}
		e.mb.alpha = uint8(clamp(255-(3*luma+chroma+2)>>2, 0, 255))
		sumUV += chroma

		for y := 0; y < 16; y++ {
			e.leftY[1+y] = e.src[y*stride+15]
		}
		for y := 0; y < 8; y++ {
			e.leftU[1+y] = e.src[y*stride+offU+7]
			e.leftV[1+y] = e.src[y*stride+offV+7]
		}
		e.leftY[0], e.leftU[0], e.leftV[0] = 127, 127, 127
		if y > 0 {
			e.leftY[0], e.leftU[0], e.leftV[0] = e.topY[16*e.x+15], e.topU[8*e.x+7], e.topV[8*e.x+7]
		}
	}
	return sumUV
}

// spread is high if the coefficients of the residuals spread far relative to
// their main peak.
func (e *mbEncoder) spread(src, pred []byte, rows int) int {
	if dsp.SSE16(src, pred, rows) == 0 {
		return 0
	}
	// Separate counters avoid waiting for the previous increment, as most
	// coefficients fall into the first bin.
	var n [4][32]uint8
	var c [4]block
	for y := 0; y < rows; y += 4 {
		dsp.ForwardDCT4(src[y*stride:], pred[y*stride:], &c)
		dsp.Bins4(&c)
		for i := range c {
			for k := 0; k < 16; k += 4 {
				v := (*[4]int16)(c[i][k:])
				n[0][v[0]&31]++
				n[1][v[1]&31]++
				n[2][v[2]&31]++
				n[3][v[3]&31]++
			}
		}
	}
	peak, last := 0, 0
	for i := range 32 {
		if sum := int(n[0][i]) + int(n[1][i]) + int(n[2][i]) + int(n[3][i]); sum > 0 {
			peak = max(peak, sum)
			last = i
		}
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
