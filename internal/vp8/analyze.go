package vp8

import (
	"math/bits"
	"sync"

	"github.com/akazwz/webp/internal/dsp"
	"github.com/akazwz/webp/internal/par"
)

// analyze measures how well each macroblock compresses and groups them into
// segments, so that bits go where artifacts would be visible. For non-fast
// efforts it also caches each macroblock's source Hadamard textures for reuse
// during mode decision.
func (e *encoder) analyze() {
	var mu sync.Mutex
	var histogram [256]int
	sumUV := 0
	workers := par.Workers(len(e.mbs) / minMBsPerWorker)
	borrowed := make([]*mbEncoder, 0, workers)
	par.Each(workers, e.mbH, func() func(y int) {
		w := e.acquireMBEncoder()
		mu.Lock()
		borrowed = append(borrowed, w)
		mu.Unlock()
		return func(y int) {
			var localHist [256]int
			chroma := w.analyzeRow(y, &localHist)
			mu.Lock()
			sumUV += chroma
			for a, n := range localHist {
				if n != 0 {
					histogram[a] += n
				}
			}
			mu.Unlock()
		}
	})
	for _, w := range borrowed {
		w.release()
	}
	e.alphaUV = sumUV / len(e.mbs)
	e.assignSegments(&histogram)
}

func isqrt64(n uint64) int {
	if n == 0 {
		return 0
	}
	x := uint64(1) << ((bits.Len64(n) + 1) >> 1)
	for {
		y := (x + n/x) >> 1
		if y >= x {
			return int(x)
		}
		x = y
	}
}

// analyzeRow sets the alpha values of a row. It returns the sum of those of
// chroma alone.
func (e *mbEncoder) analyzeRow(y int, hist *[256]int) int {
	e.y = y
	sumUV := 0
	if e.opts.Effort == EffortFast {
		pic := e.pic
		yStride := pic.Stride()
		cStride := yStride >> 1
		yRowBase := 16 * y * yStride
		cRowBase := 8 * y * cStride
		mbs := e.mbs[y*e.mbW:]
		for x := range e.mbW {
			yb := yRowBase + 16*x
			r0 := pic.Y[yb+1*yStride : yb+1*yStride+16]
			r1 := pic.Y[yb+5*yStride : yb+5*yStride+16]
			r2 := pic.Y[yb+9*yStride : yb+9*yStride+16]
			r3 := pic.Y[yb+13*yStride : yb+13*yStride+16]
			a0, a1, a2, a3 := int(r0[1]), int(r0[5]), int(r0[9]), int(r0[13])
			b0, b1, b2, b3 := int(r1[2]), int(r1[6]), int(r1[10]), int(r1[14])
			c0, c1, c2, c3 := int(r2[3]), int(r2[7]), int(r2[11]), int(r2[15])
			d0, d1, d2, d3 := int(r3[0]), int(r3[4]), int(r3[8]), int(r3[12])
			sy := a0 + a1 + a2 + a3 + b0 + b1 + b2 + b3 + c0 + c1 + c2 + c3 + d0 + d1 + d2 + d3
			sy2 := a0*a0 + a1*a1 + a2*a2 + a3*a3 +
				b0*b0 + b1*b1 + b2*b2 + b3*b3 +
				c0*c0 + c1*c1 + c2*c2 + c3*c3 +
				d0*d0 + d1*d1 + d2*d2 + d3*d3
			sseY := 16*sy2 - sy*sy

			cb := cRowBase + 8*x
			su, su2, sv, sv2 := 0, 0, 0, 0
			for ry := 1; ry < 8; ry += 4 {
				ru := pic.U[cb+ry*cStride : cb+ry*cStride+8]
				rv := pic.V[cb+ry*cStride : cb+ry*cStride+8]
				u0, u1, u2, u3 := int(ru[1]), int(ru[3]), int(ru[5]), int(ru[7])
				v0, v1, v2, v3 := int(rv[1]), int(rv[3]), int(rv[5]), int(rv[7])
				su += u0 + u1 + u2 + u3
				su2 += u0*u0 + u1*u1 + u2*u2 + u3*u3
				sv += v0 + v1 + v2 + v3
				sv2 += v0*v0 + v1*v1 + v2*v2 + v3*v3
			}
			sseC := (8*su2 - su*su) + (8*sv2 - sv*sv)

			luma := min(isqrt64(uint64(sseY))*255/700, 255)
			chroma := min(isqrt64(uint64(2*sseC))*255/500, 255)
			a := uint8(clamp(255-(3*luma+chroma+2)>>2, 0, 255))
			mbs[x].alpha = a
			hist[a]++
			sumUV += chroma
		}
		return sumUV
	}

	for e.x = 0; e.x < e.mbW; e.x++ {
		e.load()
		var lumaAC int64
		for ry := range 4 {
			o := 4 * ry * stride
			out := (*[4]int32)(e.mb.texture[4*ry:])
			lumaAC += int64(dsp.Texture4AC(e.src[o:], out))
		}
		var chromaAC int64
		var ct [4]int32
		for ry := range 2 {
			o := 4*ry*stride + offU
			chromaAC += int64(dsp.Texture4AC(e.src[o:], &ct))
		}
		luma := min(isqrt64(uint64(max(lumaAC, 0)))*255/450, 255)
		chroma := min(isqrt64(uint64(max(2*chromaAC, 0)))*255/350, 255)
		a := uint8(clamp(255-(3*luma+chroma+2)>>2, 0, 255))
		e.mb.alpha = a
		hist[a]++
		sumUV += chroma
	}
	return sumUV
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
