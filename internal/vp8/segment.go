package vp8

import (
	"math"

	"github.com/akazwz/webp/internal/dsp"
)

// Tuning constants of libwebp's default configuration.
const (
	noiseShaping   = 50 // percent of spatial noise shaping
	filterStrength = 60
	midAlpha       = 64 // neutral susceptibility
	minAlpha       = 30
	maxAlpha       = 100
)

// A segment groups macroblocks that share quantizers and filter strength.
type segment struct {
	alpha, beta int // relative susceptibility: -127 to 127, and 0 to 255
	quant       int
	filter      int

	y1, y2, uv dsp.Matrix

	lambdaI16, lambdaI4, lambdaUV, lambdaMode int64
	trellisI16, trellisI4, lambdaTexture      int64
	minDistortion                             int64
	penaltyI4                                 int64
}

// Rounding biases per matrix (luma, luma DC, chroma) for DC and AC.
var quantBias = [3][2]uint32{{96, 110}, {96, 108}, {110, 115}}

var sharpening = [16]uint32{0, 30, 60, 90, 30, 60, 90, 90, 60, 90, 90, 90, 90, 90, 90, 90}

// setMatrix fills m and returns the average quantizer step.
func setMatrix(m *dsp.Matrix, dc, ac uint16, kind int) int64 {
	// Only the first coefficient differs, so dividing twice is enough.
	set := func(i int, q, iq uint16, bias uint32) {
		m.Q[i], m.IQ[i], m.Bias[i], m.Sharpen[i] = q, iq, bias<<9, 0
		if kind == 0 {
			m.Sharpen[i] = uint16(sharpening[i] * uint32(q) >> 11)
		}
	}
	set(0, dc, uint16((1<<17)/uint32(dc)), quantBias[kind][0])
	iq := uint16((1 << 17) / uint32(ac))
	for i := 1; i < len(m.Q); i++ {
		set(i, ac, iq, quantBias[kind][1])
	}
	sum := int(dc) + 15*int(ac)
	m.SetZero()
	return int64(sum+8) >> 4
}

func clamp(v, lo, hi int) int { return min(max(v, lo), hi) }

// setQuality derives the quantizers and filter strengths of all segments.
func (e *encoder) setQuality() {
	q := min(max(e.opts.Quality, 0), 100) / 100
	linear := 2*q - 1
	if q < 0.75 {
		linear = q * 2 / 3
	}
	base := math.Cbrt(linear)
	const amplitude = 0.9 * noiseShaping / 100 / 128
	for i := range e.segments {
		s := &e.segments[i]
		if i < e.numSegments {
			c := math.Pow(base, 1-amplitude*float64(s.alpha))
			s.quant = clamp(int(127*(1-c)), 0, 127)
		} else {
			s.quant = e.segments[0].quant
		}
		step := int(acTable[s.quant] >> 2)
		f := int(filterLevels[0][min(step, 63)]) * 5 * filterStrength / (256 + s.beta)
		if f < 2 {
			f = 0
		}
		s.filter = min(f, 63)
	}
	e.dqUVAC = (e.alphaUV - midAlpha) * 10 / (maxAlpha - minAlpha) * noiseShaping / 100
	e.dqUVAC = clamp(e.dqUVAC, -4, 6)
	e.dqUVDC = clamp(-4*noiseShaping/100, -15, 15)
	e.mergeSegments()

	for i := range e.segments[:e.numSegments] {
		s := &e.segments[i]
		at := func(d, hi int) int { return clamp(s.quant+d, 0, hi) }
		q4 := setMatrix(&s.y1, dcTable[s.quant], acTable[s.quant], 0)
		q16 := setMatrix(&s.y2, 2*dcTable[s.quant], ac2Table[s.quant], 1)
		quv := setMatrix(&s.uv, dcTable[at(e.dqUVDC, 117)], acTable[at(e.dqUVAC, 127)], 2)
		s.lambdaI4 = max(3*q4*q4>>7, 1)
		s.lambdaI16 = max(3*q16*q16, 1)
		s.lambdaUV = max(3*quv*quv>>6, 1)
		s.lambdaMode = max(q4*q4>>7, 1)
		s.trellisI4 = max(7*q4*q4>>3, 1)
		s.trellisI16 = max(q16*q16>>2, 1)
		s.lambdaTexture = max(noiseShaping*q4>>5, 1)
		s.minDistortion = 20 * int64(s.y1.Q[0])
		s.penaltyI4 = 1000 * q4 * q4
	}
}

// mergeSegments drops segments that ended up with equal parameters.
func (e *encoder) mergeSegments() {
	var remap [4]uint8
	n := 0
	for i := range e.segments[:e.numSegments] {
		s := e.segments[i]
		j := 0
		for j < n && (e.segments[j].quant != s.quant || e.segments[j].filter != s.filter) {
			j++
		}
		if j == n {
			e.segments[n] = s
			n++
		}
		remap[i] = uint8(j)
	}
	if n == e.numSegments {
		return
	}
	for i := range e.mbs {
		e.mbs[i].segment = remap[e.mbs[i].segment]
	}
	for i := n; i < 4; i++ {
		e.segments[i] = e.segments[n-1]
	}
	e.numSegments = n
}

// adjustFilter strengthens the filter where flat macroblocks show DC steps.
func (e *encoder) adjustFilter(maxEdge *[4]int) {
	e.filterLevel = 0
	for i := range e.segments {
		k := min(i, e.numSegments-1)
		s := &e.segments[k]
		step := maxEdge[k] * int(s.y2.Q[1]) >> 3
		s.filter = max(s.filter, int(filterLevels[0][min(step, 63)]))
		e.segments[i].filter = s.filter
		e.filterLevel = max(e.filterLevel, s.filter)
	}
}
