package vp8

import "webp/internal/dsp"

// modeScore is the outcome of coding a macroblock in some way.
type modeScore struct {
	distortion int64 // sum of squared errors
	texture    int64 // loss of texture
	header     int64 // cost of the modes
	rate       int64 // cost of the levels
	score      int64
	nz         uint32 // blocks with non-zero levels: 16 luma, 8 chroma, DC
	modes      [16]uint8
	dc         block
	luma       [4][4]block
	chroma     [2][4]block // two rows of U, U, V, V
	chromaErr  [2][3]int8
}

const maxScore = 1 << 60

func (s *modeScore) update(lambda int64) {
	s.score = (s.rate+s.header)*lambda + 256*(s.distortion+s.texture)
}

// Mode choices that leave few AC levels in smooth areas are favored, since
// noise there is easy to see.
const (
	flatLimitI4 = 3
	flatLimitUV = 2
	flatPenalty = 140
)

func (e *encoder) chooseModes() {
	e.predictLuma()
	e.predictChroma()
	if e.opts.Effort == EffortFast {
		e.chooseByError()
		return
	}
	e.choose16()
	e.choose4()
	e.chooseChroma()
}

func countAC(b *block) int {
	n := 0
	for _, v := range b[1:] {
		if v != 0 {
			n++
		}
	}
	return n
}

func (e *encoder) isFlatSource() bool {
	v := e.src[0]
	for y := 0; y < 16; y++ {
		for _, p := range e.src[y*stride:][:16] {
			if p != v {
				return false
			}
		}
	}
	return true
}

func (e *encoder) textures(p []byte, out *[4][4]int32) {
	for y := range out {
		dsp.Texture4(p[4*y*stride:], &out[y])
	}
}

func textureLoss(a, b int32) int64 {
	return int64(max(a-b, b-a) >> 5)
}

func (e *encoder) choose16() {
	seg := e.seg
	var srcTexture, texture [4][4]int32
	e.textures(e.src[:], &srcTexture)
	flat := e.isFlatSource()
	best, s := e.score, e.trial
	best.score = maxScore
	for mode := range e.numModes {
		e.code16(s, mode, e.tmp[:])
		s.distortion = int64(dsp.SSE16(e.src[:], e.tmp[:], 16))
		e.textures(e.tmp[:], &texture)
		loss := int64(0)
		for y := range texture {
			for x := range texture[y] {
				loss += textureLoss(texture[y][x], srcTexture[y][x])
			}
		}
		s.texture = (seg.lambdaTexture*loss + 128) >> 8
		s.header = int64(modeCosts16[mode])
		s.rate = 0
		if s.update(seg.lambdaI16); s.score >= best.score {
			continue // the rate only adds to the score
		}
		s.rate = int64(e.cost16(s))
		if flat {
			for y := range s.luma {
				for x := range s.luma[y] {
					flat = flat && countAC(&s.luma[y][x]) == 0
				}
			}
			if flat {
				s.distortion *= 2
				s.texture *= 2
			}
		}
		s.update(seg.lambdaI16)
		if s.score < best.score {
			for i := range s.modes {
				s.modes[i] = uint8(mode)
			}
			best, s = s, best
			e.swapOut()
		}
	}
	e.score, e.trial = best, s
	best.update(seg.lambdaMode)
	e.mb.is4x4 = false
	e.mb.modes = best.modes
	if best.nz&(1<<24|0xffff) == 1<<24 && best.distortion > seg.minDistortion {
		for _, i := range [3]int{1, 2, 4} {
			v := int(best.dc[i])
			seg.maxEdge = max(seg.maxEdge, v, -v)
		}
	}
}

// swapOut makes the luma in tmp the best reconstruction.
func (e *encoder) swapOut() { e.out, e.tmp = e.tmp, e.out }

// code16 quantizes and reconstructs luma with a 16x16 prediction.
func (e *encoder) code16(s *modeScore, mode int, dst []byte) {
	seg := e.seg
	pred := e.pred[pred16[mode]:]
	var c [4][4]block
	var dc block
	for y := range c {
		o := 4 * y * stride
		dsp.ForwardDCT4(e.src[o:], pred[o:], &c[y])
		for x := range c[y] {
			dc[4*y+x] = c[y][x][0]
			c[y][x][0] = 0
		}
	}
	var t block
	forwardWHT(&dc, &t)
	s.nz = 0
	if dsp.Quantize(&t, &s.dc, &seg.y2) {
		s.nz = 1 << 24
	}
	inverseWHT(&t, &dc)
	if e.opts.Effort == EffortBest {
		top, left := e.topCtx[e.x], e.leftCtx
		for y := range c {
			for x := range c[y] {
				nz := e.trellis(&c[y][x], &s.luma[y][x], int(top[x]+left[y]), typeI16AC, &seg.y1, seg.trellisI16)
				top[x], left[y] = nz, nz
				s.nz |= uint32(nz) << (4*y + x)
			}
		}
	} else {
		for y := range c {
			s.nz |= dsp.Quantize4(&c[y], &s.luma[y], &seg.y1) << (4 * y)
		}
	}
	for y := range c {
		for x := range c[y] {
			c[y][x][0] = dc[4*y+x]
		}
		o := 4 * y * stride
		dsp.InverseDCT4(pred[o:], &c[y], dst[o:])
	}
}

func (e *encoder) cost16(s *modeScore) int {
	top, left := e.topCtx[e.x], e.leftCtx
	cost := e.blockCost(typeI16DC, 0, int(top[contextDC]+left[contextDC]), &s.dc, lastNonZero(&s.dc))
	for y := range s.luma {
		for x := range s.luma[y] {
			cost += e.contextCost(typeI16AC, 1, &top[x], &left[y], &s.luma[y][x])
		}
	}
	return cost
}

// contextCost is blockCost, updating the contexts on both sides.
func (e *encoder) contextCost(typ, first int, t, l *uint8, levels *block) int {
	last := lastNonZero(levels)
	cost := e.blockCost(typ, first, int(*t+*l), levels, last)
	nz := uint8(0)
	if last >= first {
		nz = 1
	}
	*t, *l = nz, nz
	return cost
}

// startI4 collects the samples around the macroblock.
func (e *encoder) startI4() {
	topY, _, _, _, _, _ := e.neighbors()
	e.border.init(topY, e.leftY[1:], e.leftY[0])
	if topY != nil && e.x+1 < e.mbW {
		copy(e.border[33:], e.topY[16*(e.x+1):][:4])
	}
}

// modeCostsI4 returns the costs of the modes of block i given its neighbors.
func (e *encoder) modeCostsI4(i int, modes *[16]uint8) *[10]uint16 {
	var top, left uint8
	if i < 4 {
		top = e.topModes[4*e.x+i]
	} else {
		top = modes[i-4]
	}
	if i&3 == 0 {
		left = e.leftModes[i>>2]
	} else {
		left = modes[i-1]
	}
	return &subModeCosts[top][left]
}

// loadI4 repeats block i of the source four times side by side.
func (e *encoder) loadI4(i int) {
	o := 4*(i>>2)*stride + 4*(i&3)
	for y := 0; y < 4; y++ {
		p := e.src[o+y*stride:][:4]
		row := e.src4[y*stride:][:16]
		copy(row, p)
		copy(row[4:], row[:4])
		copy(row[8:], row[:8])
	}
}

func copy4x4(dst, src []byte) {
	for y := 0; y < 4; y++ {
		copy(dst[y*stride:][:4], src[y*stride:])
	}
}

// choose4 tries individual modes for the 4x4 blocks, and keeps them if that
// beats the 16x16 mode in e.score.
func (e *encoder) choose4() {
	if e.maxI4Bits == 0 {
		return
	}
	seg, s := e.seg, e.trial
	s.distortion, s.texture, s.rate, s.nz = 0, 0, 0, 0
	s.header = 211 // cost of choosing 4x4 modes
	s.update(seg.lambdaMode)
	bits := int64(0)
	top, left := e.topCtx[e.x], e.leftCtx
	pred, rec := e.pred[predI4:], e.rec4[:]
	e.startI4()
	for i := range 16 {
		e.loadI4(i)
		predictAll4(pred, e.border.block(i))
		modeCosts := e.modeCostsI4(i, &s.modes)
		t, l := &top[i&3], &left[i>>2]
		ctx := int(*t + *l)

		var srcTexture [4]int32
		dsp.Texture4(e.src4[:], &srcTexture)
		var levels [3][4]block
		var candidates [12]modeCandidate
		first := 0
		for g := range levels {
			// Modes 0 to 3, 4 to 7, and 8 to 9 with two unused blocks.
			o := g>>1*4*stride + g&1*16
			var c [4]block
			var sse, texture [4]int32
			dsp.ForwardDCT4(e.src4[:], pred[o:], &c)
			var nz uint32
			if e.opts.Effort == EffortBest {
				for k := range c {
					nz |= uint32(e.trellis(&c[k], &levels[g][k], ctx, typeI4, &seg.y1, seg.trellisI4)) << k
				}
			} else {
				nz = dsp.Quantize4(&c, &levels[g], &seg.y1)
			}
			dsp.InverseDCT4(pred[o:], &c, rec[o:])
			dsp.SSE4(e.src4[:], rec[o:], &sse)
			dsp.Texture4(rec[o:], &texture)
			for k := 0; k < 4 && 4*g+k < numModesI4; k++ {
				mode := 4*g + k
				m := &candidates[mode]
				m.mode = mode
				m.distortion = int64(sse[k])
				m.texture = (seg.lambdaTexture*textureLoss(texture[k], srcTexture[k]) + 128) >> 8
				m.header = int64(modeCosts[mode])
				m.nz = nz >> k & 1
				m.score = 256*(m.distortion+m.texture) + m.header*seg.lambdaI4
				if m.score < candidates[first].score {
					first = mode
				}
			}
		}
		// The rate only adds to the score. Starting with the most promising
		// mode saves computing it for most of the others.
		best := modeCandidate{score: maxScore}
		for i := -1; i < numModesI4; i++ {
			mode := i
			if i < 0 {
				mode = first
			} else if i == first {
				continue
			}
			m := &candidates[mode]
			if m.score >= best.score {
				continue
			}
			lv := &levels[mode>>2][mode&3]
			last := lastNonZero(lv)
			if mode > 0 && (last <= flatLimitI4 || countAC(lv) <= flatLimitI4) {
				m.rate = flatPenalty
			}
			m.rate += int64(e.blockCost(typeI4, 0, ctx, lv, last))
			m.score += m.rate * seg.lambdaI4
			if m.score < best.score {
				best = *m
			}
		}
		s.distortion += best.distortion
		s.texture += best.texture
		s.header += best.header
		s.rate += best.rate
		s.nz |= best.nz << i
		s.update(seg.lambdaMode)
		bits += best.header
		if s.score >= e.score.score || bits > int64(e.maxI4Bits) {
			return
		}
		mode := best.mode
		s.modes[i] = uint8(mode)
		s.luma[i>>2][i&3] = levels[mode>>2][mode&3]
		r := rec[mode>>3*4*stride+mode&7*4:]
		copy4x4(e.tmp[4*(i>>2)*stride+4*(i&3):], r)
		e.border.update(i, r)
		*t, *l = uint8(best.nz), uint8(best.nz)
	}
	e.score, e.trial = s, e.score
	e.swapOut()
	e.mb.is4x4 = true
	e.mb.modes = s.modes
}

type modeCandidate struct {
	mode                                     int
	distortion, texture, header, rate, score int64
	nz                                       uint32
}

func (e *encoder) chooseChroma() {
	seg, s := e.seg, e.trial
	var bestLevels [2][4]block
	var bestErr [2][3]int8
	var bestNZ uint32
	best := int64(maxScore)
	src := e.src[offU:]
	for mode := range e.numModes {
		e.codeChroma(s, mode, e.tmp[:])
		s.distortion = int64(dsp.SSE16(src, e.tmp[offU:], 8))
		s.texture = 0
		s.header = int64(modeCostsUV[mode])
		s.rate = 0
		if s.update(seg.lambdaUV); s.score >= best {
			continue
		}
		s.rate = int64(e.costChroma(s))
		if mode > 0 {
			n := 0
			for y := range s.chroma {
				for x := range s.chroma[y] {
					n += countAC(&s.chroma[y][x])
				}
			}
			if n <= flatLimitUV {
				s.rate += 8 * flatPenalty
			}
		}
		s.update(seg.lambdaUV)
		if s.score < best {
			best = s.score
			bestLevels, bestErr, bestNZ = s.chroma, s.chromaErr, s.nz
			e.mb.modeUV = uint8(mode)
			copyChroma(e.out[:], e.tmp[:])
		}
	}
	e.score.chroma, e.score.chromaErr = bestLevels, bestErr
	e.score.nz |= bestNZ
	e.diffuse()
}

func copyChroma(dst, src []byte) {
	for y := 0; y < 8; y++ {
		copy(dst[y*stride+offU:][:16], src[y*stride+offU:])
	}
}

func (e *encoder) costChroma(s *modeScore) int {
	top, left := e.topCtx[e.x], e.leftCtx
	cost := 0
	for c := 0; c < 4; c += 2 {
		for y := 0; y < 2; y++ {
			for x := 0; x < 2; x++ {
				cost += e.contextCost(typeChroma, 0, &top[4+c+x], &left[4+c+y], &s.chroma[y][c+x])
			}
		}
	}
	return cost
}

// codeChroma quantizes and reconstructs both chroma blocks.
func (e *encoder) codeChroma(s *modeScore, mode int, dst []byte) {
	m := &e.seg.uv
	pred := e.pred[predC[mode]:]
	var c [2][4]block
	for y := range c {
		o := 4 * y * stride
		dsp.ForwardDCT4(e.src[o+offU:], pred[o:], &c[y])
	}
	e.correctDC(&c, s)
	s.nz = 0
	// No trellis here: it costs visible color for few bytes.
	for y := range c {
		s.nz |= dsp.Quantize4(&c[y], &s.chroma[y], m) << (16 + 4*y)
	}
	for y := range c {
		o := 4 * y * stride
		dsp.InverseDCT4(pred[o:], &c[y], dst[o+offU:])
	}
}

// correctDC spreads the quantization error of the chroma DC coefficients to
// the neighboring blocks, against banding in smooth gradients.
func (e *encoder) correctDC(c *[2][4]block, s *modeScore) {
	m := &e.seg.uv
	quantize := func(v *int16) int {
		sign, mag := 1, int(*v)
		if mag < 0 {
			sign, mag = -1, -mag
		}
		q := (mag*int(m.IQ[0]) + int(m.Bias[0])) >> 17 * int(m.Q[0])
		*v = int16(sign * q)
		return sign * (mag - q) >> 1
	}
	for p := range 2 {
		top, left := &e.topErr[e.x][p], &e.leftErr[p]
		c0, c1 := &c[0][2*p][0], &c[0][2*p+1][0]
		c2, c3 := &c[1][2*p][0], &c[1][2*p+1][0]
		*c0 += int16((7*int(top[0]) + 8*int(left[0])) >> 3)
		e0 := quantize(c0)
		*c1 += int16((7*int(top[1]) + 8*e0) >> 3)
		e1 := quantize(c1)
		*c2 += int16((7*e0 + 8*int(left[1])) >> 3)
		e2 := quantize(c2)
		*c3 += int16((7*e1 + 8*e2) >> 3)
		e3 := quantize(c3)
		s.chromaErr[p] = [3]int8{int8(e1), int8(e2), int8(e3)}
	}
}

// diffuse stores the errors for the macroblocks to the right and below.
func (e *encoder) diffuse() {
	for p, err := range e.score.chromaErr {
		top, left := &e.topErr[e.x][p], &e.leftErr[p]
		left[0] = err[0]
		left[1] = int8(3 * int(err[2]) >> 2)
		top[0] = err[1]
		top[1] = err[2] - left[1]
	}
}

// chooseByError picks the modes whose prediction is closest to the source.
func (e *encoder) chooseByError() {
	const lambdaI16, lambdaI4, lambdaUV = 106, 11, 120
	seg, s, mb := e.seg, e.score, e.mb
	s.nz = 0
	best16, mode16 := int64(maxScore), 0
	for mode := range e.numModes {
		d := int64(dsp.SSE16(e.src[:], e.pred[pred16[mode]:], 16))
		if score := 256*d + int64(modeCosts16[mode])*lambdaI16; score < best16 {
			best16, mode16 = score, mode
		}
	}
	try4 := e.maxI4Bits > 0
	if (e.x == 0 || e.y == 0) && e.isFlatSource() {
		// Avoid the odd values of samples outside the picture.
		try4, mode16 = false, modeDC
		if e.x != 0 && e.numModes > 1 {
			mode16 = modeV
			if e.y == 0 {
				mode16 = modeH
			}
		}
	}

	is4x4 := try4
	if try4 {
		score, bits := seg.penaltyI4, 0
		pred, rec := e.pred[predI4:], e.rec4[:]
		e.startI4()
		for i := range 16 {
			e.loadI4(i)
			predictAll4(pred, e.border.block(i))
			modeCosts := e.modeCostsI4(i, &s.modes)
			best, bestMode := int64(maxScore), 0
			for g := range 3 {
				var sse [4]int32
				dsp.SSE4(e.src4[:], pred[g>>1*4*stride+g&1*16:], &sse)
				for k := 0; k < 4 && 4*g+k < numModesI4; k++ {
					if v := 256*int64(sse[k]) + int64(modeCosts[4*g+k])*lambdaI4; v < best {
						best, bestMode = v, 4*g+k
					}
				}
			}
			bits += int(modeCosts[bestMode])
			score += best
			if score >= best16 || bits > e.maxI4Bits {
				is4x4 = false
				break
			}
			s.modes[i] = uint8(bestMode)
			g := bestMode >> 2
			o := g>>1*4*stride + g&1*16
			var c, levels [4]block
			dsp.ForwardDCT4(e.src4[:], pred[o:], &c)
			nz := dsp.Quantize4(&c, &levels, &seg.y1)
			dsp.InverseDCT4(pred[o:], &c, rec[o:])
			s.nz |= nz >> (bestMode & 3) & 1 << i
			s.luma[i>>2][i&3] = levels[bestMode&3]
			r := rec[o+4*(bestMode&3):]
			copy4x4(e.out[4*(i>>2)*stride+4*(i&3):], r)
			e.border.update(i, r)
		}
	}
	mb.is4x4 = is4x4
	if !is4x4 {
		e.code16(s, mode16, e.out[:])
		for i := range s.modes {
			s.modes[i] = uint8(mode16)
		}
	}
	mb.modes = s.modes

	best := int64(maxScore)
	for mode := range e.numModes {
		d := int64(dsp.SSE16(e.src[offU:], e.pred[predC[mode]:], 8))
		if score := 256*d + int64(modeCostsUV[mode])*lambdaUV; score < best {
			best = score
			mb.modeUV = uint8(mode)
		}
	}
	nz := s.nz
	e.codeChroma(s, int(mb.modeUV), e.out[:])
	s.nz |= nz
	e.diffuse()
}
