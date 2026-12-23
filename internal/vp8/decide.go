package vp8

import (
	"encoding/binary"
	"math/bits"

	"github.com/akazwz/webp/internal/dsp"
)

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

	// Masks of the non-zero levels, 16 bits per block.
	dcMask     uint16
	lumaMask   [4]uint64
	chromaMask [2]uint64
}

// blockBits reduces the masks of four blocks to a bit for each without branches.
func blockBits(m uint64) uint32 {
	const hi = 0x8000800080008000
	const lo = 0x0001000100010001
	nz := (m | ((m | hi) - lo)) & hi
	return uint32(nz>>15&1 | nz>>30&2 | nz>>45&4 | nz>>60&8)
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

func (e *mbEncoder) chooseModes() {
	e.predictLuma(numModes)
	e.predictChroma(numModes)
	if e.opts.Effort == EffortFast {
		e.chooseByError()
		return
	}
	e.choose16()
	e.choose4()
	e.chooseChroma()
}

// acMask selects all but the first level of four blocks.
const acMask = 0xfffefffefffefffe

func (e *mbEncoder) isFlatSource() bool {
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

func (e *mbEncoder) textures(p []byte, out *[4][4]int32) {
	for y := range out {
		dsp.Texture4(p[4*y*stride:], &out[y])
	}
}

func textureLoss(a, b int32) int64 {
	return int64(max(a-b, b-a) >> 5)
}

func (e *mbEncoder) choose16() {
	seg := e.seg
	srcTexture := &e.mb.texture
	var texture [4][4]int32
	flat := e.isFlatSource()
	best, s := e.score, e.trial
	best.score = maxScore

	// Measure prediction error once and try the best-predicted modes first so
	// later modes bail out before cost16.
	var order [numModes]int
	var predErr [numModes]int
	exact := -1
	for mode := range e.numModes {
		d := dsp.SSE16(e.src[:], e.pred[pred16[mode]:], 16)
		predErr[mode] = d
		order[mode] = mode
		if d == 0 && exact < 0 {
			exact = mode
		}
	}
	if exact < 0 {
		for i := 1; i < e.numModes; i++ {
			m := order[i]
			d := predErr[m]
			j := i - 1
			for ; j >= 0 && predErr[order[j]] > d; j-- {
				order[j+1] = order[j]
			}
			order[j+1] = m
		}
	}

	bestPred := predErr[order[0]]
	if e.opts.Effort == EffortBest {
		// Stage 1: rank candidate 16x16 modes with fast SIMD quantization,
		// then run full 16-block trellis only on the Stage-1 winner (and
		// runner-up if competitive).
		var topModes [2]int
		topModes[0], topModes[1] = -1, -1
		var topScores [2]int64
		topScores[0], topScores[1] = maxScore, maxScore
		if exact >= 0 {
			topModes[0] = exact
		} else {
			for idx, mode := range order[:e.numModes] {
				if idx >= 1 && predErr[mode] > bestPred+bestPred>>1+4096 {
					break
				}
				e.code16Mode(s, mode, e.tmp[:], false)
				if s.nz == 0 {
					s.distortion = int64(predErr[mode])
				} else {
					s.distortion = int64(dsp.SSE16(e.src[:], e.tmp[:], 16))
				}
				e.textures(e.tmp[:], &texture)
				loss := int64(0)
				for y := range texture {
					for x := range texture[y] {
						loss += textureLoss(texture[y][x], srcTexture[4*y+x])
					}
				}
				s.texture = (seg.lambdaTexture*loss + 128) >> 8
				s.header = int64(modeCosts16[mode])
				s.rate = 0
				s.update(seg.lambdaI16)
				if topScores[1] < maxScore && s.score >= topScores[1] {
					continue
				}
				s.rate = int64(e.cost16(s))
				if flat {
					isFlat := true
					for _, m := range s.lumaMask {
						isFlat = isFlat && m&acMask == 0
					}
					if isFlat {
						s.distortion *= 2
						s.texture *= 2
					}
				}
				s.update(seg.lambdaI16)
				if s.score < topScores[0] {
					topModes[1], topScores[1] = topModes[0], topScores[0]
					topModes[0], topScores[0] = mode, s.score
				} else if s.score < topScores[1] {
					topModes[1], topScores[1] = mode, s.score
				}
			}
		}
		nTry := 1
		if topModes[1] >= 0 && topScores[1] < topScores[0]+topScores[0]>>4+2048 {
			nTry = 2
		}
		for _, mode := range topModes[:nTry] {
			e.code16Mode(s, mode, e.tmp[:], true)
			if s.nz == 0 {
				s.distortion = int64(predErr[mode])
			} else {
				s.distortion = int64(dsp.SSE16(e.src[:], e.tmp[:], 16))
			}
			e.textures(e.tmp[:], &texture)
			loss := int64(0)
			for y := range texture {
				for x := range texture[y] {
					loss += textureLoss(texture[y][x], srcTexture[4*y+x])
				}
			}
			s.texture = (seg.lambdaTexture*loss + 128) >> 8
			s.header = int64(modeCosts16[mode])
			s.rate = 0
			if s.update(seg.lambdaI16); s.score >= best.score {
				continue
			}
			s.rate = int64(e.cost16(s))
			if flat {
				isFlat := true
				for _, m := range s.lumaMask {
					isFlat = isFlat && m&acMask == 0
				}
				if isFlat {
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
	} else {
		for idx, mode := range order[:e.numModes] {
			if exact >= 0 && mode != exact {
				continue
			}
			if exact < 0 && e.opts.Effort == EffortDefault && idx >= 1 && predErr[mode] > bestPred+bestPred>>1+2048 {
				break
			}
			e.code16Mode(s, mode, e.tmp[:], false)
			if s.nz == 0 {
				s.distortion = int64(predErr[mode])
			} else {
				s.distortion = int64(dsp.SSE16(e.src[:], e.tmp[:], 16))
			}
			e.textures(e.tmp[:], &texture)
			loss := int64(0)
			for y := range texture {
				for x := range texture[y] {
					loss += textureLoss(texture[y][x], srcTexture[4*y+x])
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
				isFlat := true
				for _, m := range s.lumaMask {
					isFlat = isFlat && m&acMask == 0
				}
				if isFlat {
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
	}
	e.score, e.trial = best, s
	best.update(seg.lambdaMode)
	e.mb.is4x4 = false
	e.mb.modes = best.modes
	if best.nz&(1<<24|0xffff) == 1<<24 && best.distortion > seg.minDistortion {
		for _, i := range [3]int{1, 2, 4} {
			v := int(best.dc[i])
			edge := &e.maxEdge[e.mb.segment]
			*edge = max(*edge, v, -v)
		}
	}
}

// swapOut makes the luma in tmp the best reconstruction.
func (e *mbEncoder) swapOut() { e.out, e.tmp = e.tmp, e.out }

// code16 quantizes and reconstructs luma with a 16x16 prediction.
func (e *mbEncoder) code16(s *modeScore, mode int, dst []byte) {
	e.code16Mode(s, mode, dst, e.opts.Effort == EffortBest)
}

func (e *mbEncoder) code16Mode(s *modeScore, mode int, dst []byte, useTrellis bool) {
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
	s.dcMask = dsp.Quantize(&t, &s.dc, &seg.y2)
	if s.dcMask != 0 {
		s.nz = 1 << 24
	}
	inverseWHT(&t, &dc)
	if useTrellis {
		top, left := e.topInCtx[e.x], e.leftCtx
		for y := range c {
			masks := uint64(0)
			for x := range c[y] {
				mask := e.trellis(&c[y][x], &s.luma[y][x], int(top[x]+left[y]), typeI16AC, &seg.y1, seg.trellisI16)
				nz := uint8(min(mask, 1))
				top[x], left[y] = nz, nz
				masks |= uint64(mask) << (16 * x)
			}
			s.lumaMask[y] = masks
			s.nz |= blockBits(masks) << (4 * y)
		}
	} else {
		for y := range c {
			s.lumaMask[y] = dsp.Quantize4(&c[y], &s.luma[y], &seg.y1)
			s.nz |= blockBits(s.lumaMask[y]) << (4 * y)
		}
	}
	for y := range c {
		o := 4 * y * stride
		if s.lumaMask[y] == 0 {
			dcRow := (*[4]int16)(dc[4*y:])
			if dcRow[0]|dcRow[1]|dcRow[2]|dcRow[3] == 0 {
				copyRow4(dst[o:], pred[o:])
			} else {
				dsp.AddDC4(pred[o:], dcRow, dst[o:])
			}
			continue
		}
		for x := range c[y] {
			c[y][x][0] = dc[4*y+x]
		}
		dsp.InverseDCT4(pred[o:], &c[y], dst[o:])
	}
}

func copyRow4(dst, src []byte) {
	for y := range 4 {
		*(*[16]byte)(dst[y*stride:]) = [16]byte(src[y*stride:])
	}
}

func (e *mbEncoder) cost16(s *modeScore) int {
	top, left := e.topInCtx[e.x], e.leftCtx
	cost := e.blockCostFull(typeI16DC, 0, int(top[contextDC]+left[contextDC]), &s.dc, s.dcMask)
	for y := range s.luma {
		for x := range s.luma[y] {
			cost += e.contextCost(typeI16AC, 1, &top[x], &left[y], &s.luma[y][x], uint16(s.lumaMask[y]>>(16*x)))
		}
	}
	return cost
}

// contextCost is blockCost, updating the contexts on both sides.
func (e *mbEncoder) contextCost(typ, first int, t, l *uint8, levels *block, nonZero uint16) int {
	cost := e.blockCostFull(typ, first, int(*t+*l), levels, nonZero)
	nz := uint8(min(nonZero, 1))
	*t, *l = nz, nz
	return cost
}

// startI4 collects the samples around the macroblock.
func (e *mbEncoder) startI4() {
	topY, _, _, _, _, _ := e.neighbors()
	e.border.init(topY, e.leftY[1:], e.leftY[0])
	if topY != nil && e.x+1 < e.mbW {
		copy(e.border[33:], e.topInY[16*(e.x+1):][:4])
	}
}

// modeCostsI4 returns the costs of the modes of block i given its neighbors.
func (e *mbEncoder) modeCostsI4(i int, modes *[16]uint8) *[10]uint16 {
	var top, left uint8
	if i < 4 {
		top = e.topInModes[4*e.x+i]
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
func (e *mbEncoder) loadI4(i int) {
	o := 4*(i>>2)*stride + 4*(i&3)
	for y := 0; y < 4; y++ {
		p := e.src[o+y*stride:][:4]
		v := uint64(binary.LittleEndian.Uint32(p)) * (1<<32 + 1)
		row := e.src4[y*stride:][:16]
		binary.LittleEndian.PutUint64(row, v)
		binary.LittleEndian.PutUint64(row[8:], v)
	}
}

func copy4x4(dst, src []byte) {
	_ = dst[3*stride+3]
	_ = src[3*stride+3]
	*(*[4]byte)(dst[0:]) = [4]byte(src[0:])
	*(*[4]byte)(dst[stride:]) = [4]byte(src[stride:])
	*(*[4]byte)(dst[2*stride:]) = [4]byte(src[2*stride:])
	*(*[4]byte)(dst[3*stride:]) = [4]byte(src[3*stride:])
}

// choose4 tries individual modes for the 4x4 blocks, and keeps them if that
// beats the 16x16 mode in e.score.
func (e *mbEncoder) choose4() {
	seg, s := e.seg, e.trial
	if e.maxI4Bits == 0 || 211*seg.lambdaMode >= e.score.score || (e.score.distortion == 0 && e.score.nz&(1<<24|0xffff) == 0) {
		return
	}
	if e.opts.Effort == EffortDefault && e.score.distortion <= 2*seg.minDistortion && bits.OnesCount32(e.score.nz&0xffff) <= 2 {
		return
	}
	if e.opts.Effort == EffortBest && e.score.distortion <= seg.minDistortion && e.score.nz&0xffff == 0 {
		return
	}
	s.distortion, s.texture, s.rate, s.nz = 0, 0, 0, 0
	s.header = 211 // cost of choosing 4x4 modes
	s.update(seg.lambdaMode)
	headerBits := 0
	top, left := e.topInCtx[e.x], e.leftCtx
	pred, cand, rec := e.pred[predI4:], e.rec4[4*stride:], e.rec4[:4*stride]
	e.startI4()

	if e.opts.Effort == EffortDefault {
		for i := range 16 {
			e.loadI4(i)
			modeCosts := e.modeCostsI4(i, &s.modes)
			t, l := &top[i&3], &left[i>>2]
			ctx := int(*t + *l)

			srcTex := e.mb.texture[i]
			modes, predSSE, single := e.promisingModes2Default(pred, e.border.block(i), modeCosts)
			if single {
				mode := modes[0]
				p := pred[mode>>3*4*stride+mode&7*4:]
				var c, lv block
				dsp.ForwardDCT(e.src4[:], p, &c)
				mask := dsp.Quantize(&c, &lv, &seg.y1)
				r := rec[:4*stride]
				copy4x4(r, p)
				var sseVal int32
				if mask == 0 {
					sseVal = predSSE[0]
				} else {
					if mask == 1 {
						dsp.AddDC(r, (int(c[0])+4)>>3)
					} else {
						dsp.InverseDCT(r, &c)
					}
					var sse2 [2]int32
					dsp.SSE2(e.src4[:], r, &sse2)
					sseVal = sse2[0]
				}
				var tex2 [2]int32
				dsp.Texture2(r, &tex2)
				tex := int32((seg.lambdaTexture*textureLoss(tex2[0], srcTex) + 128) >> 8)
				rate := 0
				if mode > 0 && bits.OnesCount16(mask&^1) <= flatLimitI4 {
					rate = flatPenalty
				}
				rate += e.blockCostFull(typeI4, 0, ctx, &lv, mask)
				nz := min(mask, 1)
				s.distortion += int64(sseVal)
				s.texture += int64(tex)
				s.header += int64(modeCosts[mode])
				s.rate += int64(rate)
				s.nz |= uint32(nz) << i
				s.update(seg.lambdaMode)
				headerBits += int(modeCosts[mode])
				if s.score >= e.score.score || headerBits > e.maxI4Bits {
					return
				}
				s.modes[i] = uint8(mode)
				s.luma[i>>2][i&3] = lv
				s.lumaMask[i>>2] = s.lumaMask[i>>2]&^(0xffff<<(16*(i&3))) | uint64(mask)<<(16*(i&3))
				copy4x4(e.tmp[4*(i>>2)*stride+4*(i&3):], r)
				e.border.update(i, r)
				*t, *l = uint8(nz), uint8(nz)
				continue
			}
			for k, mode := range modes {
				copy4x4(cand[4*k:], pred[mode>>3*4*stride+mode&7*4:])
			}
			c2 := (*[2]block)(e.coeffs[:2])
			lv2 := (*[2]block)(e.levels[:2])
			var sse, texture [2]int32
			var scores [2]int64
			dsp.ForwardDCT2(e.src4[:], cand, c2)
			masks := dsp.Quantize2(c2, lv2, &seg.y1)
			if masks == 0 {
				copy4x4(rec, cand)
				copy4x4(rec[4:], cand[4:])
				sse = predSSE
			} else {
				dsp.InverseDCT2(cand, c2, rec)
				dsp.SSE2(e.src4[:], rec, &sse)
			}
			dsp.Texture2(rec, &texture)
			first := 0
			for k, mode := range modes {
				texture[k] = int32((seg.lambdaTexture*textureLoss(texture[k], srcTex) + 128) >> 8)
				scores[k] = 256*int64(sse[k]+texture[k]) + int64(modeCosts[mode])*seg.lambdaI4
				if scores[k] < scores[first] {
					first = k
				}
			}
			second := 1 - first
			maskFirst := uint16(masks >> (16 * first))
			bestRate := 0
			if modes[first] > 0 && bits.OnesCount16(maskFirst&^1) <= flatLimitI4 {
				bestRate = flatPenalty
			}
			bestRate += e.blockCostFull(typeI4, 0, ctx, &lv2[first], maskFirst)
			best := first
			bestScore := scores[first] + int64(bestRate)*seg.lambdaI4
			if scores[second] < bestScore {
				limit := int((bestScore - scores[second]) / seg.lambdaI4)
				maskSecond := uint16(masks >> (16 * second))
				rate := 0
				if modes[second] > 0 && bits.OnesCount16(maskSecond&^1) <= flatLimitI4 {
					rate = flatPenalty
				}
				rate += e.blockCost(typeI4, 0, ctx, &lv2[second], maskSecond, limit-rate)
				if score := scores[second] + int64(rate)*seg.lambdaI4; score < bestScore {
					best, bestScore, bestRate = second, score, rate
				}
			}
			mode := modes[best]
			mask := uint16(masks >> (16 * best))
			nz := min(mask, 1)
			s.distortion += int64(sse[best])
			s.texture += int64(texture[best])
			s.header += int64(modeCosts[mode])
			s.rate += int64(bestRate)
			s.nz |= uint32(nz) << i
			s.update(seg.lambdaMode)
			headerBits += int(modeCosts[mode])
			if s.score >= e.score.score || headerBits > e.maxI4Bits {
				return
			}
			s.modes[i] = uint8(mode)
			s.luma[i>>2][i&3] = lv2[best]
			s.lumaMask[i>>2] = s.lumaMask[i>>2]&^(0xffff<<(16*(i&3))) | uint64(mask)<<(16*(i&3))
			r := rec[4*best:]
			copy4x4(e.tmp[4*(i>>2)*stride+4*(i&3):], r)
			e.border.update(i, r)
			*t, *l = uint8(nz), uint8(nz)
		}
		e.score, e.trial = s, e.score
		e.swapOut()
		e.mb.is4x4 = true
		e.mb.modes = s.modes
		return
	}

	// EffortBest two-stage 4x4 search:
	// Stage 1 evaluates the top-2 or top-4 prediction modes (dynamically
	// choosing 2 when the 3rd mode trails clearly) in one SIMD batch with exact
	// post-quantization RD scoring.
	// Stage 2 runs trellis on the RD winner (and runner-up when close) using
	// the already-computed DCT coefficients, keeping whichever achieves the
	// lowest pixel-domain RD score.
	var trecBuf, bestTrellisRec [4 * stride]byte
	var rawCoeffs [4]block
	for i := range 16 {
		e.loadI4(i)
		modeCosts := e.modeCostsI4(i, &s.modes)
		t, l := &top[i&3], &left[i>>2]
		ctx := int(*t + *l)

		srcTex := e.mb.texture[i]
		modes, predSSE, count := e.promisingModes4(pred, e.border.block(i), modeCosts)
		c4, lv4 := &e.coeffs, &e.levels
		var masks uint64
		var sse, texture [4]int32
		var baseScores, fullScores [4]int64
		var rates [4]int
		var r0, r1 int

		if count == 2 {
			copy4x4(cand, pred[modes[0]>>3*4*stride+modes[0]&7*4:])
			copy4x4(cand[4:], pred[modes[1]>>3*4*stride+modes[1]&7*4:])
			raw2 := (*[2]block)(rawCoeffs[:2])
			c2 := (*[2]block)(c4[:2])
			lv2 := (*[2]block)(lv4[:2])
			dsp.ForwardDCT2(e.src4[:], cand, raw2)
			*c2 = *raw2
			masks = uint64(dsp.Quantize2(c2, lv2, &seg.y1))
			if masks == 0 {
				copy4x4(rec, cand)
				copy4x4(rec[4:], cand[4:])
				sse[0], sse[1] = predSSE[0], predSSE[1]
			} else {
				dsp.InverseDCT2(cand, c2, rec)
				dsp.SSE2(e.src4[:], rec, (*[2]int32)(sse[:2]))
			}
			dsp.Texture2(rec, (*[2]int32)(texture[:2]))
			for k := range 2 {
				mode := modes[k]
				texture[k] = int32((seg.lambdaTexture*textureLoss(texture[k], srcTex) + 128) >> 8)
				baseScores[k] = 256*int64(sse[k]+texture[k]) + int64(modeCosts[mode])*seg.lambdaI4
				mk := uint16(masks >> (16 * k))
				rt := 0
				if mode > 0 && bits.OnesCount16(mk&^1) <= flatLimitI4 {
					rt = flatPenalty
				}
				rt += e.blockCostFull(typeI4, 0, ctx, &lv4[k], mk)
				rates[k] = rt
				fullScores[k] = baseScores[k] + int64(rt)*seg.lambdaI4
			}
			r0, r1 = 0, 1
			if fullScores[1] < fullScores[0] {
				r0, r1 = 1, 0
			}
		} else {
			for k, mode := range modes {
				copy4x4(cand[4*k:], pred[mode>>3*4*stride+mode&7*4:])
			}
			dsp.ForwardDCT4(e.src4[:], cand, &rawCoeffs)
			*c4 = rawCoeffs
			masks = dsp.Quantize4(c4, lv4, &seg.y1)
			if masks == 0 {
				copyRow4(rec, cand)
				sse = predSSE
			} else {
				dsp.InverseDCT4(cand, c4, rec)
				dsp.SSE4(e.src4[:], rec, &sse)
			}
			dsp.Texture4(rec, &texture)
			// Rank all 4 candidates by base score in registers, then evaluate
			// exact rates with early-exit bounds so modes that cannot reach
			// top-2 skip blockCost.
			for k, mode := range modes {
				texture[k] = int32((seg.lambdaTexture*textureLoss(texture[k], srcTex) + 128) >> 8)
				baseScores[k] = 256*int64(sse[k]+texture[k]) + int64(modeCosts[mode])*seg.lambdaI4
			}
			bk0 := baseScores[0]<<2 | 0
			bk1 := baseScores[1]<<2 | 1
			bk2 := baseScores[2]<<2 | 2
			bk3 := baseScores[3]<<2 | 3
			if bk1 < bk0 {
				bk0, bk1 = bk1, bk0
			}
			if bk3 < bk2 {
				bk2, bk3 = bk3, bk2
			}
			if bk2 < bk0 {
				bk0, bk2 = bk2, bk0
			}
			if bk3 < bk1 {
				bk1, bk3 = bk3, bk1
			}
			if bk2 < bk1 {
				bk1, bk2 = bk2, bk1
			}
			ord := [4]int{int(bk0 & 3), int(bk1 & 3), int(bk2 & 3), int(bk3 & 3)}
			r0, r1 = ord[0], ord[1]
			for idx, k := range ord {
				mode := modes[k]
				mk := uint16(masks >> (16 * k))
				rt := 0
				if mode > 0 && bits.OnesCount16(mk&^1) <= flatLimitI4 {
					rt = flatPenalty
				}
				if idx < 2 {
					rt += e.blockCostFull(typeI4, 0, ctx, &lv4[k], mk)
					rates[k] = rt
					fullScores[k] = baseScores[k] + int64(rt)*seg.lambdaI4
					if idx == 1 && (fullScores[r1] < fullScores[r0] || (fullScores[r1] == fullScores[r0] && r1 < r0)) {
						r0, r1 = r1, r0
					}
					continue
				}
				ceil := fullScores[r1]
				if k < r1 {
					ceil++
				}
				if baseScores[k]+int64(rt)*seg.lambdaI4 >= ceil {
					fullScores[k] = maxScore
					continue
				}
				lim := int((ceil - 1 - baseScores[k]) / seg.lambdaI4)
				rt += e.blockCost(typeI4, 0, ctx, &lv4[k], mk, lim-rt)
				rates[k] = rt
				sc := baseScores[k] + int64(rt)*seg.lambdaI4
				fullScores[k] = sc
				if sc < ceil {
					if sc < fullScores[r0] || (sc == fullScores[r0] && k < r0) {
						r1, r0 = r0, k
					} else {
						r1 = k
					}
				}
			}
		}

		// Start with the Stage-1 RD winner; refine r0 (and r1 if close) via trellis.
		bestMode := modes[r0]
		bestMask := uint16(masks >> (16 * r0))
		bestLevels := lv4[r0]
		bestSSE := sse[r0]
		bestTex := texture[r0]
		bestRate := rates[r0]
		bestScore := fullScores[r0]
		bestRec := rec[4*r0:]

		evalTrellis := func(k int) {
			mode := modes[k]
			tc := rawCoeffs[k]
			var tlv block
			tm := e.trellis(&tc, &tlv, ctx, typeI4, &seg.y1, seg.trellisI4)
			if tm == uint16(masks>>(16*k)) && tlv == lv4[k] {
				return
			}
			p := cand[4*k:]
			copy4x4(trecBuf[:], p)
			if tm == 1 {
				dsp.AddDC(trecBuf[:], (int(tc[0])+4)>>3)
			} else if tm != 0 {
				dsp.InverseDCT(trecBuf[:], &tc)
			}
			var tsse2, ttex2 [2]int32
			dsp.SSE2(e.src4[:], trecBuf[:], &tsse2)
			dsp.Texture2(trecBuf[:], &ttex2)
			ttex := int32((seg.lambdaTexture*textureLoss(ttex2[0], srcTex) + 128) >> 8)
			trt := 0
			if mode > 0 && bits.OnesCount16(tm&^1) <= flatLimitI4 {
				trt = flatPenalty
			}
			trt += e.blockCostFull(typeI4, 0, ctx, &tlv, tm)
			tsc := 256*int64(tsse2[0]+ttex) + int64(int(modeCosts[mode])+trt)*seg.lambdaI4
			if tsc < bestScore {
				bestMode, bestMask, bestLevels = mode, tm, tlv
				bestSSE, bestTex, bestRate, bestScore = tsse2[0], ttex, trt, tsc
				copy4x4(bestTrellisRec[:], trecBuf[:])
				bestRec = bestTrellisRec[:]
			}
		}

		evalTrellis(r0)
		if fullScores[r1] < bestScore+bestScore>>4+4096 {
			evalTrellis(r1)
		}

		nz := min(bestMask, 1)
		s.distortion += int64(bestSSE)
		s.texture += int64(bestTex)
		s.header += int64(modeCosts[bestMode])
		s.rate += int64(bestRate)
		s.nz |= uint32(nz) << i
		s.update(seg.lambdaMode)
		headerBits += int(modeCosts[bestMode])
		if s.score >= e.score.score || headerBits > e.maxI4Bits {
			return
		}
		s.modes[i] = uint8(bestMode)
		s.luma[i>>2][i&3] = bestLevels
		s.lumaMask[i>>2] = s.lumaMask[i>>2]&^(0xffff<<(16*(i&3))) | uint64(bestMask)<<(16*(i&3))
		copy4x4(e.tmp[4*(i>>2)*stride+4*(i&3):], bestRec)
		e.border.update(i, bestRec)
		*t, *l = uint8(nz), uint8(nz)
	}
	e.score, e.trial = s, e.score
	e.swapOut()
	e.mb.is4x4 = true
	e.mb.modes = s.modes
}

// promisingModes2Default evaluates the four basic 4x4 modes first and skips
// the diagonal predictions and SSE evaluations when one of the basic modes
// matches closely.
func (e *mbEncoder) promisingModes2Default(pred []byte, border *[16]byte, modeCosts *[10]uint16) (best [2]int, predSSE [2]int32, single bool) {
	dsp.PredictBasic4(pred, border)
	var sse [3][4]int32
	dsp.SSE4(e.src4[:], pred, &sse[0])
	k0, k1 := int64(maxScore), int64(maxScore)
	lambda := e.seg.lambdaI4
	minSSE := sse[0][0]
	for mode := range 4 {
		if sse[0][mode] < minSSE {
			minSSE = sse[0][mode]
		}
		key := (256*int64(sse[0][mode])+int64(modeCosts[mode])*lambda)<<4 | int64(mode)
		if key < k1 {
			if key < k0 {
				k1, k0 = k0, key
			} else {
				k1 = key
			}
		}
	}
	if minSSE <= 32 {
		m0, m1 := int(k0&15), int(k1&15)
		s0, s1 := k0>>4, k1>>4
		return [2]int{m0, m1}, [2]int32{sse[0][m0], sse[0][m1]}, s1 > s0+s0>>2+4096
	}
	dsp.PredictDiag4(pred, border)
	dsp.SSE4(e.src4[:], pred[16:], &sse[1])
	dsp.SSE2(e.src4[:], pred[4*stride:], (*[2]int32)(sse[2][:2]))
	for mode := 4; mode < numModesI4; mode++ {
		key := (256*int64(sse[mode>>2][mode&3])+int64(modeCosts[mode])*lambda)<<4 | int64(mode)
		if key < k1 {
			if key < k0 {
				k1, k0 = k0, key
			} else {
				k1 = key
			}
		}
	}
	m0, m1 := int(k0&15), int(k1&15)
	s0, s1 := k0>>4, k1>>4
	return [2]int{m0, m1}, [2]int32{sse[m0>>2][m0&3], sse[m1>>2][m1&3]}, s1 > s0+s0>>2+8192
}

// promisingModes4 returns the top 4 (or 2, when the 3rd trails clearly) 4x4
// modes whose predictions come closest to the source, weighted by mode header
// cost, along with their prediction SSEs.
func (e *mbEncoder) promisingModes4(pred []byte, border *[16]byte, modeCosts *[10]uint16) ([4]int, [4]int32, int) {
	dsp.PredictBasic4(pred, border)
	var sse [3][4]int32
	dsp.SSE4(e.src4[:], pred, &sse[0])
	lambda := e.seg.lambdaI4
	k0 := (256*int64(sse[0][0]) + int64(modeCosts[0])*lambda) << 4
	k1 := (256*int64(sse[0][1])+int64(modeCosts[1])*lambda)<<4 | 1
	k2 := (256*int64(sse[0][2])+int64(modeCosts[2])*lambda)<<4 | 2
	k3 := (256*int64(sse[0][3])+int64(modeCosts[3])*lambda)<<4 | 3
	if k1 < k0 {
		k0, k1 = k1, k0
	}
	if k3 < k2 {
		k2, k3 = k3, k2
	}
	if k2 < k0 {
		k0, k2 = k2, k0
	}
	if k3 < k1 {
		k1, k3 = k3, k1
	}
	if k2 < k1 {
		k1, k2 = k2, k1
	}
	minSSE := min(min(sse[0][0], sse[0][1]), min(sse[0][2], sse[0][3]))
	if minSSE > 24 {
		dsp.PredictDiag4(pred, border)
		dsp.SSE4(e.src4[:], pred[16:], &sse[1])
		dsp.SSE2(e.src4[:], pred[4*stride:], (*[2]int32)(sse[2][:2]))
		for mode := 4; mode < numModesI4; mode++ {
			key := (256*int64(sse[mode>>2][mode&3])+int64(modeCosts[mode])*lambda)<<4 | int64(mode)
			if key < k3 {
				k3 = key
				if k3 < k2 {
					k2, k3 = k3, k2
					if k2 < k1 {
						k1, k2 = k2, k1
						if k1 < k0 {
							k0, k1 = k1, k0
						}
					}
				}
			}
		}
	}
	m0, m1, m2, m3 := int(k0&15), int(k1&15), int(k2&15), int(k3&15)
	s0, s2 := k0>>4, k2>>4
	count := 4
	if s2 > s0+s0+32768 {
		count = 2
	}
	return [4]int{m0, m1, m2, m3}, [4]int32{sse[m0>>2][m0&3], sse[m1>>2][m1&3], sse[m2>>2][m2&3], sse[m3>>2][m3&3]}, count
}

func (e *mbEncoder) chooseChroma() {
	seg, s := e.seg, e.trial
	var bestLevels [2][4]block
	var bestMask [2]uint64
	var bestErr [2][3]int8
	var bestNZ uint32
	best := int64(maxScore)
	src := e.src[offU:]
	var order [numModes]int
	var predErr [numModes]int
	exact := -1
	for mode := range e.numModes {
		d := dsp.SSE16(src, e.pred[predC[mode]:], 8)
		predErr[mode] = d
		order[mode] = mode
		if d == 0 && exact < 0 {
			exact = mode
		}
	}
	if exact < 0 {
		for i := 1; i < e.numModes; i++ {
			m := order[i]
			d := predErr[m]
			j := i - 1
			for ; j >= 0 && predErr[order[j]] > d; j-- {
				order[j+1] = order[j]
			}
			order[j+1] = m
		}
	}
	bestPred := predErr[order[0]]
	for idx, mode := range order[:e.numModes] {
		if exact >= 0 && mode != exact {
			continue
		}
		if exact < 0 && e.opts.Effort == EffortDefault && idx >= 1 && predErr[mode] > bestPred+bestPred>>1+1024 {
			break
		}
		if exact < 0 && e.opts.Effort == EffortBest && idx >= 1 && predErr[mode] > bestPred+bestPred+2048 {
			break
		}
		e.codeChroma(s, mode, e.tmp[:])
		if s.nz == 0 {
			s.distortion = int64(predErr[mode])
		} else {
			s.distortion = int64(dsp.SSE16(src, e.tmp[offU:], 8))
		}
		s.texture = 0
		s.header = int64(modeCostsUV[mode])
		s.rate = 0
		if s.update(seg.lambdaUV); s.score >= best {
			continue
		}
		s.rate = int64(e.costChroma(s))
		if mode > 0 {
			n := 0
			for _, m := range s.chromaMask {
				n += bits.OnesCount64(m & acMask)
			}
			if n <= flatLimitUV {
				s.rate += 8 * flatPenalty
			}
		}
		s.update(seg.lambdaUV)
		if s.score < best {
			best = s.score
			bestLevels, bestMask, bestErr, bestNZ = s.chroma, s.chromaMask, s.chromaErr, s.nz
			e.mb.modeUV = uint8(mode)
			copyChroma(e.out[:], e.tmp[:])
		}
	}
	e.score.chroma, e.score.chromaMask, e.score.chromaErr = bestLevels, bestMask, bestErr
	e.score.nz |= bestNZ
	e.diffuse()
}

func copyChroma(dst, src []byte) {
	for y := 0; y < 8; y++ {
		*(*[16]byte)(dst[y*stride+offU:]) = [16]byte(src[y*stride+offU:])
	}
}

func (e *mbEncoder) costChroma(s *modeScore) int {
	top, left := e.topInCtx[e.x], e.leftCtx
	cost := 0
	for c := 0; c < 4; c += 2 {
		for y := 0; y < 2; y++ {
			for x := 0; x < 2; x++ {
				cost += e.contextCost(typeChroma, 0, &top[4+c+x], &left[4+c+y], &s.chroma[y][c+x], uint16(s.chromaMask[y]>>(16*(c+x))))
			}
		}
	}
	return cost
}

// codeChroma quantizes and reconstructs both chroma blocks.
func (e *mbEncoder) codeChroma(s *modeScore, mode int, dst []byte) {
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
		s.chromaMask[y] = dsp.Quantize4(&c[y], &s.chroma[y], m)
		s.nz |= blockBits(s.chromaMask[y]) << (16 + 4*y)
	}
	for y := range c {
		o := 4 * y * stride
		if s.chromaMask[y] == 0 {
			copyRow4(dst[o+offU:], pred[o:])
			continue
		}
		dsp.InverseDCT4(pred[o:], &c[y], dst[o+offU:])
	}
}

// correctDC spreads the quantization error of the chroma DC coefficients to
// the neighboring blocks, against banding in smooth gradients.
func (e *mbEncoder) correctDC(c *[2][4]block, s *modeScore) {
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
		top, left := &e.topInErr[e.x][p], &e.leftErr[p]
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
func (e *mbEncoder) diffuse() {
	for p, err := range e.score.chromaErr {
		top, left := &e.topOutErr[e.x][p], &e.leftErr[p]
		left[0] = err[0]
		left[1] = int8(3 * int(err[2]) >> 2)
		top[0] = err[1]
		top[1] = err[2] - left[1]
	}
}

// chooseByError picks the modes whose prediction is closest to the source.
func (e *mbEncoder) chooseByError() {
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
	try4 := e.maxI4Bits > 0 && best16 > seg.penaltyI4*20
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
		score, headerBits := seg.penaltyI4, 0
		pred := e.pred[predI4:]
		e.startI4()
		for i := range 16 {
			e.loadI4(i)
			border := e.border.block(i)
			dsp.PredictBasic4(pred, border)
			modeCosts := e.modeCostsI4(i, &s.modes)
			best, bestMode := int64(maxScore), 0
			var sse [3][4]int32
			dsp.SSE4(e.src4[:], pred, &sse[0])
			minSSE := sse[0][0]
			for mode := range 4 {
				if sse[0][mode] < minSSE {
					minSSE = sse[0][mode]
				}
				if v := 256*int64(sse[0][mode]) + int64(modeCosts[mode])*lambdaI4; v < best {
					best, bestMode = v, mode
				}
			}
			if minSSE > 160 {
				dsp.PredictDiag4(pred, border)
				dsp.SSE4(e.src4[:], pred[16:], &sse[1])
				dsp.SSE2(e.src4[:], pred[4*stride:], (*[2]int32)(sse[2][:2]))
				for mode := 4; mode < 10; mode++ {
					if v := 256*int64(sse[mode>>2][mode&3]) + int64(modeCosts[mode])*lambdaI4; v < best {
						best, bestMode = v, mode
					}
				}
			}
			headerBits += int(modeCosts[bestMode])
			score += best
			if score >= best16 || headerBits > e.maxI4Bits {
				is4x4 = false
				break
			}
			s.modes[i] = uint8(bestMode)
			p := pred[bestMode>>3*4*stride+bestMode&7*4:]
			var c, lv block
			dsp.ForwardDCT(e.src4[:], p, &c)
			mask := uint64(dsp.Quantize(&c, &lv, &seg.y1))
			r := e.out[4*(i>>2)*stride+4*(i&3):]
			copy4x4(r, p)
			if mask == 1 {
				dsp.AddDC(r, (int(c[0])+4)>>3)
			} else if mask != 0 {
				dsp.InverseDCT(r, &c)
			}
			s.nz |= uint32(min(mask, 1)) << i
			s.lumaMask[i>>2] = s.lumaMask[i>>2]&^(0xffff<<(16*(i&3))) | mask<<(16*(i&3))
			s.luma[i>>2][i&3] = lv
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
