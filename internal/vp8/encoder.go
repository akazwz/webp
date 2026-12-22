// Package vp8 encodes and decodes VP8 key frames, the payload of lossy WebP.
//
// The bitstream is defined by RFC 6386. The encoder's rate-distortion search,
// its constants and its cost tables follow libwebp.
package vp8

import (
	"errors"
	"math/bits"

	"github.com/akazwz/webp/internal/dsp"
)

// MaxDimension is the largest width or height a VP8 frame can have.
const MaxDimension = 1<<14 - 1

// Effort selects how much work the encoder does to shrink the output.
type Effort int

const (
	EffortFast    Effort = iota // choose modes by prediction error only
	EffortDefault               // weigh distortion against coded size
	EffortBest                  // also optimize every quantized level
)

// Options configures Encode.
type Options struct {
	Quality float64 // 0 to 100
	Effort  Effort
}

// A Picture is a frame in 4:2:0 format with BT.601 limited range samples. The
// planes cover whole macroblocks: Stride() and Stride()/2 bytes per row.
type Picture struct {
	Width, Height int
	Y, U, V       []byte
}

// NewPicture allocates the planes of a picture.
func NewPicture(width, height int) *Picture {
	p := &Picture{Width: width, Height: height}
	n := 256 * p.mbW() * p.mbH()
	buf := make([]byte, n+n/2)
	p.Y, p.U, p.V = buf[:n:n], buf[n:n+n/4:n+n/4], buf[n+n/4:]
	return p
}

// Stride returns the distance between luma rows.
func (p *Picture) Stride() int { return 16 * p.mbW() }

func (p *Picture) mbW() int { return (p.Width + 15) >> 4 }
func (p *Picture) mbH() int { return (p.Height + 15) >> 4 }

// Extend fills the samples beyond the picture with the nearest ones.
func (p *Picture) Extend() {
	extend := func(plane []byte, stride, w, h int) {
		for y := 0; y < h; y++ {
			row := plane[y*stride:][:stride]
			for x := w; x < stride; x++ {
				row[x] = row[w-1]
			}
		}
		for y := h * stride; y < len(plane); y += stride {
			copy(plane[y:y+stride], plane[y-stride:y])
		}
	}
	extend(p.Y, p.Stride(), p.Width, p.Height)
	extend(p.U, p.Stride()/2, (p.Width+1)/2, (p.Height+1)/2)
	extend(p.V, p.Stride()/2, (p.Width+1)/2, (p.Height+1)/2)
}

var errPartitionSize = errors.New("vp8: picture too large to encode")

type block = dsp.Block

// macroblock holds what the first partition needs to know.
type macroblock struct {
	modes   [16]uint8 // 4x4 modes, or 16 copies of the 16x16 mode
	modeUV  uint8
	segment uint8
	alpha   uint8 // susceptibility to compression, during analysis
	is4x4   bool
	skip    bool // all levels are zero
}

// contexts tells for the 4 luma, 2 U and 2 V blocks on one side of a
// macroblock, and for its luma DC block, whether they had non-zero levels.
type contexts [9]uint8

const contextDC = 8

type encoder struct {
	pic      *Picture
	opts     Options
	mbW, mbH int
	mbs      []macroblock

	segments    [4]segment
	numSegments int
	alphaUV     int
	dqUVDC      int
	dqUVAC      int
	filterLevel int

	probs   coeffProbs
	costs   costTables
	byPos   [4][16]*[3]levelCosts // costs for each position
	tokens  tokenBuffer
	numSkip int

	// Limits on the size of the first partition, and thereby on the choice of
	// modes: the cost of 4x4 modes per macroblock, and the 16x16 modes to try.
	maxPartition int
	maxI4Bits    int
	numModes     int

	// State of the current macroblock.
	x, y             int
	mb               *macroblock
	seg              *segment
	topY, topU, topV []byte // samples above, for the whole row
	leftY            [17]byte
	leftU, leftV     [9]byte // the corner, then the samples to the left
	topCtx           []contexts
	leftCtx          contexts
	topErr           [][2][2]int8 // chroma DC quantization errors
	leftErr          [2][2]int8
	topModes         []uint8
	leftModes        [4]uint8

	src    [workLen]byte
	src4   [4 * stride]byte // the current 4x4 block, four times
	pred   [predLen]byte
	rec4   [8 * stride]byte // reconstructions of the 4x4 modes, then predictions
	coeffs [4]block         // of the 4x4 modes
	levels [4]block
	out    *[workLen]byte // best reconstruction
	tmp    *[workLen]byte
	border i4Border
	score  *modeScore
	trial  *modeScore
}

// Encode returns the VP8 frame of a picture whose borders are extended.
func Encode(p *Picture, opts Options) ([]byte, error) {
	return newEncoder(p, opts).encode()
}

// encode retries with fewer choices if the modes overflow the first partition,
// which happens for huge pictures only.
func (e *encoder) encode() ([]byte, error) {
	e.analyze()
	for {
		e.setQuality()
		e.encodeFrame()
		data, ok := e.assemble()
		switch {
		case ok:
			return data, nil
		case e.maxI4Bits > 0:
			e.maxI4Bits /= 4
			if e.maxI4Bits < 256 {
				e.maxI4Bits = 0
			}
		case e.numModes > 1:
			// With a single mode and without segments and skipping, a
			// macroblock takes less than four bits. That always fits.
			e.numModes, e.numSegments = 1, 1
			for i := range e.mbs {
				e.mbs[i].segment = 0
			}
		default:
			return nil, errPartitionSize
		}
	}
}

func newEncoder(p *Picture, opts Options) *encoder {
	w, h := p.mbW(), p.mbH()
	e := &encoder{
		pic: p, opts: opts, mbW: w, mbH: h,
		mbs:         make([]macroblock, w*h),
		numSegments: 4,
		// Leave some room for everything but the 4x4 modes.
		maxPartition: 1<<19 - 1,
		maxI4Bits:    min(256*16*16, 256*510*8*1024/(w*h)),
		numModes:     numModes,
		topY:         make([]byte, 16*w),
		topU:         make([]byte, 8*w),
		topV:         make([]byte, 8*w),
		topCtx:       make([]contexts, w),
		topErr:       make([][2][2]int8, w),
		topModes:     make([]uint8, 4*w),
		out:          new([workLen]byte),
		tmp:          new([workLen]byte),
		score:        new(modeScore),
		trial:        new(modeScore),
	}
	for typ := range e.byPos {
		for n := range e.byPos[typ] {
			e.byPos[typ][n] = &e.costs[typ][bands[n]]
		}
	}
	return e
}

// encodeFrame chooses the modes and levels of all macroblocks and records the
// tokens. Probabilities adapt along the way so that costs stay realistic.
func (e *encoder) encodeFrame() {
	e.probs = defaultCoeffProbs
	e.costs.update(&e.probs)
	e.tokens.reset()
	e.numSkip = 0
	clear(e.topCtx)
	clear(e.topErr)
	clear(e.topModes)

	refresh := max(e.mbW*e.mbH/8, 96)
	countdown := refresh
	for e.y = 0; e.y < e.mbH; e.y++ {
		e.startRow()
		for e.x = 0; e.x < e.mbW; e.x++ {
			if countdown == 0 {
				e.tokens.optimizeProbs(&e.probs)
				e.costs.update(&e.probs)
				countdown = refresh
			}
			countdown--
			e.load()
			e.chooseModes()
			e.record()
			e.saveBorders()
		}
	}
	e.tokens.optimizeProbs(&e.probs)
	e.adjustFilter()
}

func (e *encoder) startRow() {
	corner := byte(129)
	if e.y == 0 {
		corner = 127
	}
	for i := range e.leftY {
		e.leftY[i] = 129
	}
	for i := range e.leftU {
		e.leftU[i], e.leftV[i] = 129, 129
	}
	e.leftY[0], e.leftU[0], e.leftV[0] = corner, corner, corner
	e.leftCtx = contexts{}
	e.leftErr = [2][2]int8{}
	e.leftModes = [4]uint8{}
}

// load copies the current macroblock into the work buffer.
func (e *encoder) load() {
	e.mb = &e.mbs[e.y*e.mbW+e.x]
	e.seg = &e.segments[e.mb.segment]
	s := 16 * e.mbW
	o := 16 * (e.y*s + e.x)
	for y := 0; y < 16; y++ {
		*(*[16]byte)(e.src[y*stride:]) = [16]byte(e.pic.Y[o+y*s:])
	}
	s /= 2
	o = 8 * (e.y*s + e.x)
	for y := 0; y < 8; y++ {
		*(*[8]byte)(e.src[y*stride+offU:]) = [8]byte(e.pic.U[o+y*s:])
		*(*[8]byte)(e.src[y*stride+offV:]) = [8]byte(e.pic.V[o+y*s:])
	}
}

func (e *encoder) saveBorders() {
	topY, topU, topV := e.topY[16*e.x:][:16], e.topU[8*e.x:][:8], e.topV[8*e.x:][:8]
	if e.y == 0 {
		e.leftY[0], e.leftU[0], e.leftV[0] = 127, 127, 127
	} else {
		e.leftY[0], e.leftU[0], e.leftV[0] = topY[15], topU[7], topV[7]
	}
	for y := 0; y < 16; y++ {
		e.leftY[1+y] = e.out[y*stride+15]
	}
	for y := 0; y < 8; y++ {
		e.leftU[1+y] = e.out[y*stride+offU+7]
		e.leftV[1+y] = e.out[y*stride+offV+7]
	}
	copy(topY, e.out[15*stride:])
	copy(topU, e.out[7*stride+offU:])
	copy(topV, e.out[7*stride+offV:])

	copy(e.topModes[4*e.x:][:4], e.mb.modes[12:])
	for y := range e.leftModes {
		e.leftModes[y] = e.mb.modes[4*y+3]
	}
}

// neighbors returns the samples around the current macroblock, or nil outside
// the picture.
func (e *encoder) neighbors() (topY, topU, topV, leftY, leftU, leftV []byte) {
	if e.y > 0 {
		topY, topU, topV = e.topY[16*e.x:][:16], e.topU[8*e.x:][:8], e.topV[8*e.x:][:8]
	}
	if e.x > 0 {
		leftY, leftU, leftV = e.leftY[1:], e.leftU[1:], e.leftV[1:]
	}
	return
}

// predictLuma writes the predictions of the first 16x16 modes.
func (e *encoder) predictLuma(modes int) {
	topY, _, _, leftY, _, _ := e.neighbors()
	for mode, o := range pred16[:modes] {
		predictMode(e.pred[o:], topY, leftY, e.leftY[0], 16, mode)
	}
}

func (e *encoder) predictChroma(modes int) {
	_, topU, topV, _, leftU, leftV := e.neighbors()
	for mode, o := range predC[:modes] {
		predictMode(e.pred[o:], topU, leftU, e.leftU[0], 8, mode)
		predictMode(e.pred[o+8:], topV, leftV, e.leftV[0], 8, mode)
	}
}

// record emits the tokens of the current macroblock. A macroblock without any
// level is only flagged, which leaves the same contexts as coding its zeros.
func (e *encoder) record() {
	s, mb := e.score, e.mb
	top, left := &e.topCtx[e.x], &e.leftCtx
	mb.skip = s.nz == 0 && e.numModes > 1
	if mb.skip {
		e.numSkip++
		dcTop, dcLeft := top[contextDC], left[contextDC]
		*top, *left = contexts{}, contexts{}
		if mb.is4x4 {
			top[contextDC], left[contextDC] = dcTop, dcLeft
		}
		return
	}
	e.tokens.reserve(25 * maxTokensPerBlock)
	add := func(typ, first int, t, l *uint8, levels *block, nonZero uint16) {
		last := bits.Len16(nonZero) - 1
		e.tokens.addBlock(typ, first, int(*t+*l), levels, last)
		nz := uint8(0)
		if last >= first {
			nz = 1
		}
		*t, *l = nz, nz
	}
	typ, first := typeI4, 0
	if !mb.is4x4 {
		add(typeI16DC, 0, &top[contextDC], &left[contextDC], &s.dc, s.dcMask)
		typ, first = typeI16AC, 1
	}
	for y := range s.luma {
		for x := range s.luma[y] {
			add(typ, first, &top[x], &left[y], &s.luma[y][x], uint16(s.lumaMask[y]>>(16*x)))
		}
	}
	for c := 0; c < 4; c += 2 {
		for y := 0; y < 2; y++ {
			for x := 0; x < 2; x++ {
				add(typeChroma, 0, &top[4+c+x], &left[4+c+y], &s.chroma[y][c+x], uint16(s.chromaMask[y]>>(16*(c+x))))
			}
		}
	}
}
