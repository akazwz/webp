// Package vp8 encodes and decodes VP8 key frames, the payload of lossy WebP.
//
// The bitstream is defined by RFC 6386. The encoder's rate-distortion search,
// its constants and its cost tables follow libwebp.
package vp8

import (
	"errors"
	"sync"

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
	pooled        *[]byte
}

var picturePool sync.Pool

// NewPicture allocates the planes of a picture.
func NewPicture(width, height int) *Picture {
	p := &Picture{Width: width, Height: height}
	n := 256 * p.mbW() * p.mbH()
	buf := make([]byte, n+n/2)
	p.Y, p.U, p.V = buf[:n:n], buf[n:n+n/4:n+n/4], buf[n+n/4:]
	return p
}

// AcquirePicture returns a Picture backed by a pooled buffer when possible.
// The caller must write all samples before use and call Release when done.
func AcquirePicture(width, height int) *Picture {
	p := &Picture{Width: width, Height: height}
	n := 256 * p.mbW() * p.mbH()
	total := n + n/2
	var bp *[]byte
	if v, ok := picturePool.Get().(*[]byte); ok && cap(*v) >= total {
		bp = v
	} else {
		b := make([]byte, total)
		bp = &b
	}
	buf := (*bp)[:total]
	p.Y, p.U, p.V = buf[:n:n], buf[n:n+n/4:n+n/4], buf[n+n/4:]
	p.pooled = bp
	return p
}

// Release returns the picture's buffer to the pool if it was acquired from it.
func (p *Picture) Release() {
	if p.pooled != nil {
		picturePool.Put(p.pooled)
		p.pooled = nil
		p.Y, p.U, p.V = nil, nil, nil
	}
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
	texture [16]int32 // precomputed source Hadamard textures of 4x4 luma blocks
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

	probs        coeffProbs // the final ones
	rows         [][]uint16 // tokens
	groups       []rowGroup // reused across frames
	progress     []rowProgress
	modeWriter   boolWriter
	partWriters  [8]boolWriter
	slotProbsBuf [numTokenIDs]uint8
	numSkip      int

	// Limits on the size of the first partition, and thereby on the choice of
	// modes: the cost of 4x4 modes per macroblock, and the 16x16 modes to try.
	maxPartition int
	maxI4Bits    int
	numModes     int

	// The lower edge of the macroblocks coded so far, one per column.
	topY, topU, topV []byte
	topCtx           []contexts
	topErr           [][2][2]int8 // chroma DC quantization errors
	topModes         []uint8

	// Per-row copies of the borders above, used by multi-worker wavefront
	// encoding to eliminate cross-row false sharing on 128-byte cache lines.
	rowTopY, rowTopU, rowTopV []byte
	rowTopCtx                 []contexts
	rowTopErr                 [][2][2]int8
	rowTopModes               []uint8
}

// An mbEncoder codes macroblocks, one row after the other. Several of them can
// work on neighboring rows at the same time (see wavefront.go).
type mbEncoder struct {
	*encoder
	probs      *coeffProbs // as expected so far
	costs      *costTables
	byPos      [4][17]*[3]levelCosts // costs for each position
	zeroPrefix [4][17]uint32         // prefix sums of byPos[typ][n][0].level[0]
	tokens     tokenBuffer
	numSkip    int
	maxEdge    [4]int // by segment, the largest DC step seen in smooth macroblocks

	// State of the current macroblock.
	x, y                      int
	mb                        *macroblock
	seg                       *segment
	topInY, topInU, topInV    []byte
	topOutY, topOutU, topOutV []byte
	topInCtx, topOutCtx       []contexts
	topInErr, topOutErr       [][2][2]int8
	topInModes, topOutModes   []uint8
	leftY                     [17]byte
	leftU, leftV              [9]byte // the corner, then the samples to the left
	leftCtx                   contexts
	leftErr                   [2][2]int8
	leftModes                 [4]uint8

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
	e := acquireEncoder(p, opts)
	defer e.release()
	return e.encode()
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

var (
	encoderPool   sync.Pool
	mbEncoderPool sync.Pool
)

func newEncoder(p *Picture, opts Options) *encoder { return acquireEncoder(p, opts) }

func acquireEncoder(p *Picture, opts Options) *encoder {
	w, h := p.mbW(), p.mbH()
	n := w * h
	e, _ := encoderPool.Get().(*encoder)
	if e == nil {
		e = new(encoder)
	}
	e.pic, e.opts, e.mbW, e.mbH = p, opts, w, h
	if cap(e.mbs) < n {
		e.mbs = make([]macroblock, n)
	} else {
		e.mbs = e.mbs[:n]
	}
	e.numSegments = 4
	e.maxPartition = 1<<19 - 1
	e.maxI4Bits = min(256*16*16, 256*510*8*1024/n)
	e.numModes = numModes
	if cap(e.topY) < 16*w {
		e.topY = make([]byte, 16*w)
	} else {
		e.topY = e.topY[:16*w]
	}
	if cap(e.topU) < 8*w {
		e.topU = make([]byte, 8*w)
	} else {
		e.topU = e.topU[:8*w]
	}
	if cap(e.topV) < 8*w {
		e.topV = make([]byte, 8*w)
	} else {
		e.topV = e.topV[:8*w]
	}
	if cap(e.topCtx) < w {
		e.topCtx = make([]contexts, w)
	} else {
		e.topCtx = e.topCtx[:w]
	}
	if cap(e.topErr) < w {
		e.topErr = make([][2][2]int8, w)
	} else {
		e.topErr = e.topErr[:w]
	}
	if cap(e.topModes) < 4*w {
		e.topModes = make([]uint8, 4*w)
	} else {
		e.topModes = e.topModes[:4*w]
	}
	if cap(e.rows) < h {
		e.rows = make([][]uint16, h)
	} else {
		e.rows = e.rows[:h]
	}
	return e
}

func (e *encoder) release() {
	e.pic = nil
	encoderPool.Put(e)
}

func (e *encoder) acquireMBEncoder() *mbEncoder {
	w, _ := mbEncoderPool.Get().(*mbEncoder)
	if w == nil {
		w = &mbEncoder{
			out: new([workLen]byte), tmp: new([workLen]byte),
			score: new(modeScore), trial: new(modeScore),
		}
	}
	w.encoder = e
	w.topInY, w.topInU, w.topInV = e.topY, e.topU, e.topV
	w.topOutY, w.topOutU, w.topOutV = e.topY, e.topU, e.topV
	w.topInCtx, w.topOutCtx = e.topCtx, e.topCtx
	w.topInErr, w.topOutErr = e.topErr, e.topErr
	w.topInModes, w.topOutModes = e.topModes, e.topModes
	return w
}

func (w *mbEncoder) release() {
	w.encoder = nil
	w.mb = nil
	w.seg = nil
	w.probs = nil
	w.costs = nil
	w.topInY, w.topInU, w.topInV = nil, nil, nil
	w.topOutY, w.topOutU, w.topOutV = nil, nil, nil
	w.topInCtx, w.topOutCtx = nil, nil
	w.topInErr, w.topOutErr = nil, nil
	w.topInModes, w.topOutModes = nil, nil
	mbEncoderPool.Put(w)
}

func (e *mbEncoder) bindRowBorders(y int) {
	w := e.mbW
	inY, outY := y*16*w, (y+1)*16*w
	inC, outC := y*8*w, (y+1)*8*w
	inM, outM := y*4*w, (y+1)*4*w
	inB, outB := y*w, (y+1)*w
	e.topInY, e.topOutY = e.rowTopY[inY:inY+16*w], e.rowTopY[outY:outY+16*w]
	e.topInU, e.topOutU = e.rowTopU[inC:inC+8*w], e.rowTopU[outC:outC+8*w]
	e.topInV, e.topOutV = e.rowTopV[inC:inC+8*w], e.rowTopV[outC:outC+8*w]
	e.topInCtx, e.topOutCtx = e.rowTopCtx[inB:inB+w], e.rowTopCtx[outB:outB+w]
	e.topInErr, e.topOutErr = e.rowTopErr[inB:inB+w], e.rowTopErr[outB:outB+w]
	e.topInModes, e.topOutModes = e.rowTopModes[inM:inM+4*w], e.rowTopModes[outM:outM+4*w]
}

func (e *mbEncoder) startRow(y int) {
	e.y = y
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
func (e *mbEncoder) load() {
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

func (e *mbEncoder) saveBorders() {
	if e.y == 0 {
		e.leftY[0], e.leftU[0], e.leftV[0] = 127, 127, 127
	} else {
		e.leftY[0] = e.topInY[16*e.x+15]
		e.leftU[0] = e.topInU[8*e.x+7]
		e.leftV[0] = e.topInV[8*e.x+7]
	}
	for y := 0; y < 16; y++ {
		e.leftY[1+y] = e.out[y*stride+15]
	}
	for y := 0; y < 8; y++ {
		e.leftU[1+y] = e.out[y*stride+offU+7]
		e.leftV[1+y] = e.out[y*stride+offV+7]
	}
	copy(e.topOutY[16*e.x:][:16], e.out[15*stride:])
	copy(e.topOutU[8*e.x:][:8], e.out[7*stride+offU:])
	copy(e.topOutV[8*e.x:][:8], e.out[7*stride+offV:])

	copy(e.topOutModes[4*e.x:][:4], e.mb.modes[12:])
	for y := range e.leftModes {
		e.leftModes[y] = e.mb.modes[4*y+3]
	}
}

// neighbors returns the samples around the current macroblock, or nil outside
// the picture.
func (e *mbEncoder) neighbors() (topY, topU, topV, leftY, leftU, leftV []byte) {
	if e.y > 0 {
		topY, topU, topV = e.topInY[16*e.x:][:16], e.topInU[8*e.x:][:8], e.topInV[8*e.x:][:8]
	}
	if e.x > 0 {
		leftY, leftU, leftV = e.leftY[1:], e.leftU[1:], e.leftV[1:]
	}
	return
}

// predictLuma writes the predictions of the first 16x16 modes.
func (e *mbEncoder) predictLuma(modes int) {
	topY, _, _, leftY, _, _ := e.neighbors()
	for mode, o := range pred16[:modes] {
		predictMode(e.pred[o:], topY, leftY, e.leftY[0], 16, mode)
	}
}

func (e *mbEncoder) predictChroma(modes int) {
	_, topU, topV, _, leftU, leftV := e.neighbors()
	for mode, o := range predC[:modes] {
		predictMode(e.pred[o:], topU, leftU, e.leftU[0], 8, mode)
		predictMode(e.pred[o+8:], topV, leftV, e.leftV[0], 8, mode)
	}
}

// record emits the tokens of the current macroblock. A macroblock without any
// level is only flagged, which leaves the same contexts as coding its zeros.
func (e *mbEncoder) record() {
	s, mb := e.score, e.mb
	top := e.topInCtx[e.x]
	left := &e.leftCtx
	mb.skip = s.nz == 0 && e.numModes > 1
	if mb.skip {
		e.numSkip++
		dcTop, dcLeft := top[contextDC], left[contextDC]
		top, *left = contexts{}, contexts{}
		if mb.is4x4 {
			top[contextDC], left[contextDC] = dcTop, dcLeft
		}
		e.topOutCtx[e.x] = top
		return
	}
	tb := &e.tokens
	// Reserve enough space for the entire macroblock (at most 25 blocks) once.
	tb.reserve(25 * maxTokensPerBlock)
	counts := &tb.counts
	typ, first := typeI4, 0
	if !mb.is4x4 {
		if s.dcMask == 0 {
			slot := typeI16DC*probsPerType + int(top[contextDC]+left[contextDC])*probsPerContext
			t0 := uint16(slot) << 1
			tb.tokens = append(tb.tokens, t0)
			counts[t0&(2*numTokenIDs-1)]++
			top[contextDC], left[contextDC] = 0, 0
		} else {
			tb.addBlockNonEmpty(typeI16DC, 0, int(top[contextDC]+left[contextDC]), &s.dc, s.dcMask)
			top[contextDC], left[contextDC] = 1, 1
		}
		typ, first = typeI16AC, 1
	}
	lumaBase := typ*probsPerType + int(bands[first])*probsPerBand
	lumaMaskFilter := ^uint16((1 << uint(first)) - 1)
	for y := range s.luma {
		lCtx := left[y]
		rowMask := s.lumaMask[y]
		for x := range s.luma[y] {
			nzMask := uint16(rowMask>>(16*x)) & lumaMaskFilter
			if nzMask == 0 {
				t0 := uint16(lumaBase+int(top[x]+lCtx)*probsPerContext) << 1
				tb.tokens = append(tb.tokens, t0)
				counts[t0&(2*numTokenIDs-1)]++
				top[x], lCtx = 0, 0
			} else {
				tb.addBlockNonEmpty(typ, first, int(top[x]+lCtx), &s.luma[y][x], nzMask)
				top[x], lCtx = 1, 1
			}
		}
		left[y] = lCtx
	}
	const chromaBase = typeChroma * probsPerType
	for c := 0; c < 4; c += 2 {
		for y := 0; y < 2; y++ {
			lCtx := left[4+c+y]
			rowMask := s.chromaMask[y]
			for x := 0; x < 2; x++ {
				nzMask := uint16(rowMask >> (16 * (c + x)))
				if nzMask == 0 {
					t0 := uint16(chromaBase+int(top[4+c+x]+lCtx)*probsPerContext) << 1
					tb.tokens = append(tb.tokens, t0)
					counts[t0&(2*numTokenIDs-1)]++
					top[4+c+x], lCtx = 0, 0
				} else {
					tb.addBlockNonEmpty(typeChroma, 0, int(top[4+c+x]+lCtx), &s.chroma[y][c+x], nzMask)
					top[4+c+x], lCtx = 1, 1
				}
			}
			left[4+c+y] = lCtx
		}
	}
	e.topOutCtx[e.x] = top
}
