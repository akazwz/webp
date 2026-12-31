package vp8

import (
	"bytes"
	"encoding/binary"
	"errors"
	"math/bits"

	"github.com/akazwz/webp/internal/dsp"
)

var (
	errFormat    = errors.New("vp8: invalid format")
	errTruncated = errors.New("vp8: unexpected end of data")
)

const headerSize = 10

// DecodeConfig returns the dimensions of a frame of the given size, of which it
// needs only the first ten bytes.
func DecodeConfig(data []byte, size int64) (width, height int, err error) {
	if len(data) < headerSize {
		return 0, 0, errTruncated
	}
	// It must be a key frame of a known version that is to be shown.
	if data[0]&1 != 0 || data[0]>>1&7 > 3 || data[0]>>4&1 == 0 || data[3] != 0x9d || data[4] != 0x01 || data[5] != 0x2a {
		return 0, 0, errFormat
	}
	if int64(firstPartition(data)) >= size {
		return 0, 0, errTruncated
	}
	// The upper two bits are a scale for display, which WebP ignores.
	width = (int(data[6]) | int(data[7])<<8) & 0x3fff
	height = (int(data[8]) | int(data[9])<<8) & 0x3fff
	if width == 0 || height == 0 {
		return 0, 0, errFormat
	}
	return width, height, nil
}

// firstPartition returns the size of the first partition.
func firstPartition(data []byte) int { return int(data[0])>>5 | int(data[1])<<3 | int(data[2])<<11 }

type decoder struct {
	pic        *Picture
	finish     func(luma, u, v []byte)
	first      int // the row of macroblocks that pic starts with
	emit       func(p *Picture, first, from, to int)
	height     int
	mbW, mbH   int
	r          boolReader    // first partition
	partitions [8]boolReader // coefficients
	numParts   int

	useSegments, updateMap bool
	treeProbs              [3]uint8
	quant                  [4]decoderQuant
	filters                [4][2]loopFilter // by segment and whether modes are 4x4
	simpleFilter           bool
	filtering              bool
	skipProb               uint8
	useSkip                bool
	probs                  coeffProbs

	flatProbs [4][17][4][16]uint8 // flat, power-of-2 strided probabilities per position
	topModes  []uint8
	leftModes [4]uint8
	topCtx    []contexts
	leftCtx   contexts
}

// A residual holds the dequantized coefficients of a macroblock.
type residual struct {
	// Blocks without a bit in nzRows are zero. Reconstruction clears the others,
	// which are few, so that the next macroblock can use them.
	coeffs   [6][4]block // four rows of luma, two of U, U, V, V
	nzRows   [6]uint8    // a bit per block with coefficients
	acRows   [6]uint8    // a bit per block with coefficients beyond DC
	wideRows [6]uint8    // a bit per block with any |coeff| > 2200
}

type decoderQuant struct{ y1, y2, uv [2]int32 }

type decodedMB struct {
	filter  loopFilter
	segment uint8
	modes   [16]uint8
	modeUV  uint8
	is4x4   bool
	skip    bool
}

// Decode decodes a frame into a picture from newPicture. It calls finish, unless
// that is nil, for ranges of rows that together cover the planes, once nothing
// else accesses them. The rows count macroblocks, but for the filter's sake they
// end a few samples early.
func Decode(data []byte, newPicture func(width, height int) *Picture, finish func(luma, u, v []byte)) (*Picture, error) {
	width, height, err := DecodeConfig(data, int64(len(data)))
	if err != nil {
		return nil, err
	}
	d, err := newDecoder(data, width, height)
	if err != nil {
		return nil, err
	}
	d.pic, d.finish = newPicture(width, height), finish
	if Parallel(data, width, height) {
		err = d.decodeParallel()
	} else {
		err = d.decodeRows()
	}
	if err != nil {
		d.pic.Release()
		return nil, err
	}
	return d.pic, nil
}

// windowRows is how many rows of macroblocks DecodeRows keeps. A few fit in the
// cache.
const windowRows = 5

// DecodeRows is Decode for a single goroutine that needs each row only once. It
// calls emit for ranges of rows of the image that follow on each other. Those are
// final, like the rows of chroma next to them. Row y of the image is row y-first
// of the picture, which is valid until emit returns.
func DecodeRows(data []byte, emit func(p *Picture, first, from, to int)) error {
	width, height, err := DecodeConfig(data, int64(len(data)))
	if err != nil {
		return err
	}
	d, err := newDecoder(data, width, height)
	if err != nil {
		return err
	}
	d.pic, d.emit = AcquirePicture(width, 16*min(windowRows, d.mbH)), emit
	defer d.pic.Release()
	return d.decodeRows()
}

func newDecoder(data []byte, width, height int) (*decoder, error) {
	first := firstPartition(data)
	data = data[headerSize:]
	if first >= len(data) {
		return nil, errTruncated
	}
	d := &decoder{r: newBoolReader(data[:first]), height: height, mbW: (width + 15) >> 4, mbH: (height + 15) >> 4}
	if !d.r.valid() {
		return nil, errFormat
	}
	if err := d.header(data[first:]); err != nil {
		return nil, err
	}
	d.topModes = make([]uint8, 4*d.mbW)
	d.topCtx = make([]contexts, d.mbW)
	return d, nil
}

// slide makes room for row y. The one above stays, as filtering changes it, and as
// its last rows have not been emitted.
func (d *decoder) slide(y int) {
	if d.emit == nil || y-d.first < windowRows {
		return
	}
	n := 16 * d.pic.Stride()
	copy(d.pic.Y[:n], d.pic.Y[(windowRows-1)*n:])
	copy(d.pic.U[:n/4], d.pic.U[(windowRows-1)*n/4:])
	copy(d.pic.V[:n/4], d.pic.V[(windowRows-1)*n/4:])
	d.first = y - 1
}

// emitRow emits what is final after row y. Filtering the next one changes up to
// three samples above it, and inspects a fourth one. Odd rows of luma need the
// row of chroma below, so the last one that is ready is 16*y+5, with 8*y+3.
func (d *decoder) emitRow(y int) {
	from, to := max(16*y-10, 0), 16*y+6
	if y == d.mbH-1 {
		to = d.height
	}
	if from < to {
		d.emit(d.pic, 16*d.first, from, to)
	}
}

// decodeRows decodes the macroblocks one after the other.
func (d *decoder) decodeRows() error {
	// Prediction uses unfiltered samples of the row above, so filtering lags
	// behind and saved rows stand in for the picture.
	rec := d.newReconstructor(newTopRow(d.mbW))
	if d.filtering && !d.simpleFilter && dsp.HasBlockFilter() {
		rec.filter = new(dsp.BlockFilter)
		rec.place = dsp.Placement{Y: d.pic.Y, U: d.pic.U, V: d.pic.V, Stride: d.pic.Stride(), StrideC: d.pic.Stride() / 2}
		d.filtering = false // nothing is left to do for rows
	}
	mbs := make([]decodedMB, d.mbW)
	var res residual
	for y := range d.mbH {
		d.slide(y)
		d.leftModes, d.leftCtx = [4]uint8{}, contexts{}
		r := d.partition(y)
		for x := range mbs {
			d.readModes(&mbs[x], x)
			d.readCoefficients(r, &mbs[x], &res, x)
			rec.reconstruct(&mbs[x], &res, x, y)
		}
		if d.r.overrun() || r.overrun() {
			return errTruncated
		}
		d.finishRow(mbs, y)
	}
	return nil
}

// finishRow does what is left to do after reconstructing a row.
func (d *decoder) finishRow(mbs []decodedMB, y int) {
	if d.filtering {
		d.filterRow(mbs, y)
	}
	if d.emit != nil {
		d.emitRow(y)
	}
	if d.finish == nil {
		return
	}
	// Filtering the next row accesses up to four rows of samples in this one.
	from, to := max(16*y-8, 0), 16*y+8
	if y == d.mbH-1 {
		to = 16 * d.mbH
	}
	p, stride := d.pic, d.pic.Stride()
	from, to = from*stride, to*stride
	d.finish(p.Y[from:to], p.U[from/4:to/4], p.V[from/4:to/4])
}

// partition returns the reader for the coefficients of a row.
func (d *decoder) partition(y int) *boolReader { return &d.partitions[y&(d.numParts-1)] }

func (d *decoder) header(rest []byte) error {
	r := &d.r
	r.uint(1) // color space
	r.uint(1) // clamping is always done
	var segQuant, segFilter [4]int
	absolute := true // in libwebp, segments without values have zeros
	d.useSegments = r.flag()
	if d.useSegments {
		d.updateMap = r.flag()
		if r.flag() {
			absolute = r.flag()
			for i := range segQuant {
				segQuant[i] = r.flagged(7)
			}
			for i := range segFilter {
				segFilter[i] = r.flagged(6)
			}
		}
		if d.updateMap {
			for i := range d.treeProbs {
				d.treeProbs[i] = 255
				if r.flag() {
					d.treeProbs[i] = uint8(r.uint(8))
				}
			}
		}
	}

	d.simpleFilter = r.flag()
	level := r.uint(6)
	sharpness := r.uint(3)
	var refDelta, modeDelta int
	if r.flag() && r.flag() {
		for i := range 8 {
			if r.flag() {
				v := r.signed(6)
				switch i {
				case 0: // intra-coded frame
					refDelta = v
				case 4: // 4x4 modes
					modeDelta = v
				}
			}
		}
	}

	d.numParts = 1 << r.uint(2)
	sizes := 3 * (d.numParts - 1)
	if len(rest) < sizes {
		return errTruncated
	}
	data := rest[sizes:]
	for i := range d.numParts {
		n := len(data)
		if i < d.numParts-1 {
			s := rest[3*i:]
			n = min(n, int(s[0])|int(s[1])<<8|int(s[2])<<16)
		}
		if i == d.numParts-1 && n == 0 {
			return errTruncated
		}
		d.partitions[i] = newBoolReader(data[:n])
		if !d.partitions[i].valid() {
			return errFormat
		}
		data = data[n:]
	}

	base := r.uint(7)
	var delta [5]int
	for i := range delta {
		delta[i] = r.flagged(4)
	}
	for i := range d.quant {
		q, f := base, level
		if d.useSegments {
			if absolute {
				q, f = segQuant[i], segFilter[i]
			} else {
				q, f = q+segQuant[i], f+segFilter[i]
			}
		}
		at := func(k, hi int) int { return clamp(q+delta[k], 0, hi) }
		d.quant[i] = decoderQuant{
			y1: [2]int32{int32(dcTable[at(0, 127)]), int32(acTable[clamp(q, 0, 127)])},
			y2: [2]int32{2 * int32(dcTable[at(1, 127)]), max(int32(acTable[at(2, 127)])*155/100, 8)},
			uv: [2]int32{int32(dcTable[at(3, 117)]), int32(acTable[at(4, 127)])},
		}
		// The reference decoder of RFC 6386 limits f to 63 before adding the
		// deltas, too. libwebp does not, and images should look the same.
		f += refDelta
		d.filters[i] = [2]loopFilter{newLoopFilter(f, sharpness), newLoopFilter(f+modeDelta, sharpness)}
	}
	d.filtering = level != 0

	r.flag() // whether to keep the probabilities for the next frame
	d.probs = defaultCoeffProbs
	for typ := range d.probs {
		for b := range d.probs[typ] {
			for c := range d.probs[typ][b] {
				for i := range d.probs[typ][b][c] {
					if r.get(coeffUpdateProbs[typ][b][c][i]) {
						d.probs[typ][b][c][i] = uint8(r.uint(8))
					}
				}
			}
		}
	}
	for typ := range d.flatProbs {
		for n := range d.flatProbs[typ] {
			src := &d.probs[typ][bands[n]]
			for ctx := range 3 {
				copy(d.flatProbs[typ][n][ctx][:], src[ctx][:])
			}
		}
	}
	d.useSkip = r.flag()
	if d.useSkip {
		d.skipProb = uint8(r.uint(8))
	}
	if r.overrun() {
		return errTruncated
	}
	return nil
}

//go:noinline
func fillBoolSlow(data []byte, pos int, value uint64, avail int) (int, uint64, int) {
	for ; avail <= 48; avail += 8 {
		value <<= 8
		if pos < len(data) {
			value |= uint64(data[pos])
		}
		pos++
	}
	return pos, value, avail
}

func (d *decoder) readModes(mb *decodedMB, x int) {
	r := &d.r
	data := r.data
	dataLen := len(data)
	pos, value, avail, rng, last := r.pos, r.value, r.n, r.rng, r.last

	mb.segment = 0
	if avail < 24 {
		if pos+4 <= dataLen {
			value = value<<32 | uint64(binary.BigEndian.Uint32(data[pos:]))
			pos += 4
			avail += 32
		} else {
			pos, value, avail = fillBoolSlow(data, pos, value, avail)
		}
	}
	if d.updateMap {
		av := uint(avail) & 63
		mid := split(rng, d.treeProbs[0])
		var s uint64
		if uint32(value>>av) > uint32(mid) {
			value -= (mid + 1) << av
			s = width(rng) - mid
			mb.segment = 2
		} else {
			s = mid + 1
		}
		last = renormShift(s)
		rng = renorm(s, last)
		avail -= last

		av = uint(avail) & 63
		mid = split(rng, d.treeProbs[1+mb.segment>>1])
		if uint32(value>>av) > uint32(mid) {
			value -= (mid + 1) << av
			s = width(rng) - mid
			mb.segment++
		} else {
			s = mid + 1
		}
		last = renormShift(s)
		rng = renorm(s, last)
		avail -= last
	}

	mb.skip = false
	if d.useSkip {
		av := uint(avail) & 63
		mid := split(rng, d.skipProb)
		var s uint64
		if uint32(value>>av) > uint32(mid) {
			value -= (mid + 1) << av
			s = width(rng) - mid
			mb.skip = true
		} else {
			s = mid + 1
		}
		last = renormShift(s)
		rng = renorm(s, last)
		avail -= last
	}

	if avail < 24 {
		if pos+4 <= dataLen {
			value = value<<32 | uint64(binary.BigEndian.Uint32(data[pos:]))
			pos += 4
			avail += 32
		} else {
			pos, value, avail = fillBoolSlow(data, pos, value, avail)
		}
	}
	av := uint(avail) & 63
	mid := split(rng, 145)
	var s uint64
	if uint32(value>>av) > uint32(mid) {
		value -= (mid + 1) << av
		s = width(rng) - mid
		mb.is4x4 = false
	} else {
		s = mid + 1
		mb.is4x4 = true
	}
	last = renormShift(s)
	rng = renorm(s, last)
	avail -= last

	top := d.topModes[4*x:][:4]
	if mb.is4x4 {
		left := &d.leftModes
		for i := range mb.modes {
			p := &subModeProbs[top[i&3]][left[i>>2]]
			node := int8(0)
			for node >= 0 {
				if avail < 8 {
					if pos+4 <= dataLen {
						value = value<<32 | uint64(binary.BigEndian.Uint32(data[pos:]))
						pos += 4
						avail += 32
					} else {
						pos, value, avail = fillBoolSlow(data, pos, value, avail)
					}
				}
				av := uint(avail) & 63
				next := &modeTree[node]
				mid := split(rng, p[node])
				var s uint64
				if uint32(value>>av) > uint32(mid) {
					value -= (mid + 1) << av
					s = width(rng) - mid
					node = next[1]
				} else {
					s = mid + 1
					node = next[0]
				}
				last = renormShift(s)
				rng = renorm(s, last)
				avail -= last
			}
			mode := uint8(^node)
			mb.modes[i] = mode
			top[i&3], left[i>>2] = mode, mode
		}
	} else {
		if avail < 16 {
			if pos+4 <= dataLen {
				value = value<<32 | uint64(binary.BigEndian.Uint32(data[pos:]))
				pos += 4
				avail += 32
			} else {
				pos, value, avail = fillBoolSlow(data, pos, value, avail)
			}
		}
		av := uint(avail) & 63
		mode := uint8(modeDC)
		mid := split(rng, 156)
		if uint32(value>>av) > uint32(mid) {
			value -= (mid + 1) << av
			s := width(rng) - mid
			last = renormShift(s)
			rng = renorm(s, last)
			avail -= last
			mode = modeH
			av = uint(avail) & 63
			mid = width(rng) >> 1
			if uint32(value>>av) > uint32(mid) {
				value -= (mid + 1) << av
				s = width(rng) - mid
				mode = modeTM
			} else {
				s = mid + 1
			}
			last = renormShift(s)
			rng = renorm(s, last)
			avail -= last
		} else {
			s := mid + 1
			last = renormShift(s)
			rng = renorm(s, last)
			avail -= last
			av = uint(avail) & 63
			mid = split(rng, 163)
			if uint32(value>>av) > uint32(mid) {
				value -= (mid + 1) << av
				s = width(rng) - mid
				mode = modeV
			} else {
				s = mid + 1
			}
			last = renormShift(s)
			rng = renorm(s, last)
			avail -= last
		}
		mb.modes[0] = mode
		top[0], top[1], top[2], top[3] = mode, mode, mode, mode
		d.leftModes[0], d.leftModes[1], d.leftModes[2], d.leftModes[3] = mode, mode, mode, mode
	}

	mb.modeUV = modeDC
	if avail < 24 {
		if pos+4 <= dataLen {
			value = value<<32 | uint64(binary.BigEndian.Uint32(data[pos:]))
			pos += 4
			avail += 32
		} else {
			pos, value, avail = fillBoolSlow(data, pos, value, avail)
		}
	}
	av = uint(avail) & 63
	mid = split(rng, 142)
	if uint32(value>>av) > uint32(mid) {
		value -= (mid + 1) << av
		s := width(rng) - mid
		last = renormShift(s)
		rng = renorm(s, last)
		avail -= last
		mb.modeUV = modeV
		av = uint(avail) & 63
		mid = split(rng, 114)
		if uint32(value>>av) > uint32(mid) {
			value -= (mid + 1) << av
			s = width(rng) - mid
			last = renormShift(s)
			rng = renorm(s, last)
			avail -= last
			mb.modeUV = modeH
			av = uint(avail) & 63
			mid = split(rng, 183)
			if uint32(value>>av) > uint32(mid) {
				value -= (mid + 1) << av
				s = width(rng) - mid
				mb.modeUV = modeTM
			} else {
				s = mid + 1
			}
			last = renormShift(s)
			rng = renorm(s, last)
			avail -= last
		} else {
			s = mid + 1
			last = renormShift(s)
			rng = renorm(s, last)
			avail -= last
		}
	} else {
		s = mid + 1
		last = renormShift(s)
		rng = renorm(s, last)
		avail -= last
	}
	r.pos, r.value, r.n, r.rng, r.last = pos, value, avail, rng, last
}

// modeTree is the code of the 4x4 modes. Each node has two entries, for a zero
// and a one: the next node, or the complement of a mode.
var modeTree = [9][2]int8{
	{^modeDC, 1},
	{^modeTM, 2},
	{^modeV, 3},
	{4, 6},
	{^modeH, 5},
	{^modeRD, ^modeVR},
	{^modeLD, 7},
	{^modeVL, 8},
	{^modeHD, ^modeHU},
}

// readCoefficients reads the levels of a macroblock and dequantizes them.
func (d *decoder) readCoefficients(r *boolReader, mb *decodedMB, res *residual, x int) {
	d.readCoefficientsWithCtx(r, mb, res, &d.topCtx[x], &d.leftCtx)
}

func (d *decoder) readCoefficientsWithCtx(r *boolReader, mb *decodedMB, res *residual, top, left *contexts) {
	inner := 0
	if mb.is4x4 {
		inner = 1
	}
	mb.filter = d.filters[mb.segment][inner]
	res.nzRows, res.acRows, res.wideRows = [6]uint8{}, [6]uint8{}, [6]uint8{}
	if mb.skip {
		dcTop, dcLeft := top[contextDC], left[contextDC]
		*top, *left = contexts{}, contexts{}
		if mb.is4x4 {
			top[contextDC], left[contextDC] = dcTop, dcLeft
		}
		mb.filter.inner = mb.is4x4
		return
	}

	data := r.data
	dataLen := len(data)
	pos, value, avail, rng, last := r.pos, r.value, r.n, r.rng, r.last

	q := &d.quant[mb.segment]
	lumaProbs := &d.flatProbs[typeI4]
	first := 0
	any := uint8(0)
	if !mb.is4x4 {
		dcProbs := &d.flatProbs[typeI16DC]
		ctx := top[contextDC] + left[contextDC]
		if avail < 8 {
			if pos+4 <= dataLen {
				value = value<<32 | uint64(binary.BigEndian.Uint32(data[pos:]))
				pos += 4
				avail += 32
			} else {
				pos, value, avail = fillBoolSlow(data, pos, value, avail)
			}
		}
		av := uint(avail) & 63
		mid := split(rng, dcProbs[0][ctx][0])
		if uint32(value>>av) <= uint32(mid) {
			s := mid + 1
			last = renormShift(s)
			rng = renorm(s, last)
			avail -= last
			top[contextDC], left[contextDC] = 0, 0
		} else {
			value -= (mid + 1) << av
			s := width(rng) - mid
			shift := renormShift(s)
			rng = renorm(s, shift)
			avail -= shift
			var dc, out block
			_, _, pos, value, avail, rng, last = readBlockBody(dcProbs, data, pos, value, avail, rng, 0, ctx, q.y2[0], q.y2[1], &dc)
			top[contextDC], left[contextDC] = 1, 1
			any = 1
			inverseWHT(&dc, &out)
			for i, v := range out {
				if v != 0 {
					res.coeffs[i>>2][i&3][0] = v
					bit := uint8(1) << (i & 3)
					res.nzRows[i>>2] |= bit
					if uint32(int32(v)+2200) > 4400 {
						res.wideRows[i>>2] |= bit
					}
				}
			}
		}
		lumaProbs = &d.flatProbs[typeI16AC]
		first = 1
	}

	qy0, qy1 := q.y1[0], q.y1[1]
	lumaEOB := &lumaProbs[first]
	for by := range 4 {
		lCtx := left[by]
		nzRow, acRow, wideRow := res.nzRows[by], uint8(0), res.wideRows[by]
		for bx := range 4 {
			ctx := top[bx] + lCtx
			if avail < 8 {
				if pos+4 <= dataLen {
					value = value<<32 | uint64(binary.BigEndian.Uint32(data[pos:]))
					pos += 4
					avail += 32
				} else {
					pos, value, avail = fillBoolSlow(data, pos, value, avail)
				}
			}
			av := uint(avail) & 63
			mid := split(rng, lumaEOB[ctx][0])
			if uint32(value>>av) <= uint32(mid) {
				s := mid + 1
				last = renormShift(s)
				rng = renorm(s, last)
				avail -= last
				top[bx], lCtx = 0, 0
				continue
			}
			value -= (mid + 1) << av
			s := width(rng) - mid
			shift := renormShift(s)
			rng = renorm(s, shift)
			avail -= shift
			var end int
			var wide bool
			end, wide, pos, value, avail, rng, last = readBlockBody(lumaProbs, data, pos, value, avail, rng, first, ctx, qy0, qy1, &res.coeffs[by][bx])
			bit := uint8(1) << bx
			nzRow |= bit
			if end > 1 {
				acRow |= bit
			}
			if wide {
				wideRow |= bit
			}
			top[bx], lCtx = 1, 1
		}
		left[by] = lCtx
		res.nzRows[by], res.acRows[by], res.wideRows[by] = nzRow, acRow, wideRow
		any |= nzRow
	}

	chromaProbs := &d.flatProbs[typeChroma]
	chromaEOB := &chromaProbs[0]
	qc0, qc1 := q.uv[0], q.uv[1]
	for c := 0; c < 4; c += 2 {
		for by := range 2 {
			lCtx := left[4+c+by]
			nzRow, acRow, wideRow := res.nzRows[4+by], res.acRows[4+by], res.wideRows[4+by]
			for bx := range 2 {
				ctx := top[4+c+bx] + lCtx
				if avail < 8 {
					if pos+4 <= dataLen {
						value = value<<32 | uint64(binary.BigEndian.Uint32(data[pos:]))
						pos += 4
						avail += 32
					} else {
						pos, value, avail = fillBoolSlow(data, pos, value, avail)
					}
				}
				av := uint(avail) & 63
				mid := split(rng, chromaEOB[ctx][0])
				if uint32(value>>av) <= uint32(mid) {
					s := mid + 1
					last = renormShift(s)
					rng = renorm(s, last)
					avail -= last
					top[4+c+bx], lCtx = 0, 0
					continue
				}
				value -= (mid + 1) << av
				s := width(rng) - mid
				shift := renormShift(s)
				rng = renorm(s, shift)
				avail -= shift
				var end int
				var wide bool
				end, wide, pos, value, avail, rng, last = readBlockBody(chromaProbs, data, pos, value, avail, rng, 0, ctx, qc0, qc1, &res.coeffs[4+by][c+bx])
				bit := uint8(1) << (c + bx)
				nzRow |= bit
				if end > 1 {
					acRow |= bit
				}
				if wide {
					wideRow |= bit
				}
				top[4+c+bx], lCtx = 1, 1
			}
			left[4+c+by] = lCtx
			res.nzRows[4+by], res.acRows[4+by], res.wideRows[4+by] = nzRow, acRow, wideRow
			any |= nzRow
		}
	}
	r.pos, r.value, r.n, r.rng, r.last = pos, value, avail, rng, last
	mb.filter.inner = mb.is4x4 || any != 0
}

// readBlockBody decodes a non-empty coefficient block after its initial
// non-EOB flag has already been consumed. A single inline 32-bit refill at the
// top of each iteration guarantees >= 24 bits (enough for p[1], p[2], sign,
// and p[0], at most 22 bits) with zero function calls in the hot path.
func readBlockBody(probs *[17][4][16]uint8, data []byte, pos int, value uint64, avail int, rng uint64, n int, ctx uint8, q0, q1 int32, out *block) (int, bool, int, uint64, int, uint64, int) {
	dataLen := len(data)
	p := &probs[n][ctx]
	wide := false
	for {
		if avail < 24 {
			if pos+4 <= dataLen {
				value = value<<32 | uint64(binary.BigEndian.Uint32(data[pos:]))
				pos += 4
				avail += 32
			} else {
				pos, value, avail = fillBoolSlow(data, pos, value, avail)
			}
		}
		// Is the coefficient zero?
		av := uint(avail) & 63
		mid := split(rng, p[1])
		if uint32(value>>av) <= uint32(mid) {
			s := mid + 1
			shift := renormShift(s)
			rng = renorm(s, shift)
			avail -= shift
			n++
			if n == 16 {
				return 16, wide, pos, value, avail, rng, shift
			}
			p = &probs[n][0]
			continue
		}
		value -= (mid + 1) << av
		s := width(rng) - mid
		shift := renormShift(s)
		rng = renorm(s, shift)
		avail -= shift

		// Is it larger than one?
		av = uint(avail) & 63
		mid = split(rng, p[2])
		var c int16
		if uint32(value>>av) <= uint32(mid) {
			s = mid + 1
			shift = renormShift(s)
			rng = renorm(s, shift)
			avail -= shift
			p = &probs[n+1][1]
			// Sign bit (prob=128): rng <= 253 so shift is guaranteed to be 1.
			// Since |v| == 1 and max quantizer <= 264 << 2200, skip multiply & wide check.
			av = uint(avail) & 63
			mid = width(rng) >> 1
			mask := uint64(int64(int32(uint32(mid)-uint32(value>>av)) >> 31))
			value -= ((mid + 1) & mask) << av
			avail--
			rng = fromWidth((width(rng) + mask) | 1)
			qv := q1
			if n == 0 {
				qv = q0
			}
			c = int16((qv ^ int32(mask)) - int32(mask))
		} else {
			value -= (mid + 1) << av
			s = width(rng) - mid
			shift = renormShift(s)
			rng = renorm(s, shift)
			avail -= shift
			// Ensure >= 24 bits for inline v in [2..4] (at most 3 bools = 21 bits + 1 sign bit).
			if avail < 24 {
				if pos+4 <= dataLen {
					value = value<<32 | uint64(binary.BigEndian.Uint32(data[pos:]))
					pos += 4
					avail += 32
				} else {
					pos, value, avail = fillBoolSlow(data, pos, value, avail)
				}
			}
			var v int32
			av = uint(avail) & 63
			mid = split(rng, p[3])
			if uint32(value>>av) <= uint32(mid) {
				s = mid + 1
				shift = renormShift(s)
				rng = renorm(s, shift)
				avail -= shift
				av = uint(avail) & 63
				mid = split(rng, p[4])
				if uint32(value>>av) <= uint32(mid) {
					s = mid + 1
					shift = renormShift(s)
					rng = renorm(s, shift)
					avail -= shift
					v = 2
				} else {
					value -= (mid + 1) << av
					s = width(rng) - mid
					shift = renormShift(s)
					rng = renorm(s, shift)
					avail -= shift
					av = uint(avail) & 63
					mid = split(rng, p[5])
					if uint32(value>>av) <= uint32(mid) {
						s = mid + 1
						shift = renormShift(s)
						rng = renorm(s, shift)
						avail -= shift
						v = 3
					} else {
						value -= (mid + 1) << av
						s = width(rng) - mid
						shift = renormShift(s)
						rng = renorm(s, shift)
						avail -= shift
						v = 4
					}
				}
				// Sign bit (prob=128): rng <= 253 so shift is guaranteed to be 1.
				// Since v <= 4 and max quantizer <= 264, |c| <= 1056 << 2200 (never wide).
				av = uint(avail) & 63
				mid = width(rng) >> 1
				mask := uint64(int64(int32(uint32(mid)-uint32(value>>av)) >> 31))
				value -= ((mid + 1) & mask) << av
				avail--
				rng = fromWidth((width(rng) + mask) | 1)
				v = (v ^ int32(mask)) - int32(mask)
				qv := q1
				if n == 0 {
					qv = q0
				}
				c = int16(v * qv)
				if uint32(int32(c)+2200) > 4400 {
					wide = true
				}
				if avail < 8 {
					if pos+4 <= dataLen {
						value = value<<32 | uint64(binary.BigEndian.Uint32(data[pos:]))
						pos += 4
						avail += 32
					} else {
						pos, value, avail = fillBoolSlow(data, pos, value, avail)
					}
				}
			} else {
				value -= (mid + 1) << av
				s = width(rng) - mid
				shift = renormShift(s)
				rng = renorm(s, shift)
				avail -= shift
				v, value, avail, rng, pos = readVeryLarge(p, data, dataLen, value, avail, rng, pos)
				if avail < 16 {
					if pos+4 <= dataLen {
						value = value<<32 | uint64(binary.BigEndian.Uint32(data[pos:]))
						pos += 4
						avail += 32
					} else {
						pos, value, avail = fillBoolSlow(data, pos, value, avail)
					}
				}
				av = uint(avail) & 63
				mid = width(rng) >> 1
				mask := uint64(int64(int32(uint32(mid)-uint32(value>>av)) >> 31))
				value -= ((mid + 1) & mask) << av
				avail--
				rng = fromWidth((width(rng) + mask) | 1)
				v = (v ^ int32(mask)) - int32(mask)
				qv := q1
				if n == 0 {
					qv = q0
				}
				c = int16(v * qv)
				if uint32(int32(c)+2200) > 4400 {
					wide = true
				}
			}
			p = &probs[n+1][2]
		}
		out[zigzag[n&15]&15] = c
		n++
		if n == 16 {
			return 16, wide, pos, value, avail, rng, 1
		}

		// Do more coefficients follow?
		av = uint(avail) & 63
		mid = split(rng, p[0])
		if uint32(value>>av) <= uint32(mid) {
			s = mid + 1
			shift = renormShift(s)
			return n, wide, pos, value, avail - shift, renorm(s, shift), shift
		}
		value -= (mid + 1) << av
		s = width(rng) - mid
		shift = renormShift(s)
		rng = renorm(s, shift)
		avail -= shift
	}
}

type largeReader struct {
	data  []byte
	pos   int
	value uint64
	avail int
	rng   uint64
}

func (lr *largeReader) bit(prob uint8) int32 {
	if lr.avail < 8 {
		if lr.pos+4 <= len(lr.data) {
			lr.value = lr.value<<32 | uint64(binary.BigEndian.Uint32(lr.data[lr.pos:]))
			lr.pos += 4
			lr.avail += 32
		} else {
			lr.pos, lr.value, lr.avail = fillBoolSlow(lr.data, lr.pos, lr.value, lr.avail)
		}
	}
	av := uint(lr.avail) & 63
	mid := split(lr.rng, prob)
	var res int32
	var s uint64
	if uint32(lr.value>>av) > uint32(mid) {
		lr.value -= (mid + 1) << av
		s = width(lr.rng) - mid
		res = 1
	} else {
		s = mid + 1
	}
	shift := renormShift(s)
	lr.rng = renorm(s, shift)
	lr.avail -= shift
	return res
}

//go:noinline
func readVeryLarge(p *[16]uint8, data []byte, dataLen int, value uint64, avail int, rng uint64, pos int) (int32, uint64, int, uint64, int) {
	lr := largeReader{data: data, pos: pos, value: value, avail: avail, rng: rng}
	if lr.bit(p[6]) == 0 {
		if lr.bit(p[7]) == 0 {
			return 5 + lr.bit(159), lr.value, lr.avail, lr.rng, lr.pos
		}
		return 7 + 2*lr.bit(165) + lr.bit(145), lr.value, lr.avail, lr.rng, lr.pos
	}
	var extra []uint8
	base := int32(3)
	if lr.bit(p[8]) == 0 {
		if lr.bit(p[9]) == 0 {
			base, extra = base+8, extraBits3
		} else {
			base, extra = base+8<<1, extraBits4
		}
	} else if lr.bit(p[10]) == 0 {
		base, extra = base+8<<2, extraBits5
	} else {
		base, extra = base+8<<3, extraBits6
	}
	v := int32(0)
	for _, prob := range extra {
		v = v<<1 | lr.bit(prob)
	}
	return base + v, lr.value, lr.avail, lr.rng, lr.pos
}

// topRow holds, for each column, unfiltered samples from the lower edge of the
// last macroblock that was reconstructed.
type topRow struct{ y, u, v []byte }

func newTopRow(mbW int) *topRow {
	return &topRow{make([]byte, 16*mbW), make([]byte, 8*mbW), make([]byte, 8*mbW)}
}

// A reconstructor handles the macroblocks of a row from left to right.
type reconstructor struct {
	*decoder
	topIn  *topRow
	topOut *topRow
	corner [3]byte // samples of Y, U and V above and to the left of the next macroblock
	leftY  [16]byte
	leftU  [8]byte
	leftV  [8]byte
	work   [workLen]byte
	luma4  dsp.Luma4

	// filter is set to filter each macroblock right away.
	filter *dsp.BlockFilter
	place  dsp.Placement
}

func (d *decoder) newReconstructor(top *topRow) *reconstructor {
	return &reconstructor{decoder: d, topIn: top, topOut: top}
}

func reconstructRow4(row []byte, res *residual, idx int) {
	nz := res.nzRows[idx]
	if nz == 0 {
		return
	}
	if res.acRows[idx] == 0 {
		c := &res.coeffs[idx]
		dc := [4]int16{c[0][0], c[1][0], c[2][0], c[3][0]}
		dsp.AddDC4(row, &dc, row)
		c[0][0], c[1][0], c[2][0], c[3][0] = 0, 0, 0, 0
		return
	}
	if bits.OnesCount8(nz) == 1 {
		bx := bits.TrailingZeros8(nz)
		c := &res.coeffs[idx][bx]
		if res.wideRows[idx] != 0 {
			dsp.InverseDCT(row[4*bx:], c)
		} else {
			dsp.InverseDCTFast(row[4*bx:], c)
		}
		*c = block{}
		return
	}
	if res.wideRows[idx] != 0 {
		dsp.InverseDCT4(row, &res.coeffs[idx], row)
	} else {
		dsp.InverseDCT4Fast(row, &res.coeffs[idx], row)
	}
	for m := nz; m != 0; m &= m - 1 {
		res.coeffs[idx][bits.TrailingZeros8(m)] = block{}
	}
}

// reconstruct predicts a macroblock, adds the residuals and stores it.
func (d *reconstructor) reconstruct(mb *decodedMB, res *residual, x, y int) {
	topIn, topOut := d.topIn, d.topOut
	out := d.work[:]
	stY := d.pic.Stride()
	stC := stY / 2
	oY, oC := 16*((y-d.first)*stY+x), 8*((y-d.first)*stC+x)

	var topY, topU, topV, leftY, leftU, leftV []byte
	cornerY, cornerU, cornerV := byte(127), byte(127), byte(127)
	if y > 0 {
		topY, topU, topV = topIn.y[16*x:][:16], topIn.u[8*x:][:8], topIn.v[8*x:][:8]
		cornerY, cornerU, cornerV = 129, 129, 129
	}
	if x > 0 {
		leftY, leftU, leftV = d.leftY[:], d.leftU[:], d.leftV[:]
		if y > 0 {
			cornerY, cornerU, cornerV = d.corner[0], d.corner[1], d.corner[2]
		}
	}

	var above [3]byte
	if y > 0 { // before they are replaced
		above = [3]byte{topIn.y[16*x+15], topIn.u[8*x+7], topIn.v[8*x+7]}
	}
	if d.filter != nil {
		f, p := &mb.filter, &d.place
		if f.limit != 0 {
			d.filter.SetLimits(f.edges())
		}
		p.O, p.OC = oY, oC
		p.Left, p.Top, p.Last, p.Filter, p.FilterInner = x > 0, y > 0, x == d.mbW-1, f.limit != 0, f.inner
		if mb.skip && !mb.is4x4 {
			if l, ok := flatPrediction(topY, leftY, cornerY, int(mb.modes[0])); ok {
				u, okU := flatPrediction(topU, leftU, cornerU, int(mb.modeUV))
				v, okV := flatPrediction(topV, leftV, cornerV, int(mb.modeUV))
				if okU && okV && d.filter.StoreFlat(l, u, v, p) {
					fillRow(topOut.y[16*x:], l, 16)
					fillRow(topOut.u[8*x:], u, 8)
					fillRow(topOut.v[8*x:], v, 8)
					fillRow(d.leftY[:], l, 16)
					fillRow(d.leftU[:], u, 8)
					fillRow(d.leftV[:], v, 8)
					d.corner = above
					return
				}
			}
		}
	}
	stored, direct, filled := false, false, false
	if d.filter != nil && !mb.is4x4 && repeatsRow(leftY, int(mb.modes[0])) && repeatsRow(leftU, int(mb.modeUV)) {
		y0, y1 := predictedRow(topY, leftY, int(mb.modes[0]))
		u, _ := predictedRow(topU, leftU, int(mb.modeUV))
		v, _ := predictedRow(topV, leftV, int(mb.modeUV))
		dsp.FillBlock(&d.work, y0, y1, u, v)
		filled = true
	}
	if mb.is4x4 {
		wide := res.wideRows[0] | res.wideRows[1] | res.wideRows[2] | res.wideRows[3]
		if dsp.HasLuma4() && wide == 0 {
			stored = d.filter == nil
			if stored {
				d.reconstructLuma4(d.pic.Y[oY:], stY, mb, res, x, topY, leftY, cornerY)
			} else {
				d.reconstructLuma4(out, stride, mb, res, x, topY, leftY, cornerY)
			}
		} else {
			d.predictBlocks(mb, res, x, topY, leftY, cornerY)
		}
	} else if d.filter == nil && (mb.skip || res.nzRows[0]|res.nzRows[1]|res.nzRows[2]|res.nzRows[3] == 0) &&
		predictLuma(d.pic.Y[oY:], stY, topY, leftY, int(mb.modes[0]), &d.leftY, (*[16]byte)(topOut.y[16*x:])) {
		direct = true
	} else {
		if !filled {
			predictMode(out, topY, leftY, cornerY, 16, int(mb.modes[0]))
		}
		if !mb.skip {
			for i := range 4 {
				if res.nzRows[i] != 0 {
					reconstructRow4(out[4*i*stride:], res, i)
				}
			}
		}
	}
	directC := d.filter == nil && (mb.skip || res.nzRows[4]|res.nzRows[5] == 0) &&
		predictChroma(d.pic.U[oC:], stC, topU, leftU, int(mb.modeUV), &d.leftU, (*[8]byte)(topOut.u[8*x:])) &&
		predictChroma(d.pic.V[oC:], stC, topV, leftV, int(mb.modeUV), &d.leftV, (*[8]byte)(topOut.v[8*x:]))
	if !directC && !filled {
		predictMode(out[offU:], topU, leftU, cornerU, 8, int(mb.modeUV))
		predictMode(out[offV:], topV, leftV, cornerV, 8, int(mb.modeUV))
	}
	if !mb.skip {
		for i := range 2 {
			if res.nzRows[4+i] != 0 {
				reconstructRow4(out[4*i*stride+offU:], res, 4+i)
			}
		}
	}

	d.corner = above
	if d.filter != nil {
		*(*[16]byte)(topOut.y[16*x:]) = [16]byte(out[15*stride:])
		*(*[8]byte)(topOut.u[8*x:]) = [8]byte(out[7*stride+offU:])
		*(*[8]byte)(topOut.v[8*x:]) = [8]byte(out[7*stride+offV:])
		d.filter.Store(&d.work, &d.place)
		d.leftY = d.filter.Right
		d.leftU, d.leftV = [8]byte(d.filter.RightChroma[:8]), [8]byte(d.filter.RightChroma[8:])
		return
	}
	if stored {
		d.leftY = d.luma4.Right
		*(*[16]byte)(topOut.y[16*x:]) = d.luma4.Bottom
	} else if !direct {
		storeLuma(d.pic.Y[oY:], stY, &d.work, &d.leftY)
		copy(topOut.y[16*x:][:16], out[15*stride:])
	}
	if directC {
		return
	}
	storeChroma(d.pic.U[oC:], stC, out[offU:], &d.leftU)
	storeChroma(d.pic.V[oC:], stC, out[offV:], &d.leftV)
	copy(topOut.u[8*x:][:8], out[7*stride+offU:])
	copy(topOut.v[8*x:][:8], out[7*stride+offV:])
}

var row127, row129 = [16]byte(bytes.Repeat([]byte{127}, 16)), [16]byte(bytes.Repeat([]byte{129}, 16))

// reconstructLuma4 does the same as predictBlocks with a single kernel, and
// stores the result.
func (d *reconstructor) reconstructLuma4(dst []byte, dstStride int, mb *decodedMB, res *residual, x int, topY, leftY []byte, corner byte) {
	m := &d.luma4
	m.Modes, m.Coeffs = &mb.modes, (*[4][4]block)(res.coeffs[:4])
	m.NonZero, m.AC = [4]uint8(res.nzRows[:4]), [4]uint8(res.acRows[:4])
	m.Corner = corner
	m.Left = row129
	if leftY != nil {
		m.Left = [16]byte(leftY)
	}
	if topY == nil {
		m.Top, m.TopRight = row127, [4]byte(row127[:4])
	} else {
		m.Top = [16]byte(topY)
		if x+1 < d.mbW {
			m.TopRight = [4]byte(d.topIn.y[16*(x+1):])
		} else {
			v := topY[15]
			m.TopRight = [4]byte{v, v, v, v}
		}
	}
	dsp.ReconstructLuma4(dst, dstStride, m)
}

// storeLuma copies a macroblock to the picture and its last column to right.
// It collects the column in registers, as reading single bytes together soon
// after storing them takes long.
func storeLuma(dst []byte, dstStride int, work *[workLen]byte, right *[16]byte) {
	var last [2]uint64
	for h := range last {
		v, src := uint64(0), (*[7*stride + 16]byte)(work[8*h*stride:])
		for y := range 8 {
			row := (*[16]byte)(src[y*stride:])
			o := (8*h + y) * dstStride
			*(*[16]byte)(dst[o : o+16 : o+16]) = *row
			v = v<<8 | uint64(row[15])
		}
		last[h] = v
	}
	binary.BigEndian.PutUint64(right[:8], last[0])
	binary.BigEndian.PutUint64(right[8:], last[1])
}

// storeChroma is storeLuma for a chroma plane.
func storeChroma(dst []byte, dstStride int, work []byte, right *[8]byte) {
	src := (*[7*stride + 8]byte)(work)
	last := uint64(0)
	for y := range 8 {
		w := binary.LittleEndian.Uint64(src[y*stride:])
		o := y * dstStride
		binary.LittleEndian.PutUint64(dst[o:o+8:o+8], w)
		last = last<<8 | w>>56
	}
	binary.BigEndian.PutUint64(right[:], last)
}

// predictBlocks reconstructs luma with a mode for each 4x4 block.
func (d *reconstructor) predictBlocks(mb *decodedMB, res *residual, x int, topY, leftY []byte, corner byte) {
	var b i4Border
	b.init(topY, leftY, corner)
	if topY != nil && x+1 < d.mbW {
		*(*[4]byte)(b[33:]) = *(*[4]byte)(d.topIn.y[16*(x+1):])
	}
	out := d.work[:]
	for by := range 4 {
		nzRow := res.nzRows[by]
		acRow := res.acRows[by]
		wideRow := res.wideRows[by]
		rowOff := 4 * by * stride
		for bx := range 4 {
			i := 4*by + bx
			p := out[rowOff+4*bx:]
			bd := b.block(i)
			switch mode := int(mb.modes[i]); mode {
			case modeDC:
				sum := uint32(bd[0]) + uint32(bd[1]) + uint32(bd[2]) + uint32(bd[3]) +
					uint32(bd[5]) + uint32(bd[6]) + uint32(bd[7]) + uint32(bd[8])
				w := ((sum + 4) >> 3) * 0x01010101
				binary.LittleEndian.PutUint32(p[0*stride:], w)
				binary.LittleEndian.PutUint32(p[1*stride:], w)
				binary.LittleEndian.PutUint32(p[2*stride:], w)
				binary.LittleEndian.PutUint32(p[3*stride:], w)
			case modeV:
				a0 := (uint32(bd[4]) + 2*uint32(bd[5]) + uint32(bd[6]) + 2) >> 2
				a1 := (uint32(bd[5]) + 2*uint32(bd[6]) + uint32(bd[7]) + 2) >> 2
				a2 := (uint32(bd[6]) + 2*uint32(bd[7]) + uint32(bd[8]) + 2) >> 2
				a3 := (uint32(bd[7]) + 2*uint32(bd[8]) + uint32(bd[9]) + 2) >> 2
				w := a0 | a1<<8 | a2<<16 | a3<<24
				binary.LittleEndian.PutUint32(p[0*stride:], w)
				binary.LittleEndian.PutUint32(p[1*stride:], w)
				binary.LittleEndian.PutUint32(p[2*stride:], w)
				binary.LittleEndian.PutUint32(p[3*stride:], w)
			case modeH:
				r0 := ((uint32(bd[4]) + 2*uint32(bd[3]) + uint32(bd[2]) + 2) >> 2) * 0x01010101
				r1 := ((uint32(bd[3]) + 2*uint32(bd[2]) + uint32(bd[1]) + 2) >> 2) * 0x01010101
				r2 := ((uint32(bd[2]) + 2*uint32(bd[1]) + uint32(bd[0]) + 2) >> 2) * 0x01010101
				r3 := ((uint32(bd[1]) + 3*uint32(bd[0]) + 2) >> 2) * 0x01010101
				binary.LittleEndian.PutUint32(p[0*stride:], r0)
				binary.LittleEndian.PutUint32(p[1*stride:], r1)
				binary.LittleEndian.PutUint32(p[2*stride:], r2)
				binary.LittleEndian.PutUint32(p[3*stride:], r3)
			default:
				dsp.Predict4(p, bd, mode)
			}
			bit := uint8(1) << bx
			if nzRow&bit != 0 {
				c := &res.coeffs[by][bx]
				if acRow&bit != 0 {
					if wideRow&bit != 0 {
						dsp.InverseDCT(p, c)
					} else {
						dsp.InverseDCTFast(p, c)
					}
				} else {
					dsp.AddDC(p, (int(c[0])+4)>>3)
				}
				*c = block{}
			}
			b.update(i, p)
		}
	}
}
