package vp8

import (
	"errors"
	"math/bits"
	"runtime"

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

	byPos     [4][17]*[3][probsPerContext]uint8 // probabilities for each position
	topModes  []uint8
	leftModes [4]uint8
	topCtx    []contexts
	leftCtx   contexts
}

// A residual holds the dequantized coefficients of a macroblock.
type residual struct {
	// Blocks without a bit in nzRows are zero. Reconstruction clears the others,
	// which are few, so that the next macroblock can use them.
	coeffs [6][4]block // four rows of luma, two of U, U, V, V
	nzRows [6]uint8    // a bit per block with coefficients
	acRows [4]uint8    // a bit per luma block with more than the first one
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

// Decode decodes a frame. It calls finish, unless that is nil, for ranges of rows
// that together cover the planes, once nothing else accesses them. The rows count
// macroblocks, but for the filter's sake they end a few samples early.
func Decode(data []byte, finish func(luma, u, v []byte)) (*Picture, error) {
	width, height, err := DecodeConfig(data, int64(len(data)))
	if err != nil {
		return nil, err
	}
	first := firstPartition(data)
	data = data[headerSize:]
	if first >= len(data) {
		return nil, errTruncated
	}
	d := &decoder{r: newBoolReader(data[:first]), finish: finish}
	if !d.r.valid() {
		return nil, errFormat
	}
	if err := d.header(data[first:]); err != nil {
		return nil, err
	}
	d.pic = NewPicture(width, height)
	d.mbW, d.mbH = d.pic.mbW(), d.pic.mbH()
	d.topModes = make([]uint8, 4*d.mbW)
	d.topCtx = make([]contexts, d.mbW)
	if d.mbW*d.mbH >= minParallelMBs && runtime.GOMAXPROCS(0) > 1 {
		err = d.decodeParallel()
	} else {
		err = d.decodeRows()
	}
	if err != nil {
		return nil, err
	}
	return d.pic, nil
}

// decodeRows decodes the macroblocks one after the other.
func (d *decoder) decodeRows() error {
	// Prediction uses unfiltered samples of the row above, so filtering lags
	// behind and saved rows stand in for the picture.
	rec := d.newReconstructor(newTopRow(d.mbW))
	mbs := make([]decodedMB, d.mbW)
	var res residual
	for y := range d.mbH {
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
	for typ := range d.byPos {
		for n := range d.byPos[typ] {
			d.byPos[typ][n] = &d.probs[typ][bands[n]]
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

func (d *decoder) readModes(mb *decodedMB, x int) {
	r := &d.r
	mb.segment = 0
	if d.updateMap {
		if r.get(d.treeProbs[0]) {
			mb.segment = 2
		}
		if r.get(d.treeProbs[1+mb.segment>>1]) {
			mb.segment++
		}
	}
	mb.skip = d.useSkip && r.get(d.skipProb)
	mb.is4x4 = !r.get(145)
	top := d.topModes[4*x:][:4]
	if mb.is4x4 {
		for i := range mb.modes {
			mode := readMode4(r, &subModeProbs[top[i&3]][d.leftModes[i>>2]])
			mb.modes[i] = mode
			top[i&3], d.leftModes[i>>2] = mode, mode
		}
	} else {
		mode := uint8(modeDC)
		if r.get(156) {
			mode = modeH
			if r.get(128) {
				mode = modeTM
			}
		} else if r.get(163) {
			mode = modeV
		}
		mb.modes[0] = mode
		for i := range top {
			top[i], d.leftModes[i] = mode, mode
		}
	}
	mb.modeUV = modeDC
	if r.get(142) {
		mb.modeUV = modeV
		if r.get(114) {
			mb.modeUV = modeH
			if r.get(183) {
				mb.modeUV = modeTM
			}
		}
	}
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

func readMode4(r *boolReader, p *[9]uint8) uint8 {
	value, avail, size, last := r.value, r.n, r.size, 0
	node := int8(0)
	for node >= 0 {
		if avail < 0 {
			r.value, r.n = value, avail
			r.fill()
			value, avail = r.value, r.n
		}
		next := &modeTree[node]
		split := 1 + (size-1)*uint32(p[node])>>8
		top := uint64(split) << 56
		if value < top {
			size = split
			node = next[0]
		} else {
			value -= top
			size -= split
			node = next[1]
		}
		size, last = normalize(size)
		value <<= uint(last)
		avail -= last
	}
	r.value, r.n, r.size, r.last = value, avail, size, last
	return uint8(^node)
}

// readCoefficients reads the levels of a macroblock and dequantizes them.
func (d *decoder) readCoefficients(r *boolReader, mb *decodedMB, res *residual, x int) {
	top, left := &d.topCtx[x], &d.leftCtx
	inner := 0
	if mb.is4x4 {
		inner = 1
	}
	mb.filter = d.filters[mb.segment][inner]
	res.nzRows, res.acRows = [6]uint8{}, [4]uint8{}
	if mb.skip {
		dcTop, dcLeft := top[contextDC], left[contextDC]
		*top, *left = contexts{}, contexts{}
		if mb.is4x4 {
			top[contextDC], left[contextDC] = dcTop, dcLeft
		}
		mb.filter.inner = mb.is4x4
		return
	}
	q := &d.quant[mb.segment]
	typ, first := typeI4, 0
	any := uint8(0)
	if !mb.is4x4 {
		var dc, out block
		nz := uint8(min(d.readBlock(r, typeI16DC, top[contextDC]+left[contextDC], &q.y2, 0, &dc), 1))
		top[contextDC], left[contextDC] = nz, nz
		if nz != 0 {
			any = 1
			inverseWHT(&dc, &out)
			for i, v := range out {
				res.coeffs[i>>2][i&3][0] = v
				if v != 0 {
					res.nzRows[i>>2] |= 1 << (i & 3)
				}
			}
		}
		typ, first = typeI16AC, 1
	}
	for by := range 4 {
		for bx := range 4 {
			end := d.readBlock(r, typ, top[bx]+left[by], &q.y1, first, &res.coeffs[by][bx])
			nz := uint8(min(end, 1))
			res.acRows[by] |= uint8(min(end>>1, 1)) << bx
			top[bx], left[by] = nz, nz
			res.nzRows[by] |= nz << bx
		}
		any |= res.nzRows[by]
	}
	for c := 0; c < 4; c += 2 {
		for by := range 2 {
			for bx := range 2 {
				nz := uint8(min(d.readBlock(r, typeChroma, top[4+c+bx]+left[4+c+by], &q.uv, 0, &res.coeffs[4+by][c+bx]), 1))
				top[4+c+bx], left[4+c+by] = nz, nz
				res.nzRows[4+by] |= nz << (c + bx)
				any |= nz
			}
		}
	}
	mb.filter.inner = mb.is4x4 || any != 0
}

// readBlock reads the coefficients of a block from position n on. It returns
// the end of the coefficients that have tokens, or zero if there are none.
//
// Most of the decoding time is spent here, so the common symbols are decoded
// in place, on local copies of the reader's state. Each takes up to seven bits.
func (d *decoder) readBlock(r *boolReader, typ int, ctx uint8, q *[2]int32, n int, out *block) int {
	probs := &d.byPos[typ]
	p := &probs[n][ctx]
	value, avail, size := r.value, r.n, r.size
	if avail < 0 {
		r.fill()
		value, avail = r.value, r.n
	}
	split := 1 + (size-1)*uint32(p[0])>>8
	top := uint64(split) << 56
	if value < top {
		size, shift := normalize(split)
		r.size = size
		r.value = value << uint(shift)
		r.n = avail - shift
		r.last = shift
		return 0
	}
	value -= top
	size -= split
	var shift int
	size, shift = normalize(size)
	value <<= uint(shift)
	avail -= shift
	for {
		if avail < 28 {
			r.value, r.n = value, avail
			r.fill()
			value, avail = r.value, r.n
		}
		// Is the coefficient zero?
		split := 1 + (size-1)*uint32(p[1])>>8
		top := uint64(split) << 56
		if value < top {
			var shift int
			size, shift = normalize(split)
			value <<= uint(shift)
			avail -= shift
			n++
			if n == 16 {
				r.value, r.n, r.size, r.last = value, avail, size, shift
				return 16
			}
			p = &probs[n][0]
			continue
		}
		value -= top
		size -= split
		var shift int
		size, shift = normalize(size)
		value <<= uint(shift)
		avail -= shift

		// Is it larger than one?
		v := int32(1)
		next := probs[n+1]
		split = 1 + (size-1)*uint32(p[2])>>8
		top = uint64(split) << 56
		if value < top {
			size, shift = normalize(split)
			value <<= uint(shift)
			avail -= shift
			p = &next[1]
		} else {
			value -= top
			size -= split
			r.size, shift = normalize(size)
			r.value = value << uint(shift)
			r.n = avail - shift
			v = readLarge(r, p)
			if r.n < 14 {
				r.fill()
			}
			value, avail, size = r.value, r.n, r.size
			p = &next[2]
		}

		// The sign is unpredictable, so avoid a branch.
		split = (size + 1) >> 1
		_, less := bits.Sub64(value, uint64(split)<<56, 0)
		negative := less - 1 // all ones, or zero
		value -= uint64(split) << 56 & negative
		size = split + (size-2*split)&uint32(negative)
		size, shift = normalize(size)
		value <<= uint(shift)
		avail -= shift
		v = (v ^ int32(negative)) - int32(negative)
		out[zigzag[n&15]&15] = int16(v * q[min(n, 1)])
		n++
		if n == 16 {
			r.value, r.n, r.size, r.last = value, avail, size, shift
			return 16
		}

		// Do more coefficients follow?
		split = 1 + (size-1)*uint32(p[0])>>8
		top = uint64(split) << 56
		if value < top {
			size, shift = normalize(split)
			r.size = size
			r.value = value << uint(shift)
			r.n = avail - shift
			r.last = shift
			return n
		}
		value -= top
		size -= split
		size, shift = normalize(size)
		value <<= uint(shift)
		avail -= shift
	}
}

func readLarge(r *boolReader, p *[probsPerContext]uint8) int32 {
	bit := func(prob uint8) int32 {
		if r.get(prob) {
			return 1
		}
		return 0
	}
	if !r.get(p[3]) {
		if !r.get(p[4]) {
			return 2
		}
		return 3 + bit(p[5])
	}
	if !r.get(p[6]) {
		if !r.get(p[7]) {
			return 5 + bit(159)
		}
		return 7 + 2*bit(165) + bit(145)
	}
	var extra []uint8
	base := int32(3)
	if !r.get(p[8]) {
		if !r.get(p[9]) {
			base, extra = base+8, extraBits3
		} else {
			base, extra = base+8<<1, extraBits4
		}
	} else if !r.get(p[10]) {
		base, extra = base+8<<2, extraBits5
	} else {
		base, extra = base+8<<3, extraBits6
	}
	v := int32(0)
	for _, prob := range extra {
		v = v<<1 | bit(prob)
	}
	return base + v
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
	top    *topRow
	corner [3]byte // samples of Y, U and V above and to the left of the next macroblock
	work   [workLen]byte
}

func (d *decoder) newReconstructor(top *topRow) *reconstructor {
	return &reconstructor{decoder: d, top: top}
}

// reconstruct predicts a macroblock, adds the residuals and stores it.
func (d *reconstructor) reconstruct(mb *decodedMB, res *residual, x, y int) {
	top := d.top
	out := d.work[:]
	stY := d.pic.Stride()
	stC := stY / 2
	oY, oC := 16*(y*stY+x), 8*(y*stC+x)

	var topY, topU, topV, leftY, leftU, leftV []byte
	var ly [16]byte
	var lu, lv [8]byte
	cornerY, cornerU, cornerV := byte(127), byte(127), byte(127)
	if y > 0 {
		topY, topU, topV = top.y[16*x:][:16], top.u[8*x:][:8], top.v[8*x:][:8]
		cornerY, cornerU, cornerV = 129, 129, 129
	}
	if x > 0 {
		// The macroblock to the left is still in the picture, unfiltered.
		for i := range ly {
			ly[i] = d.pic.Y[oY+i*stY-1]
		}
		for i := range lu {
			lu[i], lv[i] = d.pic.U[oC+i*stC-1], d.pic.V[oC+i*stC-1]
		}
		leftY, leftU, leftV = ly[:], lu[:], lv[:]
		if y > 0 {
			cornerY, cornerU, cornerV = d.corner[0], d.corner[1], d.corner[2]
		}
	}

	if mb.is4x4 {
		d.predictBlocks(mb, res, x, topY, leftY, cornerY)
	} else {
		predictMode(out, topY, leftY, cornerY, 16, int(mb.modes[0]))
		for i, nz := range res.nzRows[:4] {
			if nz != 0 {
				row := out[4*i*stride:]
				dsp.InverseDCT4(row, &res.coeffs[i], row)
				res.coeffs[i] = [4]block{}
			}
		}
	}
	predictMode(out[offU:], topU, leftU, cornerU, 8, int(mb.modeUV))
	predictMode(out[offV:], topV, leftV, cornerV, 8, int(mb.modeUV))
	for i, nz := range res.nzRows[4:] {
		if nz != 0 {
			row := out[4*i*stride+offU:]
			dsp.InverseDCT4(row, &res.coeffs[4+i], row)
			res.coeffs[4+i] = [4]block{}
		}
	}

	d.corner = [3]byte{top.y[16*x+15], top.u[8*x+7], top.v[8*x+7]}
	for i := range 16 {
		*(*[16]byte)(d.pic.Y[oY+i*stY:]) = [16]byte(out[i*stride:])
	}
	for i := range 8 {
		*(*[8]byte)(d.pic.U[oC+i*stC:]) = [8]byte(out[i*stride+offU:])
		*(*[8]byte)(d.pic.V[oC+i*stC:]) = [8]byte(out[i*stride+offV:])
	}
	copy(top.y[16*x:][:16], out[15*stride:])
	copy(top.u[8*x:][:8], out[7*stride+offU:])
	copy(top.v[8*x:][:8], out[7*stride+offV:])
}

// predictBlocks reconstructs luma with a mode for each 4x4 block.
func (d *reconstructor) predictBlocks(mb *decodedMB, res *residual, x int, topY, leftY []byte, corner byte) {
	var b i4Border
	b.init(topY, leftY, corner)
	if topY != nil && x+1 < d.mbW {
		copy(b[33:], d.top.y[16*(x+1):][:4])
	}
	out := d.work[:]
	for i, mode := range mb.modes {
		p := out[4*(i>>2)*stride+4*(i&3):]
		dsp.Predict4(p, b.block(i), int(mode))
		if res.nzRows[i>>2]>>(i&3)&1 != 0 {
			c := &res.coeffs[i>>2][i&3]
			if res.acRows[i>>2]>>(i&3)&1 != 0 {
				dsp.InverseDCT(p, c)
			} else {
				addDC(p, (int(c[0])+4)>>3)
			}
			*c = block{}
		}
		b.update(i, p)
	}
}

// addDC adds v to a 4x4 block, which is what the inverse transform does if only
// the first coefficient is not zero.
func addDC(p []byte, v int) {
	for y := range 4 {
		row := p[y*stride:][:4]
		row[0], row[1] = clip8(int(row[0])+v), clip8(int(row[1])+v)
		row[2], row[3] = clip8(int(row[2])+v), clip8(int(row[3])+v)
	}
}
