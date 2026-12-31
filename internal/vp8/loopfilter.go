package vp8

import "github.com/akazwz/webp/internal/dsp"

// A loopFilter holds the parameters for filtering a macroblock. Differences
// between samples must not exceed the limits for an edge to be filtered.
type loopFilter struct {
	limit    int // of the step across an inner edge; zero disables the filter
	interior int // of the steps beside the edge
	variance int // steps above this get a weaker filter
	inner    bool
}

func newLoopFilter(level, sharpness int) loopFilter {
	level = clamp(level, 0, 63)
	if level == 0 {
		return loopFilter{}
	}
	f := loopFilter{interior: level}
	if sharpness > 0 {
		f.interior >>= 1
		if sharpness > 4 {
			f.interior >>= 1
		}
		f.interior = min(f.interior, 9-sharpness)
	}
	f.interior = max(f.interior, 1)
	f.limit = 2*level + f.interior
	switch {
	case level >= 40:
		f.variance = 2
	case level >= 15:
		f.variance = 1
	}
	return f
}

// edges returns the limits for edges between macroblocks and for those inside.
func (f *loopFilter) edges() (outer, inner dsp.Edge) {
	outer = dsp.Edge{Limit: uint8(f.limit + 4), Interior: uint8(f.interior), Variance: uint8(f.variance), Outer: true}
	inner = dsp.Edge{Limit: uint8(f.limit), Interior: uint8(f.interior), Variance: uint8(f.variance)}
	return
}

// filterRow filters a row of macroblocks.
func (d *decoder) filterRow(mbs []decodedMB, y int) {
	p := d.pic
	stY := p.Stride()
	stC := stY / 2
	for x := range mbs {
		f := &mbs[x].filter
		if f.limit == 0 {
			continue
		}
		oY, oC := 16*((y-d.first)*stY+x), 8*((y-d.first)*stC+x)
		if d.simpleFilter {
			if x > 0 {
				f.simple(p.Y, oY, 1, stY, f.limit+4)
			}
			if f.inner {
				for i := 4; i < 16; i += 4 {
					f.simple(p.Y, oY+i, 1, stY, f.limit)
				}
			}
			if y > 0 {
				f.simple(p.Y, oY, stY, 1, f.limit+4)
			}
			if f.inner {
				for i := 4; i < 16; i += 4 {
					f.simple(p.Y, oY+i*stY, stY, 1, f.limit)
				}
			}
			continue
		}
		outer, inner := f.edges()
		// Chroma planes are filtered together, as are the halves of vertical luma edges.
		if x > 0 {
			dsp.FilterColumns(p.Y[oY-4:], p.Y[oY-4+8*stY:], stY, outer)
			dsp.FilterColumns(p.U[oC-4:], p.V[oC-4:], stC, outer)
		}
		if f.inner {
			dsp.FilterLuma(p.Y, oY, stY, y > 0, outer, inner)
			dsp.FilterColumns(p.U[oC:], p.V[oC:], stC, inner)
		} else if y > 0 {
			dsp.FilterRow(p.Y[oY-4*stY:], stY, outer)
		}
		if y > 0 {
			dsp.FilterRows(p.U[oC-4*stC:], p.V[oC-4*stC:], stC, outer)
		}
		if f.inner {
			dsp.FilterRows(p.U[oC:], p.V[oC:], stC, inner)
		}
	}
}

func absDiff(a, b byte) int {
	d := int(a) - int(b)
	return max(d, -d)
}

// simple filters the edge before p[o]. Samples across the edge are step apart,
// and those along the edge are next apart.
func (f *loopFilter) simple(p []byte, o, step, next, limit int) {
	for range 16 {
		p1, p0, q0, q1 := p[o-2*step], p[o-step], p[o], p[o+step]
		if 4*absDiff(p0, q0)+absDiff(p1, q1) <= 2*limit+1 {
			a := 3*(int(q0)-int(p0)) + min(max(int(p1)-int(q1), -128), 127)
			p[o-step] = clip8(int(p0) + min(max((a+3)>>3, -16), 15))
			p[o] = clip8(int(q0) - min(max((a+4)>>3, -16), 15))
		}
		o += next
	}
}
