//go:build !(go1.28 && amd64)

package dsp

// HasBlockFilter reports whether a BlockFilter can be used.
func HasBlockFilter() bool { return false }

// A BlockFilter would filter macroblocks before they are stored.
type BlockFilter struct{ Right, RightChroma [16]byte }

// SetLimits is not available.
func (f *BlockFilter) SetLimits(outer, inner Edge) { panic("dsp: no SIMD") }

// Store is not available.
func (f *BlockFilter) Store(src *[16 * Stride]byte, p *Placement) { panic("dsp: no SIMD") }

// StoreFlat is not available.
func (f *BlockFilter) StoreFlat(y, u, v uint8, p *Placement) bool { panic("dsp: no SIMD") }

// FillBlock is not available.
func FillBlock(dst *[16 * Stride]byte, y0, y1, u, v uint64) { panic("dsp: no SIMD") }
