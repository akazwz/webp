//go:build !go1.28 || !(arm64 || amd64)

package dsp

const useSIMD = false

func forwardDCT4SIMD(src, pred []byte, out *[4]Block)           { panic("dsp: no SIMD") }
func forwardDCT2SIMD(src, pred []byte, out *[2]Block)           { panic("dsp: no SIMD") }
func forwardDCTSIMD(src, pred []byte, out *Block)               { panic("dsp: no SIMD") }
func inverseDCT4SIMD(pred []byte, in *[4]Block, dst []byte)     { panic("dsp: no SIMD") }
func inverseDCT4FastSIMD(pred []byte, in *[4]Block, dst []byte) { panic("dsp: no SIMD") }
func inverseDCT2SIMD(pred []byte, in *[2]Block, dst []byte)     { panic("dsp: no SIMD") }
func addDC4SIMD(pred []byte, dc *[4]int16, dst []byte)          { panic("dsp: no SIMD") }
func quantize4SIMD(coeffs, levels *[4]Block, m *Matrix) uint64  { panic("dsp: no SIMD") }
func quantize2SIMD(coeffs, levels *[2]Block, m *Matrix) uint32  { panic("dsp: no SIMD") }
func quantizeSIMD(in, out *Block, m *Matrix) uint16             { panic("dsp: no SIMD") }
func texture4SIMD(p []byte, out *[4]int32)                      { panic("dsp: no SIMD") }
func texture4ACSIMD(p []byte, out *[4]int32) int32              { panic("dsp: no SIMD") }
func texture2SIMD(p []byte, out *[2]int32)                      { panic("dsp: no SIMD") }
func sse16SIMD(a, b []byte, rows int) int                       { panic("dsp: no SIMD") }
func sse4SIMD(a, b []byte, out *[4]int32)                       { panic("dsp: no SIMD") }
func sse2SIMD(a, b []byte, out *[2]int32)                       { panic("dsp: no SIMD") }

func filterRowSIMD(p []byte, stride int, e Edge)                          { panic("dsp: no SIMD") }
func filterRowsSIMD(a, b []byte, stride int, e Edge)                      { panic("dsp: no SIMD") }
func filterColumnsSIMD(a, b []byte, stride int, e Edge)                   { panic("dsp: no SIMD") }
func fill16SIMD(d *[15*Stride + 16]byte, v byte)                          { panic("dsp: no SIMD") }
func filterLumaSIMD(p []byte, o, stride int, top bool, outer, inner Edge) { panic("dsp: no SIMD") }
func bins4SIMD(c *[4]Block)                                               { panic("dsp: no SIMD") }
func inverseDCTSIMD(p []byte, in *Block)                                  { panic("dsp: no SIMD") }
func inverseDCTFastSIMD(p []byte, in *Block)                              { panic("dsp: no SIMD") }
func addDCSIMD(p []byte, v int)                                           { panic("dsp: no SIMD") }
func predict4SIMD(dst []byte, border *[16]byte, mode int)                 { panic("dsp: no SIMD") }
func reconstructLuma4SIMD(dst []byte, stride int, m *Luma4)               { panic("dsp: no SIMD") }
func predictTMSIMD(dst, top, left []byte, corner byte)                    { panic("dsp: no SIMD") }
func predictAll4SIMD(dst []byte, border *[16]byte)                        { panic("dsp: no SIMD") }
func predictBasic4SIMD(dst []byte, border *[16]byte)                      { panic("dsp: no SIMD") }
func predictDiag4SIMD(dst []byte, border *[16]byte)                       { panic("dsp: no SIMD") }
func nonZeroMask256SIMD(counts *[256]uint32, mask *[4]uint64) {
	panic("dsp: no SIMD")
}
func expandSIMD(p []byte, k *expandConsts) int { panic("dsp: no SIMD") }
func lumaSIMD(dst, rgba []byte) int            { panic("dsp: no SIMD") }
func rgbaToYUV420SIMD(y0, y1, u, v, r0, r1 []byte) (int, bool) {
	panic("dsp: no SIMD")
}
func pixelResidualsSIMD(out, cur, left, top, topLeft, topRight []uint32, mode int) int {
	panic("dsp: no SIMD")
}
func pixelResidualsL1SIMD(cur, left, top, topLeft, topRight []uint32, mode int) (int, uint32) {
	panic("dsp: no SIMD")
}
func subtractGreenSIMD(pix []uint32) int                   { panic("dsp: no SIMD") }
func subtractScaledSIMD(out, v, a, b []int16, ma, mb int8) { panic("dsp: no SIMD") }
func addPredictionSIMD(pix, top, topLeft, topRight []uint32, mode int) int {
	panic("dsp: no SIMD")
}
func addFromLeftSIMD(pix []uint32, left uint32, top, topLeft, topRight []uint32, mode int) int {
	panic("dsp: no SIMD")
}
func addGreenSIMD(pix []uint32) int { panic("dsp: no SIMD") }
func addScaledSIMD(pix []uint32, greenToRed, greenToBlue, redToBlue int8) int {
	panic("dsp: no SIMD")
}
func crossColorStatsSIMD(pix []uint32, width, x0, y0, x1, y1 int) (int32, int32, int32, int32, int32) {
	panic("dsp: no SIMD")
}
func subScaledTileSIMD(pix []uint32, width, x0, y0, x1, y1 int, greenToRed, greenToBlue, redToBlue int8) {
	panic("dsp: no SIMD")
}
func storeRGBASIMD(dst []byte, pix []uint32) int        { panic("dsp: no SIMD") }
func loadRGBASIMD(dst []uint32, src []byte) (int, bool) { panic("dsp: no SIMD") }

func blendChromaSIMD(dst []uint16, near, far []byte) int { panic("dsp: no SIMD") }

func yuvToNRGBASIMD(dst, y []byte, u, v []uint16, alpha []byte) int { panic("dsp: no SIMD") }

func greenSIMD(dst []byte, pix []uint32) int { panic("dsp: no SIMD") }

const fromLeftModes = 0

func unfilterHorizontalSIMD(row []byte, left byte) int { panic("dsp: no SIMD") }

func unfilterVerticalSIMD(row, top []byte) int { panic("dsp: no SIMD") }

func unfilterGradientSIMD(row, top []byte, left byte) int { panic("dsp: no SIMD") }

func storeHashedSIMD(table *[1 << 11]uint32, pix []uint32, mul uint32, shift uint) int {
	panic("dsp: no SIMD")
}

func addGreenStoreRGBASIMD(dst []byte, pix []uint32) int { panic("dsp: no SIMD") }

func flatRunSIMD(pix, top []uint32, left uint32) int { panic("dsp: no SIMD") }

func zeroRunSIMD(pix []uint32, mask uint32) int { panic("dsp: no SIMD") }

func addScaledTilesSIMD(pix, multipliers []uint32, bits int) int { panic("dsp: no SIMD") }

func lastHashedSIMD(pix []uint32, mul uint32, shift uint, slot uint32) int {
	panic("dsp: no SIMD")
}
