//go:build !go1.28 || !(arm64 || amd64)

package dsp

const useSIMD = false

func forwardDCT4SIMD(src, pred []byte, out *[4]Block)          { panic("dsp: no SIMD") }
func inverseDCT4SIMD(pred []byte, in *[4]Block, dst []byte)    { panic("dsp: no SIMD") }
func quantize4SIMD(coeffs, levels *[4]Block, m *Matrix) uint64 { panic("dsp: no SIMD") }
func texture4SIMD(p []byte, out *[4]int32)                     { panic("dsp: no SIMD") }
func sse16SIMD(a, b []byte, rows int) int                      { panic("dsp: no SIMD") }
func sse4SIMD(a, b []byte, out *[4]int32)                      { panic("dsp: no SIMD") }

func filterRowSIMD(p []byte, stride int, e Edge)          { panic("dsp: no SIMD") }
func filterRowsSIMD(a, b []byte, stride int, e Edge)      { panic("dsp: no SIMD") }
func filterColumnsSIMD(a, b []byte, stride int, e Edge)   { panic("dsp: no SIMD") }
func bins4SIMD(c *[4]Block)                               { panic("dsp: no SIMD") }
func inverseDCTSIMD(p []byte, in *Block)                  { panic("dsp: no SIMD") }
func predict4SIMD(dst []byte, border *[16]byte, mode int) { panic("dsp: no SIMD") }
func predictTMSIMD(dst, top, left []byte, corner byte)    { panic("dsp: no SIMD") }
func predictAll4SIMD(dst []byte, border *[16]byte)        { panic("dsp: no SIMD") }
func expandSIMD(p []byte, k *expandConsts) int            { panic("dsp: no SIMD") }
func lumaSIMD(dst, rgba []byte) int                       { panic("dsp: no SIMD") }
func pixelResidualsSIMD(out, cur, left, top, topLeft, topRight []uint32, mode int) int {
	panic("dsp: no SIMD")
}
func subtractScaledSIMD(out, v, a, b []int16, ma, mb int8) { panic("dsp: no SIMD") }
func addPredictionSIMD(pix, top, topLeft, topRight []uint32, mode int) int {
	panic("dsp: no SIMD")
}
func addFromLeftSIMD(pix []uint32, left uint32, top, topLeft []uint32, mode int) int {
	panic("dsp: no SIMD")
}
func addGreenSIMD(pix []uint32) int { panic("dsp: no SIMD") }
func addScaledSIMD(pix []uint32, greenToRed, greenToBlue, redToBlue int8) int {
	panic("dsp: no SIMD")
}
func storeRGBASIMD(dst []byte, pix []uint32) int { panic("dsp: no SIMD") }
