package dsp

// A Placement says where a macroblock belongs, and which edges to filter.
type Placement struct {
	Y, U, V             []byte
	O, OC               int // of the first sample of luma, and of chroma
	Stride, StrideC     int
	Left, Top, Last     bool // whether there are macroblocks on the left and above, but none on the right
	Filter, FilterInner bool // whether to filter at all, and also inside
}
