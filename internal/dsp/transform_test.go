package dsp

import (
	"math/rand/v2"
	"testing"
)

// TestInverseDCTScalar compares with one formula for all blocks, whichever
// coefficients are zero.
func TestInverseDCTScalar(t *testing.T) {
	reference := func(pred []byte, in *Block, dst []byte) {
		var t [16]int32
		for i := range 4 {
			i0, i1, i2, i3 := int32(in[i]), int32(in[4+i]), int32(in[8+i]), int32(in[12+i])
			c, d := mulSin(i1)-mulCos(i3), mulCos(i1)+mulSin(i3)
			t[i], t[4+i], t[8+i], t[12+i] = i0+i2+d, i0-i2+c, i0-i2-c, i0+i2-d
		}
		for i := range 4 {
			r := t[4*i:]
			c, d := mulSin(r[1])-mulCos(r[3]), mulCos(r[1])+mulSin(r[3])
			for x, v := range [4]int32{r[0] + r[2] + d, r[0] - r[2] + c, r[0] - r[2] - c, r[0] + r[2] - d} {
				dst[i*Stride+x] = clip8(int32(pred[i*Stride+x]) + (v+4)>>3)
			}
		}
	}
	r := rand.New(rand.NewPCG(11, 12))
	for range 200000 {
		var in Block
		for i := range r.IntN(len(in) + 1) {
			in[i] = int16(r.IntN(4001) - 2000)
		}
		var pred, got, want [4 * Stride]byte
		for i := range pred {
			pred[i] = byte(r.Uint32())
		}
		reference(pred[:], &in, want[:])
		inverseDCTScalar(pred[:], &in, got[:])
		if got != want {
			t.Fatalf("inverseDCTScalar differs for %v", in)
		}
		inverseDCTSparse(pred[:], &in, got[:])
		if got != want {
			t.Fatalf("inverseDCTSparse differs for %v", in)
		}
	}
}
