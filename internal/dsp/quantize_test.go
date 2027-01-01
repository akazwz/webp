package dsp

import (
	"math/rand/v2"
	"testing"
)

// TestQuantizeScalar compares with the plain formula, mostly around the magnitudes
// that Zero is about.
func TestQuantizeScalar(t *testing.T) {
	r := rand.New(rand.NewPCG(3, 4))
	for range 200000 {
		var m Matrix
		for i := range m.Q {
			q := 4 + r.IntN(300)
			m.Q[i], m.IQ[i] = uint16(q), uint16((1<<quantFix)/q)
			m.Bias[i] = uint32(80+r.IntN(50)) << 9
			m.Sharpen[i] = uint16(r.IntN(q/8 + 1))
		}
		m.SetZero()
		var in, out, wantIn, want Block
		var mask uint16
		for i := range in {
			zero := int(m.Zero[i/4] >> (16 * (i % 4)) & 0xffff)
			v := zero + r.IntN(4) - 2
			if r.IntN(3) == 0 {
				v = r.IntN(zero + 1)
			} else if r.IntN(20) == 0 {
				v = r.IntN(1 << 15)
			}
			in[i] = int16(v)
			if r.IntN(2) == 0 {
				in[i] = -in[i]
			}
		}
		for n, j := range zigzag {
			v := int(in[j])
			l := min((max(v, -v)+int(m.Sharpen[j]))*int(m.IQ[j])+int(m.Bias[j]), (maxLevel+1)<<quantFix-1) >> quantFix
			if l != 0 {
				mask |= 1 << n
			}
			if v < 0 {
				l = -l
			}
			want[n], wantIn[j] = int16(l), int16(l*int(m.Q[j]))
		}
		before := in
		if got := quantizeScalar(&in, &out, &m); got != mask || out != want || in != wantIn {
			t.Fatalf("%v with %v: got %016b, %v, %v, want %016b, %v, %v", before, m, got, out, in, mask, want, wantIn)
		}
	}
}
