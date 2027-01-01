package dsp

import (
	"math/rand/v2"
	"testing"
)

// textureReference is textureScalar with one number in a variable.
func textureReference(p []byte) int32 {
	var t [16]int32
	for i := 0; i < 4; i++ {
		r := p[i*Stride:][:4]
		a0, a1 := int32(r[0])+int32(r[2]), int32(r[1])+int32(r[3])
		a2, a3 := int32(r[1])-int32(r[3]), int32(r[0])-int32(r[2])
		t[4*i], t[4*i+1], t[4*i+2], t[4*i+3] = a0+a1, a3+a2, a3-a2, a0-a1
	}
	var sum int32
	for i := 0; i < 4; i++ {
		a0, a1 := t[i]+t[8+i], t[4+i]+t[12+i]
		a2, a3 := t[4+i]-t[12+i], t[i]-t[8+i]
		sum += int32(spectralWeights[i])*abs(a0+a1) +
			int32(spectralWeights[4+i])*abs(a3+a2) +
			int32(spectralWeights[8+i])*abs(a3-a2) +
			int32(spectralWeights[12+i])*abs(a0-a1)
	}
	return sum
}

func TestTextureScalar(t *testing.T) {
	r := rand.New(rand.NewPCG(7, 8))
	var p [4 * Stride]byte
	for i := range 100000 {
		for y := range 4 {
			for x := range 4 {
				p[y*Stride+x] = byte(r.Uint32())
				if i%2 == 0 { // the largest differences
					p[y*Stride+x] = -(p[y*Stride+x] & 1)
				}
			}
		}
		if got, want := textureScalar(p[:]), textureReference(p[:]); got != want {
			t.Fatalf("got %d, want %d", got, want)
		}
	}
}
