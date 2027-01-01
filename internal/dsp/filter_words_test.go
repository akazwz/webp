package dsp

import (
	"bytes"
	"math/rand/v2"
	"testing"
)

func absDiff(a, b byte) int32 {
	d := int32(a) - int32(b)
	return max(d, -d)
}

// filterScalar filters eight positions. Samples across the edge are step
// apart, and positions along it are next apart.
func filterScalar(p []byte, step, next int, e Edge) {
	clamp := func(v int32) int32 { return min(max(v, -128), 127) }
	limit, interior := 2*int32(e.Limit)+1, int32(e.Interior)
	for i := range 8 {
		s := p[i*next : i*next+7*step+1]
		p1, p0, q0, q1 := s[2*step], s[3*step], s[4*step], s[5*step]
		if 4*absDiff(p0, q0)+absDiff(p1, q1) > limit {
			continue
		}
		p3, p2, q2, q3 := s[0], s[step], s[6*step], s[7*step]
		dp, dq := absDiff(p1, p0), absDiff(q1, q0)
		if max(absDiff(p3, p2), absDiff(p2, p1), dp, absDiff(q3, q2), absDiff(q2, q1), dq) > interior {
			continue
		}
		a := 3 * (int32(q0) - int32(p0))
		steep := max(dp, dq) > int32(e.Variance)
		if steep || e.Outer {
			a += clamp(int32(p1) - int32(q1))
		}
		a = clamp(a)
		if e.Outer && !steep {
			a1, a2, a3 := (27*a+63)>>7, (18*a+63)>>7, (9*a+63)>>7
			s[step], s[2*step], s[3*step] = clip8(int32(p2)+a3), clip8(int32(p1)+a2), clip8(int32(p0)+a1)
			s[4*step], s[5*step], s[6*step] = clip8(int32(q0)-a1), clip8(int32(q1)-a2), clip8(int32(q2)-a3)
			continue
		}
		a1, a2 := min(a+4, 127)>>3, min(a+3, 127)>>3
		s[3*step], s[4*step] = clip8(int32(p0)+a2), clip8(int32(q0)-a1)
		if !steep {
			a3 := (a1 + 1) >> 1
			s[2*step], s[5*step] = clip8(int32(p1)+a3), clip8(int32(q1)-a3)
		}
	}
}

func TestFilterWords(t *testing.T) {
	r := rand.New(rand.NewPCG(7, 8))
	const stride = 11
	changed := 0
	for n := range 300000 {
		p := make([]byte, 8*stride)
		base, spread := r.IntN(256), 1<<r.IntN(8)
		for i := range p {
			p[i] = byte(min(max(base+r.IntN(2*spread)-spread, 0), 255))
		}
		e := Edge{uint8(r.IntN(194)), uint8(1 + r.IntN(63)), uint8(r.IntN(3)), n%2 == 0}
		if n%3 == 0 { // filter as much as possible
			e.Limit, e.Interior = 193, 63
		}
		for _, columns := range []bool{false, true} {
			got, want := bytes.Clone(p), bytes.Clone(p)
			if columns {
				filterColumn8(got, stride, e)
				filterScalar(want, 1, stride, e)
			} else {
				filterRow8(got, stride, e)
				filterScalar(want, stride, 1, e)
			}
			if !bytes.Equal(got, want) {
				t.Fatalf("columns %v, %+v: %v becomes %v, want %v", columns, e, p, got, want)
			}
			if !bytes.Equal(p, want) {
				changed++
			}
		}
	}
	if changed < 100000 {
		t.Errorf("only %d blocks changed", changed)
	}
}
