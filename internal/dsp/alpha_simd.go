//go:build go1.28 && (arm64 || amd64)

package dsp

import "simd/archsimd"

// prefixSums adds to each byte all bytes before it.
func prefixSums(v u8x16) u8x16 {
	var zero u8x16
	v = v.Add(zero.ConcatWindow(v, 15))
	v = v.Add(zero.ConcatWindow(v, 14))
	v = v.Add(zero.ConcatWindow(v, 12))
	return v.Add(zero.ConcatWindow(v, 8))
}

func unfilterHorizontalSIMD(row []byte, left byte) int {
	n := 0
	for ; n+16 <= len(row); n += 16 {
		p := (*[16]byte)(row[n : n+16 : n+16])
		prefixSums(archsimd.LoadUint8x16Array(p)).Add(archsimd.BroadcastUint8x16(left)).StoreArray(p)
		left = p[15]
	}
	return n
}

func unfilterVerticalSIMD(row, top []byte) int {
	n := 0
	for ; n+16 <= len(row); n += 16 {
		p := (*[16]byte)(row[n : n+16 : n+16])
		archsimd.LoadUint8x16Array(p).Add(load16(top[n:])).StoreArray(p)
	}
	return n
}

// unfilterGradientSIMD first ignores the limits. Then the differences to the
// samples above just add up. The result is right if each sample follows from the
// one before in the way that has limits. Otherwise, repeating that step gets at
// least one more right each time.
func unfilterGradientSIMD(row, top []byte, left byte) int {
	n := 0
	for ; n+16 <= len(row); n += 16 {
		p := (*[16]byte)(row[n : n+16 : n+16])
		v, corner, t := archsimd.LoadUint8x16Array(p), load16(top[n:]), load16(top[n+1:])
		// Of the difference to add and the one to subtract, one is zero.
		more, less := t.SubSaturated(corner), corner.SubSaturated(t)
		first := archsimd.BroadcastUint8x16(left)
		out := prefixSums(v).Add(t).Add(archsimd.BroadcastUint8x16(left - top[n]))
		for {
			next := first.ConcatWindow(out, 15).AddSaturated(more).SubSaturated(less).Add(v)
			d := next.Xor(out).ReshapeToUint64s()
			if d.Elem(0)|d.Elem(1) == 0 {
				break
			}
			out = next
			for range 3 {
				out = first.ConcatWindow(out, 15).AddSaturated(more).SubSaturated(less).Add(v)
			}
		}
		out.StoreArray(p)
		left = p[15]
	}
	return n
}
