package dsp

// BlendChroma stores 3*near + far in the elements of dst after the first, for
// YUVToNRGBA. It repeats the first and the last one, at the borders of the image.
func BlendChroma(dst []uint16, near, far []byte) {
	n := len(near)
	far, d := far[:n], dst[1:][:n+1]
	i := 0
	if useSIMD {
		i = blendChromaSIMD(d, near, far)
	}
	for ; i < n; i++ {
		d[i] = 3*uint16(near[i]) + uint16(far[i])
	}
	dst[0], d[n] = d[0], d[n-1]
}

// YUVToNRGBA converts a row from limited range BT.601, interpolating between the
// chroma samples from BlendChroma. If alpha is nil, the result is opaque.
func YUVToNRGBA(dst, y []byte, u, v []uint16, alpha []byte) {
	dst = dst[:4*len(y)]
	i := 0
	if useSIMD {
		i = yuvToNRGBASIMD(dst, y, u, v, alpha)
	}
	for ; i < len(y); i++ {
		// The closest samples weigh three times as much as the second closest.
		near := i/2 + 1
		far := near - 1 + i&1*2
		cu, cv := (3*int32(u[near])+int32(u[far])+8)>>4, (3*int32(v[near])+int32(v[far])+8)>>4
		// 14 fractional bits, in two steps.
		l := int32(y[i]) * 19077 >> 8
		q := dst[4*i:][:4]
		q[0] = clampFixed(l + cv*26149>>8 - 14234)
		q[1] = clampFixed(l - cu*6419>>8 - cv*13320>>8 + 8708)
		q[2] = clampFixed(l + cu*33050>>8 - 17685)
		q[3] = 255
		if alpha != nil {
			q[3] = alpha[i]
		}
	}
}

// clampFixed rounds a number with 6 fractional bits down to a byte.
func clampFixed(v int32) byte { return byte(min(max(v>>6, 0), 255)) }
