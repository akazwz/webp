package vp8

// forwardWHT transforms the DC coefficients of the 16 luma blocks.
func forwardWHT(in, out *[16]int16) {
	var t [16]int
	for i := 0; i < 4; i++ {
		r := in[4*i:][:4]
		a0, a1 := int(r[0])+int(r[2]), int(r[1])+int(r[3])
		a2, a3 := int(r[1])-int(r[3]), int(r[0])-int(r[2])
		t[4*i], t[4*i+1], t[4*i+2], t[4*i+3] = a0+a1, a3+a2, a3-a2, a0-a1
	}
	for i := 0; i < 4; i++ {
		a0, a1 := t[i]+t[8+i], t[4+i]+t[12+i]
		a2, a3 := t[4+i]-t[12+i], t[i]-t[8+i]
		out[i] = int16((a0 + a1) >> 1)
		out[4+i] = int16((a3 + a2) >> 1)
		out[8+i] = int16((a3 - a2) >> 1)
		out[12+i] = int16((a0 - a1) >> 1)
	}
}

func inverseWHT(in, out *[16]int16) {
	var t [16]int
	for i := 0; i < 4; i++ {
		a0, a1 := int(in[i])+int(in[12+i]), int(in[4+i])+int(in[8+i])
		a2, a3 := int(in[4+i])-int(in[8+i]), int(in[i])-int(in[12+i])
		t[i], t[8+i], t[4+i], t[12+i] = a0+a1, a0-a1, a3+a2, a3-a2
	}
	for i := 0; i < 4; i++ {
		r := t[4*i:][:4]
		dc := r[0] + 3
		a0, a1 := dc+r[3], r[1]+r[2]
		a2, a3 := r[1]-r[2], dc-r[3]
		out[4*i] = int16((a0 + a1) >> 3)
		out[4*i+1] = int16((a3 + a2) >> 3)
		out[4*i+2] = int16((a0 - a1) >> 3)
		out[4*i+3] = int16((a3 - a2) >> 3)
	}
}
