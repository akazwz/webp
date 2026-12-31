package dsp

// UnfilterHorizontal adds to each sample the one before, starting with left.
func UnfilterHorizontal(row []byte, left byte) {
	if useSIMD {
		if n := unfilterHorizontalSIMD(row, left); n > 0 {
			row, left = row[n:], row[n-1]
		}
	}
	for i, v := range row {
		left += v
		row[i] = left
	}
}

// UnfilterVertical adds the samples above.
func UnfilterVertical(row, top []byte) {
	top = top[:len(row)]
	if useSIMD {
		n := unfilterVerticalSIMD(row, top)
		row, top = row[n:], top[n:]
	}
	for i, v := range top {
		row[i] += v
	}
}

// UnfilterGradient adds left+above-corner, limited to the range of samples. The
// samples above start with the first corner, so there is one more.
func UnfilterGradient(row, top []byte, left byte) {
	top = top[:len(row)+1]
	if useSIMD {
		if n := unfilterGradientSIMD(row, top, left); n > 0 {
			row, top, left = row[n:], top[n:], row[n-1]
		}
	}
	corner := int(top[0])
	for i, v := range row {
		t := int(top[i+1])
		left = v + byte(min(max(int(left)+t-corner, 0), 255))
		row[i] = left
		corner = t
	}
}
