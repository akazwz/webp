package vp8l

import "testing"

// The tests in this file are based on those of libwebp, see THIRD_PARTY_NOTICES.

func TestBuildCodeTable(t *testing.T) {
	for _, c := range []struct {
		lengths []uint8
		ok      bool
	}{
		{[]uint8{0, 0, 0, 0}, false},
		{[]uint8{0, 0, 1, 0}, true},
		{[]uint8{1, 1}, true},
		{[]uint8{2, 1, 2}, true},
		{[]uint8{1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 4}, false},
		{[]uint8{1, 2}, false}, // incomplete
		{[]uint8{2, 2, 2}, false},
		{[]uint8{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 15}, true},
		{[]uint8{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}, false},
	} {
		if err := new(decoder).build(new(codeTable), c.lengths); (err == nil) != c.ok {
			t.Errorf("%v: %v", c.lengths, err)
		}
	}
}

// putSimpleCode writes a code with one symbol of eight bits.
func putSimpleCode(w *bitWriter, symbol int) {
	w.put(0b101, 3)
	w.put(uint32(symbol), 8)
}

func readTestCode(w *bitWriter, symbols int) error {
	d := &decoder{r: bitReader{data: append(w.finish(), make([]byte, 8)...)}}
	return d.readCode(new(codeTable), make([]uint8, symbols))
}

func TestSimpleCodes(t *testing.T) {
	for _, c := range []struct {
		symbol, symbols int
		ok              bool
	}{{255, 256, true}, {numDistanceCodes - 1, numDistanceCodes, true}, {numDistanceCodes, numDistanceCodes, false}, {255, numDistanceCodes, false}} {
		w := new(bitWriter)
		putSimpleCode(w, c.symbol)
		if err := readTestCode(w, c.symbols); (err == nil) != c.ok {
			t.Errorf("%+v: %v", c, err)
		}
	}
}

// TestZeroRuns fills the code lengths exactly, and then by one too many.
func TestZeroRuns(t *testing.T) {
	const symbols = numLiterals + numLengthCodes
	for last, ok := range map[int]bool{symbols - 2 - 138 - 129: true, symbols - 1 - 138 - 129: false} {
		w := new(bitWriter)
		w.put(0, 1)
		w.put(0, 4) // the lengths of four codes follow: 17, 18, 0 and 1
		for _, n := range []uint32{0, 1, 0, 1} {
			w.put(n, 3)
		}
		w.put(0, 1)
		w.put(0, 2) // two codes of length 1
		for _, run := range []int{138, 129, last} {
			w.put(1, 1)
			w.put(uint32(run-11), 7)
		}
		if err := readTestCode(w, symbols); (err == nil) != ok {
			t.Errorf("last run %d: %v", last, err)
		}
	}
}

// TestManyGroups uses the groups of prefix codes out of order.
func TestManyGroups(t *testing.T) {
	const size, perRow, groups = 64, 16, 201
	color := func(g int) uint32 { return black | uint32(g)<<16 | uint32(255-g)<<8 | uint32(g*7&255) }
	index := make([]int, perRow*perRow)
	index[0], index[1] = 1, 0
	for g := 2; g < groups; g++ {
		index[g] = g
	}
	w := new(bitWriter)
	w.put(signature, 8)
	w.put(size-1, 14)
	w.put(size-1, 14)
	w.put(1, 4)
	w.put(0b0100, 3) // no transform, no cache; the regions
	w.put(0, 3)      // of 4x4 pixels
	w.put(0, 1)
	// 256 literals, all with codes of eight bits.
	w.put(0, 1)
	w.put(12-4, 4)
	for i := range 12 {
		w.put(uint32(i/11), 3)
	}
	w.put(1, 1)
	w.put(3, 3)
	w.put(254, 8)
	for range 4 {
		putSimpleCode(w, 0)
	}
	for _, g := range index {
		for i := 7; i >= 0; i-- {
			w.put(uint32(g>>i&1), 1)
		}
	}
	for g := range groups {
		c := color(g)
		for _, s := range []uint32{c >> 8 & 255, c >> 16 & 255, c & 255, 255, 0} {
			putSimpleCode(w, int(s))
		}
	}
	pix, _, err := decode(append(w.finish(), make([]byte, 8)...))
	if err != nil {
		t.Fatal(err)
	}
	for i, p := range pix {
		if want := color(index[i/size/4*perRow+i%size/4]); p != want {
			t.Fatalf("pixel %d is %#x, want %#x", i, p, want)
		}
	}
}
