package vp8l

import "testing"

// FuzzCodeTable builds the tables of arbitrary prefix codes and compares them
// with the definition of the code, for everything the input can start with.
// Arbitrary files hardly ever contain a complete code with long codewords.
func FuzzCodeTable(f *testing.F) {
	const alphabet = numLiterals + numLengthCodes + 1<<maxCacheBits
	f.Add([]byte{0}, uint16(1), uint16(0), uint8(0))           // one symbol
	f.Add([]byte{0}, uint16(16), uint16(0), uint8(0))          // one codeword of each length
	f.Add([]byte{0, 0, 1, 0}, uint16(40), uint16(0), uint8(0)) // several second tables
	f.Add([]byte{7, 90, 200, 31}, uint16(256), uint16(0), uint8(0))
	f.Add([]byte("a large alphabet"), uint16(alphabet), uint16(0), uint8(0))
	f.Add([]byte{0, 0}, uint16(16), uint16(3), uint8(15)) // not a complete code
	f.Fuzz(func(t *testing.T, choices []byte, symbols, changed uint16, change uint8) {
		n := int(symbols)
		if len(choices) == 0 || n == 0 || n > alphabet {
			return
		}
		choice := func(i, n int) int {
			return (int(choices[2*i%len(choices)]) | int(choices[(2*i+1)%len(choices)])<<8) % n
		}
		// Split codewords until there is one for each symbol. Every
		// complete code can result.
		lengths := []uint8{0}
		for i := 0; len(lengths) < n; i++ {
			k := choice(i, len(lengths))
			for lengths[k] == maxCodeLength {
				k = (k + 1) % len(lengths)
			}
			lengths[k]++
			lengths = append(lengths, lengths[k])
		}
		if n == 1 {
			lengths[0] = 1
		}
		for i := range lengths {
			k := choice(i, n)
			lengths[i], lengths[k] = lengths[k], lengths[i]
		}
		// Unused symbols, and a length that the code may not have room for.
		lengths = append(lengths, make([]uint8, min(int(change>>4), alphabet-n))...)
		if change&15 != 0 {
			lengths[int(changed)%len(lengths)] = change & 15
		}

		// The table of another code comes first, as in a file.
		d := new(decoder)
		other := []uint8{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 15}
		var before, table codeTable
		if err := buildLengths(d, &before, other); err != nil {
			t.Fatal(err)
		}
		want, ok := slowTable(lengths)
		if err := buildLengths(d, &table, lengths); (err == nil) != ok {
			t.Fatalf("%v: %v, want ok %v", lengths, err, ok)
		}
		if ok {
			checkTable(t, &table, d.sub, want)
		}
		want, _ = slowTable(other)
		checkTable(t, &before, d.sub, want)
	})
}

func buildLengths(d *decoder, t *codeTable, lengths []uint8) error {
	d.code.reset()
	for s, n := range lengths {
		if n > 0 {
			d.code.add(s, n)
		}
	}
	return d.build(t)
}

type codeword struct {
	symbol uint32
	length uint
}

// slowTable returns the codeword that each input of maxCodeLength bits starts
// with. It follows the specification: codewords of the same length are
// consecutive numbers, in the order of the symbols, sent from the highest bit.
func slowTable(lengths []uint8) (table []codeword, ok bool) {
	table = make([]codeword, 1<<maxCodeLength)
	used, last := 0, 0
	for s, n := range lengths {
		if n > 0 {
			used++
			last = s
		}
	}
	if used == 1 { // takes no bits
		for i := range table {
			table[i].symbol = uint32(last)
		}
		return table, true
	}
	next := 0 // the first input not assigned yet, with the first bit highest
	for n := 1; n <= maxCodeLength; n++ {
		for s, length := range lengths {
			if int(length) != n {
				continue
			}
			for range 1 << (maxCodeLength - n) {
				if next == len(table) {
					return nil, false // too many codewords
				}
				reversed := 0
				for b := range maxCodeLength {
					reversed |= next >> b & 1 << (maxCodeLength - 1 - b)
				}
				table[reversed] = codeword{uint32(s), uint(n)}
				next++
			}
		}
	}
	return table, next == len(table)
}

func checkTable(t *testing.T, table *codeTable, sub []uint32, want []codeword) {
	t.Helper()
	for i, w := range want {
		// What follows must not matter.
		for _, rest := range []uint64{0, 1<<64 - 1<<maxCodeLength} {
			if s, n := table.next(uint64(i)|rest, sub); s != w.symbol || n != w.length {
				t.Fatalf("input %015b: symbol %d of %d bits, want %d of %d", i, s, n, w.symbol, w.length)
			}
		}
	}
}
