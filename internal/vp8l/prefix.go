package vp8l

import "slices"

// codeWords holds the code of each symbol: its bits, reversed, in the
// upper half of the word and its length in the lower half.
type codeWords []uint32

func (c codeWords) put(w *bitWriter, symbol int) {
	v := c[symbol]
	w.put(v>>16, int(v&0xffff))
}

// codeLengths computes the lengths of an optimal prefix code of at most limit
// bits. A lone symbol gets length one.
func codeLengths(counts []uint32, limit int) []uint8 {
	type node struct {
		count       uint64
		left, right int32
	}
	lengths := make([]uint8, len(counts))
	symbols := make([]uint64, 0, len(counts)) // count and symbol
	for s, n := range counts {
		if n > 0 {
			symbols = append(symbols, uint64(n)<<16|uint64(s))
		}
	}
	if len(symbols) == 1 {
		lengths[symbols[0]&0xffff] = 1
	}
	if len(symbols) < 2 {
		return lengths
	}
	slices.Sort(symbols)
	n := len(symbols)
	nodes := make([]node, 2*n-1)
	depth := make([]uint8, 2*n-1)
	// Raising the smallest counts flattens the tree until it fits.
	for least := uint64(1); ; least *= 2 {
		for i, s := range symbols {
			nodes[i] = node{count: max(s>>16, least)}
		}
		leaf, inner := 0, n
		for k := n; k < len(nodes); k++ {
			var pick [2]int32
			for i := range pick {
				if inner >= k || leaf < n && nodes[leaf].count <= nodes[inner].count {
					pick[i] = int32(leaf)
					leaf++
				} else {
					pick[i] = int32(inner)
					inner++
				}
			}
			nodes[k] = node{nodes[pick[0]].count + nodes[pick[1]].count, pick[0], pick[1]}
		}
		depth[len(nodes)-1] = 0
		deepest := uint8(0)
		for k := len(nodes) - 1; k >= n; k-- {
			d := depth[k] + 1
			depth[nodes[k].left], depth[nodes[k].right] = d, d
			deepest = max(deepest, d)
		}
		if int(deepest) <= limit {
			break
		}
	}
	for i, s := range symbols {
		lengths[s&0xffff] = depth[i]
	}
	return lengths
}

// assignCodes derives the canonical codes. A lone symbol takes no bits.
func assignCodes(lengths []uint8) codeWords {
	words := make(codeWords, len(lengths))
	var count, next [maxCodeLength + 2]uint32
	used := 0
	for _, n := range lengths {
		if n > 0 {
			count[n]++
			used++
		}
	}
	if used < 2 {
		return words
	}
	for n := 1; n <= maxCodeLength; n++ {
		next[n+1] = (next[n] + count[n]) << 1
	}
	for s, n := range lengths {
		if n > 0 {
			reversed := uint32(0)
			for i, c := uint8(0), next[n]; i < n; i++ {
				reversed = reversed<<1 | c>>i&1
			}
			next[n]++
			words[s] = reversed<<16 | uint32(n)
		}
	}
	return words
}

// smoothCounts evens out counts that are nearly equal, so that code lengths
// repeat and take less space.
func smoothCounts(counts []uint32) []uint32 {
	n := len(counts)
	for n > 0 && counts[n-1] == 0 {
		n--
	}
	out := slices.Clone(counts)
	if n < 3 {
		return out
	}
	c := out[:n]
	// Leave runs alone that are already cheap.
	keep := make([]bool, n)
	for i := 0; i < n; {
		j := i + 1
		for j < n && c[j] == c[i] {
			j++
		}
		if c[i] == 0 && j-i >= 5 || c[i] != 0 && j-i >= 7 {
			for k := i; k < j; k++ {
				keep[k] = true
			}
		}
		i = j
	}
	run, sum := 0, uint32(0)
	limit := (c[0] + c[1] + c[2]) / 3
	for i := 0; i <= n; i++ {
		if i == n || keep[i] || i > 0 && keep[i-1] || max(c[i], limit)-min(c[i], limit) >= 4 {
			if run >= 4 || run >= 3 && sum == 0 {
				v := uint32(0)
				if sum > 0 {
					v = max((sum+uint32(run)/2)/uint32(run), 1)
				}
				for k := i - run; k < i; k++ {
					c[k] = v
				}
			}
			run, sum = 0, 0
			switch {
			case i+2 < n:
				limit = (c[i] + c[i+1] + c[i+2]) / 3
			case i < n:
				limit = c[i]
			}
		}
		run++
		if i < n {
			sum += c[i]
			if run >= 4 {
				limit = (sum + uint32(run)/2) / uint32(run)
			}
		}
	}
	return out
}

// putCode writes a prefix code for the counted symbols and returns it.
func putCode(w *bitWriter, counts []uint32) codeWords {
	var used [2]int
	n := 0
	for s, c := range counts {
		if c > 0 {
			if n < 2 {
				used[n] = s
			}
			n++
		}
	}
	if n <= 2 && used[0] < 256 && used[1] < 256 {
		w.put(1, 1)
		w.putBool(n == 2)
		if used[0] < 2 {
			w.put(uint32(used[0])<<1, 2)
		} else {
			w.put(uint32(used[0])<<1|1, 9)
		}
		lengths := make([]uint8, len(counts))
		if n > 0 {
			lengths[used[0]] = 1
		}
		if n == 2 {
			w.put(uint32(used[1]), 8)
			lengths[used[1]] = 1
		}
		return assignCodes(lengths)
	}

	// Smoothing the counts pays off only sometimes.
	var best []uint8
	var bestRuns []lengthRun
	bestSize := 0
	for i, c := range [2][]uint32{counts, smoothCounts(counts)} {
		lengths := codeLengths(c, maxCodeLength)
		runs := lengthRuns(lengths)
		size := 0
		var h [19]uint32
		for _, r := range runs {
			h[r.symbol]++
			size += r.extraBits()
		}
		for s, n := range codeLengths(h[:], 7) {
			size += int(h[s]) * int(n)
		}
		for s, n := range lengths {
			size += int(counts[s]) * int(n)
		}
		if i == 0 || size < bestSize {
			best, bestRuns, bestSize = lengths, runs, size
		}
	}
	putLengths(w, bestRuns)
	return assignCodes(best)
}

// A lengthRun is a symbol of the code that stores code lengths.
type lengthRun struct{ symbol, extra uint8 }

func (r lengthRun) extraBits() int {
	switch r.symbol {
	case 16:
		return 2
	case 17:
		return 3
	case 18:
		return 7
	}
	return 0
}

// lengthRuns run-length encodes lengths, dropping trailing zeros.
func lengthRuns(lengths []uint8) []lengthRun {
	n := len(lengths)
	for n > 0 && lengths[n-1] == 0 {
		n--
	}
	var runs []lengthRun
	previous := uint8(8)
	for i := 0; i < n; {
		v := lengths[i]
		j := i + 1
		for j < n && lengths[j] == v {
			j++
		}
		k := j - i
		i = j
		if v == 0 {
			for k >= 11 {
				m := min(k, 138)
				runs = append(runs, lengthRun{18, uint8(m - 11)})
				k -= m
			}
			if k >= 3 {
				runs = append(runs, lengthRun{17, uint8(k - 3)})
				k = 0
			}
		} else {
			if v != previous {
				runs = append(runs, lengthRun{v, 0})
				previous = v
				k--
			}
			for k >= 3 {
				m := min(k, 6)
				runs = append(runs, lengthRun{16, uint8(m - 3)})
				k -= m
			}
		}
		for ; k > 0; k-- {
			runs = append(runs, lengthRun{v, 0})
		}
	}
	return runs
}

func putLengths(w *bitWriter, runs []lengthRun) {
	var h [19]uint32
	for _, r := range runs {
		h[r.symbol]++
	}
	lengths := codeLengths(h[:], 7)
	words := assignCodes(lengths)
	n := 19
	for n > 4 && lengths[codeLengthOrder[n-1]] == 0 {
		n--
	}
	w.put(0, 1)
	w.put(uint32(n-4), 4)
	for _, s := range codeLengthOrder[:n] {
		w.put(uint32(lengths[s]), 3)
	}
	// The number of symbols that follow, which is at least two here.
	w.put(1, 1)
	v := uint32(len(runs) - 2)
	size := 2
	for v>>size != 0 {
		size += 2
	}
	w.put(uint32(size/2-1), 3)
	w.put(v, size)
	for _, r := range runs {
		words.put(w, int(r.symbol))
		w.put(uint32(r.extra), r.extraBits())
	}
}
