package vp8l

import "slices"

// codeWords holds the code of each symbol: its bits, reversed, in the
// upper half of the word and its length in the lower half.
type codeWords []uint32

func (c codeWords) put(w *bitWriter, symbol int) {
	v := c[symbol]
	w.put(v>>16, int(v&0xffff))
}

// codeLengthsInto writes the lengths of an optimal prefix code of at most limit
// bits into dst (which must have length len(counts)). A lone symbol gets length one.
func codeLengthsInto(lengths []uint8, counts []uint32, limit int) {
	type node struct {
		count       uint64
		left, right int32
	}
	clear(lengths)
	var symStack [280]uint64
	var symbols []uint64
	if len(counts) <= len(symStack) {
		symbols = symStack[:0]
	} else {
		symbols = make([]uint64, 0, len(counts))
	}
	for s, n := range counts {
		if n > 0 {
			symbols = append(symbols, uint64(n)<<16|uint64(s))
		}
	}
	if len(symbols) == 1 {
		lengths[symbols[0]&0xffff] = 1
	}
	if len(symbols) < 2 {
		return
	}
	slices.Sort(symbols)
	n := len(symbols)
	var nodeStack [560]node
	var depthStack [560]uint8
	var nodes []node
	var depth []uint8
	if 2*n-1 <= len(nodeStack) {
		nodes = nodeStack[:2*n-1]
		depth = depthStack[:2*n-1]
	} else {
		nodes = make([]node, 2*n-1)
		depth = make([]uint8, 2*n-1)
	}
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
}

// codeLengths computes the lengths of an optimal prefix code of at most limit
// bits. A lone symbol gets length one.
func codeLengths(counts []uint32, limit int) []uint8 {
	lengths := make([]uint8, len(counts))
	codeLengthsInto(lengths, counts, limit)
	return lengths
}

// assignCodesInto writes the canonical codes for lengths into words (which must
// be zeroed and have length len(lengths)). A lone symbol takes no bits.
func assignCodesInto(words codeWords, lengths []uint8) {
	var count, next [maxCodeLength + 2]uint32
	used := 0
	for _, n := range lengths {
		if n > 0 {
			count[n]++
			used++
		}
	}
	if used < 2 {
		return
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
}

// assignCodes derives the canonical codes. A lone symbol takes no bits.
func assignCodes(lengths []uint8) codeWords {
	words := make(codeWords, len(lengths))
	assignCodesInto(words, lengths)
	return words
}

// smoothCountsInto evens out counts that are nearly equal into out (which must
// have length len(counts)), so that code lengths repeat and take less space.
func smoothCountsInto(out, counts []uint32) {
	copy(out, counts)
	n := len(counts)
	for n > 0 && counts[n-1] == 0 {
		n--
	}
	if n < 3 {
		return
	}
	c := out[:n]
	// Leave runs alone that are already cheap.
	var keepStack [histCache + 1<<maxCacheBits]bool
	var keep []bool
	if n <= len(keepStack) {
		keep = keepStack[:n]
	} else {
		keep = make([]bool, n)
	}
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
}

// preparedCode holds the precomputed representation of a prefix code so that
// multiple Huffman groups can be built in parallel before writing sequentially.
type preparedCode struct {
	simple bool
	n      int
	used   [2]int
	runs   []lengthRun
	words  codeWords
}

func prepareCode(counts []uint32) preparedCode {
	return prepareCodeOpt(counts, true)
}

func prepareCodeFast(counts []uint32) preparedCode {
	return prepareCodeOpt(counts, false)
}

func prepareCodeOpt(counts []uint32, trySmooth bool) preparedCode {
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
		var lenStack [histCache + 1<<maxCacheBits]uint8
		var lengths []uint8
		if len(counts) <= len(lenStack) {
			lengths = lenStack[:len(counts)]
		} else {
			lengths = make([]uint8, len(counts))
		}
		if n > 0 {
			lengths[used[0]] = 1
		}
		if n == 2 {
			lengths[used[1]] = 1
		}
		return preparedCode{simple: true, n: n, used: used, words: assignCodes(lengths)}
	}
	var lenBuf0, lenBuf1 [histCache + 1<<maxCacheBits]uint8
	var l0, l1 []uint8
	if len(counts) <= len(lenBuf0) {
		l0, l1 = lenBuf0[:len(counts)], lenBuf1[:len(counts)]
	} else {
		l0, l1 = make([]uint8, len(counts)), make([]uint8, len(counts))
	}
	if !trySmooth {
		codeLengthsInto(l0, counts, maxCodeLength)
		return preparedCode{runs: lengthRuns(l0), words: assignCodes(l0)}
	}

	var smoothStack [histCache + 1<<maxCacheBits]uint32
	var smoothed []uint32
	if len(counts) <= len(smoothStack) {
		smoothed = smoothStack[:len(counts)]
	} else {
		smoothed = make([]uint32, len(counts))
	}
	smoothCountsInto(smoothed, counts)

	var runStack0, runStack1 [histCache + 1<<maxCacheBits]lengthRun
	var hLen [19]uint8
	cands := [2][]uint32{counts, smoothed}
	lenDsts := [2][]uint8{l0, l1}
	runDsts := [2][]lengthRun{runStack0[:0], runStack1[:0]}
	bestIdx := 0
	bestSize := 0
	var bestRuns []lengthRun
	for i, c := range cands {
		codeLengthsInto(lenDsts[i], c, maxCodeLength)
		runs := lengthRunsInto(runDsts[i], lenDsts[i])
		size := 0
		var h [19]uint32
		for _, r := range runs {
			h[r.symbol]++
			size += r.extraBits()
		}
		codeLengthsInto(hLen[:], h[:], 7)
		for s, ln := range hLen {
			size += int(h[s]) * int(ln)
		}
		for s, ln := range lenDsts[i] {
			size += int(counts[s]) * int(ln)
		}
		if i == 0 || size < bestSize {
			bestIdx, bestRuns, bestSize = i, runs, size
		}
	}
	return preparedCode{runs: slices.Clone(bestRuns), words: assignCodes(lenDsts[bestIdx])}
}

func (p *preparedCode) write(w *bitWriter) codeWords {
	if p.simple {
		w.put(1, 1)
		w.putBool(p.n == 2)
		if p.used[0] < 2 {
			w.put(uint32(p.used[0])<<1, 2)
		} else {
			w.put(uint32(p.used[0])<<1|1, 9)
		}
		if p.n == 2 {
			w.put(uint32(p.used[1]), 8)
		}
		return p.words
	}
	putLengths(w, p.runs)
	return p.words
}

// putCode writes a prefix code for the counted symbols and returns it.
func putCode(w *bitWriter, counts []uint32) codeWords {
	p := prepareCode(counts)
	return p.write(w)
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
	return lengthRunsInto(nil, lengths)
}

func lengthRunsInto(runs []lengthRun, lengths []uint8) []lengthRun {
	n := len(lengths)
	for n > 0 && lengths[n-1] == 0 {
		n--
	}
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
	var lengths [19]uint8
	codeLengthsInto(lengths[:], h[:], 7)
	var words [19]uint32
	assignCodesInto(words[:], lengths[:])
	cw := codeWords(words[:])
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
		cw.put(w, int(r.symbol))
		w.put(uint32(r.extra), r.extraBits())
	}
}
