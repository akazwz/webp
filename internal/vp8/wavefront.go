package vp8

import (
	"sync"
	"sync/atomic"

	"github.com/akazwz/webp/internal/par"
)

// minMBsPerWorker is the least work worth starting a goroutine for.
const minMBsPerWorker = 64

// A rowGroup is a number of rows coded with the same estimate of the
// probabilities. That is based on the rows before the previous group, which
// allows to start a group while the previous one is still being coded. The
// output thus does not depend on the number of goroutines.
type rowGroup struct {
	probs  coeffProbs
	costs  costTables
	mu     sync.Mutex
	counts tokenCounts // of the rows in this group
	done   sync.WaitGroup
}

// rowProgress tracks the last completed macroblock column of a row using an
// atomic fast path with on-demand channel parking so waiters never busy-spin.
// Padded to 128 bytes to avoid false sharing on Apple Silicon cache lines.
type rowProgress struct {
	done    atomic.Int32
	waiting atomic.Int32
	ch      chan struct{}
	_       [112]byte
}

func (p *rowProgress) publish(x int32) {
	p.done.Store(x)
	if p.waiting.Load() != 0 {
		p.wake()
	}
}

//go:noinline
func (p *rowProgress) wake() {
	if p.waiting.Swap(0) != 0 {
		select {
		case p.ch <- struct{}{}:
		default:
		}
	}
}

func (p *rowProgress) finish(mbW int32) {
	p.publish(mbW)
}

func (p *rowProgress) wait(need int32) int32 {
	if v := p.done.Load(); v >= need {
		return v
	}
	for range 32 {
		if v := p.done.Load(); v >= need {
			return v
		}
	}
	for {
		p.waiting.Store(1)
		if v := p.done.Load(); v >= need {
			return v
		}
		<-p.ch
		if v := p.done.Load(); v >= need {
			return v
		}
	}
}

const rowStep = 4

// encodeFrame chooses the modes and levels of all macroblocks and records the
// tokens.
//
// A macroblock depends on those to the left, above and to the upper right. So
// each row can be coded while the one above is, some macroblocks behind it.
func (e *encoder) encodeFrame() {
	clear(e.topCtx)
	clear(e.topErr)
	clear(e.topModes)
	e.numSkip = 0

	groupRows := max((e.mbH+3)/4, 8)
	if e.opts.Effort == EffortBest {
		groupRows = max((e.mbH+7)/8, 4)
	}
	numGroups := (e.mbH + groupRows - 1) / groupRows
	if cap(e.groups) < numGroups {
		e.groups = make([]rowGroup, numGroups)
	} else {
		e.groups = e.groups[:numGroups]
	}
	groups := e.groups
	var maxEdge [4]int

	workers := par.Workers(min(len(e.mbs)/minMBsPerWorker, max(e.mbW/(rowStep+1), 1)))
	if e.mbW <= 2 || e.mbH <= 1 {
		workers = 1
	}

	fast := e.opts.Effort == EffortFast
	if workers == 1 && fast {
		w := e.acquireMBEncoder()
		defer w.release()
		clear(w.tokens.counts[:2*numAdaptive])
		w.numSkip, w.maxEdge = 0, [4]int{}
		for y := range e.mbH {
			w.startRow(y)
			if e.rows[y] == nil {
				w.tokens.tokens = make([]uint16, 0, max(e.mbW*64, 2*maxTokensPerBlock))
			} else {
				w.tokens.tokens = e.rows[y][:0]
			}
			for w.x = 0; w.x < e.mbW; w.x++ {
				w.load()
				w.chooseModes()
				w.record()
				w.saveBorders()
			}
			e.rows[y] = w.tokens.tokens
			w.tokens.tokens = nil
		}
		e.numSkip += w.numSkip
		for i, v := range w.maxEdge {
			maxEdge[i] = max(maxEdge[i], v)
		}
		w.tokens.counts.optimizeProbs(&e.probs)
		e.adjustFilter(&maxEdge)
		return
	}

	for i := range groups {
		clear(groups[i].counts[:2*numAdaptive])
	}
	var total tokenCounts // of the groups before the previous one
	if workers > 1 {
		for i := range groups {
			groups[i].done = sync.WaitGroup{}
			groups[i].done.Add(min(groupRows, e.mbH-i*groupRows))
		}
	}

	initGroup := func(i int) {
		g := &groups[i]
		if i == 0 {
			g.probs = defaultCoeffProbs
			g.costs = defaultCostTables
			return
		}
		if i >= 2 {
			if workers > 1 {
				groups[i-2].done.Wait()
			}
			total.add(&groups[i-2].counts)
		}
		g.probs = defaultCoeffProbs
		total.optimizeProbs(&g.probs)
		g.costs = groups[i-1].costs
		g.costs.update(&g.probs, &groups[i-1].probs)
	}

	if workers == 1 {
		w := e.acquireMBEncoder()
		defer w.release()
		w.numSkip, w.maxEdge = 0, [4]int{}
		for y := range e.mbH {
			gi := y / groupRows
			g := &groups[gi]
			if y%groupRows == 0 {
				initGroup(gi)
			}
			w.useCosts(g)
			clear(w.tokens.counts[:2*numAdaptive])
			w.startRow(y)
			if e.rows[y] == nil {
				w.tokens.tokens = make([]uint16, 0, max(e.mbW*64, 2*maxTokensPerBlock))
			} else {
				w.tokens.tokens = e.rows[y][:0]
			}
			for w.x = 0; w.x < e.mbW; w.x++ {
				w.load()
				w.chooseModes()
				w.record()
				w.saveBorders()
			}
			e.rows[y] = w.tokens.tokens
			w.tokens.tokens = nil
			g.counts.add(&w.tokens.counts)
		}
		e.numSkip += w.numSkip
		for i, v := range w.maxEdge {
			maxEdge[i] = max(maxEdge[i], v)
		}
		for i := max(len(groups)-2, 0); i < len(groups); i++ {
			total.add(&groups[i].counts)
		}
		total.optimizeProbs(&e.probs)
		e.adjustFilter(&maxEdge)
		return
	}

	rowsN := e.mbH + 1
	mbW := e.mbW
	if cap(e.rowTopY) < rowsN*16*mbW {
		e.rowTopY = make([]byte, rowsN*16*mbW)
	} else {
		e.rowTopY = e.rowTopY[:rowsN*16*mbW]
	}
	if cap(e.rowTopU) < rowsN*8*mbW {
		e.rowTopU = make([]byte, rowsN*8*mbW)
	} else {
		e.rowTopU = e.rowTopU[:rowsN*8*mbW]
	}
	if cap(e.rowTopV) < rowsN*8*mbW {
		e.rowTopV = make([]byte, rowsN*8*mbW)
	} else {
		e.rowTopV = e.rowTopV[:rowsN*8*mbW]
	}
	if cap(e.rowTopCtx) < rowsN*mbW {
		e.rowTopCtx = make([]contexts, rowsN*mbW)
	} else {
		e.rowTopCtx = e.rowTopCtx[:rowsN*mbW]
	}
	if cap(e.rowTopErr) < rowsN*mbW {
		e.rowTopErr = make([][2][2]int8, rowsN*mbW)
	} else {
		e.rowTopErr = e.rowTopErr[:rowsN*mbW]
	}
	if cap(e.rowTopModes) < rowsN*4*mbW {
		e.rowTopModes = make([]uint8, rowsN*4*mbW)
	} else {
		e.rowTopModes = e.rowTopModes[:rowsN*4*mbW]
	}
	clear(e.rowTopCtx[:mbW])
	clear(e.rowTopErr[:mbW])
	clear(e.rowTopModes[:4*mbW])

	if cap(e.progress) < e.mbH {
		p := make([]rowProgress, e.mbH)
		for y := range p {
			p[y].ch = make(chan struct{}, 1)
		}
		e.progress = p
	} else {
		e.progress = e.progress[:e.mbH]
	}
	progress := e.progress
	for y := range progress {
		progress[y].done.Store(-1)
		progress[y].waiting.Store(0)
		select {
		case <-progress[y].ch:
		default:
		}
	}
	var mu sync.Mutex
	borrowed := make([]*mbEncoder, 0, workers)

	par.Each(workers, e.mbH, func() func(y int) {
		w := e.acquireMBEncoder()
		w.tokens.counts = tokenCounts{}
		w.numSkip, w.maxEdge = 0, [4]int{}
		mu.Lock()
		borrowed = append(borrowed, w)
		mu.Unlock()
		return func(y int) {
			gi := y / groupRows
			g := &groups[gi]
			if !fast {
				defer g.done.Done()
			}
			defer progress[y].finish(int32(e.mbW)) // unblock row below even after a panic
			prevDone := int32(-1)
			if y > 0 {
				prevDone = progress[y-1].wait(int32(min(rowStep-1, e.mbW-1)))
			}
			if !fast {
				if y%groupRows == 0 {
					initGroup(gi)
				}
				w.useCosts(g)
				w.tokens.counts = tokenCounts{}
			}
			w.bindRowBorders(y)
			w.startRow(y)
			if e.rows[y] == nil {
				w.tokens.tokens = make([]uint16, 0, max(e.mbW*64, 2*maxTokensPerBlock))
			} else {
				w.tokens.tokens = e.rows[y][:0]
			}
			for w.x = 0; w.x < e.mbW; w.x++ {
				if y > 0 {
					need := int32(min(w.x+1, e.mbW-1))
					if prevDone < need {
						prevDone = progress[y-1].wait(need)
					}
				}
				w.load()
				w.chooseModes()
				w.record()
				w.saveBorders()
				if w.x&(rowStep-1) == rowStep-1 || w.x == e.mbW-1 {
					progress[y].publish(int32(w.x))
				}
			}
			e.rows[y] = w.tokens.tokens
			w.tokens.tokens = nil
			if !fast {
				g.mu.Lock()
				g.counts.add(&w.tokens.counts)
				g.mu.Unlock()
			}
		}
	})
	copy(e.topY, e.rowTopY[e.mbH*16*mbW:])
	copy(e.topU, e.rowTopU[e.mbH*8*mbW:])
	copy(e.topV, e.rowTopV[e.mbH*8*mbW:])
	for _, w := range borrowed {
		e.numSkip += w.numSkip
		for i, v := range w.maxEdge {
			maxEdge[i] = max(maxEdge[i], v)
		}
		if fast {
			total.add(&w.tokens.counts)
		}
		w.release()
	}
	if !fast {
		for i := max(len(groups)-2, 0); i < len(groups); i++ {
			total.add(&groups[i].counts)
		}
	}
	total.optimizeProbs(&e.probs)
	e.adjustFilter(&maxEdge)
}

func (e *mbEncoder) useCosts(g *rowGroup) {
	e.probs, e.costs = &g.probs, &g.costs
	for typ := range e.byPos {
		var sum uint32
		e.zeroPrefix[typ][0] = 0
		for n := range 16 {
			c := &g.costs[typ][bands[n]]
			e.byPos[typ][n] = c
			sum += uint32(c[0].level[0])
			e.zeroPrefix[typ][n+1] = sum
		}
		e.byPos[typ][16] = &g.costs[typ][0]
	}
}
