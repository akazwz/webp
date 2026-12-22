package vp8

import (
	"sync"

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

// rowStep is how many macroblocks are coded between looking at the progress of
// the row above.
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

	groupRows := max((max(len(e.mbs)/8, 96)+e.mbW-1)/e.mbW, 1)
	groups := make([]rowGroup, (e.mbH+groupRows-1)/groupRows)
	for i := range groups {
		groups[i].done.Add(min(groupRows, e.mbH-i*groupRows))
	}
	// Each row announces the steps that the next one can take.
	steps := (e.mbW + rowStep - 1) / rowStep
	ready := make([]chan struct{}, e.mbH)
	for y := range ready {
		ready[y] = make(chan struct{}, steps)
	}
	var total tokenCounts // of the groups before the previous one
	var mu sync.Mutex
	var maxEdge [4]int

	workers := par.Workers(min(len(e.mbs)/minMBsPerWorker, e.mbW/(rowStep+1)))
	par.Each(workers, e.mbH, func() func(y int) {
		w := e.newMBEncoder()
		return func(y int) {
			g := &groups[y/groupRows]
			defer g.done.Done()
			defer close(ready[y]) // lets the next row go on even after a panic
			w.startRow(y)
			w.tokens.reset()
			w.numSkip, w.maxEdge = 0, [4]int{}
			for step := range steps {
				if y > 0 {
					<-ready[y-1]
				}
				if step == 0 {
					if y%groupRows == 0 {
						// The previous group has started, and is done with total.
						if i := y / groupRows; i >= 2 {
							groups[i-2].done.Wait()
							total.add(&groups[i-2].counts)
						}
						g.probs = defaultCoeffProbs
						total.optimizeProbs(&g.probs)
						g.costs.update(&g.probs)
					}
					w.useCosts(g)
				}
				for w.x = step * rowStep; w.x < min((step+1)*rowStep, e.mbW); w.x++ {
					w.load()
					w.chooseModes()
					w.record()
					w.saveBorders()
					if w.x > 0 && w.x%rowStep == 0 {
						ready[y] <- struct{}{}
					}
				}
			}
			e.rows[y] = append(e.rows[y][:0], w.tokens.tokens...)
			g.mu.Lock()
			g.counts.add(&w.tokens.counts)
			g.mu.Unlock()
			mu.Lock()
			defer mu.Unlock()
			e.numSkip += w.numSkip
			for i, v := range w.maxEdge {
				maxEdge[i] = max(maxEdge[i], v)
			}
		}
	})
	for i := max(len(groups)-2, 0); i < len(groups); i++ {
		total.add(&groups[i].counts)
	}
	total.optimizeProbs(&e.probs)
	e.adjustFilter(&maxEdge)
}

func (e *mbEncoder) useCosts(g *rowGroup) {
	e.probs, e.costs = &g.probs, &g.costs
	for typ := range e.byPos {
		for n := range e.byPos[typ] {
			e.byPos[typ][n] = &g.costs[typ][bands[n]]
		}
	}
}
