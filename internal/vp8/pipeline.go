package vp8

import (
	"sync/atomic"

	"github.com/akazwz/webp/internal/par"
)

const (
	// Smaller pictures are decoded by a single goroutine, as starting others
	// takes longer than it saves.
	minParallelMBs = 200
	// pipelineRows is how many rows are in the works, enough to keep all
	// goroutines busy.
	pipelineRows = 10
	// reconstructStep is how many macroblocks are reconstructed between looking
	// at the progress of the row above.
	reconstructStep = 8
)

// A decodedRow is what one stage of decodeParallel hands to the next.
type decodedRow struct {
	y             int
	mbs           []decodedMB
	residuals     []residual
	reconstructed chan struct{}
}

// decodeParallel does the same as decodeRows in four stages, which work on
// different rows at the same time: reading modes, reading coefficients,
// reconstruction and filtering.
//
// The first two read different partitions. Reconstruction is the slowest stage,
// so several goroutines share it, each some macroblocks behind the one with the
// row above. It touches only the samples of its row in the picture. Filtering a
// row touches those and the last ones of the row above, both of which
// reconstruction is done with.
func (d *decoder) decodeParallel() error {
	var group par.Group
	var failed atomic.Bool
	// try calls f unless something failed. All stages keep passing rows on
	// after a failure, so that none gets stuck.
	try := func(f func() bool) {
		if failed.Load() {
			return
		}
		ok := false
		defer group.Catch()
		defer func() {
			if !ok {
				failed.Store(true)
			}
		}()
		ok = f()
	}
	newQueue := func() chan *decodedRow { return make(chan *decodedRow, pipelineRows) }
	source, withModes, parsed, filtering, finished := newQueue(), newQueue(), newQueue(), newQueue(), newQueue()

	group.Go(func() {
		defer close(withModes)
		for row := range source {
			try(func() bool {
				d.leftModes = [4]uint8{}
				for x := range row.mbs {
					d.readModes(&row.mbs[x], x)
				}
				return !d.r.overrun()
			})
			withModes <- row
		}
	})
	group.Go(func() {
		defer close(parsed)
		defer close(filtering)
		for row := range withModes {
			try(func() bool {
				d.leftCtx = contexts{}
				r := d.partition(row.y)
				for x := range row.mbs {
					d.readCoefficients(r, &row.mbs[x], &row.residuals[x], x)
				}
				return !r.overrun()
			})
			parsed <- row
			filtering <- row
		}
	})
	// Each row announces the steps that the next one can take.
	steps := (d.mbW + reconstructStep - 1) / reconstructStep
	ready := make([]chan struct{}, d.mbH)
	for y := range ready {
		ready[y] = make(chan struct{}, steps)
	}
	top := newTopRow(d.mbW)
	for range max(par.Workers(5)-2, 1) {
		group.Go(func() {
			rec := d.newReconstructor(top)
			for row := range parsed {
				y := row.y
				try(func() bool {
					for x := range row.mbs {
						if y > 0 && x%reconstructStep == 0 {
							<-ready[y-1]
						}
						rec.reconstruct(&row.mbs[x], &row.residuals[x], x, y)
						if x > 0 && x%reconstructStep == 0 {
							ready[y] <- struct{}{}
						}
					}
					return true
				})
				if y > 0 {
					// After a failure, the row above may still be in the works.
					for range ready[y-1] {
					}
				}
				close(ready[y])
				row.reconstructed <- struct{}{}
			}
		})
	}
	group.Go(func() {
		defer close(finished)
		for row := range filtering {
			<-row.reconstructed
			try(func() bool {
				d.finishRow(row.mbs, row.y)
				return true
			})
			finished <- row
		}
	})

	// Rows go round until all are done.
	next := min(pipelineRows, d.mbH)
	for y := range next {
		source <- &decodedRow{
			y: y, mbs: make([]decodedMB, d.mbW), residuals: make([]residual, d.mbW),
			reconstructed: make(chan struct{}, 1),
		}
	}
	for busy := next; busy > 0; {
		row := <-finished
		if next == d.mbH || failed.Load() {
			busy--
			continue
		}
		row.y = next
		next++
		source <- row
	}
	close(source)
	group.Wait()
	if failed.Load() {
		return errTruncated
	}
	return nil
}
