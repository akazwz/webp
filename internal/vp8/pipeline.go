package vp8

import (
	"runtime"
	"sync/atomic"

	"github.com/akazwz/webp/internal/par"
)

const (
	// Pictures that take less work are decoded by a single goroutine, as starting
	// others takes longer than it saves. Four bytes take about as long as what
	// each macroblock needs in any case.
	minParallelWork = 1000
	// pipelineRows is how many rows are in the works, enough to keep all
	// goroutines busy.
	pipelineRows = 10
	// reconstructStep is how many macroblocks are reconstructed between
	// publishing progress to the row below.
	reconstructStep = 8
)

// Parallel reports whether Decode uses several goroutines.
func Parallel(data []byte, width, height int) bool {
	return (width+15)>>4*((height+15)>>4)+len(data)/4 >= minParallelWork && runtime.GOMAXPROCS(0) > 1
}

// A decodedRow is what one stage of decodeParallel hands to the next.
type decodedRow struct {
	y             int
	mbs           []decodedMB
	residuals     []residual
	reconstructed chan struct{}
}

// decodeParallel decodes macroblocks across multiple goroutines. When the
// bitstream uses multiple coefficient partitions (e.g. 4 or 8), each partition
// worker runs fused entropy decoding + reconstruction in a lock-free wavefront
// so arithmetic decoding itself executes in parallel across rows.
func (d *decoder) decodeParallel() error {
	if d.numParts > 1 && d.mbW >= 2 && par.Workers(d.numParts) > 1 {
		return d.decodeParallelMultiPart()
	}
	return d.decodeParallelSinglePart()
}

func (d *decoder) decodeParallelMultiPart() error {
	var group par.Group
	var failed atomic.Bool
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

	poolSize := max(pipelineRows, d.numParts+4)
	source := make(chan *decodedRow, poolSize)
	filtering := make(chan *decodedRow, poolSize)
	finished := make(chan *decodedRow, poolSize)
	partCh := make([]chan *decodedRow, d.numParts)
	for p := range partCh {
		partCh[p] = make(chan *decodedRow, poolSize)
	}

	// Independent per-row context and bottom-edge buffers eliminate cross-row
	// write contention between neighboring partition workers.
	ctxBuf := make([]contexts, d.mbH*d.mbW)
	rowCtx := make([][]contexts, d.mbH)
	topBuf := make([]byte, d.mbH*32*d.mbW)
	tops := make([]topRow, d.mbH)
	for y := range d.mbH {
		rowCtx[y] = ctxBuf[y*d.mbW : (y+1)*d.mbW]
		base := y * 32 * d.mbW
		tops[y] = topRow{
			y: topBuf[base : base+16*d.mbW],
			u: topBuf[base+16*d.mbW : base+24*d.mbW],
			v: topBuf[base+24*d.mbW : base+32*d.mbW],
		}
	}

	progress := make([]rowProgress, d.mbH)
	for y := range progress {
		progress[y].done.Store(-1)
		progress[y].ch = make(chan struct{}, 1)
	}

	// Stage 1: read macroblock modes sequentially from the first partition and
	// dispatch rows to their coefficient partition workers in strict order.
	group.Go(func() {
		defer func() {
			for _, ch := range partCh {
				close(ch)
			}
			close(filtering)
		}()
		for row := range source {
			try(func() bool {
				d.leftModes = [4]uint8{}
				for x := range row.mbs {
					d.readModes(&row.mbs[x], x)
				}
				return !d.r.overrun()
			})
			filtering <- row
			partCh[row.y&(d.numParts-1)] <- row
		}
	})

	// Stage 2+3 fused: one dedicated worker per coefficient partition performs
	// entropy decoding and immediate L1-local reconstruction in a wavefront.
	for p := range d.numParts {
		ch := partCh[p]
		r := &d.partitions[p]
		group.Go(func() {
			rec := d.newReconstructor(nil)
			var res residual
			for row := range ch {
				y := row.y
				if y > 0 {
					rec.topIn = &tops[y-1]
				} else {
					rec.topIn = nil
				}
				rec.topOut = &tops[y]
				try(func() bool {
					var leftCtx contexts
					var prevCtx []contexts
					if y > 0 {
						prevCtx = rowCtx[y-1]
					}
					curCtx := rowCtx[y]
					prevDone := int32(-1)
					for x := range row.mbs {
						if y > 0 {
							need := int32(min(x+1, d.mbW-1))
							if prevDone < need {
								prevDone = progress[y-1].wait(need)
							}
						}
						var top contexts
						if y > 0 {
							top = prevCtx[x]
						}
						d.readCoefficientsWithCtx(r, &row.mbs[x], &res, &top, &leftCtx)
						curCtx[x] = top
						rec.reconstruct(&row.mbs[x], &res, x, y)
						if x&(reconstructStep-1) == reconstructStep-1 || x == d.mbW-1 {
							progress[y].publish(int32(x))
						}
					}
					return !r.overrun()
				})
				progress[y].finish(int32(d.mbW))
				row.reconstructed <- struct{}{}
			}
		})
	}

	// Stage 4: loop-filter completed rows in top-to-bottom order.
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

	next := min(poolSize, d.mbH)
	for y := range next {
		source <- &decodedRow{
			y: y, mbs: make([]decodedMB, d.mbW),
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

// decodeParallelSinglePart handles single-partition frames in four stages:
// reading modes, reading coefficients, parallel wavefront reconstruction, and
// loop filtering.
func (d *decoder) decodeParallelSinglePart() error {
	var group par.Group
	var failed atomic.Bool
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
	progress := make([]rowProgress, d.mbH)
	for y := range progress {
		progress[y].done.Store(-1)
		progress[y].ch = make(chan struct{}, 1)
	}
	top := newTopRow(d.mbW)
	for range max(par.Workers(5)-2, 1) {
		group.Go(func() {
			rec := d.newReconstructor(top)
			for row := range parsed {
				y := row.y
				try(func() bool {
					prevDone := int32(-1)
					for x := range row.mbs {
						if y > 0 {
							need := int32(min(x+1, d.mbW-1))
							if prevDone < need {
								prevDone = progress[y-1].wait(need)
							}
						}
						rec.reconstruct(&row.mbs[x], &row.residuals[x], x, y)
						if x&(reconstructStep-1) == reconstructStep-1 || x == d.mbW-1 {
							progress[y].publish(int32(x))
						}
					}
					return true
				})
				if y > 0 {
					// After a failure, a row may be skipped while the one above is
					// still being written. All rows share the samples in top, so
					// the row below must not start before that is over.
					progress[y-1].wait(int32(d.mbW - 1))
				}
				progress[y].finish(int32(d.mbW))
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
