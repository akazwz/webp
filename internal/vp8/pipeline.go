package vp8

import "github.com/akazwz/webp/internal/par"

// Smaller pictures are decoded by a single goroutine, as starting others takes
// longer than it saves.
const minParallelMBs = 200

// A parsedRow is what one stage of decodeParallel hands to the next.
type parsedRow struct {
	y         int
	mbs       []decodedMB
	residuals []residual
}

// decodeParallel does the same as decodeRows in three stages, which work on
// different rows at the same time: parsing, reconstruction and filtering.
//
// Reconstructing a row touches only its own samples in the picture. Filtering
// it touches those and the last ones of the row above, both of which
// reconstruction is done with.
func (d *decoder) decodeParallel() error {
	const rows = 6 // enough to keep all stages busy
	free := make(chan *parsedRow, rows)
	for range rows {
		free <- &parsedRow{mbs: make([]decodedMB, d.mbW), residuals: make([]residual, d.mbW)}
	}
	parsed := make(chan *parsedRow, rows)
	reconstructed := make(chan *parsedRow, rows)
	top := newTopRow(d.mbW)
	var stages par.Group
	stages.Go(func() {
		defer close(reconstructed)
		for row := range parsed {
			func() {
				defer stages.Catch() // to keep the rows going round
				for x := range row.mbs {
					d.reconstruct(&row.mbs[x], &row.residuals[x], x, row.y, top)
				}
			}()
			reconstructed <- row
		}
	})
	stages.Go(func() {
		for row := range reconstructed {
			func() {
				defer stages.Catch()
				d.finishRow(row.mbs, row.y)
			}()
			free <- row
		}
	})

	var err error
	for y := range d.mbH {
		row := <-free
		row.y = y
		r := d.startRow(y)
		for x := range row.mbs {
			d.readModes(&row.mbs[x], x)
			d.readCoefficients(r, &row.mbs[x], &row.residuals[x], x)
		}
		if d.r.overrun() || r.overrun() {
			err = errTruncated
			break
		}
		parsed <- row
	}
	close(parsed)
	stages.Wait()
	return err
}
