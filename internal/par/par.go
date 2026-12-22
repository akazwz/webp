// Package par spreads work over the available processors.
package par

import (
	"runtime"
	"sync"
	"sync/atomic"
)

// Workers returns how many goroutines to use for work that keeps up to limit of
// them busy: at least one and at most GOMAXPROCS.
func Workers(limit int) int { return max(min(runtime.GOMAXPROCS(0), limit), 1) }

// Each handles the indexes below n in up to the given number of goroutines.
// Each goroutine calls start once and passes indexes to the function it returns.
// They are taken in ascending order. A panic is passed on to the caller, after
// the other goroutines have finished.
func Each(workers, n int, start func() func(i int)) {
	if workers = min(workers, n); workers <= 1 {
		if n > 0 {
			f := start()
			for i := range n {
				f(i)
			}
		}
		return
	}
	var next atomic.Int64
	var group Group
	for range workers {
		group.Go(func() {
			f := start()
			for i := int(next.Add(1)) - 1; i < n; i = int(next.Add(1)) - 1 {
				f(i)
			}
		})
	}
	group.Wait()
}

// Do calls f for the indexes below n in up to the given number of goroutines.
func Do(workers, n int, f func(i int)) {
	Each(workers, n, func() func(int) { return f })
}

// A Group runs functions in goroutines. Its zero value is ready to use.
type Group struct {
	wait   sync.WaitGroup
	once   sync.Once
	failed any
}

func (g *Group) Go(f func()) {
	g.wait.Add(1)
	go func() {
		defer g.wait.Done()
		defer g.Catch()
		f()
	}()
}

// Catch, when deferred, stops a panic and leaves it to Wait.
func (g *Group) Catch() {
	if v := recover(); v != nil {
		g.once.Do(func() { g.failed = v })
	}
}

// Wait waits for all functions. It panics if one of them did.
func (g *Group) Wait() {
	g.wait.Wait()
	if g.failed != nil {
		panic(g.failed)
	}
}

// Grid handles steps of rows, where a step depends on the one before in its row
// and on the same step of the row above. Each of up to the given number of
// goroutines calls start once and passes rows to the function it returns. That
// must call wait before each step, and finish it before the next call.
func Grid(workers, rows, steps int, start func() func(row int, wait func())) {
	workers = Workers(min(workers, rows, steps))
	if workers == 1 {
		Each(1, rows, func() func(int) {
			f := start()
			return func(row int) { f(row, func() {}) }
		})
		return
	}
	finished := make([]chan struct{}, rows)
	for i := range finished {
		finished[i] = make(chan struct{}, steps)
	}
	Each(workers, rows, func() func(int) {
		f := start()
		return func(row int) {
			defer close(finished[row]) // the last step, or all after a panic
			first := true
			f(row, func() {
				if !first {
					finished[row] <- struct{}{}
				}
				first = false
				if row > 0 {
					<-finished[row-1]
				}
			})
		}
	})
}
