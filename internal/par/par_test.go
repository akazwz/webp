package par

import (
	"sync/atomic"
	"testing"
)

func TestDo(t *testing.T) {
	for _, workers := range []int{0, 1, 3, 50} {
		for _, n := range []int{0, 1, 2, 40} {
			calls := make([]atomic.Int32, n)
			Do(workers, n, func(i int) { calls[i].Add(1) })
			for i := range calls {
				if got := calls[i].Load(); got != 1 {
					t.Errorf("%d workers: %d calls for %d of %d", workers, got, i, n)
				}
			}
		}
	}
}

func TestPanic(t *testing.T) {
	for _, workers := range []int{1, 4} {
		func() {
			defer func() {
				if v := recover(); v != "oops" {
					t.Errorf("%d workers: recovered %v", workers, v)
				}
			}()
			Do(workers, 10, func(i int) {
				if i == 3 {
					panic("oops")
				}
			})
		}()
	}
}
