package vp8

import (
	"bytes"
	"encoding/binary"
	"math/rand/v2"
	"testing"

	"github.com/akazwz/webp/internal/dsp"
)

// TestPredictDirect compares predictions in the picture with those of
// predictMode, whose blocks are copied.
func TestPredictDirect(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))
	for i := range 4000 {
		size, mode := 16, i%numModes
		if i&4 != 0 {
			size = 8
		}
		var top, left []byte
		var right, bottom [16]byte
		for j := range right {
			right[j], bottom[j] = byte(r.Uint32()), byte(r.Uint32())
		}
		// As in the decoder, results replace the samples that they depend on.
		if i&8 != 0 {
			left = right[:size]
		}
		if i&16 != 0 {
			top = bottom[:size]
		}
		dstStride := size * (1 + r.IntN(3))
		got := make([]byte, (size-1)*dstStride+size)
		want := bytes.Clone(got)

		var work [workLen]byte
		predictMode(work[:], top, left, 1, size, mode)
		var wantRight, wantBottom [16]byte
		for y := range size {
			row := work[y*stride:][:size]
			copy(want[y*dstStride:], row)
			wantRight[y] = row[size-1]
			copy(wantBottom[:], row)
		}
		var ok bool
		if size == 16 {
			ok = predictLuma(got, dstStride, top, left, mode, &right, &bottom)
		} else {
			ok = predictChroma(got, dstStride, top, left, mode, (*[8]byte)(right[:]), (*[8]byte)(bottom[:]))
		}
		if ok != (mode != modeTM || top == nil || left == nil) {
			t.Fatalf("mode %d: handled is %v", mode, ok)
		}
		if ok && (!bytes.Equal(got, want) || !bytes.Equal(right[:size], wantRight[:size]) || !bytes.Equal(bottom[:size], wantBottom[:size])) {
			t.Fatalf("mode %d of size %d differs, with top %v, left %v", mode, size, top != nil, left != nil)
		}
	}
}

func TestFlatPrediction(t *testing.T) {
	r := rand.New(rand.NewPCG(3, 4))
	flat := 0
	for i := range 20000 {
		size, mode := 16, i%numModes
		if i&4 != 0 {
			size = 8
		}
		v := byte(r.Uint32())
		samples := bytes.Repeat([]byte{v}, 33)
		for range r.IntN(3) {
			samples[r.IntN(len(samples))] += byte(r.IntN(3))
		}
		var top, left []byte
		if i&8 != 0 {
			top = samples[1:][:size]
		}
		if i&16 != 0 {
			left = samples[17:][:size]
		}
		got, ok := flatPrediction(top, left, samples[0], mode)
		if !ok {
			continue
		}
		flat++
		var work [workLen]byte
		predictMode(work[:], top, left, samples[0], size, mode)
		for y := range size {
			for _, w := range work[y*stride:][:size] {
				if w != got {
					t.Fatalf("mode %d of size %d predicts %d, not %d, with top %v, left %v", mode, size, w, got, top, left)
				}
			}
		}
	}
	if flat < 2000 {
		t.Errorf("only %d were flat", flat)
	}
}

func TestPredictedRow(t *testing.T) {
	r := rand.New(rand.NewPCG(5, 6))
	for i := range 4000 {
		size, mode := 16, i%numModes
		if i&4 != 0 {
			size = 8
		}
		samples := make([]byte, 32)
		for k := range samples {
			samples[k] = byte(r.Uint32())
		}
		var top, left []byte
		if i&8 != 0 {
			top = samples[:size]
		}
		if i&16 != 0 {
			left = samples[16:][:size]
		}
		if !repeatsRow(left, mode) {
			continue
		}
		lo, hi := predictedRow(top, left, mode)
		var row [16]byte
		binary.LittleEndian.PutUint64(row[:], lo)
		binary.LittleEndian.PutUint64(row[size-8:], hi)
		var work [workLen]byte
		predictMode(work[:], top, left, 1, size, mode)
		for y := range size {
			if got := work[y*stride:][:size]; !bytes.Equal(got, row[:size]) {
				t.Fatalf("mode %d of size %d, with top %v, left %v: row %d is %v, not %v", mode, size, top != nil, left != nil, y, got, row[:size])
			}
		}
		if size == 16 && dsp.HasBlockFilter() {
			var all [workLen]byte
			u, v := r.Uint64(), r.Uint64()
			dsp.FillBlock(&all, lo, hi, u, v)
			for y := range 16 {
				binary.LittleEndian.PutUint64(row[:], u)
				binary.LittleEndian.PutUint64(row[8:], v)
				if !bytes.Equal(all[y*stride:][:16], work[y*stride:][:16]) || y < 8 && !bytes.Equal(all[y*stride+16:][:16], row[:]) {
					t.Fatalf("FillBlock: row %d differs", y)
				}
			}
		}
	}
}
