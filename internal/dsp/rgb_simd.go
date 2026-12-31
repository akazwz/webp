//go:build go1.28 && (arm64 || amd64)

package dsp

import "simd/archsimd"

func loadU16(p []uint16) u16x8 { return archsimd.LoadUint16x8Array((*[8]uint16)(p)) }
