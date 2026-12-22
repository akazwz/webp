// Package webp implements a WebP image encoder and decoder in pure Go.
//
// It handles still images, lossy and lossless, with or without transparency.
// Importing the package makes image.Decode recognize WebP.
//
// The formats are specified in RFC 9649 (container and lossless) and RFC 6386
// (lossy).
package webp

import (
	"encoding/binary"
	"image"
	"image/color"
	"io"

	"webp/internal/vp8"
	"webp/internal/vp8l"
)

func init() {
	image.RegisterFormat("webp", "RIFF????WEBPVP8", Decode, DecodeConfig)
}

// MaxDimension is the largest width or height of an image that Encode accepts.
const MaxDimension = vp8.MaxDimension

// DefaultQuality is the quality used if Options does not set one.
const DefaultQuality = 75

// CompressionLevel trades encoding speed for size.
type CompressionLevel int

const (
	DefaultCompression CompressionLevel = 0
	BestSpeed          CompressionLevel = -1
	BestCompression    CompressionLevel = -2
)

// Options are the encoding parameters.
type Options struct {
	// Lossless keeps all pixels as they are, including the colors of fully
	// transparent ones.
	Lossless bool

	// Quality ranges from 1 to 100, higher is better. Zero means
	// DefaultQuality. It has no effect on lossless images.
	Quality int

	Compression CompressionLevel
}

// A FormatError reports that the input is not a valid WebP image.
type FormatError string

func (e FormatError) Error() string { return "webp: invalid format: " + string(e) }

// An UnsupportedError reports that the input uses a valid but unimplemented
// WebP feature.
type UnsupportedError string

func (e UnsupportedError) Error() string { return "webp: unsupported feature: " + string(e) }

type encodeError string

func (e encodeError) Error() string { return "webp: " + string(e) }

// Encode writes the image m to w in WebP format. With nil options it encodes
// with loss at DefaultQuality.
//
// Colors have 8 bits per channel. Transparency is always lossless.
func Encode(w io.Writer, m image.Image, o *Options) error {
	var opts Options
	if o != nil {
		opts = *o
	}
	if opts.Quality == 0 {
		opts.Quality = DefaultQuality
	}
	if opts.Quality < 1 || opts.Quality > 100 {
		return encodeError("quality out of range")
	}
	var lossy vp8.Effort
	var lossless vp8l.Effort
	switch opts.Compression {
	case DefaultCompression:
		lossy, lossless = vp8.EffortDefault, vp8l.EffortDefault
	case BestSpeed:
		lossy, lossless = vp8.EffortFast, vp8l.EffortFast
	case BestCompression:
		lossy, lossless = vp8.EffortBest, vp8l.EffortBest
	default:
		return encodeError("unknown compression level")
	}
	width, height := m.Bounds().Dx(), m.Bounds().Dy()
	if width < 1 || height < 1 || width > MaxDimension || height > MaxDimension {
		return encodeError("image dimensions out of range")
	}

	var c container
	if opts.Lossless {
		c.add("VP8L", vp8l.Encode(packedPixels(m), width, height, lossless))
	} else {
		pic, alpha := newPicture(m)
		if alpha != nil {
			var x [10]byte
			x[0] = flagAlpha
			putUint24(x[4:], width-1)
			putUint24(x[7:], height-1)
			c.add("VP8X", x[:])
			c.add("ALPH", encodeAlpha(alpha, width, height, lossless))
		}
		data, err := vp8.Encode(pic, vp8.Options{Quality: float64(opts.Quality), Effort: lossy})
		if err != nil {
			return encodeError(err.Error())
		}
		c.add("VP8 ", data)
	}
	_, err := w.Write(c.bytes())
	return err
}

// Flags in a VP8X chunk.
const (
	flagAnimation = 0x02
	flagAlpha     = 0x10
)

// A container collects the chunks of a RIFF file.
type container struct{ buf []byte }

const containerHeader = 12

func (c *container) add(id string, data []byte) {
	if c.buf == nil {
		c.buf = make([]byte, 0, containerHeader+8+len(data)+1)
		c.buf = append(c.buf, "RIFF\x00\x00\x00\x00WEBP"...)
	}
	c.buf = append(c.buf, id...)
	c.buf = binary.LittleEndian.AppendUint32(c.buf, uint32(len(data)))
	c.buf = append(c.buf, data...)
	if len(data)&1 != 0 {
		c.buf = append(c.buf, 0)
	}
}

func (c *container) bytes() []byte {
	binary.LittleEndian.PutUint32(c.buf[4:], uint32(len(c.buf)-8))
	return c.buf
}

func putUint24(b []byte, v int) { b[0], b[1], b[2] = byte(v), byte(v>>8), byte(v>>16) }
func uint24(b []byte) int       { return int(b[0]) | int(b[1])<<8 | int(b[2])<<16 }

// Decode reads a WebP image from r. The result is an *image.NRGBA for lossless
// images. For lossy ones it is an *image.YCbCr, or an *image.NYCbCrA if there
// is transparency.
//
// A small file can hold an image of up to 16384x16384 pixels. Check the
// dimensions with DecodeConfig before decoding untrusted input.
func Decode(r io.Reader) (image.Image, error) {
	f, err := readFile(r, false)
	if err != nil {
		return nil, err
	}
	if f.lossless {
		pix, c, err := vp8l.Decode(f.data)
		if err != nil {
			return nil, FormatError(err.Error())
		}
		m := image.NewNRGBA(image.Rect(0, 0, c.Width, c.Height))
		for i, p := range pix {
			binary.BigEndian.PutUint32(m.Pix[4*i:], p<<8|p>>24)
		}
		return m, nil
	}
	pic, err := vp8.Decode(f.data)
	if err != nil {
		return nil, FormatError(err.Error())
	}
	m := toYCbCr(pic)
	if f.alpha == nil {
		return m, nil
	}
	alpha, err := decodeAlpha(f.alpha, pic.Width, pic.Height)
	if err != nil {
		return nil, err
	}
	return &image.NYCbCrA{YCbCr: *m, A: alpha, AStride: pic.Width}, nil
}

// DecodeConfig returns the color model and dimensions of a WebP image without
// decoding it.
func DecodeConfig(r io.Reader) (image.Config, error) {
	f, err := readFile(r, true)
	if err != nil {
		return image.Config{}, err
	}
	c := image.Config{ColorModel: color.YCbCrModel, Width: f.width, Height: f.height}
	switch {
	case f.lossless:
		c.ColorModel = color.NRGBAModel
	case f.alpha != nil:
		c.ColorModel = color.NYCbCrAModel
	}
	return c, nil
}

// A file holds the parts of a WebP file needed for decoding.
type file struct {
	width, height int
	lossless      bool
	data          []byte // the image chunk, or just its start
	alpha         []byte // nil if absent
}

// readFile reads the chunks up to the image. If configOnly is set, it keeps
// just enough of them to tell the format.
func readFile(r io.Reader, configOnly bool) (*file, error) {
	var h [containerHeader]byte
	if _, err := io.ReadFull(r, h[:]); err != nil {
		return nil, unexpected(err)
	}
	if string(h[:4]) != "RIFF" || string(h[8:]) != "WEBP" {
		return nil, FormatError("not a WebP file")
	}
	remaining := int64(binary.LittleEndian.Uint32(h[4:])) - 4
	f := new(file)
	extended, hasAlpha := false, false
	canvasWidth, canvasHeight := 0, 0
	for first := true; ; first = false {
		if _, err := io.ReadFull(r, h[:8]); err != nil {
			return nil, unexpected(err)
		}
		size := int64(binary.LittleEndian.Uint32(h[4:]))
		if remaining -= 8 + size; remaining < 0 {
			return nil, FormatError("chunk exceeds the file size")
		}
		padded := size + size&1
		remaining -= size & 1
		switch id := string(h[:4]); {
		case id == "VP8X" && first:
			x, err := readChunk(r, padded, padded)
			if err != nil {
				return nil, err
			}
			if len(x) < 10 {
				return nil, FormatError("VP8X chunk too short")
			}
			if x[0]&flagAnimation != 0 {
				return nil, UnsupportedError("animation")
			}
			extended, hasAlpha = true, x[0]&flagAlpha != 0
			canvasWidth, canvasHeight = uint24(x[4:])+1, uint24(x[7:])+1
		case id == "ALPH" && extended && f.alpha == nil:
			keep := padded
			if configOnly {
				keep = 0
			}
			data, err := readChunk(r, padded, keep)
			if err != nil {
				return nil, err
			}
			if hasAlpha {
				f.alpha = data[:min(size, keep)]
			}
		case id == "VP8 " || id == "VP8L":
			// The padding after the last chunk is often missing.
			keep := size
			if configOnly {
				keep = min(size, 10)
			}
			data := []byte(nil)
			var err error
			if data, err = readPrefix(r, keep); err != nil {
				return nil, err
			}
			f.data = data
			if id == "VP8L" {
				f.lossless = true
				c, err := vp8l.DecodeConfig(data)
				if err != nil {
					return nil, FormatError(err.Error())
				}
				f.width, f.height = c.Width, c.Height
			} else if f.width, f.height, err = vp8.DecodeConfig(data); err != nil {
				return nil, FormatError(err.Error())
			}
			if extended && (canvasWidth != f.width || canvasHeight != f.height) {
				return nil, FormatError("image does not match the canvas")
			}
			return f, nil
		default: // metadata
			if _, err := readChunk(r, padded, 0); err != nil {
				return nil, err
			}
		}
	}
}

// readChunk reads size bytes and returns the first keep of them.
func readChunk(r io.Reader, size, keep int64) ([]byte, error) {
	data, err := readPrefix(r, keep)
	if err != nil {
		return nil, err
	}
	if _, err := io.CopyN(io.Discard, r, size-keep); err != nil {
		return nil, unexpected(err)
	}
	return data, nil
}

// readPrefix reads n bytes. It does not trust n when allocating.
func readPrefix(r io.Reader, n int64) ([]byte, error) {
	const step = 1 << 20
	buf := make([]byte, 0, min(n, step))
	for int64(len(buf)) < n {
		if len(buf) == cap(buf) {
			grown := make([]byte, len(buf), min(n, 2*int64(cap(buf))))
			copy(grown, buf)
			buf = grown
		}
		k, err := io.ReadFull(r, buf[len(buf):cap(buf)])
		buf = buf[:len(buf)+k]
		if err != nil {
			return nil, unexpected(err)
		}
	}
	return buf, nil
}

func unexpected(err error) error {
	if err == io.EOF {
		return io.ErrUnexpectedEOF
	}
	return err
}
