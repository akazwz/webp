// Package webp implements a WebP image encoder and decoder in pure Go.
//
// It handles still images and animations, lossy and lossless, with or without
// transparency.
// Importing the package makes image.Decode recognize WebP.
//
// The formats are specified in RFC 9649 (container and lossless) and RFC 6386
// (lossy).
package webp

import (
	"bytes"
	"encoding/binary"
	"image"
	"image/color"
	"io"

	"github.com/akazwz/webp/internal/dsp"
	"github.com/akazwz/webp/internal/par"
	"github.com/akazwz/webp/internal/vp8"
	"github.com/akazwz/webp/internal/vp8l"
)

func init() {
	image.RegisterFormat("webp", "RIFF????WEBPVP8", Decode, DecodeConfig)
}

// MaxDimension is the largest width or height of an image that Encode accepts.
const MaxDimension = vp8.MaxDimension

// DefaultQuality is the quality used if Options does not set one.
const DefaultQuality = 75

// CompressionLevel trades encoding speed for size. The zero value is
// DefaultCompression.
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

	// Metadata is stored along with the image, if not nil.
	Metadata *Metadata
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
//
// The output does not depend on the number of processors, but may change
// between versions of this package.
func Encode(w io.Writer, m image.Image, o *Options) error {
	s, err := newSettings(o)
	if err != nil {
		return err
	}
	width, height := m.Bounds().Dx(), m.Bounds().Dy()
	if err := checkSize(width, height); err != nil {
		return err
	}
	e, err := encodeImage(m, s)
	if err != nil {
		return err
	}
	var c container
	flags := s.Metadata.flags()
	if e.hasAlpha && (!e.lossless || flags != 0) {
		flags |= flagAlpha
	}
	if flags != 0 {
		c.addHeader(flags, width, height)
	}
	c.addProfile(s.Metadata)
	e.addTo(&c)
	return c.finish(w, s.Metadata)
}

// settings are validated options.
type settings struct {
	Options
	lossy    vp8.Effort
	lossless vp8l.Effort
}

func newSettings(o *Options) (settings, error) {
	var s settings
	if o != nil {
		s.Options = *o
	}
	if s.Quality == 0 {
		s.Quality = DefaultQuality
	}
	if s.Quality < 1 || s.Quality > 100 {
		return s, encodeError("quality out of range")
	}
	switch s.Compression {
	case DefaultCompression:
		s.lossy, s.lossless = vp8.EffortDefault, vp8l.EffortDefault
	case BestSpeed:
		s.lossy, s.lossless = vp8.EffortFast, vp8l.EffortFast
	case BestCompression:
		s.lossy, s.lossless = vp8.EffortBest, vp8l.EffortBest
	default:
		return s, encodeError("unknown compression level")
	}
	return s, nil
}

func checkSize(width, height int) error {
	if width < 1 || height < 1 || width > MaxDimension || height > MaxDimension {
		return encodeError("image dimensions out of range")
	}
	return nil
}

// An encoded image is what goes into the chunks of a still image or a frame.
type encoded struct {
	lossless bool
	data     []byte
	alpha    []byte // of lossy images, nil if opaque
	hasAlpha bool
}

func encodeImage(m image.Image, s settings) (encoded, error) {
	width, height := m.Bounds().Dx(), m.Bounds().Dy()
	if s.Lossless {
		pix, pixBuf, opaque := packedPixels(m)
		defer vp8l.ReleasePixels(pixBuf)
		return encoded{
			lossless: true,
			data:     vp8l.EncodeOwned(pix, width, height, !opaque, s.lossless),
			hasAlpha: !opaque,
		}, nil
	}
	var e encoded
	pic, alpha := newPicture(m)
	defer pic.Release()
	e.hasAlpha = alpha != nil
	var err error
	if alpha == nil {
		e.data, err = vp8.Encode(pic, vp8.Options{Quality: float64(s.Quality), Effort: s.lossy})
	} else {
		par.Do(par.Workers(2), 2, func(i int) {
			if i == 0 {
				e.data, err = vp8.Encode(pic, vp8.Options{Quality: float64(s.Quality), Effort: s.lossy})
			} else {
				e.alpha = encodeAlpha(alpha, width, height, s.lossless)
			}
		})
	}
	if err != nil {
		return e, encodeError(err.Error())
	}
	return e, nil
}

func (e *encoded) addTo(c *container) {
	if e.lossless {
		c.add("VP8L", e.data)
		return
	}
	if e.alpha != nil {
		c.add("ALPH", e.alpha)
	}
	c.add("VP8 ", e.data)
}

// Flags in a VP8X chunk.
const (
	flagAnimation = 0x02
	flagXMP       = 0x04
	flagEXIF      = 0x08
	flagAlpha     = 0x10
	flagICC       = 0x20
)

// A container collects the chunks of a RIFF file without copying chunk payloads.
type containerChunk struct {
	id      string
	data    []byte
	hdrSize uint32 // written in the chunk's 4-byte size field (equals len(data) unless overridden by ANMF)
}

type container struct {
	inline [8]containerChunk
	n      int
	extra  []containerChunk
	vp8x   [10]byte
	size   int64 // bytes after the 12-byte RIFF+size+WEBP header
}

const containerHeader = 12

func (c *container) add(id string, data []byte) int {
	ch := containerChunk{id: id, data: data, hdrSize: uint32(len(data))}
	idx := c.n + len(c.extra)
	if c.n < len(c.inline) {
		c.inline[c.n] = ch
		c.n++
	} else {
		c.extra = append(c.extra, ch)
	}
	c.size += 8 + int64(len(data)) + int64(len(data)&1)
	return idx
}

func (c *container) setChunkSize(idx int, size uint32) {
	if idx < len(c.inline) {
		c.inline[idx].hdrSize = size
	} else {
		c.extra[idx-len(c.inline)].hdrSize = size
	}
}

// addHeader adds the chunk that has to come first unless there is only an image.
func (c *container) addHeader(flags byte, width, height int) {
	c.vp8x = [10]byte{}
	c.vp8x[0] = flags
	putUint24(c.vp8x[4:], width-1)
	putUint24(c.vp8x[7:], height-1)
	c.add("VP8X", c.vp8x[:])
}

func (c *container) forEachChunk(fn func(containerChunk) error) error {
	for i := range c.n {
		if err := fn(c.inline[i]); err != nil {
			return err
		}
	}
	for _, ch := range c.extra {
		if err := fn(ch); err != nil {
			return err
		}
	}
	return nil
}

// finish adds the metadata that comes last and writes the file.
func (c *container) finish(w io.Writer, m *Metadata) error {
	if containerHeader+c.size+m.size() > maxFileSize {
		return encodeError("file size limit exceeded")
	}
	c.addMetadata(m)
	if c.n == 0 {
		return nil
	}
	var hdr [containerHeader + 8]byte
	copy(hdr[0:4], "RIFF")
	binary.LittleEndian.PutUint32(hdr[4:8], uint32(4+c.size))
	copy(hdr[8:12], "WEBP")
	first := c.inline[0]
	copy(hdr[12:16], first.id)
	binary.LittleEndian.PutUint32(hdr[16:20], first.hdrSize)
	if _, err := w.Write(hdr[:]); err != nil {
		return err
	}
	if len(first.data) > 0 {
		if _, err := w.Write(first.data); err != nil {
			return err
		}
		if len(first.data)&1 != 0 {
			var pad [1]byte
			if _, err := w.Write(pad[:]); err != nil {
				return err
			}
		}
	}
	writeChunk := func(ch containerChunk) error {
		var chHdr [8]byte
		copy(chHdr[0:4], ch.id)
		binary.LittleEndian.PutUint32(chHdr[4:8], ch.hdrSize)
		if _, err := w.Write(chHdr[:]); err != nil {
			return err
		}
		if len(ch.data) > 0 {
			if _, err := w.Write(ch.data); err != nil {
				return err
			}
			if len(ch.data)&1 != 0 {
				var pad [1]byte
				if _, err := w.Write(pad[:]); err != nil {
					return err
				}
			}
		}
		return nil
	}
	for i := 1; i < c.n; i++ {
		if err := writeChunk(c.inline[i]); err != nil {
			return err
		}
	}
	for _, ch := range c.extra {
		if err := writeChunk(ch); err != nil {
			return err
		}
	}
	return nil
}

// maxFileSize is the limit for RIFF files that libwebp accepts.
const maxFileSize = 1<<32 - 10

func (c *container) bytes() []byte {
	if c.n == 0 {
		return nil
	}
	buf := make([]byte, 0, containerHeader+int(c.size))
	buf = append(buf, "RIFF\x00\x00\x00\x00WEBP"...)
	_ = c.forEachChunk(func(ch containerChunk) error {
		buf = append(buf, ch.id...)
		buf = binary.LittleEndian.AppendUint32(buf, ch.hdrSize)
		buf = append(buf, ch.data...)
		if len(ch.data)&1 != 0 {
			buf = append(buf, 0)
		}
		return nil
	})
	binary.LittleEndian.PutUint32(buf[4:], uint32(len(buf)-8))
	return buf
}

func putUint24(b []byte, v int) { b[0], b[1], b[2] = byte(v), byte(v>>8), byte(v>>16) }
func uint24(b []byte) int       { return int(b[0]) | int(b[1])<<8 | int(b[2])<<16 }

// Decode reads a WebP image from r. The result is an *image.NRGBA for lossless
// images. For lossy ones it is an *image.YCbCr, or an *image.NYCbCrA if there
// is transparency. For animations it is the first frame, as an *image.NRGBA.
//
// A small file can hold an image of up to 16384x16384 pixels. Check the
// dimensions with DecodeConfig before decoding untrusted input.
func Decode(r io.Reader) (image.Image, error) {
	f, err := readFile(r, readFirst)
	if err != nil {
		return nil, err
	}
	d := &f.frames[0]
	if f.animated || d.lossless {
		return f.decodeFirst()
	}
	pic, alpha, err := d.decodeLossy(vp8.NewPicture, expand)
	if err != nil {
		return nil, err
	}
	m := &image.YCbCr{
		Y: pic.Y, Cb: pic.U, Cr: pic.V,
		YStride: pic.Stride(), CStride: pic.Stride() / 2,
		SubsampleRatio: image.YCbCrSubsampleRatio420,
		Rect:           image.Rect(0, 0, pic.Width, pic.Height),
	}
	if alpha == nil {
		return m, nil
	}
	return &image.NYCbCrA{YCbCr: *m, A: alpha, AStride: pic.Width}, nil
}

// DecodeNRGBA is like Decode, but always returns RGB colors, which are not
// premultiplied with alpha. For lossy images it interpolates the chroma samples,
// with the same result as libwebp. Converting the image that Decode returns gives
// slightly different colors.
func DecodeNRGBA(r io.Reader) (*image.NRGBA, error) {
	f, err := readFile(r, readFirst)
	if err != nil {
		return nil, err
	}
	return f.decodeFirst()
}

// decodeFirst returns what an image shows, or an animation at its start.
func (f *file) decodeFirst() (*image.NRGBA, error) {
	if !f.animated {
		return f.frames[0].decode()
	}
	c := newCanvas(f.width, f.height)
	if err := c.draw(&f.frames[0]); err != nil {
		return nil, err
	}
	return c.m, nil
}

// DecodeConfig returns the color model and dimensions of a WebP image without
// decoding it.
func DecodeConfig(r io.Reader) (image.Config, error) {
	f, err := readFile(r, readConfig)
	if err != nil {
		return image.Config{}, err
	}
	c := image.Config{ColorModel: color.YCbCrModel, Width: f.width, Height: f.height}
	switch {
	case f.animated || f.frames[0].lossless:
		c.ColorModel = color.NRGBAModel
	case f.frames[0].alpha != nil:
		c.ColorModel = color.NYCbCrAModel
	}
	return c, nil
}

// A file holds the parts of a WebP file needed for decoding.
type file struct {
	width, height int
	animated      bool
	loopCount     int
	frames        []frame // one for still images
}

// A frame is an image and its place in an animation.
type frame struct {
	x, y, width, height int
	delay               int  // in milliseconds
	overwrite           bool // replace the canvas instead of drawing over it
	dispose             bool // clear the area afterwards
	lossless            bool
	data                []byte // the image chunk, or just its start
	alpha               []byte // nil if absent
}

func (f *frame) decodeLossless() (*image.NRGBA, error) {
	c, err := vp8l.DecodeConfig(f.data)
	if err != nil {
		return nil, FormatError(err.Error())
	}
	var m *image.NRGBA
	var rest []byte
	next := func(pixels int) []byte {
		if m == nil { // not earlier, as the data may be bad
			m = image.NewNRGBA(image.Rect(0, 0, c.Width, c.Height))
			rest = m.Pix
		}
		dst := rest[:4*pixels]
		rest = rest[4*pixels:]
		return dst
	}
	err = vp8l.Decode(f.data,
		func(rows []uint32, addGreen bool) {
			if addGreen {
				dsp.AddGreenStoreRGBA(next(len(rows)), rows)
			} else {
				dsp.StoreRGBA(next(len(rows)), rows)
			}
		},
		func(rows vp8l.Indexed) { rows.StoreRGBA(next(rows.Pixels())) })
	if err != nil {
		return nil, FormatError(err.Error())
	}
	return m, nil
}

// decodeLossy passes the functions on to vp8.Decode.
func (f *frame) decodeLossy(newPicture func(w, h int) *vp8.Picture, finish func(y, u, v []byte)) (pic *vp8.Picture, alpha []byte, err error) {
	var alphaErr error
	par.Do(par.Workers(2), 2, func(i int) {
		if i == 0 {
			pic, err = vp8.Decode(f.data, newPicture, finish)
		} else if f.alpha != nil {
			alpha, alphaErr = decodeAlpha(f.alpha, f.width, f.height)
		}
	})
	if err != nil {
		return nil, nil, FormatError(err.Error())
	}
	if alphaErr != nil {
		pic.Release()
		return nil, nil, alphaErr
	}
	return pic, alpha, nil
}

// expand converts samples to the full range that the image package uses.
func expand(y, u, v []byte) {
	dsp.ExpandLuma(y)
	dsp.ExpandChroma(u)
	dsp.ExpandChroma(v)
}

// What readFile reads.
type readMode int

const (
	readConfig readMode = iota // just enough to tell the format
	readFirst                  // the first frame
	readAll
)

func readFile(r io.Reader, mode readMode) (*file, error) {
	chunks, err := newChunkReader(r)
	if err != nil {
		return nil, err
	}
	f, err := readChunks(chunks, mode)
	if err != nil || mode == readConfig || f.animated && mode == readFirst {
		return f, err
	}
	// Do not take a truncated file for a complete one.
	if _, err := io.CopyN(io.Discard, r, chunks.remaining); err != nil {
		return nil, unexpected(err)
	}
	return f, nil
}

func readChunks(chunks *chunkReader, mode readMode) (*file, error) {
	id, size, err := chunks.next()
	if err != nil {
		return nil, err
	}
	f := new(file)
	if id == "VP8 " || id == "VP8L" {
		var still frame
		if err := still.read(chunks, id, size, mode); err != nil {
			return nil, err
		}
		f.width, f.height, f.frames = still.width, still.height, []frame{still}
		return f, nil
	}
	if id != "VP8X" {
		return nil, errKind
	}

	x, err := chunks.read(size)
	if err != nil {
		return nil, err
	}
	if len(x) != 10 {
		return nil, FormatError("wrong size of VP8X chunk")
	}
	f.width, f.height = uint24(x[4:])+1, uint24(x[7:])+1
	chunks.padded = true
	if x[0]&flagAnimation == 0 {
		if id, size, err = chunks.next(); err != nil {
			return nil, err
		}
		var still frame
		if err := still.read(chunks, id, size, mode); err != nil {
			return nil, err
		}
		if still.width != f.width || still.height != f.height {
			return nil, FormatError("image does not match the canvas")
		}
		f.frames = []frame{still}
		return f, nil
	}

	f.animated = true
	if max(f.width, f.height) > maxCanvas {
		return nil, UnsupportedError("animation larger than 16384 pixels")
	}
	if mode == readConfig {
		return f, nil
	}
	for chunks.remaining > 0 {
		id, size, err := chunks.next()
		if err != nil {
			return nil, err
		}
		if id != "ANIM" && id != "ANMF" {
			if err := chunks.skip(size); err != nil {
				return nil, err
			}
			continue
		}
		// As in libwebp, the padding is part of the content. It can thus be that
		// of the last chunk in a frame.
		padding := size & 1
		chunks.remaining -= padding
		data, err := chunks.read(size + padding)
		if err != nil {
			return nil, err
		}
		if id == "ANIM" {
			if len(data) < 6 {
				return nil, FormatError("ANIM chunk too short")
			}
			f.loopCount = int(binary.LittleEndian.Uint16(data[4:]))
			continue
		}
		var a frame
		if err := a.parse(data); err != nil {
			return nil, err
		}
		if a.x+a.width > f.width || a.y+a.height > f.height {
			return nil, FormatError("frame exceeds the canvas")
		}
		f.frames = append(f.frames, a)
		if mode == readFirst {
			break
		}
	}
	if len(f.frames) == 0 {
		return nil, FormatError("animation without frames")
	}
	return f, nil
}

// maxCanvas is the largest dimension of still images.
const maxCanvas = 1 << 14

// parse reads the content of an ANMF chunk.
func (f *frame) parse(data []byte) error {
	const header = 16
	if len(data) < header {
		return FormatError("ANMF chunk too short")
	}
	f.x, f.y = 2*uint24(data), 2*uint24(data[3:])
	width, height := uint24(data[6:])+1, uint24(data[9:])+1
	f.delay = uint24(data[12:])
	f.dispose, f.overwrite = data[15]&frameDispose != 0, data[15]&frameOverwrite != 0
	chunks := &chunkReader{r: bytes.NewReader(data[header:]), remaining: int64(len(data) - header), padded: true}
	id, size, err := chunks.next()
	if err == nil {
		err = f.read(chunks, id, size, readFirst)
	}
	if err == nil {
		err = chunks.pad(int64(len(f.data)))
	}
	// Only unknown chunks may follow the image.
	for err == nil && chunks.remaining > 0 {
		if id, size, err = chunks.next(); err != nil {
			break
		}
		switch id {
		case "VP8 ", "VP8L", "VP8X", "ALPH", "ANIM", "ANMF", "ICCP", "EXIF", "XMP ":
			return FormatError("unexpected chunk after the image of a frame")
		}
		err = chunks.skip(size)
	}
	if err == io.ErrUnexpectedEOF {
		return FormatError("incomplete frame")
	}
	if err == nil && (f.width != width || f.height != height) {
		return FormatError("image does not match the frame")
	}
	return err
}

// read reads chunks up to the image, given the header of the first one. As in
// libwebp, an alpha chunk counts even if the VP8X chunk does not announce it.
func (f *frame) read(chunks *chunkReader, id string, size int64, mode readMode) error {
	for {
		switch {
		case id == "VP8 " || id == "VP8L":
			n := size
			if mode == readConfig {
				n = min(n, 10)
			}
			var err error
			if f.data, err = readPrefix(chunks.r, n); err != nil {
				return err
			}
			if id == "VP8L" {
				f.lossless = true
				c, err := vp8l.DecodeConfig(f.data)
				if err != nil {
					return FormatError(err.Error())
				}
				f.width, f.height = c.Width, c.Height
			} else if f.width, f.height, err = vp8.DecodeConfig(f.data, size); err != nil {
				return FormatError(err.Error())
			}
			return nil
		case id == "ALPH" && mode != readConfig:
			var err error
			if f.alpha, err = chunks.read(size); err != nil {
				return err
			}
		default:
			if id == "ALPH" {
				f.alpha = []byte{}
			}
			if err := chunks.skip(size); err != nil {
				return err
			}
		}
		var err error
		if id, size, err = chunks.next(); err != nil {
			return err
		}
	}
}

// A chunkReader reads the chunks of a RIFF file or of a frame.
type chunkReader struct {
	r         io.Reader
	remaining int64
	// Whether the padding of the last chunk must fit as well. As in libwebp,
	// that goes for files with a VP8X chunk.
	padded bool
}

const errKind = FormatError("unknown kind of image")

// newChunkReader reads the header of a file.
func newChunkReader(r io.Reader) (*chunkReader, error) {
	var h [containerHeader]byte
	if _, err := io.ReadFull(r, h[:]); err != nil {
		return nil, unexpected(err)
	}
	if string(h[:4]) != "RIFF" || string(h[8:]) != "WEBP" {
		return nil, FormatError("not a WebP file")
	}
	return &chunkReader{r: r, remaining: int64(binary.LittleEndian.Uint32(h[4:])) - 4}, nil
}

// next reads a chunk header. The content must be read or skipped after that.
func (c *chunkReader) next() (id string, size int64, err error) {
	var h [8]byte
	if _, err := io.ReadFull(c.r, h[:]); err != nil {
		return "", 0, unexpected(err)
	}
	size = int64(binary.LittleEndian.Uint32(h[4:]))
	c.remaining -= 8 + size
	if c.remaining < 0 || c.padded && c.remaining < size&1 {
		return "", 0, FormatError("chunk exceeds the file size")
	}
	return string(h[:4]), size, nil
}

// read reads the content of a chunk and the padding.
func (c *chunkReader) read(size int64) ([]byte, error) {
	data, err := readPrefix(c.r, size)
	if err != nil {
		return nil, err
	}
	return data, c.pad(size)
}

func (c *chunkReader) skip(size int64) error {
	if _, err := io.CopyN(io.Discard, c.r, size); err != nil {
		return unexpected(err)
	}
	return c.pad(size)
}

// pad skips the padding of a chunk. It may be missing at the end.
func (c *chunkReader) pad(size int64) error {
	if size&1 == 0 || c.remaining == 0 {
		return nil
	}
	c.remaining--
	if _, err := io.CopyN(io.Discard, c.r, 1); err != nil && c.remaining > 0 {
		return unexpected(err)
	}
	return nil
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
