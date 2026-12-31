package webp

import (
	"encoding/binary"
	"image"
	"io"
	"math"
	"runtime"
	"sync"
	"time"

	"github.com/akazwz/webp/internal/vp8"
)

// An Animation is a sequence of images.
type Animation struct {
	// Images are the successive pictures. Each is complete, so all have the
	// same size. EncodeAll finds and stores just what changes between them.
	Images []image.Image

	// Delay is how long to show each image. The format has a resolution of
	// one millisecond and a limit of about 4.6 hours.
	Delay []time.Duration

	// LoopCount is how many times to play the animation, up to 65535. Zero
	// means forever.
	LoopCount int
}

const (
	maxDelay     = 1<<24 - 1 // in milliseconds
	maxLoopCount = 1<<16 - 1
)

// Flags in an ANMF chunk.
const (
	frameDispose   = 0x01
	frameOverwrite = 0x02
)

// DecodeAll reads a WebP animation from r. The images are of type *image.NRGBA.
// A still image gives an animation of one image without delay.
//
// Each image takes four bytes per pixel, however little changes. The file size
// of untrusted input says little about the memory needed.
func DecodeAll(r io.Reader) (*Animation, error) {
	f, err := readFile(r, readAll)
	if err != nil {
		return nil, err
	}
	a := &Animation{LoopCount: f.loopCount}
	c := newCanvas(f.width, f.height)
	for i := range f.frames {
		d := &f.frames[i]
		if err := c.draw(d); err != nil {
			return nil, err
		}
		m := c.m
		if i < len(f.frames)-1 {
			m = image.NewNRGBA(c.m.Rect)
			copy(m.Pix, c.m.Pix)
			if d.dispose {
				c.dispose(d)
			}
		}
		a.Images = append(a.Images, m)
		a.Delay = append(a.Delay, time.Duration(d.delay)*time.Millisecond)
	}
	return a, nil
}

func (f *frame) rect() image.Rectangle { return image.Rect(f.x, f.y, f.x+f.width, f.y+f.height) }

func (f *frame) decode() (*image.NRGBA, error) {
	if f.lossless {
		return f.decodeLossless()
	}
	if runtime.GOMAXPROCS(0) == 1 || len(f.alpha) < 1<<12 && !vp8.Parallel(f.data, f.width, f.height) {
		return f.decodeRows()
	}
	pic, alpha, err := f.decodeLossy(vp8.AcquirePicture, nil)
	if err != nil {
		return nil, err
	}
	defer pic.Release()
	return toNRGBA(pic, alpha), nil
}

// decodeRows is decode for lossy frames, with a single goroutine. It converts rows
// while they are in the cache, and needs no memory for a whole picture.
func (f *frame) decodeRows() (*image.NRGBA, error) {
	var alpha []byte
	var alphaErr error
	if f.alpha != nil {
		alpha, alphaErr = decodeAlpha(f.alpha, f.width, f.height)
	}
	var m *image.NRGBA
	err := vp8.DecodeRows(f.data, func(p *vp8.Picture, first, from, to int) {
		if m == nil { // not earlier, as the data may be bad
			m = image.NewNRGBA(image.Rect(0, 0, f.width, f.height))
		}
		if alphaErr == nil {
			convertRows(m, p, alpha, first, from, to)
		}
	})
	if err != nil {
		return nil, FormatError(err.Error())
	}
	if alphaErr != nil {
		return nil, alphaErr
	}
	return m, nil
}

// A canvas is what an animation shows. It starts out transparent. The format
// has a background color too, but viewers ignore it, as it advises.
type canvas struct {
	m *image.NRGBA
	// Nothing is drawn within this area. Where libwebp knows that, it copies
	// pixels, as blending may round their colors.
	blank image.Rectangle
}

func newCanvas(width, height int) canvas {
	m := image.NewNRGBA(image.Rect(0, 0, width, height))
	return canvas{m, m.Rect}
}

func (c canvas) clear(r image.Rectangle) {
	for y := r.Min.Y; y < r.Max.Y; y++ {
		clear(c.m.Pix[c.m.PixOffset(r.Min.X, y):][:4*r.Dx()])
	}
}

// dispose clears the area of the frame that was drawn last.
func (c *canvas) dispose(f *frame) {
	c.clear(f.rect())
	if c.blank != c.m.Rect {
		c.blank = f.rect()
	}
}

func (c *canvas) draw(f *frame) error {
	m, err := f.decode()
	if err != nil {
		return err
	}
	blank := c.blank.Intersect(f.rect()).Sub(image.Pt(f.x, f.y))
	if f.overwrite {
		blank = m.Rect
	}
	for y := range f.height {
		src, dst := m.Pix[y*m.Stride:][:4*f.width], c.m.Pix[c.m.PixOffset(f.x, f.y+y):][:4*f.width]
		x0, x1 := 0, 0
		if y >= blank.Min.Y && y < blank.Max.Y {
			x0, x1 = 4*blank.Min.X, 4*blank.Max.X
		}
		blend(dst[:x0], src[:x0])
		copy(dst[x0:x1], src[x0:x1])
		blend(dst[x1:], src[x1:])
	}
	if !f.dispose {
		c.blank = image.Rectangle{}
	}
	return nil
}

// blend draws pixels over others. It rounds like libwebp.
func blend(dst, src []byte) {
	dst = dst[:len(src)]
	for i := 0; i+4 <= len(src); i += 4 {
		s, d := src[i:i+4:i+4], dst[i:i+4:i+4]
		switch a := uint32(s[3]); a {
		case 255:
			copy(d, s)
		case 0:
		default:
			below := uint32(d[3]) * (256 - a) >> 8
			scale := 1 << 24 / (a + below)
			for k := range 3 {
				d[k] = byte((uint32(s[k])*a + uint32(d[k])*below) * scale >> 24)
			}
			d[3] = byte(a + below)
		}
	}
}

// EncodeAll writes an animation to w. The options apply to all images; nil
// means lossy at DefaultQuality. Lossless animations keep the colors of all
// but fully transparent pixels.
//
// Successive images without a difference are stored as one, with the sum of
// their delays.
func EncodeAll(w io.Writer, a *Animation, o *Options) error {
	s, err := newSettings(o)
	if err != nil {
		return err
	}
	switch {
	case len(a.Images) == 0:
		return encodeError("animation without images")
	case len(a.Delay) != len(a.Images):
		return encodeError("animation needs as many delays as images")
	case a.LoopCount < 0 || a.LoopCount > maxLoopCount:
		return encodeError("loop count out of range")
	}
	size := a.Images[0].Bounds().Size()
	if err := checkSize(size.X, size.Y); err != nil {
		return err
	}
	for i, m := range a.Images {
		if m.Bounds().Size() != size {
			return encodeError("images of an animation differ in size")
		}
		if d := a.Delay[i].Round(time.Millisecond).Milliseconds(); d < 0 || d > maxDelay {
			return encodeError("delay out of range")
		}
	}

	// Finding the changes is quick but needs one image after the other. The
	// results can then be encoded in parallel.
	var frames []*animationFrame
	p := newPlanner(size, s)
	var wg sync.WaitGroup
	slots := make(chan struct{}, runtime.GOMAXPROCS(0))
	for i, m := range a.Images {
		delay := int(a.Delay[i].Round(time.Millisecond).Milliseconds())
		c := p.next(m)
		if len(frames) > 0 {
			last := frames[len(frames)-1]
			if c.rect.Empty() && last.delay+delay <= maxDelay {
				last.delay += delay
				continue
			}
			last.dispose = c.disposePrevious
		}
		p.fill(&c)
		f := &animationFrame{changes: c, delay: delay}
		frames = append(frames, f)
		slots <- struct{}{}
		wg.Go(func() {
			f.encode(s)
			<-slots
		})
	}
	wg.Wait()

	flags := flagAnimation | s.Metadata.flags()
	for _, f := range frames {
		if f.err != nil {
			return f.err
		}
		if f.image.hasAlpha {
			flags |= flagAlpha
		}
	}
	var c container
	c.addHeader(flags, size.X, size.Y)
	c.addProfile(s.Metadata)
	var anim [6]byte // a transparent background and the loop count
	binary.LittleEndian.PutUint16(anim[4:], uint16(a.LoopCount))
	c.add("ANIM", anim[:])
	for _, f := range frames {
		c.addFrame(f)
	}
	return c.finish(w, s.Metadata)
}

// An animationFrame is a frame to be written.
type animationFrame struct {
	changes
	delay     int // in milliseconds
	dispose   bool
	overwrite bool
	image     encoded
	err       error
}

func (c *container) addFrame(f *animationFrame) {
	start := c.size
	var h [16]byte
	putUint24(h[0:], f.rect.Min.X/2)
	putUint24(h[3:], f.rect.Min.Y/2)
	putUint24(h[6:], f.rect.Dx()-1)
	putUint24(h[9:], f.rect.Dy()-1)
	putUint24(h[12:], f.delay)
	if f.dispose {
		h[15] |= frameDispose
	}
	if f.overwrite {
		h[15] |= frameOverwrite
	}
	idx := c.add("ANMF", h[:])
	f.image.addTo(c)
	c.setChunkSize(idx, uint32(c.size-start-8))
}

// A planner decides which part of each image to store.
type planner struct {
	shown    canvas          // the colors stored last for each pixel
	current  canvas          // the next image
	previous image.Rectangle // what was drawn last

	// Lossy compression changes colors anyway, so it can ignore differences up
	// to the tolerance. They do not add up, as shown keeps what was stored. It
	// also works better if whole blocks change or do not.
	tolerance, block int
}

func newPlanner(size image.Point, s settings) *planner {
	p := &planner{shown: newCanvas(size.X, size.Y), current: newCanvas(size.X, size.Y), block: 1}
	if !s.Lossless {
		p.tolerance = int(31 - 30*math.Sqrt(float64(s.Quality)/100))
		p.block = 8
	}
	return p
}

// changes tells how to get from one image to the next.
type changes struct {
	disposePrevious bool
	rect            image.Rectangle // empty if nothing changes
	// Two ways to fill the rectangle: overwrite it, or draw over it with
	// transparent pixels where nothing changes. Either may be nil.
	full, over *image.NRGBA
}

// next finds what changes with the image m.
func (p *planner) next(m image.Image) changes {
	read := rowReader(m)
	r := p.current.m.Rect
	for y := range r.Dy() {
		row := p.current.m.Pix[y*p.current.m.Stride:][:4*r.Dx()]
		read(y, row)
		for i := 0; i+4 <= len(row); i += 4 {
			if row[i+3] == 0 {
				binary.LittleEndian.PutUint32(row[i:], 0)
			}
		}
	}

	c := changes{rect: p.changed()}
	// If something transparent moves, it can help to clear what was drawn last.
	if !c.rect.Empty() && !p.previous.Empty() && !p.current.m.SubImage(p.previous).(*image.NRGBA).Opaque() {
		kept := image.NewNRGBA(p.previous)
		copyPixels(kept, p.shown.m, p.previous)
		p.shown.clear(p.previous)
		if alt := p.changed(); area(alt) < area(c.rect) {
			c.rect, c.disposePrevious = alt, true
			if alt.Empty() {
				c.rect = image.Rect(0, 0, 1, 1)
			}
		} else {
			copyPixels(p.shown.m, kept, p.previous)
		}
	}
	return c
}

func copyPixels(dst, src *image.NRGBA, r image.Rectangle) {
	for y := r.Min.Y; y < r.Max.Y; y++ {
		copy(dst.Pix[dst.PixOffset(r.Min.X, y):][:4*r.Dx()], src.Pix[src.PixOffset(r.Min.X, y):])
	}
}

func area(r image.Rectangle) int { return r.Dx() * r.Dy() }

func pixel(row []byte, x int) uint32 { return binary.LittleEndian.Uint32(row[4*x:]) }

// same reports whether two pixels need no update.
func (p *planner) same(a, b uint32) bool {
	if a == b || p.tolerance == 0 {
		return a == b
	}
	if a>>24 != b>>24 {
		return false
	}
	for s := 0; s < 24; s += 8 {
		if absInt(int(a>>s&255)-int(b>>s&255)) > p.tolerance {
			return false
		}
	}
	return true
}

// changed returns the smallest rectangle around the changed pixels.
func (p *planner) changed() image.Rectangle {
	var r image.Rectangle
	width := p.shown.m.Rect.Dx()
	for y := range p.shown.m.Rect.Dy() {
		a := p.shown.m.Pix[y*p.shown.m.Stride:][:4*width]
		b := p.current.m.Pix[y*p.current.m.Stride:][:4*width]
		if string(a) == string(b) {
			continue
		}
		x0, x1 := 0, width
		for x0 < x1 && p.same(pixel(a, x0), pixel(b, x0)) {
			x0++
		}
		for x0 < x1 && p.same(pixel(a, x1-1), pixel(b, x1-1)) {
			x1--
		}
		r = r.Union(image.Rect(x0, y, x1, y+1))
	}
	return r
}

// fill cuts out the images to choose from and updates what is shown.
func (p *planner) fill(c *changes) {
	if c.rect.Empty() { // a frame cannot be
		c.rect = image.Rect(0, 0, 1, 1)
	}
	c.rect.Min.X &^= 1 // offsets are even
	c.rect.Min.Y &^= 1
	p.previous = c.rect
	size := image.Rect(0, 0, c.rect.Dx(), c.rect.Dy())
	c.full, c.over = image.NewNRGBA(size), image.NewNRGBA(size)
	for y := range size.Dy() {
		copy(c.full.Pix[y*c.full.Stride:], p.current.m.Pix[p.current.m.PixOffset(c.rect.Min.X, c.rect.Min.Y+y):][:4*size.Dx()])
	}
	differ, possible := false, true
	for y := 0; y < size.Max.Y; y += p.block {
		for x := 0; x < size.Max.X; x += p.block {
			b := image.Rect(x, y, x+p.block, y+p.block).Intersect(size)
			d, ok := p.fillBlock(c, b)
			differ, possible = differ || d, possible && ok
		}
	}
	if !differ || !possible {
		c.over = nil
		copyPixels(p.shown.m, p.current.m, c.rect)
		return
	}
	// Assume that c.over is used. The other choice is only closer.
	for y := range size.Dy() {
		over := c.over.Pix[y*c.over.Stride:][:4*size.Dx()]
		shown := p.shown.m.Pix[p.shown.m.PixOffset(c.rect.Min.X, c.rect.Min.Y+y):][:len(over)]
		for x := range size.Dx() {
			if v := pixel(over, x); v != 0 {
				binary.LittleEndian.PutUint32(shown[4*x:], v)
			}
		}
	}
}

// fillBlock sets a block of c.over unless nothing changes in it. It returns
// whether that differs from c.full, and whether it is possible.
func (p *planner) fillBlock(c *changes, b image.Rectangle) (differ, possible bool) {
	changed := false
	rows := func(y int) (before, now []byte) {
		o := p.shown.m.PixOffset(c.rect.Min.X+b.Min.X, c.rect.Min.Y+y)
		return p.shown.m.Pix[o:][:4*b.Dx()], c.full.Pix[c.full.PixOffset(b.Min.X, y):][:4*b.Dx()]
	}
	for y := b.Min.Y; y < b.Max.Y && !changed; y++ {
		before, now := rows(y)
		for x := range b.Dx() {
			changed = changed || !p.same(pixel(before, x), pixel(now, x))
		}
	}
	possible = true
	for y := b.Min.Y; y < b.Max.Y; y++ {
		before, now := rows(y)
		out := c.over.Pix[c.over.PixOffset(b.Min.X, y):]
		for x := range b.Dx() {
			v := pixel(now, x)
			switch {
			case changed && v>>24 == 255:
				binary.LittleEndian.PutUint32(out[4*x:], v)
			case changed && !p.same(pixel(before, x), v):
				possible = false // it would mix with what is there
			case v != 0:
				differ = true
			}
		}
	}
	return differ, possible
}

// encode encodes both images and keeps the smaller result.
func (f *animationFrame) encode(s settings) {
	full, over := f.full, f.over
	f.full, f.over = nil, nil
	if over != nil {
		switch n := transparent(over); {
		case n == area(f.rect): // nothing changes
			full = nil
			s.Lossless = true
		case s.Compression == BestSpeed && n > area(f.rect)/2:
			// Leaving out most of the pixels nearly always pays.
			full = nil
		case s.Compression == BestSpeed:
			over = nil
		}
	}
	if full != nil {
		f.overwrite = true
		if f.image, f.err = encodeImage(full, s); f.err != nil || over == nil {
			return
		}
	}
	e, err := encodeImage(over, s)
	if err != nil {
		f.err = err
	} else if full == nil || e.size() < f.image.size() {
		f.image, f.overwrite = e, false
	}
}

func (e *encoded) size() int { return len(e.data) + len(e.alpha) }

// transparent counts the transparent pixels.
func transparent(m *image.NRGBA) (n int) {
	for i := 3; i < len(m.Pix); i += 4 {
		if m.Pix[i] == 0 {
			n++
		}
	}
	return n
}
