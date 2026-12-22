package webp

import (
	"io"
)

// Metadata is what a file holds besides images. Fields without data are nil.
type Metadata struct {
	// ICCProfile is the color profile that tells what the colors of the image
	// mean. Without one, they are sRGB. Neither Encode nor Decode converts
	// colors.
	ICCProfile []byte

	// EXIF starts with a TIFF header. The "Exif\0\0" that precedes it in JPEG
	// files does not belong here.
	EXIF []byte

	XMP []byte
}

// DecodeMetadata reads the metadata of a WebP image or animation. It does not
// decode the images or check them.
func DecodeMetadata(r io.Reader) (*Metadata, error) {
	chunks, err := newChunkReader(r)
	if err != nil {
		return nil, err
	}
	m := new(Metadata)
	extended := false
	for first := true; first || chunks.remaining > 0; first = false {
		id, size, err := chunks.next()
		if err != nil {
			return nil, err
		}
		if first {
			if extended = id == "VP8X"; !extended && id != "VP8 " && id != "VP8L" {
				return nil, errKind
			}
		}
		var field *[]byte
		switch id {
		case "ICCP":
			field = &m.ICCProfile
		case "EXIF":
			field = &m.EXIF
		case "XMP ":
			field = &m.XMP
		}
		if !extended || field == nil || *field != nil {
			err = chunks.skip(size)
		} else {
			*field, err = chunks.read(size)
		}
		if err != nil {
			return nil, err
		}
	}
	return m, nil
}

// flags returns the bits for the VP8X chunk.
func (m *Metadata) flags() (f byte) {
	if m == nil {
		return 0
	}
	if len(m.ICCProfile) > 0 {
		f |= flagICC
	}
	if len(m.EXIF) > 0 {
		f |= flagEXIF
	}
	if len(m.XMP) > 0 {
		f |= flagXMP
	}
	return f
}

// size returns an upper bound for the size of the chunks.
func (m *Metadata) size() int64 {
	if m == nil {
		return 0
	}
	return int64(len(m.ICCProfile)) + int64(len(m.EXIF)) + int64(len(m.XMP)) + 3*(8+1)
}

// addProfile adds the chunk that has to precede the image.
func (c *container) addProfile(m *Metadata) {
	if m.flags()&flagICC != 0 {
		c.add("ICCP", m.ICCProfile)
	}
}

// addMetadata adds the chunks that follow the image.
func (c *container) addMetadata(m *Metadata) {
	f := m.flags()
	if f&flagEXIF != 0 {
		c.add("EXIF", m.EXIF)
	}
	if f&flagXMP != 0 {
		c.add("XMP ", m.XMP)
	}
}
