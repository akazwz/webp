# Changelog

What changes for users of this library. Add a line under "Unreleased" with each such change.

## Unreleased

## v0.3.0 (2027-01-01)

### Added

- `DecodeNRGBA` always returns RGB colors. For lossy images it interpolates the chroma samples, with the same result as libwebp.

### Changed

- Decoding takes 13 to 20% less time, and encoding 5 to 7% less, on one core of a Xeon with Go 1.28. With Go 1.27, which builds without SIMD, decoding takes about 15% less, lossy encoding 20% less and lossless encoding 33% less.
- Files in which the image of a frame is followed by chunks other than unknown ones are now rejected, as libwebp does.
- Encoded files can differ from those of v0.2.0. Their total size is within 0.1%, at the same quality.

## v0.2.0 (2026-12-23)

### Changed

- Encoding is about twice as fast on one core, and decoding is faster too.
- Lossless files of icons and small textures with a palette are smaller by default.
- Lossy files at `BestSpeed` are about 5 to 7% larger at equal quality.
- Files with a VP8X chunk whose RIFF size leaves out the padding of the image are now rejected, as libwebp does.
- Encoded files differ from those of v0.1.0.

## v0.1.0 (2026-12-22)

First version.
