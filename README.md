# webp

A WebP encoder and decoder in pure Go: no cgo, no assembly, no dependencies.

- Lossy and lossless encoding, with or without transparency
- Animations: `EncodeAll` stores only what changes between images
- ICC profiles, EXIF and XMP metadata
- Decoding of all images; importing the package registers it with `image.Decode`
- SIMD on arm64 and amd64 (AVX2) when built with Go 1.28 or later. Go 1.27 and other architectures run scalar code with the same results.

## Usage

```sh
go get github.com/akazwz/webp
```

```go
err := webp.Encode(w, img, nil)                           // lossy, quality 75
err = webp.Encode(w, img, &webp.Options{Quality: 90})
err = webp.Encode(w, img, &webp.Options{Lossless: true})

img, err := webp.Decode(r)

meta, err := webp.DecodeMetadata(r)                       // ICC profile, EXIF, XMP
err = webp.Encode(w, img, &webp.Options{Metadata: meta})

anim, err := webp.DecodeAll(r)
err = webp.EncodeAll(w, &webp.Animation{Images: images, Delay: delays}, nil)
```

`Options.Compression` trades speed for size: `BestSpeed`, `DefaultCompression` or `BestCompression`.

`Decode` returns `*image.YCbCr` for lossy images, `*image.NYCbCrA` if they have transparency, and `*image.NRGBA` for lossless ones. For animations it returns the first image. The example of `EncodeAll` shows how to convert a GIF.

## Performance

Time and size relative to libwebp (commit 37320dd, with SIMD), in total for 23 photos, screenshots and icons, on one core of a Xeon Platinum 8259CL:

| | Encoding time | Size | Decoding time |
|---|---|---|---|
| Lossy | 1.08 | +0.5% | 1.39 |
| Lossy, `BestSpeed` | 0.99 | −0.5% | |
| Lossless | 0.67 | −1.7% | 1.22 |
| Lossless, `BestSpeed` | 0.66 | +1.9% | |

Single images differ: small icons and screenshots with few colors take up to four times as long to encode as with libwebp. With Go 1.27, and thus without SIMD, lossy images take 2.7 times as long to encode and twice as long to decode as with Go 1.28. `mise run compare` measures your own images.

## Limitations

- `DecodeAll` returns complete images, which takes four bytes per pixel and image.
- Animations have no key frames, so players have to decode from the start to jump to an image.
- Colors are not converted. If an image is not in sRGB, pass its ICC profile on in `Options.Metadata`.
- Images can be up to 16383 pixels wide and high.

## Development

[mise](https://mise.jdx.dev) installs Go and the libwebp tools, and runs the tasks in `mise.toml`:

```sh
mise install
mise run reference             # build libwebp's decoders and fetch its test files (needs a C compiler)
mise run check                 # lint and test on all targets
mise run stress                # compare many more random and damaged images with libwebp
mise run bench                 # speed of this library
mise run compare [images...]   # size, quality and speed next to libwebp; also takes GIF animations
mise run fuzz
```

Plain `go test ./...` works too. It skips the tests that need libwebp.

The decoder gives the same results as libwebp, sample by sample. The tests check this for the files libwebp is tested with, for random images and animations, and for damaged files, which both also have to reject alike.

## Acknowledgements

Parts of the encoder's algorithms and its cost tables are based on [libwebp](https://chromium.googlesource.com/webm/libwebp), Google's WebP library.

## License

BSD 3-Clause, see [LICENSE](LICENSE). The license of libwebp is in [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES).
