package webp_test

import (
	"image"
	_ "image/png"
	"log"
	"os"

	"webp"
)

func ExampleEncode() {
	in, err := os.Open("in.png")
	if err != nil {
		log.Fatal(err)
	}
	defer in.Close()
	m, _, err := image.Decode(in)
	if err != nil {
		log.Fatal(err)
	}
	out, err := os.Create("out.webp")
	if err != nil {
		log.Fatal(err)
	}
	if err := webp.Encode(out, m, &webp.Options{Quality: 80}); err != nil {
		log.Fatal(err)
	}
	if err := out.Close(); err != nil {
		log.Fatal(err)
	}
}
