# Astracode

A Eurocoded solution for all your sub-kb scanning needs.

Astra means stars but also [Astra Europa](https://astraeuropa.eu)

## The code

- Looks like a turbocharged EU flag.
- 1-24 layers, 12-1944 stars, up to 1kb of data.
- Blazingly fast scanner written in Rust.
- Scans in any orientation, even flipped.
- All colors supported.
- No false positives.
- Optional custom logo in the center.

## Aesthetic

One of the key features of Astracode is its aesthetic. It doesn't look like an ugly QR code.
It can be used as a decorative element in its own right, and only those who know will know
to scan it. You can adjust the contrast of the data bits to make it either more subtle or
easier to scan in worse conditions.

## Examples

| 1 layer · `Star` | 1 layer · `star` | 1 layer · `Astra` | 1 layer · `astra` |
|:-:|:-:|:-:|:-:|
| <img src="examples/star.svg" width="200"> | <img src="examples/star-dark.svg" width="200"> | <img src="examples/astra.svg" width="200"> | <img src="examples/astra-dark.svg" width="200"> |

| 2 layers · a link | 3 layers · the EU motto |
|:-:|:-:|
| <img src="examples/link.svg" width="400"> | <img src="examples/motto.svg" width="400"> |

| 17 layers · Schiller's Ode to Joy, 717 characters in 2,920 bits |
|:-:|
| <img src="examples/ode.svg" width="820"> |

## Try it

[Generate](https://gorilskij.com/astracode/generate) and
[scan](https://gorilskij.com/astracode/scan) Astracodes at
[gorilskij.com/astracode](https://gorilskij.com/astracode)

### Put text in it

A code holds bits and doesn't care what they mean. Text goes in with
[astracode-text](https://github.com/gorilskij/astracode-text): about 3.3 bits a character,
in any of 39 European languages.

```sh
cargo run --release -- make "https://astraeuropa.eu/" code.png    # in astracode-text
cargo run --release -- read photo.jpg
```

### Bits in, bits out

```sh
cd rust && cargo build --release
target/release/astracode encode c0ffee -o code.png
target/release/astracode scan photo.jpg
```

### Scan with your phone

The Android app is [astracode-android](https://github.com/gorilskij/astracode-android).
