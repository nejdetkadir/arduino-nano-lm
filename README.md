# arduino-nano-lm

[![CI](https://github.com/nejdetkadir/arduino-nano-lm/actions/workflows/ci.yml/badge.svg)](https://github.com/nejdetkadir/arduino-nano-lm/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

![Rendered Arduino Nano next to the names it generated, typed out at the board's measured speed](docs/demo.gif)

A 13,600-parameter transformer that runs on an Arduino Nano (ATmega328, 2 KB of RAM, 16 MHz) and makes up Turkish place names, one letter at a time.

The chip has no floating-point unit, and its 2 KB of RAM is less than the weights of one small matrix in float. So the whole forward pass runs in integers: int8 weights in flash, 16-bit fixed-point activations, and a lookup table instead of `exp`.

```
> g 5 80 7 kara
karayaldız	366
karayazı	261
karakisin	312
karan	103
karaçan	208
ok 1253
```

A Python implementation of the same integer arithmetic serves as a reference. On every check so far, the board's output matches it exactly, bit for bit: 400 held-out names letter by letter, 500 samples and 24 edge-case settings. The speed and memory figures were measured on the board, not estimated.

## Results

Measured on an ATmega328PB Nano clone at 16 MHz with `tools/bench.py`.

| Measure | Value |
|---|---|
| Model | 1 layer, d=32, 4 heads, MLP 128, context 8, 30-token vocabulary, tied embeddings |
| Weights | 13,600 parameters, int8 |
| Flash | about 20.7 KB of 30 KB (weights 13.6 KB) |
| RAM | 1,220 bytes static; at least 644 bytes still free during generation |
| Speed | 52 ms per letter, about 0.48 s per place name |
| Board vs. reference | 0 of 3,663 next-letter distributions differ on 400 held-out names |
| Loss on held-out names (nats/char, lower is better) | float 1.907, integer (board arithmetic) 1.914 |

For comparison, n-gram models on the same held-out set, with sizes at 3 bytes per stored n-gram:

| Model | Size | Loss (nats/char) |
|---|---|---|
| Transformer, integer (what the board computes) | 13.6 KB | 1.914 |
| Kneser-Ney 6-gram | about 540 KB | 1.821 |
| Kneser-Ney 5-gram | about 295 KB | 1.840 |
| Kneser-Ney, count-pruned to fit in 13.6 KB | 12.6 KB | 2.240 |

A full Kneser-Ney 5- or 6-gram predicts place names better than the transformer, but it is 20 to 40 times larger and does not fit in the Nano's 30 KB of flash. Cut down to the transformer's size, the best n-gram tried is 0.33 nats/char worse. So the transformer's advantage here is size, not quality. The pruning is simple count pruning; a smarter scheme would narrow the gap, so treat 2.240 as an upper bound for n-grams of that size.

How 500 generated names (temperature 1) compare with the real held-out names:

| | in training set | new | unique | mean length | vowel harmony | one letter from a training name |
|---|---|---|---|---|---|---|
| Real names | – | – | 100% | 8.10 | 61.6% | 39.5% |
| Transformer (on the board) | 8.4% | 91.2% | 99.4% | 8.17 | 61.6% | 27.7% |
| Kneser-Ney 6-gram | 32.2% | 66.8% | 98.8% | 8.34 | 62.0% | 35.7% |
| Kneser-Ney, pruned to 13.6 KB | 7.0% | 92.2% | 93.4% | 7.50 | 63.2% | 45.2% |
| Unigram | 0% | 100% | 82.0% | 7.12 | 55.8% | – |

The full 6-gram copies a third of its names straight from the training set; the transformer copies 8%. The last column counts names outside the training set that are one insertion, deletion or substitution away from a training name. Real place names are often that close to each other (*karaköy, karaköz*), so it is not a sign of copying on its own. Vowel harmony is the share of names whose vowels are all front or all back, a basic rule of Turkish words; on place names it does not separate the models (500 samples, about ±2 points). All 500 board samples are in `results/bench_places.json`. Some of the transformer's new names: *koyunıkaya, ağaçataş, küpkura, akacıoğlu, şehinli, selliköy*. Not all are this good: some are broken, such as *abdabirikk* or *avjaşi*.

[docs/results.md](docs/results.md) has the full numbers: a second model trained on first names, the robustness checks, and a size and quantization sweep.

## How it works

- **Training** (`tools/train.py`): PyTorch. Each window of 8 letters predicts the next letter. The model is pre-norm, with RMSNorm, ReLU in the MLP and learned position embeddings.
- **Export** (`tools/export.py`): weights become int8 with power-of-two scales, so every rescale on the board is a bit shift. The same file holds an integer implementation of the forward pass in Python. That is the reference the board must match.
- **Firmware** (`firmware/nano-lm`):
  - Weights live in flash, and activations are Q8.8 int16.
  - Keys and values for the 8-letter window are int8 (8 × 32 × 2 = 512 bytes). The window shifts and the position embeddings change, so they are recomputed for every letter. There is no incremental cache.
  - Softmax uses a 256-entry exp table, and sampling uses xorshift32.
  - The inner dot product is hand-written AVR assembly (`dot.S`).
  - Nothing is allocated at runtime.
- **Verification** (`tools/bench.py`, `tools/ui.py test`): the host sends commands over serial and compares every reply with the reference.

The board speaks a line protocol at 115200 baud:

| Command | Reply |
|---|---|
| `i` | `model <tag>` |
| `g <count> <temp×100> <seed> [prefix]` | one `<name>\t<ms>` per line, then `ok <total ms>` |
| `l <name>` | `<weight>/<sum>` for each letter and the end token: the board's probability of that letter |
| `m` | lowest free RAM since reset, in bytes |

## Quick start

You need an Arduino Nano or Uno (ATmega328P or 328PB), [arduino-cli](https://arduino.github.io/arduino-cli/) and Python 3.12.

```sh
arduino-cli core install arduino:avr
arduino-cli compile -b arduino:avr:nano:cpu=atmega328 -u -p <port> firmware/nano-lm
```

Then open a serial monitor at 115200 baud with the line ending set to Newline, and type `g 10 100 1`. For a browser UI and the bit-exactness checks:

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # on Linux add --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python tools/ui.py              # http://127.0.0.1:8765
.venv/bin/python tools/ui.py test         # board output == reference?
.venv/bin/python tools/bench.py places    # the full benchmark, about 6 minutes
```

The Python tools run on macOS and Linux. They pick the first `/dev/cu.usbserial*`, `/dev/cu.usbmodem*`, `/dev/ttyUSB*` or `/dev/ttyACM*` port.

On an Uno, use `-b arduino:avr:uno` (it builds, but it has not been tested on an Uno board). On a Nano with the old bootloader, use `cpu=atmega328old`. `ui.py` and `bench.py` flash the board themselves; set `FQBN=arduino:avr:uno` (or the old-bootloader FQBN) for them too.

## Reproducing the model

The trained checkpoint is in `runs/places_c8_a_tied.pt`, and the exact train and validation files are in `data/`. To rebuild everything:

```sh
mkdir -p data/raw && curl -o data/raw/TR.zip https://download.geonames.org/export/dump/TR.zip
.venv/bin/python tools/prepare_data.py                     # optional; overwrites data/places_{train,val}.txt
.venv/bin/python tools/train.py places 8 a tied 20000 4000   # about 3 minutes on a laptop CPU
.venv/bin/python tools/export.py places_c8_a_tied          # -> firmware/nano-lm/weights.h
```

GeoNames updates `TR.zip` daily, so `prepare_data.py` will give a slightly different dataset. Skip it to train on the committed data. `tools/ngram.py places` computes the n-gram baselines (about a minute), and `tools/report.py` prints every run in `results/` as a table.

### First names

The first-names model was trained on [TurkishNameBase](https://github.com/cemal-nadir/TurkishNameBase), which is GPL-3.0, so that data is not included here. To use it, put `TR_Man_Name.csv` and `TR_Woman_Name.csv` in `data/raw/` and run `prepare_data.py` again. It then also writes `data/names_{train,val}.txt`, and every tool accepts `names` in place of `places`.

## Limitations

- Generation is unconditional: the model makes names that sound Turkish and does nothing else. It cannot follow instructions or chat.
- With one layer and an 8-letter window, the model cannot track structure longer than 8 letters.
- There is no separate test split. The validation set also picks the best training step, the n-gram smoothing and the export's K/V shifts, so the reported losses are slightly optimistic for every model alike.
- "New" means not an exact string match. GeoNames has many near-duplicate names, so a new name can still be one letter away from a real one.
- The figures above come from a single board, a 328PB clone. Other boards should give the same outputs, since the integer math does not depend on the chip, but their timings have not been measured.

## Data

Place names are from [GeoNames](https://www.geonames.org/) (populated places in Turkey, `TR.zip`), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). `data/places_*.txt` are lowercased and filtered to the 29 letters of the Turkish alphabet.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Measurements from other boards are especially welcome.

## License

The code is under the [MIT](LICENSE) license. The place-name data is under CC BY 4.0 (see [Data](#data)).
