# Contributing

Thanks for your interest. Bug reports, measurements on other boards and focused pull requests are all welcome.

## Before you start

- For anything larger than a small fix, open an issue first so we can agree on the approach.
- Keep changes small and focused. One pull request should do one thing.

## Development setup

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
arduino-cli core install arduino:avr
```

## The one rule: the board must match the reference

`firmware/nano-lm/model.h` and the integer reference in `tools/export.py` must stay bit-exact. If you change the arithmetic in one, change the other the same way, then check on a real board:

```sh
.venv/bin/python tools/ui.py test           # quick: 3 generate commands
.venv/bin/python tools/bench.py places      # full: ~6 minutes, writes results/bench_places.json
```

The firmware's dimensions are fixed in `model.h` and `export.py` accepts only config a, so other model sizes need changes in both.

Both scripts fail with an assertion if a single name or probability differs. Please include their output in the pull request. If you do not have a board, say so in the pull request and someone else can run it.

## Style

- Python: follow the style of the file you are editing. No new dependencies without discussing it first.
- C/C++: keep it allocation-free. Every byte of SRAM matters; report the compiler's flash and RAM numbers when they change.
- Comments explain why, not what.

## Reporting measurements

When you report speed or memory numbers, include the board, the chip marking or signature (`avrdude -v` prints it), the clock, the core version (`arduino-cli core list`) and the exact command.

By contributing, you agree that your contributions are licensed under the MIT License.
