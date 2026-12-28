# Benchmarks

## Speed

| Machine | CPU | Cores used | One alert | 95% under | 99% under | CPU time | 4 clients | Memory |
|---|---|---|---|---|---|---|---|---|
| MacBook Pro | Apple M4 Max | any of 16 | **6.8 ms** (6.6 to 6.8) | 11 ms | 14 ms | 7.1 ms | 175/s | 279 MB |
| Intel desktop | Intel Core i7-8700 CPU @ 3.20GHz, family 6, model 158, stepping 10 | any of 12 | **11.8 ms** (11.6 to 12.2) | 22 ms | 30 ms | 12.3 ms | 79/s | 124 MB |
| Intel desktop | Intel Core i7-8700 CPU @ 3.20GHz, family 6, model 158, stepping 10 | 1, with 512 MB | **11.6 ms** (11.2 to 12.2) | 22 ms | 29 ms | 12.0 ms | 82/s | 135 MB |
| Small VPS | AMD EPYC-Rome Processor, family 23, model 49, stepping 0 | any of 4 | **16.2 ms** (15.7 to 16.9) | 33 ms | 45 ms | 17.1 ms | 57/s | 124 MB |
| Small VPS | AMD EPYC-Rome Processor, family 23, model 49, stepping 0 | 1, with 512 MB | **15.9 ms** (15.8 to 16.1) | 31 ms | 42 ms | 16.2 ms | 60/s | 126 MB |
| Raspberry Pi 5 | Cortex-A76, r4p1, 2.4 GHz | any of 4 | **36.0 ms** (34.7 to 39.0) | 74 ms | 107 ms | 37.9 ms | 25/s | 100 MB |
| Raspberry Pi 5 | Cortex-A76, r4p1, 2.4 GHz | 1, with 512 MB | **35.2 ms** (34.6 to 37.2) | 74 ms | 104 ms | 37.1 ms | 25/s | 104 MB |

"One alert" is the median, and in brackets the lowest and highest median of the runs. The model
uses one thread, so more cores only help with the rest. The VPS only says the family of its CPU,
EPYC Rome, and the Intel desktop ran it in WSL 2.

### How it is measured

- `speed.py` starts the service, warms it up with 50 alerts, and asks the 298 alerts of
  `data/review.csv` twice, one after the other, over HTTP on the same machine.
- Then four clients ask at once, to see how many alerts it answers in a second.
- That is one run. There are five of each kind, each with a newly started service. They take
  turns, so that a slow moment doesn't fall on only one kind.
- **Quiet machines only.** Before each run at least 90% of the CPU has to be idle. During it, what
  others use is measured too: over 10% the run doesn't count, and is done again.
- "1, with 512 MB" ties the service to the last core with `taskset`, and limits its memory with
  `systemd-run`. macOS has neither, so there is no such row for it.
- The files in `results/speed` have every run, the CPU, the system and the checksum of the model.

### Do it yourself

You need Python 3.11 or newer, Rust, and the model in `models/small` (the README of the
repository says how to get it).

```sh
cargo build --release
python3 bench/speed.py --out results/speed/my-machine.json
python3 bench/table.py
```

If it says that the machine isn't quiet, close what is running. `--wait 3600` waits up to an hour
for it. `--quiet 0` measures anyway, but don't compare those numbers.

For a small machine that shouldn't compile, build there where you can and copy these to one
folder: the program, `models/small`, `bench/speed.py` and `data/review.csv`. Then:

```sh
python3 speed.py --binary ./alertfold-classifier --model small --alerts review.csv --out my-machine.json
```

The program has to be built for the same system: `docker build --platform linux/arm64` (or
`linux/amd64`) makes one, and `docker cp` takes it out of the image. It needs glibc 2.38 or
newer, as in Debian 13 and Ubuntu 24.04.

## Accuracy

```sh
uv run python training/evaluate.py small
```

It compares the model with rules of keywords on the alerts of `data/review.csv`, by source and by
how sure the model is. The result doesn't depend on the machine: `cargo test` checks that the
service gives the same probabilities as Python.
