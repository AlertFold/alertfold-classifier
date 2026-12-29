# AlertFold classifier

A small service that finds the nature of an alert when its source doesn't say it: `outage`,
`degradation`, `security`, `vulnerability`, `update` or `task`. It runs next to
[AlertFold](https://github.com/AlertFold/alertfold), on the CPU, and sends nothing anywhere.

AlertFold can't ask it yet: that part is still to come.

## Next to AlertFold

The image has the model in it, for `amd64` and `arm64`. It needs no volume and no internet:

```yaml
services:
  classifier:
    image: ghcr.io/alertfold/alertfold-classifier:0.0.1
    restart: unless-stopped
    networks: [classifier]    # only shared with AlertFold, and `internal: true`
    read_only: true
    cap_drop: [ALL]
    security_opt: ["no-new-privileges:true"]
    cpus: 1
    mem_limit: 512m
```

[compose.example.yaml](compose.example.yaml) has both services. AlertFold will find it at
`http://classifier:8090`. Docker shows it as `healthy` when the model is ready.

## The service

```sh
curl localhost:8090/v1/classify -H 'content-type: application/json' \
  -d '{"title": "Nightly backup failed on db-1", "summary": "exit code 1"}'
```

```json
{"nature":"task","probability":0.979,"model":"small"}
```

Use the answer when `probability` is at least 0.8, and your own default otherwise.

| Variable | Default | |
|---|---|---|
| `CLASSIFIER_LISTEN` | `127.0.0.1:8090` | There is no password: keep it on this machine or a private network |
| `CLASSIFIER_MODEL` | `models/small` | The folder of the model |

`GET /healthz` answers when the model is ready. With too much to do the service answers 503
within a moment, so that nobody waits for it.

Tied to one core and 512 MB:

| | One alert | 99% under | Memory |
|---|---|---|---|
| Intel Core i7-8700 | 12 ms | 29 ms | 135 MB |
| Small VPS (AMD EPYC Rome) | 16 ms | 42 ms | 126 MB |
| Raspberry Pi 5 (Cortex-A76) | 35 ms | 104 ms | 104 MB |

More cores don't make it faster. [bench/](bench/README.md) has every result, how we measured, and
how to do it on your machine.

## The model

[LEAF-MT](https://huggingface.co/MongoDB/mdbr-leaf-mt), trained with 2,887 alerts. It reads
English, and the first 128 tokens of an alert.

| 292 alerts that it didn't learn from | Right |
|---|---|
| Rules with keywords | 57% |
| The model | 89% |
| The model when at least 80% sure, which is 83% of them | 98% |

The last row also accepts a second nature where two fit. Two models labeled the training alerts, and
only those where they agree are used. The alerts of the test were labeled by several models, and
a person decided 8 that they didn't agree on. They also guided our decisions, so expect a bit less
from your own alerts.

## Build it

The model isn't in the repository yet: train it first, which takes a few minutes.

```sh
uv run --group train python training/train.py small --final   # models/small
cargo test
cargo run --release
scripts/image.sh        # the image, tested; `publish` pushes it to ghcr.io
```

## Train it again

You need [uv](https://docs.astral.sh/uv/). `pipeline.toml` has the models and settings.

```sh
uv run python training/fetch.py                         # public rules, from fixed commits
uv run python training/extract.py                       # rules -> data/pool.jsonl
uv run python training/pool.py                          # everything without a label
uv run --group train python training/train.py small     # without --final, to measure it
uv run python training/evaluate.py small-check
```

To label too, copy `local.example.toml` to `local.toml` and say where your labelers and
machines are:

```sh
uv run python training/judge.py                         # is a labeler good enough?
uv run python training/label.py nemotron-decision data/pool-all.jsonl
uv run python training/label.py qwen4-35b data/pool-all.jsonl
uv run python training/combine.py                       # data/train.jsonl and data/review.csv
uv run python training/second_opinion.py qwen4-35b      # what is still open in data/review.csv
uv run python training/publish.py                       # dist/dataset, nothing is uploaded
python3 training/remote.py spark training/train.py small   # train on another machine
```

- **Another labeler:** add it to `[labelers]` and its address to `local.toml`, run `judge.py`,
  and list it in `[data]`.
- **Another model:** add it to `[models]` with its revision.
- **Another definition of a nature:** change `data/LABELING.md`. The labelers read it, and ask again.

`collect.py` and `generate.py` get newer texts and more messages of scripts. `sample.py` and
`dataset.py` make `data/alerts.jsonl`. `zero_shot.py`, `trained.py`, `frozen.py`, `finetune.py`,
`juri_zero_shot.py` and `report.py` are the comparison that chose the model.

### More data

The next model will learn from more sources. [data/RAW.md](data/RAW.md) lists them, and
[data/KINDS.md](data/KINDS.md) has the finer kinds. Nothing of this has a label yet:

```sh
uv run python training/raw.py all           # downloads the sources, always the same version
uv run python training/heldout.py           # data/heldout.jsonl, only to test a model
uv run python training/gather.py            # sources -> data/texts.jsonl
uv run python training/rough.py             # about how many texts each kind has
uv run python training/raw.py all --page    # writes data/RAW.md again
```

## License

[AGPL-3.0](LICENSE). The texts in `data/` keep the licenses of their sources, which
[data/SOURCES.md](data/SOURCES.md) lists. Those of the libraries are in the image, in
`/usr/share/licenses/alertfold-classifier`.
