# AlertFold classifier

A small service that finds the nature (`outage`, `degradation`, `security`, `vulnerability`,
`update`, `task`, or `none`) and specific kind ([22 kinds](data/KINDS.md)) of an alert when its
source doesn't say it. In the Rust library (`Classifier::infer_full`), the same forward pass also
emits L2-normalized `dedup` and `issue` embeddings for grouping related alerts. It runs next to
[AlertFold](https://github.com/AlertFold/alertfold), on the CPU, and sends nothing anywhere.

## Which version

Use `0.0.1`, which is also `latest`: it [finds the right nature more often](#the-model). `0.0.2` is a
preview. Only it has the kinds, the nature `none` and the embeddings. Both run with the same
settings, so to try it only change the number.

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

[compose.example.yaml](compose.example.yaml) has both services. AlertFold finds it at
`http://classifier:8090`. Docker shows it as `healthy` when the model is ready.

## The service

```sh
curl localhost:8090/v1/classify -H 'content-type: application/json' \
  -d '{"title": "Nightly backup failed on db-1", "summary": "exit code 1"}'
```

`0.0.1` answers:

```json
{"nature":"task","probability":0.979,"model":"small"}
```

And `0.0.2`:

```json
{
  "nature": "task",
  "probability": 0.953,
  "model": "ettin17m_v2",
  "kind": "job-failed",
  "kind_probability": 0.779,
  "temperature": 0.9334
}
```

`kind`, `kind_probability`, and `temperature` are additive (omitted for legacy `card.json`
models). Two more differences in `0.0.2`:
- `nature` can return `"none"` (the rollup of `success` and `other`), in addition to the 6
  original natures.
- The 128-dim `dedup_emb` / `issue_emb` vectors are exposed via the Rust library API
  (`Classifier::infer_full` + `CorrelatorConfig::from_manifest`), not in `/v1/classify`.

Use the answer when `probability` is at least `0.8`, and your own default otherwise.

| Variable | Default | |
|---|---|---|
| `CLASSIFIER_LISTEN` | `127.0.0.1:8090` | There is no password: keep it on this machine or a private network |
| `CLASSIFIER_MODEL` | `models/small` | Model bundle folder (`manifest.json` or legacy `card.json`) |
| `CLASSIFIER_MODEL_FILE` | *(auto)* | Optional ONNX filename override (defaults to `model-gather-i8.onnx` → `model-fp32.onnx` → `model.onnx`) |

`GET /healthz` answers when the model is ready. With too much to do the service answers `503`
within a moment, so that nobody waits for it.

Tied to one core (`intra_op_num_threads=1`) and 512 MB (`0.0.1` figures shown for reference):

| | One alert (p50) | 99% under (p99) | Peak RSS |
|---|---|---|---|
| Intel Core i7-8700 | `[TBD] ms` *(0.0.1: 12 ms)* | `[TBD] ms` *(0.0.1: 29 ms)* | `[TBD] MB` *(0.0.1: 135 MB)* |
| Small VPS (AMD EPYC Rome) | `[TBD] ms` *(0.0.1: 16 ms)* | `[TBD] ms` *(0.0.1: 42 ms)* | `[TBD] MB` *(0.0.1: 126 MB)* |
| Raspberry Pi 5 (Cortex-A76) | `[TBD] ms` *(0.0.1: 35 ms)* | `[TBD] ms` *(0.0.1: 104 ms)* | `[TBD] MB` *(0.0.1: 104 MB)* |

More cores don't make it faster. In batched single-thread ORT evaluation (`batch=64`, 5,104 rows),
the INT8 `ettin17m` bundle (`29.05 MB` / `27.70 MiB`) is ~47% smaller than `0.0.1` (`LEAF-MT`,
`52.15 MB`) and ~1.66× faster (`13.78s` vs `22.93s`) while doubling context length to 256 tokens.
[bench/](bench/README.md) covers the HTTP benchmark methodology and how to run it on your machine.

## The model

[ettin-encoder-17m](https://huggingface.co/jhu-clsp/ettin-encoder-17m) (17M parameters,
INT8 ONNX), reading up to 256 tokens (with secret/PII masking and head-tail truncation for long
messages).

In a single forward pass, it outputs:
- **22 kinds** ([`data/KINDS.md`](data/KINDS.md)), temperature-calibrated via `manifest.json`
  (`kind_temperature`), rolled up into **7 natures** (`outage`, `degradation`, `security`,
  `vulnerability`, `update`, `task`, `none`).
- **`dedup` and `issue` embeddings** with calibrated cosine thresholds (`dedup_threshold`,
  `issue_threshold`) loaded directly from `manifest.json` via `CorrelatorConfig::from_manifest`.

### Alerts labeled by other people (`data/heldout.jsonl`, n = 1,292 without `none`)

This is the fairest comparison. None of these alerts is in the training data of either model, and
their labels come from the authors of each source, not from us.

| Model | Nature Acc (6 natures) |
|---|---|
| `0.0.1` (`LEAF-MT`) | 70.0% |
| `ettin17m_v2` (6-nat renorm) | 62.7% |
| `LEAF-MT`, trained like `ettin17m_v2` (not released) | 76.9% |

So `0.0.2` is smaller, faster and has finer kinds, but finds the right nature less often than
`0.0.1`. `ettin17m_v2` and the last model learned from 1,261 other incidents of
`cloud-incident-reports`, the source of 342 of these alerts. `training/split_dataset.py` now leaves
such sources out.

### Our own test templates (`test_templates.jsonl`, n = 5,104)

79% of these labels come from the keyword rules (`training/rough.py`) that also labeled most of the
training data, so they flatter `ettin17m_v2`. On the 1,067 others its Nature Macro F1 is `0.713` and
its Kind Macro F1 `0.536`. The evaluation now applies its limits to those only, and
`ettin17m_v2` passes none of them.

| Model | Nature Acc (6-nat non-`none`, n = 4,810) | Macro F1 | `acc@0.80` (cov) | ECE |
|---|---|---|---|---|
| `0.0.1` (`LEAF-MT`) | 65.9% | 0.627 | 83.6% (50.5%) | 0.080 |
| `ettin17m_v2` (6-nat renorm) | 88.7% | 0.849 | 95.8% (81.2%) | 0.009 |
| `ettin17m_v2` (full 7-nat, n = 5,104) | 86.9% | 0.823 | 95.4% (78.0%) | 0.016 |

`ettin17m_v2` full-head metrics on `test_templates.jsonl`: Kind Macro F1 `0.688`, Dedup AUC
`0.713` (F1 `0.904`), Issue AUC `0.732`, `kind_temperature = 0.9334`.

### Original 292-alert test set (`dist/dataset/test.jsonl`)

| Model | Strict / Lenient Acc | Macro F1 | `acc@0.80` (cov) |
|---|---|---|---|
| Rules with keywords | 57% | — | — |
| `0.0.1` (`LEAF-MT`) | 88.7% / 90.8% | 0.880 | 96.3% / 97.5% (82.9%) |
| `ettin17m_v2` (6-nat renorm) | 81.8% / 84.6% | 0.804 | 92.7% / 94.2% (70.5%) |
| `ettin17m_v2` (clean slice: 292 − 25 overlap = 267) | 81.6% / 84.6% | 0.802 | 94.0% / 95.7% (68.9%) |

Of the 43,619 training templates, keyword rules (`training/rough.py`) gave 70% their kind of the
22 in `data/KINDS.md`, and nobody checked those. A jury of models (8 annotator families + 3-way
frontier arbitration on splits) labeled 2,500 difficult ones. No template is both in training and in
`val` or `test`.

## Build it

The model bundle, `onnx_artifacts/ettin17m_v2`, is not in the repository. [Train it](#train-it-again)
first: Steps 5–8 train, export (`model-gather-i8.onnx`, `tokenizer.json`, `manifest.json` and
`expected.json`, the outputs that the tests compare with), evaluate and download it. Then check it
and build:

```sh
OMP_NUM_THREADS=1 cargo run --release --bin verify_onnx -- --bundle onnx_artifacts/ettin17m_v2 \
    --out-json onnx_artifacts/ettin17m_v2/rust_verify_report.json
cargo test --lib
cargo test --test manifest_service
CLASSIFIER_MODEL=onnx_artifacts/ettin17m_v2 cargo run --release --bin alertfold-classifier
scripts/image.sh        # checks the bundle, builds and tests the container image; `publish` pushes to ghcr.io, only if the model passed its evaluation
```

*(Note: `tests/service.rs` tests the legacy `0.0.1` `card.json` bundle in `models/small`, which is
not committed. `Dockerfile` and `scripts/image.sh` bundle `onnx_artifacts/ettin17m_v2`; for another
bundle, set `CLASSIFIER_MODEL_DIR` for `scripts/image.sh`.)*

## Train it again

You need [uv](https://docs.astral.sh/uv/). Stage 2 builds on Stage 1 artifacts and runs Steps 5–7
(training, ONNX export, and eval) on a Spark GPU host via `scripts/run_stage2.sh`:

```sh
./scripts/run_stage2.sh --from-step 1 --to-step 8
```

- **Panel configuration:** `configs/panel_alertfold_v3.toml` (all per-annotator proposals and
  arbiter decisions are cached in `data/labels/v2_panel_cache.jsonl` for `$0` re-weighting).
- **Offline CLI arbitration:** `training/arb_packets.py` exports compact split packets for
  `claude -p` / `codex exec` / `agy` and validates responses back into `panel_labeler` cache
  format.
- **Taxonomy definitions:** `data/KINDS.md`.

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
