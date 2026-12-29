# AlertFold classifier

A small service that finds the nature (`outage`, `degradation`, `security`, `vulnerability`,
`update`, `task`, or `none`) and specific kind (22 kinds) of an alert when its source doesn't say
it, and emits `dedup` and `issue` embeddings for grouping related alerts — all in one pass. It
runs next to [AlertFold](https://github.com/AlertFold/alertfold), on the CPU, and sends nothing
anywhere.

## Next to AlertFold

The image has the model in it, for `amd64` and `arm64`. It needs no volume and no internet:

```yaml
services:
  classifier:
    image: ghcr.io/alertfold/alertfold-classifier:0.1.0   # [TBD: final release tag]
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

```json
{
  "nature": "task",
  "probability": 0.979,
  "model": "ettin17m_v2",
  "kind": "job-failed",
  "kind_probability": 0.941,
  "temperature": 0.835
}
```

`kind`, `kind_probability`, and `temperature` are additive — existing clients that only read
`nature`, `probability`, and `model` continue to work unchanged. Use the answer when `probability`
is at least `0.8`, and your own default otherwise.

| Variable | Default | |
|---|---|---|
| `CLASSIFIER_LISTEN` | `127.0.0.1:8090` | There is no password: keep it on this machine or a private network |
| `CLASSIFIER_MODEL` | `models/small` | Model bundle folder (`manifest.json` or legacy `card.json`) |
| `CLASSIFIER_MODEL_FILE` | *(auto)* | Optional ONNX filename override (defaults to `model-gather-i8.onnx` → `model-fp32.onnx` → `model.onnx`) |

`GET /healthz` answers when the model is ready. With too much to do the service answers `503`
within a moment, so that nobody waits for it.

Tied to one core (`intra_op_num_threads=1`) and 512 MB:

| | One alert (p50) | 99% under (p99) | Peak RSS |
|---|---|---|---|
| Intel Core i7-8700 | `[TBD] ms` | `[TBD] ms` | `[TBD] MB` |
| Small VPS (AMD EPYC Rome) | `[TBD] ms` | `[TBD] ms` | `[TBD] MB` |
| Raspberry Pi 5 (Cortex-A76) | `[TBD] ms` | `[TBD] ms` | `[TBD] MB` |

More cores don't make it faster. Compared to `0.0.1` (`LEAF-MT`, 52.15 MB), the INT8 `ettin17m`
model is ~47% smaller (~28 MB) and ~1.66× faster on a single CPU thread while doubling the context
window to 256 tokens. [bench/](bench/README.md) has every result, how we measured, and how to run
it on your machine.

## The model

[ettin-encoder-17m](https://huggingface.co/jhu-clsp/ettin-encoder-17m) (17M parameters,
INT8 ONNX), reading up to 256 tokens (with secret/PII masking and head-tail truncation for long
messages).

In a single forward pass, it outputs:
- **22 kinds** (temperature-calibrated via `manifest.json`), rolled up into **7 natures**
  (`outage`, `degradation`, `security`, `vulnerability`, `update`, `task`, `none`).
- **`dedup` and `issue` embeddings** with calibrated cosine thresholds (`dedup_threshold`,
  `issue_threshold`) loaded directly from `manifest.json`.

### Held-out templates (`test_templates.jsonl`, n = 5,104)

| Model | Nature Acc (6-nat non-`none`, n = 4,810) | Macro F1 | `acc@0.80` (cov) | ECE |
|---|---|---|---|---|
| `0.0.1` (`LEAF-MT`) | 65.9% | 0.627 | 83.6% (50.5%) | 0.080 |
| `ettin17m_v2` (6-nat renorm) | `[TBD]%` | `[TBD]` | `[TBD]% ([TBD]%)` | `[TBD]` |
| `ettin17m_v2` (full 7-nat, n = 5,104) | `[TBD]%` | `[TBD]` | `[TBD]% ([TBD]%)` | `[TBD]` |

`ettin17m_v2` full-head metrics on `test_templates.jsonl`: Kind Macro F1 `[TBD]`, Dedup AUC
`[TBD]`, Issue AUC `[TBD]`, `kind_temperature = [TBD]`.

### Original 292-alert test set (`dist/dataset/test.jsonl`)

| Model | Strict / Lenient Acc | Macro F1 | `acc@0.80` (cov) |
|---|---|---|---|
| Rules with keywords | 57% | — | — |
| `0.0.1` (`LEAF-MT`) | 88.7% / 90.8% | 0.880 | 96.3% / 97.5% (82.9%) |
| `ettin17m_v2` (6-nat renorm) | `[TBD]% / [TBD]%` | `[TBD]` | `[TBD]% ([TBD]%)` |
| `ettin17m_v2` (clean 268 non-overlapping slice) | `[TBD]% / [TBD]%` | `[TBD]` | `[TBD]% ([TBD]%)` |

Training templates were labeled into the 22-kind taxonomy (`data/KINDS.md`) using a multi-family
jury (8 annotator families + 3-way frontier arbitration on splits) with strict template-hash
deduplication so held-out `val` and `test` sets have zero overlap with training data.

## Build it

```sh
cargo test --release
cargo run --release
scripts/image.sh        # builds and tests the container image; `publish` pushes to ghcr.io
```

## Train it again

You need [uv](https://docs.astral.sh/uv/). The full Stage 2 pipeline (mining, multi-family panel
labeling, frozen-split audit, Spark training, INT8 ONNX export, and Rust parity verification) is
resumable via `scripts/run_stage2.sh`:

```sh
./scripts/run_stage2.sh --from-step 1 --to-step 8
```

- **Panel configuration:** `configs/panel_alertfold_v3.toml` (all per-annotator proposals and
  arbiter decisions are cached in `data/labels/v2_panel_cache.jsonl` for `$0` re-weighting).
- **Taxonomy definitions:** `data/KINDS.md`.

## License

[AGPL-3.0](LICENSE). The texts in `data/` keep the licenses of their sources, which
[data/SOURCES.md](data/SOURCES.md) lists. Those of the libraries are in the image, in
`/usr/share/licenses/alertfold-classifier`.
