# AlertFold Multi-Task Encoder Plan (17M–47M, INT8 ONNX, Single CPU Core)

Engineering plan for a single CPU-friendly INT8 ONNX encoder (`max_length=256`, `intra_op_num_threads=1`) that serves AlertFold's classification, deduplication, and multi-alert/log issue grouping in one forward pass:
- `dedup_emb` (128d, L2-normalized): exact repeats, paraphrases, and Firing ↔ Resolved pairs.
- `issue_emb` (128d, L2-normalized): cross-service incident/issue correlation vs. hard negatives.
- `kind_logits` (22-way, matching `data/KINDS.md`): single classification head whose probabilities roll up deterministically in `float32` via `M_22_to_7` to AlertFold's 6 `natures` + `none` (`success` + `other`), eliminating contradictory heads and separate `is_noise` labeling overhead. Firehose noise gating uses `p(other)` / `p(none)`.

Two specialized 128-dim projection heads eliminate the conflict between exact deduplication and broad root-cause correlation with negligible CPU overhead (`< 0.1 ms`).

## 1. Candidate Backbones (Verified on 4 CPUs: ORT `1.32.0`, 1 Thread, `taskset`)

**Locked Deployment Decisions:**
- **Primary target:** `jhu-clsp/ettin-encoder-17m` (`gather-i8` universal default, **29.1 MB**, bit-exact across x86_64 & ARM64).
- **Accuracy fallback only:** `ibm-granite/granite-embedding-30m-english` (`gather-i8`, 62.7 MB).
- **Dropped from deployment:** `ibm-granite/granite-embedding-small-english-r2` (too slow on single-core VPS / Pi 5: 115–587 ms).
- **Later quantization experiment:** once trained weights exist, optionally test `reduce_range=True` for x86_64 `dynamic-i8` (to avoid non-VNNI AVX2 `U8S8` saturation overflow); otherwise ship `gather-i8` universally (and `dynamic-i8` on ARM64 only if trained-weight drift stays `>= 0.99`).

| Candidate Backbone | Params / Shape | Pooling | Size (`fp32` / `gather-i8` / `dyn-i8`) | Status / License |
|---|---|---|---|---|
| `jhu-clsp/ettin-encoder-17m` | ~17M / 7L × 256d (ModernBERT) | `mean` | 67.7 / 29.1 / 17.2 MB | **Primary** / MIT |
| `ibm-granite/granite-embedding-30m-english` | 30.3M / 6L × 384d (RoBERTa) | `cls` | 121.1 / 62.7 / 30.6 MB | Fallback / Apache-2.0 |
| `ibm-granite/granite-embedding-small-english-r2` | 47.7M / 12L × 384d (ModernBERT) | `cls` | 191.4 / 133.5 / 48.3 MB | Dropped (latency) / Apache-2.0 |

### Single-Core Latency (`gather-i8`, `p50 / p95` ms at 64 / 128 / 256 tok)

| Machine | `ettin-17m` | `granite-30m` | `granite-r2` |
|---|---|---|---|
| **Apple M4 Max** (ARM64) | 2.2 / 2.3 \| 4.2 / 4.4 \| 9.0 / 9.4 | 3.8 / 3.9 \| 7.2 / 7.4 \| 15.3 / 15.8 | 9.2 / 9.7 \| 17.0 / 17.3 \| 36.0 / 36.6 |
| **Intel i7-8700** (`win-build-01`, x86_64, load 4.7) | 6.8 / 7.1 \| 13.0 / 17.1 \| 27.3 / 29.8 | 16.1 / 19.0 \| 31.3 / 34.3 \| 91.3 / 110.9 | 52.9 / 67.7 \| 84.3 / 131.4 \| 197.5 / 268.9 |
| **AMD EPYC-Rome** (`wrk-compute-02`, x86_64, load 0.11) | 8.9 / 9.9 \| 17.0 / 18.2 \| 35.8 / 38.4 | 20.8 / 23.0 \| 41.7 / 46.8 \| 85.3 / 91.1 | 53.3 / 57.4 \| 105.5 / 114.6 \| 213.9 / 239.7 |
| **Raspberry Pi 5** (`rpi5-1`, Cortex-A76 2.4 GHz) | 20.2 / 20.2 \| 41.7 / 41.9 \| 96.9 / 100.3 | 49.4 / 51.1 \| 102.4 / 102.7 \| 222.5 / 223.3 | 129.8 / 130.1 \| 269.2 / 273.1 \| 580.8 / 586.5 |

*ARM64-only `dynamic-i8` on Pi 5:* `ettin-17m` drops to **10.2 / 21.8 / 56.8 ms p50** (`cos=0.995`, 17.2 MB); `granite-r2` drops to 52.6 / 113.6 / 272.0 ms p50 (`cos=0.996`, 48.3 MB).

### Cross-Architecture Quantization Finding (`cos_dedup / cos_issue` vs. FP32)

| Quantization | `ettin-17m` (ARM64 / x86_64) | `granite-30m` (ARM64 / x86_64) | `granite-r2` (ARM64 / x86_64) |
|---|---|---|---|
| **`gather-i8` (universal)** | **0.99997 / 0.99997** (all 4 CPUs, `max_abs=0.000000`) | **0.99984 / 0.99983** (all 4 CPUs, `max_abs=0.000001`) | **0.99994 / 0.99993** (all 4 CPUs, `max_abs=0.000001`) |
| **`dynamic-i8` (DO NOT share!)** | Pi 5: `0.995 / 0.996` \| **x86: `0.223 / 0.162` (broken)** | Pi 5: `0.878 / 0.888` \| **x86: `0.876 / 0.883` (broken)** | Pi 5: `0.996 / 0.997` \| **x86: `0.104 / 0.216` (broken)** |

- Use **`gather-i8`** as the universal cross-arch artifact (exact parity across x86_64 and ARM64). Only use `dynamic-i8` on ARM64 in a per-arch build after re-checking trained-weight drift on `Val`—never ship it to x86_64.
- All 3 backbones matched Python `AutoTokenizer` token IDs identically in Rust (`tokenizers` with `bpe`, `len=25/25`) and `ort =2.0.0-rc.15` outputs within `max_abs <= 1e-6`.
- Pooling is configured explicitly per backbone (`cls` for IBM Granite, `mean` for Ettin) and stored in both `best_model.pt` and `manifest.json`.

## 2. Data Corpus & `data/RAW.md` Gaps (AGPL-3.0 Safe)

Reuse `data/sources.toml` / `data/RAW.md` (`42,465` deduplicated, license-verified templates already wired through `training/gather.py`):
- **Already abundant (≥1,400 — do not synthesize):** `errors` (9,871), `slow` (5,154), `intrusion` (4,413), `down` (3,127), `software-flaw` (2,106), `hardware` (1,659), `capacity` (1,592), `unreachable` (1,571), `sensitive-change` (1,417).
- **Backfill gaps (<500):** `success` (17), `installed` (83), `available` (95), `action-needed` (126), `end-of-support` (161), `other` (174), `misconfiguration` (227), `redundancy` (279), `deadline` (290), `no-data` (337), `job-failed` (419), `deploy-failed` (460), `attack` (480). `data/formats.toml` (imported from `feat/more-sources`, 151 real tool message formats) covers part of these before running synthetic backfills.
- **Boundary contrast sets:** Synthesize 50–100 pairs per tie-breaking rule in `data/LABELING.md` / `data/KINDS.md` (e.g., `0/3` vs `2/3` replicas, `100%` vs `5%` errors, cert expiry = `task`, failed deploy = `task`, config reload failed = `task`).
- **Research-only diagnostics (never trained on, never in CI):** Loghub-2k, AIOps2025 (CC BY-NC 4.0), RCA100 (CC BY-NC-SA 4.0).

## 3. Text-Only Deterministic Preprocessing (`training/log_preprocessor.py`)

Matches AlertFold's rule (*"the source, the severity and the query are not used: the model doesn't always have them"*):
1. Strip ANSI escapes and NUL bytes.
2. **Secret/PII scrubbing first** (including JSON-quoted `"password": "..."` / `"api_key":"..."` and stored `raw_examples` before any LLM call): Bearer/JWT → `<TOKEN>`, AWS/API/KV secrets → `<SECRET>`, email → `<EMAIL>`.
3. Protect high-signal failure codes and total-vs-partial markers from `<NUM>`: `CVE-*`, `HTTP/1.x 4xx/5xx`, `status=503`, `exit code 137`, `errno`, `SIG*`, nginx `(110: ...)`, **`0`**, **`0%`**, and **`100%`**.
4. Ordered masking: `<URL>` (excluding trailing `.,;:)]}<>`) → `<UUID>` → `<TS>` (ISO-8601, Nginx `YYYY/MM/DD HH:MM:SS`, syslog/CLF) → `[IPv6]:port` → IPv6 → IPv4:port → IPv4 → `port=N` → `<PATH>` → `<HEX>` → `<NUM>` (keeping units such as `<NUM>ms`).
5. Mine Drain3 templates on masked message bodies only; key templates deterministically by `template_hash = sha256(masked_template)[:16]`.
6. Token-level smart truncation (`max_length=256`, `head_tokens=180`, `tail_tokens=74`, reserving room for special tokens) supporting both `transformers` and fast Rust `tokenizers.Tokenizer`.

Shared golden fixtures live in `fixtures/preprocess_cases.json` (14 cases) and are verified by `training/test_preprocess.py`.

## 4. Splitting, Training & Export

- **Leakage-free splitting (`training/split_dataset.py`):** Union-find connected components over `(incident_id, template_hash)` only (never unioning globally on `source_system`). Use `--holdout-services` / `--holdout-sources` for zero-shot `Test` slices. Hard assertions enforce zero `template_hash` and zero `incident_id` overlap across `Train / Val / Test`. Splits both `dedup_pairs.jsonl` and `issue_pairs.jsonl` with `--max-pairs-per-template` (default `8`).
- **Training (`training/train_multitask.py`):**
  - Shared backbone → per-backbone pool `h` (`cls` or `mean`) →
    - `dedup_emb = L2Norm(Linear(d, 128)(h))` (`CoSENTLoss`, exact/paraphrase + Firing ↔ Resolved pairs)
    - `issue_emb = L2Norm(Linear(d, 128)(h))` (`CoSENTLoss`, cross-service same-issue vs. hard negatives)
    - `cls_h = Dropout(0.1)(LayerNorm(h))` → `kind_logits` (22-way weighted CE, cap `3.0`, `label_smoothing=0.05`) + rolled-up `L_nature` (`probs_7 = softmax(kind_logits.float()) @ M_22_to_7`, `clamp(min=1e-7).log()`, supporting `0.7/0.3` `also` soft targets).
  - `CoSENTLoss` runs in `float32` outside `bf16` autocast with `--scale-cosent-by-batch` so loss balance stays stable at `batch_size=512–1024` on DGX Spark (GB10).
  - Top-level picklable `ClsCollate` / `PairCollate` classes work safely under macOS/Windows `spawn`.
  - Early stopping saves `best_model.pt` on `Val` composite score tracking `issue_hard_roc_auc` (`0.75 vs 0.15`), `dedup_roc_auc`, `nature_strict_macro_f1`, and `kind_macro_f1`.
- **DGX Spark (GB10) run command:**
  ```bash
  systemd-run --scope -p MemoryMax=100G -p MemorySwapMax=0 -p OOMScoreAdjust=500 \
    uv run --group train python training/train_multitask.py --attn-impl sdpa --batch-size 512
  ```
- **ONNX Export & Quantization Ladder (`training/export_onnx_int8.py`):** Reload with `attn_implementation="eager"`, export `["dedup_emb", "issue_emb", "kind_logits"]` with `opset_version=17, dynamo=False`, padded `batch=2` dummy input. Run `quant_pre_process` before `quantize_static`, evaluate all 4 variants (`fp32`, `gather-i8`, `dynamic-i8`, `static-i8`), verify drift across all 3 outputs + rolled-up `nature` probs + `issue_pair_roc_auc`, benchmark 64/128/256 token buckets (1 thread, `ORT_SEQUENTIAL`, `enable_mem_pattern=False`), and emit `expected.json` + `manifest.json` (`preprocessor_sha256`, `nature_labels`, `kind_labels`, `kind_to_nature`, `dedup_threshold`, `issue_threshold`).

## 5. Two-Phase Grouping in Rust (`migrations/001_alert_grouping.sql`, `src/correlator.rs`)

1. **Deduplicate first (`dedup_emb`):** Fold incoming alert into an active alert in the short window when `cos_sim(a.dedup_emb, b.dedup_emb) >= dedup_threshold` (calibrated on `Val`, e.g., `0.88`). When `is_resolved` is true, Stage 1 scans `status IN ('firing', 'resolved')` so duplicate resolved events never open a new issue; auto-resolve the parent issue when zero firing alerts remain attached.
2. **Correlate into an issue (`issue_emb` + time decay):** Keep a normalized running centroid per open issue in SQLite (128d `f32` LE BLOB = 512 bytes), switching to EMA (`0.95 / 0.05`) once `alert_count >= 20`. Attach when `cos_sim(alert.issue_emb, issue.centroid) - time_penalty(Δt) >= issue_threshold` (window `T = 15 min`); otherwise open a new issue.
3. **Optional Phase 2 micro-verifier MLP:** Separate tiny MLP over `[e_a, e_b, |e_a - e_b|, e_a * e_b, log1p(Δt_min), same_nature]` evaluated only on top 2–3 borderline candidates (`0.55–0.75`). Kept outside the main ONNX graph.

## 6. Next Engineering Tasks (Before Full Training)

- Verify real Rust `tokenizers` (`bpe` feature) + `ort =2.0.0-rc.15` load and ModernBERT opset-17 export on all 3 candidate backbones.
- Add `src/preprocess.rs` parity module verified against `fixtures/preprocess_cases.json`.
- Wire `rusqlite` into `Cargo.toml` and expose `mod correlator;` from `src/lib.rs` with SQLite integration tests.
- Wire `training/run_labeling.py` to `training/config.py`'s `endpoint()`, `data/KINDS.md` 22 kinds + 25 rules, and `logprobs: true` soft probabilities (feeding adapted records from `training/adapt_texts.py`).
- Lock concrete latency gates grounded in `results/speed/*.json` on the target server CPU.
