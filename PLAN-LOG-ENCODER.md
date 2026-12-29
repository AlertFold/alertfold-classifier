# AlertFold Multi-Task Encoder Plan (17M–47M, INT8 ONNX, Single CPU Core)

Engineering plan for a single CPU-friendly INT8 ONNX encoder (`max_length=256`, `intra_op_num_threads=1`) that serves AlertFold's classification, deduplication, and multi-alert/log issue grouping in one forward pass:
- `dedup_emb` (128d, L2-normalized): exact repeats, paraphrases, and Firing ↔ Resolved pairs.
- `issue_emb` (128d, L2-normalized): cross-service incident/issue correlation vs. hard negatives.
- `kind_logits` (22-way, matching `data/KINDS.md`): single classification head whose probabilities roll up deterministically in `float32` via `M_22_to_7` to AlertFold's 6 `natures` + `none` (`success` + `other`), eliminating contradictory heads and separate `is_noise` labeling overhead. Firehose noise gating uses `p(other)` / `p(none)`.

Two specialized 128-dim projection heads eliminate the conflict between exact deduplication and broad root-cause correlation with negligible CPU overhead (`< 0.1 ms`).

## 1. Candidate Backbones (Probe Verified: Python ONNX + Rust `tokenizers`/`ort`)

| Candidate Backbone | Params / Shape | Architecture | Pooling | Size (`fp32` / `gather-i8` / `dyn-i8`) | `gather-i8` p95 (64/128/256 tok, M4 Max 1T) | `dyn-i8` cos (`dedup`/`issue`) | License |
|---|---|---|---|---|---|---|---|
| `jhu-clsp/ettin-encoder-17m` | ~17M / 7L × 256d | ModernBERT | `mean` | 67.7 / 29.1 / 17.2 MB | **2.32 / 4.40 / 9.39 ms** | **0.9990 / 0.9990** | MIT |
| `ibm-granite/granite-embedding-30m-english` | 30.3M / 6L × 384d | RoBERTa | `cls` | 121.1 / 62.7 / 30.6 MB | 3.89 / 7.40 / 15.76 ms | **0.8986 / 0.8923 (fail)** | Apache-2.0 |
| `ibm-granite/granite-embedding-small-english-r2` | 47.7M / 12L × 384d | ModernBERT | `cls` | 191.4 / 133.5 / 48.3 MB | 9.66 / 17.29 / 36.57 ms | 0.9989 / 0.9992 | Apache-2.0 |

Verified with `tokenizers` (`wordpiece` + `bpe`) and `ort =2.0.0-rc.15` (`intra_op_num_threads=1`, `ORT_SEQUENTIAL`, `enable_mem_pattern=false`, arena disabled):
- All 3 matched Python `AutoTokenizer` token IDs identically (`len=25/25`) and `gather-i8` outputs within `max_abs <= 1e-6`.
- **`granite-30m` degraded sharply under full `dynamic-i8`** (`cos=0.892`, and slower than `gather-i8`), while `gather-i8` held `cos >= 0.99983` on all 3 backbones. Always evaluate the full quantization ladder before picking an INT8 artifact.

Pooling is configured explicitly per backbone (`cls` for IBM Granite, `mean` for Ettin) and stored in both `best_model.pt` and `manifest.json`.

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
