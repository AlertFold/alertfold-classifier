# Log Encoder Plan (17M–47M, INT8 ONNX, Single CPU Core)

Engineering plan for a single CPU-friendly INT8 ONNX encoder (`max_length=256`, `intra_op_num_threads=1`) that outputs:
- L2-normalized semantic embeddings for cross-service incident clustering and similarity search.
- Three classification logits (`domain`, `severity_inferred`, `is_noise`) via lightweight pre-normalization linear heads.

Exact deduplication stays deterministic (`LogPreprocessor` + Drain3/`sha256`) so the embedding space is not torn between exact-template matching and cross-service incident grouping.

## 1. Candidate Backbones

| Candidate Backbone | Params / Shape | Architecture | Pre-trained Pooling | Max Ctx | License | Role |
|---|---|---|---|---|---|---|
| `ibm-granite/granite-embedding-small-english-r2` | 47.7M / 12L × 384d | ModernBERT-style | `cls` | 8,192 | Apache-2.0 | Primary accuracy candidate (code+text tokenizer, contrastively pre-trained; 2× deeper on 1 core) |
| `capemox/ettin-encoder-17m-pretrain-50m` | ~17M / 7L × 256d | ModernBERT-style (`jhu-clsp/ettin-encoder-17m`) | `mean` | 8,192 | Verify checkpoint card (base is MIT) | Smallest candidate (Stage 1 contrastive pre-train) |
| `ibm-granite/granite-embedding-30m-english` | 30.3M / 6L × 384d | RoBERTa (`model_type: "roberta"`) | `cls` | 512 | Apache-2.0 | Shallowest single-core candidate; clean INT8 CPU kernel path |

Pooling is configured explicitly per backbone (`cls` for IBM Granite, `mean` for Ettin Stage 1) and stored in both the checkpoint and `manifest.json`.

## 2. Data Pools & Commercial-Safety Boundary

| Pool | Sources | Target Volume | Role |
|---|---|---|---|
| **Train (Commercial-Safe)** | Anonymized production logs/alerts; license-verified repo pool (`data/sources.toml`, `witfoo/syslog-to-artifact`, `apache_bug_reports`); synthesized cross-service incidents & rare-class templates | 12k–20k unique templates; 48k–80k undirected pairs (endpoint cap 8/template) | Primary training weights |
| **Val (In-Domain)** | Group-split 10% (zero template/incident overlap; ≥1 held-out service) | ~1.5k–2k templates; ~6k–8k pairs | Early stopping, threshold tuning, Static INT8 calibration |
| **Test (Release Gate)** | Group-split 10% + 1–2 held-out services + held-out synthetic scenario seeds | ~1.5k–2k templates; ~6k–8k pairs | Touched once for Go/No-Go acceptance gates |
| **External Diagnostic (Research-Only, Opt-in)** | Loghub-2.0 / Loghub-2k, AIOps2025 (CC BY-NC 4.0), RCA100 (CC BY-NC-SA 4.0) | Full slices | Manual, non-CI, non-commercial sanity checks only; never trained on, committed, or redistributed |

Class balance floor: ≥400 unique templates per `domain` (8 classes) and ≥600 per `severity_inferred` (4 levels), plus balanced `is_noise` coverage.

## 3. Deterministic Preprocessing (`training/log_preprocessor.py`)

Identical pipeline for Drain3 ingestion, labeling, training, and inference:
1. Strip ANSI escapes and NUL bytes.
2. **Secret / PII scrubbing first** (runs before URL masking and on stored `raw_examples` before any LLM call): Bearer/JWT → `<TOKEN>`, AWS/API/key-value secrets → `<SECRET>`, email → `<EMAIL>`.
3. Protect high-signal failure codes from `<NUM>` masking (`CVE-*`, `HTTP/1.x 4xx/5xx`, `status=503`, `exit code 137`, `errno`, `SIG*`, nginx `(110: Connection timed out)`).
4. Ordered regex masking (compound before simple): `<URL>` → `<UUID>` → `<TS>` (ISO-8601 & syslog/CLF) → `[IPv6]:port` → IPv6 → IPv4:port → IPv4 → `port=N` → `<PATH>` → `<HEX>` → `<NUM>`.
5. Mine Drain3 templates on the **untruncated, masked message body only** (never with `[SRC]/[SEV]/[SVC]` prefix, which collapses Drain3's `depth=4` prefix tree). Store deterministic `template_hash = sha256(masked_template)[:16]`.
6. Prefix metadata at encode/inference time: `[SRC: <source>] [SEV: <level>] [SVC: <service>] <masked_message>`, with independent `metadata_dropout=0.40` and `drop_all_prob=0.15` during training.
7. Smart stack-trace truncation at token level (`max_length=256`, `head_tokens=180`, `tail_tokens=74`, reserving room for special tokens), supporting both `transformers` and fast Rust `tokenizers.Tokenizer`.

Shared golden parity fixtures live in `fixtures/preprocess_cases.json` and are verified by `training/test_preprocess.py`.

## 4. Tiered Labeling & Synthesis (`training/run_labeling.py`, `training/prompts/`)

See `data/LOG_TAXONOMY.md` and `training/prompts/PROMPTS.md` for locked rubrics, strict portable JSON schemas (`decision_label_v1`, `arbiter_resolution_v1`, `incident_synthesis_v1`), and the `systemone` adapter for `nemotron-decision`.

- **Stage A (Taxonomy Calibration):** 300 stratified templates labeled by Frontier LLM + human audit of 100.
- **Stage B (Consensus → Arbiter):** Run both decision models independently; accept on full agreement meeting confidence thresholds, otherwise route (with randomized A/B order to curb position bias) to the Frontier arbiter. Spot-check 200 accepted consensus labels (require ≥92% agreement).
- **Stage C (Cross-Service Synthesis):** Generate 3,000–4,000 scenarios from Train/Val/Test-partitioned seeds using only RFC 1918 / RFC 5737 IPs and `.example` hostnames. Run every `raw_log` through `LogPreprocessor`.
- **Lineage & Resilience:** Append-only JSONL cache keyed by `(template_hash, prompt_version, model_id)` with `prompt_sha256` invalidation, Pydantic schema validation, exponential backoff (up to 3 retries), and preserved soft probability vectors for v2 KL-distillation.

## 5. Splitting, Training & Export

- **Leakage-free splitting (`training/split_dataset.py`):** Union-find connected components across `(source_system, incident_id, template_hash)` plus 1–2 held-out services. Hard assertions enforce zero `template_hash` and zero `incident_id` overlap across `Train / Val / Test`. Similarity pairs are capped at `≤ 8` occurrences per template.
- **Architecture (`training/train_multitask.py`):** Shared backbone → per-backbone pool `h` (`cls` or `mean`) →
  - Similarity branch: `emb = F.normalize(h.float(), p=2, dim=-1)` → float32 `CoSENTLoss` (outside `bf16` autocast).
  - Classification branch: `Dropout(0.1) ∘ LayerNorm(h)` → linear heads for `domain` (8), `severity_inferred` (4), `is_noise` (1).
- **Loss & Regularization:** Weighted `CoSENTLoss + 0.5 * L_domain + 0.3 * L_severity + 0.2 * L_noise`, inverse-sqrt class weights capped at `3.0`, `label_smoothing=0.05`, cosine schedule with 10% warmup, `best_model.pt` saved by `Val` composite score.
- **DGX Spark (GB10) profile:** Train with `--attn-impl sdpa` (native cuDNN SDPA on `sm_121`; no `flash-attn`) and `batch_size=512–1024` inside a unified-memory cgroup cap:
  ```bash
  systemd-run --scope -p MemoryMax=100G -p MemorySwapMax=0 -p OOMScoreAdjust=500 \
    uv run --group train python training/train_multitask.py --attn-impl sdpa --batch-size 512
  ```
- **ONNX Export & Quantization Ladder (`training/export_onnx_int8.py`):** Reload with `attn_implementation="eager"`, export with `opset_version=17, dynamo=False` using a padded `batch=2` dummy trace. Evaluate all 4 steps: `model-fp32.onnx`, `model-gather-i8.onnx`, `model-dynamic-i8.onnx`, and `model-static-i8.onnx` (QDQ, 500 `Val` samples). Emit `manifest.json` containing labels, pooling, preprocess settings, `preprocessor_version` (SHA-256 of `training/log_preprocessor.py`), `Val`-calibrated `pair_optimal_threshold`, `noise_threshold=0.5`, and drift/latency report.

## 6. Commercial-Safe Go/No-Go Gates (`training/eval_onnx_harness.py`)

Measured on held-out `Test` and target CPU (`intra_op_num_threads=1`, dynamic sequence length—never padded to 256 at Batch=1):

| Metric | Target Gate | Slice / Notes |
|---|---|---|
| Domain Macro F1 | `≥ 0.88` | `with_metadata` (also report `text_only`, ECE, Brier, Acc@0.80) |
| Severity Macro F1 | `≥ 0.85` | `with_metadata` |
| Noise Detection F1 | `≥ 0.94` | `with_metadata` |
| Cross-Service ROC-AUC (all) | `≥ 0.90` | Graded `Test` pairs evaluated at `Val`-locked threshold |
| Cross-Service ROC-AUC (hard) | `≥ 0.85` | `0.75` cross-service same-incident vs `0.15` hard negative |
| FP32 → INT8 Embedding Drift | Cosine mean `≥ 0.98` | `Val` set |
| FP32 → INT8 Probability Drift | `p99 |Δp| ≤ 0.05`, Macro F1 drop `≤ 1.5%` | `Val` set, cross-check x86_64 & ARM64 |
| CPU Latency (Batch 1, 1 thread) | Bucketed p95 at 64 / 128 / 256 tokens | Measured on actual target server CPU; RSS `≤ 512 MB` |

Tier 0 serving optimization: in-memory Drain3 LRU cache keyed by `(template_hash, source, severity, service)` (or `template_hash` alone in text-only mode).

## 7. Mandatory Smoke Tests Before Full Runs

1. Regex collision + PII/secret scrubbing parity tests (`training/test_preprocess.py`).
2. Group-aware splitting + hard zero-overlap assertions + pair-cap check (`training/split_dataset.py`).
3. 10-template labeling dry run (2 annotators → arbiter → Pydantic check → cache resume with zero duplicate calls).
4. 1-batch overfit check (`train_multitask.py --smoke-overfit`: 64 dummy rows, 30 steps, assert total loss `< 0.2`) and multi-output ONNX export sanity check (`export_onnx_int8.py --smoke-export`).

## 8. Post-v1 Roadmap

1. **Soft-label distillation:** KL-divergence on saved `nemotron-decision`/`qwen4-35b` probability vectors + GB10 local teacher (`Qwen3-Reranker-4B` / `Qwen3-Embedding-8B`, Apache-2.0) continuous scores on 150k–250k `Train`-only pairs.
2. **Round 2 hard-negative mining:** Exact matmul (`E @ E.T`) inside `Train` only for false-positive neighbors (`cos_sim > 0.75`, different `incident_id`/`domain`); 1–2 epochs at `lr=1e-5`.
3. **Matryoshka Representation Learning (MRL):** Truncated, individually L2-normalized prefixes `(64, 128, 256)` for Ettin-17M and `(64, 128, 256, 384)` for Granite-30M/R2.
4. **DAPT (MLM):** Continued pretraining on unlabeled masked prod logs + `data/sources.toml` technical corpora if `> 500k` raw lines are available.
5. **QAT fallback:** 1 epoch fake-INT8 training only if post-training quantization misses the drift/F1 gates.
6. **Two-stage serving:** Fast INT8 bi-encoder plus rare reranker escalation for borderline merges (`0.55 ≤ cos_sim ≤ 0.78`).
