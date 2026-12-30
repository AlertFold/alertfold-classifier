# panel-labeler

Standalone, taxonomy-agnostic multi-model consensus labeling, soft-probability blending, and arbitration CLI. Zero coupling to any specific domain rubric—ready to extract into an independent repository.

## Quick Start

```bash
uv run --directory tools/panel_labeler panel-labeler check --config ../../configs/panel_alertfold_v3.toml
uv run --directory tools/panel_labeler panel-labeler estimate --config ../../configs/panel_alertfold_v3.toml --input items.jsonl
uv run --directory tools/panel_labeler panel-labeler run \
  --config ../../configs/panel_alertfold_v3.toml \
  --input items.jsonl \
  --cache labels_cache.jsonl \
  --out-consensus consensus.jsonl \
  --out-splits splits.jsonl
uv run --directory tools/panel_labeler panel-labeler stats --cache labels_cache.jsonl

# Reusable sample runner (custom size, seed, subset, real token/reasoning/cost table)
uv run --directory tools/panel_labeler panel-labeler sample \
  --config ../../configs/panel_alertfold_v3.toml \
  --input items.jsonl --size 20 --seed 42 --stratify-field source --out-dir /tmp/smoke20

# Human-in-the-loop (HITL) review for splits, priority choices, low-confidence, and audit samples
uv run --directory tools/panel_labeler panel-labeler export-review --config ../../configs/panel_alertfold_v3.toml --input items.jsonl --cache labels_cache.jsonl --out review.csv --filter all --audit-pct 5
uv run --directory tools/panel_labeler panel-labeler import-review --config ../../configs/panel_alertfold_v3.toml --csv review.csv --cache labels_cache.jsonl --reviewer alice
uv run --directory tools/panel_labeler panel-labeler review --config ../../configs/panel_alertfold_v3.toml --input items.jsonl --cache labels_cache.jsonl --filter splits --reviewer alice
```

## TOML Configuration Reference

- **`[task]`**: `name`, `choices`, optional `secondary_choices`, `system_prompt` / `system_prompt_file`, `prompt_tag`, `user_template`, optional `choice_descriptions` and custom `output_schema`.
- **`[annotators.<name>]`**: `adapter`, `model`, `base_url`, `api_key_env`, `pricing_id` (optional `models.dev` key or `local/free`), `weight`, `parallel`, `rpm_limit`, `timeout_s`, `retries`, `logprobs`, `extra_body`, `headers`, plus CLI fields (`preset`, `cmd`, `stdin_mode`, `unset_env`, `parser`, `json_field`).
- **`[panel]`**: `annotators`, `arbiter`, `min_consensus_ratio`, `arbitrate_splits`, `arbitrate_3_2`, `priority_choices`, `blend_mode` (`weighted` | `equal`).

## Adapter Matrix

| Adapter | Targets | Key Features |
|---|---|---|
| `openai_compat` | OpenAI, OpenRouter, DeepSeek, local vLLM / llama.cpp / Ollama | Custom `headers`, `extra_body`, `response_format`, anchored first-token `logprobs` |
| `gemini_native` | Google Gemini `/v1beta/models/{model}:generateContent` | `x-goog-api-key`, `responseMimeType: "application/json"`, OpenAPI-subset `responseSchema` |
| `decider` | Perplexity Decider v1.3 / System One (`/decisions`, `/v1/systemone`) | Full per-option calibrated probability vector |
| `cli` | Headless CLIs (`claude`, `opencode`, `codex`, `gemini`, or custom `cmd`) | Stdin piping, `unset_env`, `timeout_s`, parsers (`json_field`, `jsonl_events`, `jsonl_last`, `fenced_json`, `regex_json`) |

> **Note:** Automating third-party CLI tools via the `cli` adapter is subject to each provider's Terms of Service and usage limits. Prefer official HTTP APIs for high-volume production runs.

## Exit Status and Resuming

`run` exits with 1 when more than `--max-errors` annotation calls failed (default 0) and with 130 when it was interrupted. Answers already received stay in the cache, so running it again asks only for the missing ones. Splits without a decision are not failures.

A cached answer is reused only for the same request: system prompt, rendered user prompt (for the arbiter, with all proposals), schema and model. Entries from before this check have no `fingerprint` and are still reused, except an arbitration older than one of the proposals it covers.

## Development

```bash
uv run --directory tools/panel_labeler --extra dev pytest -v
```
