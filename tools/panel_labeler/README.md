# panel-labeler

Standalone, taxonomy-agnostic multi-model consensus labeling CLI.

## Install

```bash
cd tools/panel_labeler
uv sync --extra dev
```

## Commands

```bash
# Validate config, check env vars / CLI binaries, optional 1-item live probe
uv run panel-labeler check --config configs/alertfold_kinds_v3.toml

# Estimate per-model USD cost from live models.dev pricing (24h cached at /tmp/models_dev_api.json)
uv run panel-labeler estimate --config configs/alertfold_kinds_v3.toml --input items.jsonl

# Run consensus labeling with append-only JSONL cache & SIGINT/SIGTERM safety
uv run panel-labeler run \
  --config configs/alertfold_kinds_v3.toml \
  --input items.jsonl \
  --cache labels_cache.jsonl \
  --out-consensus consensus.jsonl \
  --out-splits splits.jsonl

# Inspect cache agreement matrix, class distribution, and latency percentiles
uv run panel-labeler stats --cache labels_cache.jsonl
```

## Adapters

- `openai_compat` — OpenAI, OpenRouter (custom `headers`), DeepSeek (`extra_body`), local vLLM/llama.cpp/Ollama (`logprobs`, `response_format`).
- `gemini_native` — Native `/v1beta/models/{model}:generateContent` with `x-goog-api-key` and `responseSchema`.
- `decider` — Perplexity Decider v1.3 / `/v1/systemone` calibrated choice-probability vector.
- `cli` — Generic subprocess adapter with built-in presets for `claude`, `opencode`, `codex`, and `gemini`, plus custom `cmd`, `stdin_mode`, `unset_env`, and stdout parsers (`json_field`, `jsonl_events`, `jsonl_last`, `fenced_json`, `regex_json`).
