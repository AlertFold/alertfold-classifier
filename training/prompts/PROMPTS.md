# Labeling & Synthesis Prompts (`data/KINDS.md` 22-Kind Contract)

All JSON schemas use the portable strict subset:
- Every object sets `"additionalProperties": false` and lists every key in `"required"`.
- Zero `minLength`, `maxLength`, `minItems`, or `maxItems` inside schemas (enforced by Pydantic in `training/run_labeling.py`).
- Reasoning-first field ordering (`rationale`, `resolution_rationale`, `incident_summary`, `unrelated_root_cause`).

## Schemas

1. **`decision_label_v1.json` (`temperature=0.0`)**: labels one text with `kind` (22 classes from `data/KINDS.md`), optional nullable `also` (7-way nature), and `confidence`.
   - `systemone` endpoints (`nemotron-decision`): single 22-choice question returning full calibrated `probabilities`; `confidence` derives from top probability (`>=0.80` high, `>=0.60` medium, else low).
   - `chat` endpoints (`qwen4-35b`): sends `logprobs: true, top_logprobs: 20` and preserves raw logprobs alongside parsed output for v2 KL-distillation.
2. **`arbiter_resolution_v1.json` (`temperature=0.0`)**: invoked on disagreement or when both annotators return `confidence: "low"`. Randomizes `Model A` / `Model B` order and maps `winning_model` back cleanly.
3. **`incident_synthesis_v1.json` (`temperature=0.7`)**: generates 4–6 heterogeneous positive events + 6 hard negatives per scenario for `issue_pairs.jsonl`. Use only RFC 1918 / RFC 5737 IPs and `.example` hostnames.
4. **`dedup_synthesis_v1.json` (`temperature=0.5`)**: generates `firing_text`, `paraphrase_text` (`1.0`), `resolved_text` (`0.9`, matching `KINDS.md` rule #3), and `distinct_negative_text` (`0.0`) for `dedup_pairs.jsonl`.
