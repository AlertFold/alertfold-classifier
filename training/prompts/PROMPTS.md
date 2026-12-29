# Labeling & Synthesis Prompts

All JSON schemas in this directory use the portable strict subset:
- Every object sets `"additionalProperties": false` and lists every key in `"required"`.
- No `minLength`, `maxLength`, `minItems`, or `maxItems` inside JSON schemas (validated in Python via Pydantic inside `training/run_labeling.py`).
- Reasoning-first field ordering (`rationale`, `resolution_rationale`, `incident_summary`, `unrelated_root_cause`).

## 1. Decision Models (`decision_label_v1.json`, `temperature=0.0`)

System prompt is built from `data/LOG_TAXONOMY.md` in `training/run_labeling.py`.
For `systemone` endpoints (e.g., `nemotron-decision`), the same rubric maps to three parallel `choice` questions (`domain`, `severity_inferred`, `is_noise`), and `confidence` derives from `min(top_probs)` (`>=0.80` high, `>=0.60` medium, else low).

## 2. Tie-Breaking Arbiter (`arbiter_resolution_v1.json`, `temperature=0.0`)

Invoked when annotators disagree on any label or both report `confidence: "low"`.
Before rendering the prompt, `run_labeling.py` randomly swaps `Model A` / `Model B` to eliminate position bias, records `swapped_ab` in the lineage record, and maps `winning_model` back to the real annotator ID.

## 3. Cross-Service Incident Synthesizer (`incident_synthesis_v1.json`, `temperature=0.7`)

Use only private RFC 1918 (`10.x.x.x`, `172.16-31.x.x`, `192.168.x.x`) or documentation RFC 5737 (`192.0.2.x`, `198.51.100.x`, `203.0.113.x`) IPs and `.example` / `example.com` hostnames—never real public IPs, domains, or credentials. Keep `raw_log` unmasked and under 400 characters; run every line through `LogPreprocessor` afterward.
