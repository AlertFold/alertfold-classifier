# AlertFold Encoder Labeling Rubric

Classification labels follow [KINDS.md](KINDS.md) (22 kinds rolling up deterministically to the 6 natures of [LABELING.md](LABELING.md) plus `none = success + other`).

- Classify strictly from the alert/log text. Source, severity, and query are not used.
- For genuinely ambiguous alerts where two natures fit, set `also` to the secondary nature (used as a `0.7 / 0.3` soft target during training and accepted in lenient scoring). Otherwise set `also` to `null`.
- Follow all 25 tie-breaking rules in [KINDS.md](KINDS.md) verbatim (injected dynamically by `training/run_labeling.py`).

## Pair Targets

- **`dedup_pairs.jsonl`** (for `dedup_emb`, 128d):
  - `1.00`: exact repeat or tight paraphrase of the same alert/log.
  - `0.90`: Firing ↔ Resolved pair for the exact same alert (matching `KINDS.md` rule #3).
  - `0.00`: distinct alert/log (even on the same host/service).
- **`issue_pairs.jsonl`** (for `issue_emb`, 128d):
  - `1.00`: same alert template or paraphrase (25% of pairs).
  - `0.75`: same underlying incident across different services/formats (25%; exclude `success`/`other`).
  - `0.15`: hard negative — same layer/format, unrelated root cause (30%).
  - `0.00`: random cross-incident negative or `success`/`other` vs. real incident (20%).
