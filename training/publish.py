"""Prepares the labeled data for Hugging Face in dist/dataset: publish.py [--push]

Without --push nothing leaves this machine. --push needs HF_TOKEN. What is
still open in data/review.csv is left out, and the page says how many.
"""

import json
import os
import shutil
import sys
from collections import Counter

from common import NATURES, ROOT, load
from config import SHARED
from review import load_review, usable

LICENSES = {"apa": "CC-BY-4.0", "github-advisories": "CC-BY-4.0", "kube-prometheus": "Apache-2.0", "falco": "Apache-2.0", "synthetic": "CC0-1.0"}
KEEP = ("id", "title", "summary", "nature", "also", "source", "license", "labeled_by", "probability")
out = ROOT / "dist/dataset"
shutil.rmtree(out, ignore_errors=True)
out.mkdir(parents=True)


def save(name: str, rows: list[dict]) -> int:
    (out / f"{name}.jsonl").write_text("".join(json.dumps({k: r.get(k) for k in KEEP}, ensure_ascii=False) + "\n" for r in rows))
    return len(rows)


train = [json.loads(line) for line in (ROOT / "data/train.jsonl").open()]
gold = [r | {"license": LICENSES[r["source"]], "labeled_by": ["claude"]} for r in load()]
sheet = load_review()
checked = usable()
missing = sum(not r["settled"] for r in sheet)
sizes = {"train": save("train", train), "validation": save("validation", gold)}
if checked:
    sizes["test"] = save("test", checked)
files = "\n".join(f"      - split: {name}\n        path: {name}.jsonl" for name in sizes)
labelers = "\n".join(f"- [{l['source']}](https://huggingface.co/{l['source']}), {l['license']}"
                     for l in (SHARED["labelers"][n] for n in SHARED["data"]["labelers"]))
(out / "README.md").write_text(f"""---
license: other
license_name: mixed-see-each-row
language: [en]
task_categories: [text-classification]
configs:
  - config_name: default
    data_files:
{files}
---

# Alert natures

Monitoring and security alerts, each with its nature: {', '.join(f'`{n}`' for n in NATURES)}.
Made for [AlertFold](https://github.com/AlertFold/alertfold). No alert comes from a real user.

| Split | Alerts | Labeled by |
|---|---|---|
| train | {sizes['train']} | the models below, where they agree |
| validation | {sizes['validation']} | Claude, an AI model by Anthropic |
{f"| test | {sizes['test']} | see `labeled_by`: a person, or the models that agreed |" if checked else ""}

{f"{missing} alerts were left out of `test` because the models couldn't agree on them, so it is slightly easier than real alerts." if missing else ""}

{labelers}

Train, by nature: {', '.join(f'{n} {c}' for n, c in Counter(r['nature'] for r in train).most_common())}.

## Where the texts come from

Each row has its own `license`.

- `apa`: [awesome-prometheus-alerts](https://github.com/samber/awesome-prometheus-alerts), Samuel Berthe and contributors, CC BY 4.0
- `kube-prometheus`: [kube-prometheus](https://github.com/prometheus-operator/kube-prometheus), Apache-2.0
- `falco`: [Falco rules](https://github.com/falcosecurity/rules), Apache-2.0
- `github-advisories`: [GitHub Advisory Database](https://github.com/advisories), CC BY 4.0
- `cloud-incidents`: [global-cloud-incidents](https://huggingface.co/datasets/WadeHo/global-cloud-incidents), CC BY 4.0
- `releases`: names and versions of public GitHub releases, in sentences of our own
- `generated`: written by {SHARED['labelers']['qwen4-35b']['source']}
- `synthetic`: written by Claude

Changes: templates were filled with invented values, and texts were put in the form of an alert.

## How it was labeled

{(ROOT / 'data/LABELING.md').read_text().replace('# How alerts are labeled', '').strip()}
""")
print(out, sizes)

if "--push" in sys.argv:
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(SHARED["publish"]["dataset"], repo_type="dataset", private=True, exist_ok=True)
    api.upload_folder(repo_id=SHARED["publish"]["dataset"], repo_type="dataset", folder_path=out)
    print("uploaded as private: make it public on its page")
