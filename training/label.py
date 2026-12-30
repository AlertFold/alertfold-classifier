"""Asks a labeler of pipeline.toml for the nature of alerts: label.py LABELER FILE [--limit N]

FILE is a .jsonl with id, title and summary. The answers go to data/labels/LABELER.jsonl.
It can be stopped and started again: only alerts without an answer are asked, or all of
them again if data/LABELING.md or the model changed.
"""

import argparse
import hashlib
import json
import math
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

from common import NATURES, ROOT, text
from config import SHARED, endpoint

# The others have no address to ask: only training/run_labeling.py uses them.
ASKABLE = [name for name, labeler in SHARED["labelers"].items() if labeler["api"] in ("chat", "systemone") and "source" in labeler]
GUIDE = (ROOT / "data/LABELING.md").read_text()
CRITERIA = dict(re.findall(r"^\| `(\w+)` \| (.+?) \|$", GUIDE, re.M))
DOUBTS = re.sub(r"\s+", " ", GUIDE.split("## Doubts")[1]).strip()
assert set(CRITERIA) == set(NATURES), "data/LABELING.md has to describe each nature"


def systemone(labeler: dict, value: str) -> tuple[str, dict]:
    question = {"type": "choice", "criteria": {n: CRITERIA[n] for n in NATURES},
                "instructions": f"What is the nature of this monitoring alert? {DOUBTS}"}
    return "/v1/systemone", {"model": labeler["model"], "state": {"alert": value}, "questions": {"nature": question}}


def chat(labeler: dict, value: str) -> tuple[str, dict]:
    return "/v1/chat/completions", {
        "model": labeler["model"], "temperature": 0, "max_tokens": 8, "logprobs": True, "top_logprobs": 20,
        "messages": [{"role": "system", "content": f"{GUIDE}\nAnswer only with the nature of the alert, one of: "
                                                   f"{', '.join(NATURES)}."},
                     {"role": "user", "content": f"<alert>\n{value}\n</alert>"}],
        "structured_outputs": {"choice": NATURES}}


def read(labeler: dict, answer: dict) -> dict:
    if labeler["api"] == "systemone":
        p = answer["answers"]["nature"]["probabilities"]
        return {n: float(p[n]) for n in NATURES}
    choice = answer["choices"][0]
    said = choice["message"]["content"].strip()
    if said not in NATURES:
        raise ValueError(f"unexpected answer: {said[:80]!r}")
    # The first token tells the natures apart.
    p = dict.fromkeys(NATURES, 0.0)
    for option in choice["logprobs"]["content"][0]["top_logprobs"]:
        fits = [n for n in NATURES if option["token"].strip() and n.startswith(option["token"].strip())]
        if len(fits) == 1:
            p[fits[0]] += math.exp(option["logprob"])
    total = sum(p.values())
    if max(p, key=p.get) != said or not total:
        return {n: float(n == said) for n in NATURES}
    return {n: v / total for n, v in p.items()}


def ask(name: str, rows: list[dict]) -> dict[str, dict]:
    """The probabilities of each alert, from the file or from the labeler."""
    labeler = SHARED["labelers"][name]
    asked_with = hashlib.sha256(json.dumps([GUIDE, labeler["source"], labeler["revision"], labeler["api"]]).encode())
    version = asked_with.hexdigest()[:12]
    path = ROOT / f"data/labels/{name}.jsonl"
    path.parent.mkdir(exist_ok=True)
    old = [json.loads(line) for line in path.open()] if path.exists() else []
    known = {row["id"]: row for row in old if row["version"] == version}
    todo = [row for row in rows if row["id"] not in known]
    if todo:
        with endpoint(name) as (url, headers), ThreadPoolExecutor(labeler["parallel"]) as pool:

            def one(row):
                route, body = (systemone if labeler["api"] == "systemone" else chat)(labeler, text(row))
                data = json.dumps(body | labeler.get("body", {})).encode()
                request = urllib.request.Request(url + route, data, headers | {"Content-Type": "application/json"})
                for wait in (2, 5, None):
                    try:
                        with urllib.request.urlopen(request, timeout=60) as response:
                            return read(labeler, json.load(response))
                    except urllib.error.HTTPError as error:
                        if error.code < 500 or wait is None:
                            raise SystemExit(f"{name}: {error.code} {error.read()[:300]!r}") from error
                    except OSError:
                        if wait is None:
                            raise
                    time.sleep(wait)

            start = time.time()
            jobs = {pool.submit(one, row): row for row in todo}
            with path.open("a") as out:
                for number, job in enumerate(as_completed(jobs), 1):
                    row = {"id": jobs[job]["id"], "version": version,
                           "probabilities": {n: round(v, 4) for n, v in job.result().items()}}
                    known[row["id"]] = row
                    out.write(json.dumps(row) + "\n")
                    out.flush()
                    if number % 100 == 0:
                        print(f"{name}: {number} of {len(todo)}, {time.time() - start:.0f} s", flush=True)
            print(f"{name}: {len(todo)} asked in {time.time() - start:.0f} s", flush=True)
    path.write_text("".join(json.dumps(known[key]) + "\n" for key in sorted(known)))
    return {key: row["probabilities"] for key, row in known.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labeler", choices=ASKABLE)
    parser.add_argument("file")
    parser.add_argument("--limit", type=int)
    options = parser.parse_args()
    ask(options.labeler, [json.loads(line) for line in open(options.file)][: options.limit])
