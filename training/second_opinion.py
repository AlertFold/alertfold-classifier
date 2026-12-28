"""Asks a chat model again, with reasoning, about what is open in data/review.csv.

second_opinion.py [LABELER] [--list FILE] [--run third]. It can also answer "none", for what isn't an
alert. The answers go to data/labels/LABELER-second.json, or
-third.json with --run third, which also adds some randomness so that it isn't a repeat. --list only writes the open
alerts without any answer, for another reviewer.
"""

import argparse
import json
import random
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from common import NATURES, ROOT, text
from config import SHARED, endpoint
from label import GUIDE
from review import load_review

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("labeler", nargs="?", default="qwen4-35b")
parser.add_argument("--list")
parser.add_argument("--run", default="second", choices=("second", "third"))
options = parser.parse_args()
rows = [r for r in load_review() if not r["settled"]]
if options.list:
    random.Random(options.run).shuffle(rows)
    with open(options.list, "w") as out:
        out.writelines(json.dumps({k: r[k] for k in ("id", "title", "summary")}, ensure_ascii=False) + "\n" for r in rows)
    raise SystemExit(f"{len(rows)} alerts in {options.list}")

labeler = SHARED["labelers"][options.labeler]
PROMPT = (f"{GUIDE}\nThink about the alert, then end with one line: ANSWER: nature. Use one of {', '.join(NATURES)}, "
          "or none if it isn't an alert at all, such as a heartbeat that always fires.")


def one(row, url, headers):
    body = {"model": labeler["model"], "temperature": 0 if options.run == "second" else 0.7, "max_tokens": 6000,
            "messages": [{"role": "system", "content": PROMPT}, {"role": "user", "content": f"<alert>\n{text(row)}\n</alert>"}],
            "chat_template_kwargs": {"enable_thinking": True}}
    call = urllib.request.Request(f"{url}/v1/chat/completions", json.dumps(body).encode(), headers | {"Content-Type": "application/json"})
    with urllib.request.urlopen(call, timeout=300) as response:
        said = json.load(response)["choices"][0]["message"]["content"] or ""
    found = re.findall(r"ANSWER:\W*(\w+)", said)
    return row["id"], found[-1].lower() if found and found[-1].lower() in (*NATURES, "none") else ""


with endpoint(options.labeler) as (url, headers), ThreadPoolExecutor(labeler["parallel"]) as pool:
    answers = dict(pool.map(lambda r: one(r, url, headers), rows))
target = ROOT / f"data/labels/{options.labeler}-{options.run}.json"
earlier = json.loads(target.read_text()) if target.exists() else {}
target.write_text(json.dumps(earlier | answers, indent=1) + "\n")
print(len(answers), "asked,", sum(not a for a in answers.values()), "without an answer")
