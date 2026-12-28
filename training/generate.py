"""Has a chat model write messages like the ones of scripts and small tools: data/generated.jsonl

generate.py [LABELER] [--rounds N]. The nature that was asked for isn't kept as the label:
the labelers decide, without knowing it. It continues where it stopped.
"""

import argparse
import hashlib
import json
import random
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from common import ROOT
from config import SHARED, endpoint
from label import CRITERIA

SENDERS = ["a cron job on a small company's server", "a homelab with many containers", "a backup tool",
           "a home-made Python script", "a CI server", "a NAS", "a router or firewall", "a database administrator's script",
           "an e-commerce shop", "a mail server", "a factory's machines and sensors", "a Kubernetes cluster",
           "a Windows server", "a hosting provider", "a school's IT department", "a payment or accounting system",
           "a smart home", "a SaaS startup's own monitoring"]
STYLES = ["terse, with raw error output and exit codes", "plain sentences written by a person",
          "titles that only name the thing and hide the problem in the summary", "automatic subject lines like those of cron or systemd",
          "with hostnames, versions, numbers and paths", "misleading at first sight: the words suggest another nature",
          "very short, some with an empty summary", "of small or unusual tools that few people know"]
SCHEMA = {"type": "object", "required": ["alerts"], "properties": {"alerts": {"type": "array", "minItems": 12, "maxItems": 12,
          "items": {"type": "object", "required": ["title", "summary"], "additionalProperties": False,
                    "properties": {"title": {"type": "string", "maxLength": 120}, "summary": {"type": "string", "maxLength": 240}}}}}}

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("labeler", nargs="?", default="qwen4-35b")
parser.add_argument("--rounds", type=int, default=20, help="requests of 12 messages for each nature")
options = parser.parse_args()
labeler = SHARED["labelers"][options.labeler]
path = ROOT / "data/generated.jsonl"
done = {json.loads(line)["request"] for line in path.open()} if path.exists() else set()

jobs = []
for nature in CRITERIA:
    for number in range(options.rounds):
        rng = random.Random(f"{nature}/{number}")
        jobs.append((f"{nature}/{number}", nature, rng.choice(SENDERS), rng.choice(STYLES), rng.randrange(2**31)))
jobs = [job for job in jobs if job[0] not in done]


def write(job, url, headers) -> str:
    request, nature, sender, style, seed = job
    prompt = (f"Write 12 different alert messages in English, as {sender} would send them to a chat channel.\n"
              f"All are about this: {CRITERIA[nature]}.\nStyle: {style}.\n"
              "Vary the subject, the wording and the length. Invent the names. Use example.com for domains and "
              "documentation addresses such as 203.0.113.7. No emoji, no category names, no real people or companies.")
    body = {"model": labeler["model"], "temperature": 1.0, "top_p": 0.95, "seed": seed, "max_tokens": 2500,
            "messages": [{"role": "user", "content": prompt}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "alerts", "schema": SCHEMA}}}
    data = json.dumps(body | labeler.get("body", {})).encode()
    call = urllib.request.Request(f"{url}/v1/chat/completions", data, headers | {"Content-Type": "application/json"})
    with urllib.request.urlopen(call, timeout=180) as response:
        answer = json.load(response)["choices"][0]
    if answer["finish_reason"] != "stop":
        return ""
    lines = []
    for item in json.loads(answer["message"]["content"])["alerts"]:
        title, summary = " ".join(item["title"].split()), " ".join(item["summary"].split())
        key = hashlib.sha256(f"{title}\n{summary}".encode()).hexdigest()[:12]
        lines.append(json.dumps({"id": f"gen-{key}", "request": request, "asked_for": nature, "sender": sender,
                                 "title": title, "summary": summary, "by": labeler["source"]}, ensure_ascii=False) + "\n")
    return "".join(lines)


with endpoint(options.labeler) as (url, headers), ThreadPoolExecutor(labeler["parallel"]) as pool, path.open("a") as out:
    for number, lines in enumerate(pool.map(lambda job: write(job, url, headers), jobs), 1):
        out.write(lines)
        out.flush()
        if number % 20 == 0:
            print(number, "of", len(jobs), flush=True)
print(sum(1 for _ in path.open()), "messages")
