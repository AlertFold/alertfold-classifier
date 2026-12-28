"""Turns the public rules into alerts as AlertFold receives them. Writes data/pool.jsonl."""

import hashlib
import json
import re
from pathlib import Path

import yaml

DATA = Path(__file__).parent.parent / "data"
VALUES = {
    "instance": "web-3:9100", "node": "node-2", "nodename": "node-2", "job": "api", "namespace": "shop",
    "pod": "checkout-7d9f8-x2k4p", "container": "checkout", "deployment": "checkout", "statefulset": "db",
    "daemonset": "agent", "cluster": "prod", "device": "sda1", "mountpoint": "/data", "name": "checkout",
    "service": "checkout", "job_name": "nightly", "persistentvolumeclaim": "data-db-0", "topic": "orders",
    "queue": "orders", "server": "web-3", "hostname": "web-3", "region": "eu-west-1", "zone": "example.com",
    "database": "shop", "datname": "shop", "reason": "Timeout", "version": "1.4.2",
}


def fill(text: str) -> str:
    def one(match):
        inside = match[1]
        if label := re.search(r"\$?\.?[lL]abels\.(\w+)", inside):
            return VALUES.get(label[1], f"{label[1].replace('_', '-')}-1")
        if "humanizePercentage" in inside:
            return "93%"
        if "humanizeDuration" in inside:
            return "12m 4s"
        return "93" if "alue" in inside else ""

    return re.sub(r"\s+", " ", re.sub(r"\{\{(.*?)\}\}", one, text)).strip()


def alerts():
    rules = yaml.safe_load((DATA / "raw/awesome-prometheus-alerts.yml").read_text())
    for group in rules["groups"]:
        for service in group["services"]:
            for exporter in service["exporters"]:
                for rule in exporter.get("rules") or []:
                    # The name as the project publishes it: "HostOutOfMemory"
                    words = re.findall(r"[A-Za-z0-9]+", rule["name"])
                    title = "".join(word[0].upper() + word[1:] for word in words)
                    yield "apa", service["name"], title, rule.get("description", ""), rule["severity"]
    for path in sorted((DATA / "raw").glob("kp-*.yaml")):
        for group in yaml.safe_load(path.read_text())["spec"]["groups"]:
            for rule in group["rules"]:
                if "alert" in rule:
                    notes = rule["annotations"]
                    text = notes.get("summary") or notes.get("description", "")
                    severity = rule["labels"].get("severity", "none")
                    yield "kube-prometheus", path.stem.removeprefix("kp-"), rule["alert"], text, severity


seen = set()
with (DATA / "pool.jsonl").open("w") as out:
    for source, group, title, summary, severity in alerts():
        title, summary = fill(title), fill(summary)
        if (title, summary) in seen:
            continue
        seen.add((title, summary))
        key = hashlib.sha256(f"{source}/{group}/{title}/{summary}".encode()).hexdigest()[:10]
        row = {"id": key, "source": source, "group": group, "title": title, "summary": summary,
               "severity": severity}
        out.write(json.dumps(row, ensure_ascii=False) + "\n")
print(len(seen), "alerts")
