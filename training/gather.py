"""Turns the raw sources into alerts, with a title and a summary: data/texts.jsonl

Reads what training/raw.py downloaded. Then it removes what isn't in English, what repeats and
what has no meaning, and marks as taken at most LIMIT texts of each source. Nothing gets a
label here.
"""

import csv
import hashlib
import io
import json
import re
import zipfile
from collections import Counter, defaultdict

import yaml

from common import ROOT
from fill import fill
from raw import SOURCES, place

LIMIT = 800
LENGTH = 320
csv.field_size_limit(10**9)
LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


def files(folder, *endings):
    return sorted(f for f in folder.rglob("*") if f.is_file() and f.name.endswith(endings))


def value(block: str, *names: str) -> str:
    """A field of a rule, without a YAML reader: many files are templates, or Jsonnet."""
    for name in names:
        found = re.search(rf"^(?P<i>[ \t]*)(?:- )?['\"]?{name}['\"]?:[ \t]*(?P<v>.*)$", block, re.M)
        if not found:
            continue
        text = found["v"].strip()
        if re.match(r"(\|\|\||[|>][-+]?\d?)(\s|$)", text) or not text:
            lines = []
            for line in block[found.end():].lstrip("\n").split("\n"):
                if line.strip() and len(line) - len(line.lstrip()) <= len(found["i"]):
                    break
                lines.append(line.strip())
            text = " ".join(lines)
        elif text[0] in "'\"":
            closed = re.match(r"(['\"])((?:\\.|(?!\1).)*)\1", block[found.start("v"):].lstrip(), re.S)
            text = closed[2] if closed else text.strip("'\", ")
        else:
            text = text.rstrip(", ")
        return text.replace('\\"', '"').replace("\\n", " ").replace("\\'", "'")
    return ""


def prometheus(folder):
    for file in files(folder, ".yaml", ".yml", ".alerts", ".tpl", ".libsonnet", ".jsonnet", ".md"):
        parts = re.split(r"^(?=[ \t]*(?:- )?['\"]?alert['\"]?:)", file.read_text(errors="ignore"), flags=re.M)
        for block in parts[1:]:
            yield value(block, "alert"), value(block, "summary", "description", "message")
            if value(block, "summary") and value(block, "description"):
                yield value(block, "summary"), value(block, "description")


def netdata(folder):
    for file in files(folder, ".conf"):
        for block in re.split(r"\n(?=\s*(?:template|alarm):)", file.read_text().replace("\\\n", " ")):
            yield value(block, "summary"), value(block, "info")


def zabbix(folder):
    def triggers(node, product):
        if isinstance(node, dict):
            for name, inside in node.items():
                if name in ("triggers", "trigger_prototypes"):
                    for trigger in inside or []:
                        yield str(trigger.get("name", "")), str(trigger.get("description", ""))
                else:
                    yield from triggers(inside, product)
        elif isinstance(node, list):
            for inside in node:
                yield from triggers(inside, product)

    for file in files(folder, ".yaml"):
        try:
            yield from triggers(yaml.load(file.read_text(errors="ignore"), LOADER), file.stem)
        except yaml.YAMLError:
            continue


def fields(title, summary, *endings):
    def read(folder):
        for file in files(folder, *endings):
            try:
                rules = yaml.load(file.read_text(errors="ignore"), LOADER)
            except yaml.YAMLError:
                continue
            for rule in rules if isinstance(rules, list) else [rules]:
                if isinstance(rule, dict) and rule.get(title):
                    yield str(rule[title]), str(rule.get(summary) or "")

    return read


def crowdsec(folder):
    for name, text in fields("name", "description", ".yaml")(folder):
        yield text, name


def osquery(folder):
    for file in files(folder, ".sql"):
        first = file.read_text().split("\n")[0].removeprefix("--").strip()
        yield first, file.stem.replace("-", " ").lstrip("0123456789 ")


def datadog(folder):
    for file in files(folder, ".json"):
        monitor = json.loads(file.read_text())
        rule = monitor.get("definition") or monitor
        yield rule.get("name") or monitor.get("title", ""), re.sub(r"@\S+|\{\{[#/^].*?\}\}", "", rule.get("message") or "")


def truenas(folder):
    for file in files(folder, ".py"):
        for block in file.read_text().split("AlertClassConfig(")[1:]:
            title = re.search(r'title="((?:\\.|[^"\\])*)"', block)
            text = re.search(r'text=\(?\s*((?:"(?:\\.|[^"\\])*"\s*)+)', block)
            if title:
                yield title[1], "".join(re.findall(r'"((?:\\.|[^"\\])*)"', text[1])).replace('\\"', '"') if text else ""


def home_assistant(folder):
    for file in files(folder, "strings.json"):
        for issue in (json.loads(file.read_text()).get("issues") or {}).values():
            step = next(iter((issue.get("fix_flow") or {}).get("step", {}).values()), {})
            yield issue.get("title", ""), issue.get("description") or step.get("description", "")


def systemd(folder):
    for block in (folder / "catalog/systemd.catalog.in").read_text().split("\n-- ")[1:]:
        subject = re.search(r"^Subject: (.+)$", block, re.M)
        if subject:
            yield re.sub(r"@(\w+)@", r"{\1}", subject[1]), re.sub(r"@(\w+)@", r"{\1}", block.partition("\n\n")[2])


def table(name, title, summary):
    def read(folder):
        with (folder / name).open() as opened:
            for row in csv.DictReader(opened):
                yield row[title], row[summary]

    return read


def cve(folder):
    # Only some: every row is a vulnerability.
    with (folder / "CVE_CWE_2025.csv").open() as opened:
        for row in csv.DictReader(opened):
            if int(hashlib.sha256(row["CVE-ID"].encode()).hexdigest(), 16) % 100 == 0 and row["CVE-ID"] >= "CVE-2015":
                yield row["CVE-ID"], row["DESCRIPTION"]


def reports(folder):
    with zipfile.ZipFile(folder / "data.zip") as archive:
        for name in ("aws", "azure", "gcp"):
            for row in csv.DictReader(io.TextIOWrapper(archive.open(f"2_clean_data/{name}.csv"), "utf-8")):
                text = row.get("external_description") or row["description"]
                heading = re.search(r"<h3[^>]*>(.*?)</h3>", text, re.S)
                title = re.sub(r"\[RESOLVED\]|\(Tracking ID.*?\)", "", row.get("status") or (heading[1] if heading else ""))
                first = re.sub(r"<[^>]+>|&nbsp;", " ", text[heading.end():] if heading else text)
                yield title or first, row.get("service") or row.get("service_name") or "Azure"


OTHERS = {
    "netdata/netdata": netdata, "zabbix/community-templates": zabbix, "DataDog/integrations-core": datadog,
    "Azure/azure-monitor-baseline-alerts": fields("name", "description", "alerts.yaml"),
    "newrelic/newrelic-quickstarts": fields("name", "description", ".yml", ".yaml"),
    "Azure/Azure-Sentinel": fields("name", "description", ".yaml"), "splunk/security_content": fields("name", "description", ".yml"),
    "panther-labs/panther-analysis": fields("DisplayName", "Description", ".yml"), "crowdsecurity/hub": crowdsec,
    "chainguard-dev/osquery-defense-kit": osquery, "truenas/middleware": truenas, "home-assistant/core": home_assistant,
    "systemd/systemd": systemd, "status-pages": table("incidents.csv", "title", "vendor"),
    "world-outages-ledger": table("events.csv", "title", "provider"), "cve": cve, "cloud-incident-reports": reports,
}


def english(text: str) -> bool:
    if sum(ord(c) > 0x24F and c.isalpha() for c in text) > 2:
        return False
    foreign = r"\b(de|da|do|em|está|esta|não|para|los|las|del|por|una|der|die|und|ist|nicht|auf|le|les|des|sur|est|il|che|di|na|jest)\b"
    return len(re.findall(foreign, text, re.I)) < 2 and not re.search(r"[ãõçñßąęłżş]", text, re.I)


# How a rule describes itself. The alert that it sends doesn't say this.
ABOUT = re.compile(r"^'?(The following analytic|This (rule|detection|query|alert|analytic|monitor)|Alert|Rule|Detection)?( is triggered (when|if)| triggers when"
                   r"| (detects?|identifies|monitors for|looks for|alerts (on|when)|generically detects)|^(Detects?|Identifies|Finds))( when)? ", re.I)


def clean(text: str, key: str) -> str:
    text = re.sub(r"<[a-zA-Z/][^>]*>|\[([^\]]+)\]\([^)]*\)", lambda m: m[1] or " ", text)
    text = re.sub(r"https?://\S+", "", fill(text.replace("\\n", " "), key)).replace("`", "").replace("**", "").strip(" -:|'")
    text = ABOUT.sub("", text)
    text = text[:1].upper() + text[1:]
    if len(text) <= LENGTH:
        return text
    cut = text[:LENGTH]
    return cut[: cut.rfind(". ") + 1] or cut.rsplit(" ", 1)[0]


def main():
    reasons, counts, rows, seen = Counter(), defaultdict(Counter), [], set()
    for source in SOURCES["repository"] + SOURCES["dataset"]:
        if source["use"] != "alerts" or not (read := OTHERS.get(source["name"]) or (prometheus if source["group"] == "Prometheus rules" else None)):
            continue
        mine = []
        for title, summary in read(place(source)):
            counts[source["name"]]["found"] += 1
            key = f"{source['name']}/{title}/{summary}"
            title, summary = clean(title, key), clean(summary, key)
            whole = f"{title} {summary}"
            same = re.sub(r"[\W\d_]+", "", re.sub(r"\b[\w-]*\d[\w.:-]*\b", "", whole)).lower()
            words = re.findall(r"[a-z]{3,}", re.sub(r"([a-z])([A-Z])", r"\1 \2", whole).lower())
            why = ("no title" if not title else "no meaning" if len(set(words)) < 2 else "placeholders" if re.search(r"[{}]|\[%key|%\(|<%|\$\w", whole)
                   else "not English" if not english(whole) else "repeated" if same in seen else None)
            if why:
                reasons[why] += 1
                continue
            seen.add(same)
            digest = hashlib.sha256(key.encode()).hexdigest()
            mine.append({"id": digest[:12], "source": source["name"], "license": source["license"], "title": title, "summary": "" if summary == title else summary})
        counts[source["name"]]["kept"] = len(mine)
        # By the digest: the same ones each time, from anywhere in the source.
        rows += [r | {"taken": number < LIMIT} for number, r in enumerate(sorted(mine, key=lambda r: r["id"]))]
        counts[source["name"]]["taken"] = min(len(mine), LIMIT)
    (ROOT / "data/texts.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    for name, count in counts.items():
        print(f"{name:45} {count['found']:7} found {count['kept']:6} kept {count['taken']:5} taken")
    print(len(rows), "texts,", sum(r["taken"] for r in rows), "taken. Left out:", dict(reasons))


if __name__ == "__main__":
    main()
