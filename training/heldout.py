"""Writes data/heldout.jsonl: alerts that other people labeled, only to test. No model learns from them.

Their labels are the authors' own, translated to our kinds: "said" keeps what they wrote. A source is for this when
it says use = "test" in data/sources.toml, and gather.py leaves out of the training texts what says the same.

heldout.py --rules downloads the rules of Emerging Threats again. They change every day and have no versions, so
those we test with are in data/raw/emerging-threats.jsonl.
"""

import argparse
import csv
import hashlib
import html
import io
import json
import re
import tomllib
import urllib.request
import zipfile
from collections import Counter, defaultdict

import yaml

from common import ROOT, only_to_test
from gather import english
from formats import written
from raw import SOURCES, is_there, place
from rough import KINDS

OUT = ROOT / "data/heldout.jsonl"
RULES = ROOT / "data/raw/emerging-threats.jsonl"
NATURE = {kind: nature for kind, nature, _ in KINDS} | {"intrusion": "security", "attack": "security", "sensitive-change": "security", "misconfiguration": "vulnerability"}
# What the researchers call each symptom, and our kinds for it. UNKNOWN and OTHERS say too little.
SYMPTOMS = {"UNAVIL": ["down", "unreachable"], "ERROR": ["errors"], "DELAY": ["slow"], "DEPERF": ["slow"]}
SPELLED = {"UNVAIL": "UNAVIL"}
# Classes of Emerging Threats. They tell the nature well, but not which of the two kinds: a buffer overflow can be in any of them.
CLASSES = ["attempted-recon", "network-scan", "web-application-attack", "attempted-dos", "attempted-admin", "attempted-user", "exploit-kit",
           "trojan-activity", "command-and-control", "credential-theft", "coin-mining", "successful-admin"]
# Folders of Nuclei, and how many of each.
FOLDERS = {"cves": ("software-flaw", 150), "misconfiguration": ("misconfiguration", 100), "default-logins": ("misconfiguration", 50)}
# Events of Teleport, by the name that its authors show. Most of its events say that somebody worked as usual, and aren't here.
EVENTS = {name: "sensitive-change" for name in (
    "Reset Password Token Created", "GitHub Auth Connector Created", "OIDC Auth Connector Created", "SAML Connector Created", "User Created", "User Role Created",
    "User Role Updated", "Trusted Cluster Token Created", "Trusted Cluster Created", "Join Token Created", "Database User Permissions Updated", "Database User Created",
    "MFA Device Deleted", "Lock Deleted", "Recovery Codes Generated", "Bot Created", "Login Rule Deleted", "Access list created", "Access list member added",
    "External Audit Storage Disabled", "SPIFFE Federation Created", "Cluster Authentication Preferences Updated", "Session Recording Configuration Updated",
    "Static Host User Created", "Scoped Join Token Created", "Client IP Restrictions update")} | {name: "job-failed" for name in (
    "Okta synchronization failed", "Okta user synchronization failed", "Okta access list synchronization failed", "AWS IAM Identity Center Resource Sync Failed")}
NAMED = {"user": "ana", "name": "deploy", "updated_by": "ana", "db_user": "reports", "error": "connection timed out"}


def plain(text: str) -> str:
    return " ".join(html.unescape(re.sub(r"<[a-zA-Z/][^>]*>", " ", text)).split())


def first(rows, many: int):
    """Always the same ones, but not those that come first in the alphabet."""
    return sorted(rows, key=lambda row: hashlib.sha256(str(row).encode()).hexdigest())[:many]


def readable(text: str) -> str:
    """Google writes its incidents in Markdown, and the end of a line as two signs. The training texts have none of that."""
    return plain(re.sub(r"\\[nrt]", " ", text).replace("**", "")).strip(" :")


def cloud(folder):
    """Incidents of AWS, Azure and Google Cloud. Three researchers wrote down the symptom of each and its category."""
    with zipfile.ZipFile(folder / "data.zip") as archive:
        for name in ("aws", "azure", "gcp"):
            for row in csv.DictReader(io.TextIOWrapper(archive.open(f"4_label_data/{name}_label.csv"), "utf-8")):
                said = [SPELLED.get(word, word) for word in re.findall(r"\w+", row["label_user_symptom_category"])]
                symptom = readable(row["label_user_symptom"])
                if not said or not set(said) <= set(SYMPTOMS) or symptom in ("", "UNKNOWN"):
                    continue
                heading = re.search(r"<h3[^>]*>(.*?)</h3>", row["description"], re.S)
                title = readable(re.sub(r"\[RESOLVED\]|\(Tracking ID.*?\)", "", row.get("status") or (heading[1] if heading else "")))
                title = title.rsplit(" | ", 1)[-1]     # some say it in Korean too, before the English
                title = next((name for name in (title, row["label_service_name"]) if name not in ("", "UNKNOWN")), "")
                yield title or symptom[:1].upper() + symptom[1:], symptom if title else "", said, [kind for word in said for kind in SYMPTOMS[word]]


def tool(name):
    def read(folder):
        tool = tomllib.loads((ROOT / "data/heldout.toml").read_text())[name]
        for title, summary, said, kinds in tool["rows"]:
            yield re.sub(r"[{}]", "", title), re.sub(r"[{}]", "", summary), [said], kinds
    return read


def teleport(folder):
    text = (folder / "web/packages/teleport/src/services/audit/makeEvent.ts").read_text()
    for said, title, rest in re.findall(r"type: '([^']+)',\s*desc: '([^']+)',(.*?)\n  \},", text, re.S):
        if title in EVENTS:
            sentence = re.search(r"`([^`]+)`", rest)
            names = re.findall(r"\$\{([^}]*)\}", sentence[1]) if sentence else []
            known = sentence and sentence[1] != title and all(name in NAMED for name in names)
            yield title, re.sub(r"\$\{(\w+)\}", lambda m: NAMED[m[1]], sentence[1]) if known else "", [said], [EVENTS[title]]


def nuclei(folder):
    for name, (kind, many) in FOLDERS.items():
        found = []
        for file in sorted((folder / "http" / name).rglob("*.yaml")):
            info = yaml.safe_load(file.read_text())["info"]
            if info.get("description"):
                found.append((plain(info["name"]), plain(info["description"])))
        for title, summary in first(set(found), many):
            yield title, summary, [name], [kind]


def rules():
    """The messages of Emerging Threats that we test with, 25 of each class."""
    for row in map(json.loads, RULES.read_text().splitlines()):
        yield row["message"], "", [row["class"]], ["attack", "intrusion"]


def download():
    request = urllib.request.Request("https://rules.emergingthreats.net/open/suricata-7.0.3/emerging-all.rules", headers={"User-Agent": "alertfold-classifier"})
    with urllib.request.urlopen(request, timeout=60) as response:
        text = response.read().decode()
    found = defaultdict(list)
    for line in text.splitlines():
        rule = [re.search(field, line) for field in (r'msg:"([^"]+)"', r"classtype:([\w-]+)", r"\bsid:(\d+)")]
        if line.startswith("alert ") and all(rule):
            message, name, number = rule[0][1], rule[1][1], int(rule[2][1])
            # Those with other numbers, or that start with GPL, are of Snort, under GPL-2.0. The ones without # are in use.
            if 2000000 <= number <= 2799999 and name in CLASSES and re.match(r"ET (?!DELETED|RETIRED|INFO)", message):
                found[name].append((number, message))
    made = [{"sid": number, "class": name, "message": message} for name in CLASSES for number, message in first(found[name], 25)]
    RULES.write_text("".join(json.dumps(row) + "\n" for row in made))
    notice = text[text.index("#  Copyright (c)"):text.index("#*****", text.index("#  Copyright (c)"))]
    RULES.with_suffix(".LICENSE").write_text("\n".join(line.lstrip("#").strip() for line in notice.splitlines()).strip() + "\n")
    print(len(made), "rules of", len(found), "classes")


SIGNS = str.maketrans("", "", "`[]")     # of Markdown, around names and links


def home_assistant_apps(folder):
    """At most four new versions of each app, in the words of its list of changes."""
    for file in sorted(folder.glob("*/CHANGELOG.md")):
        found = []
        # Without who did it, that comes after an @, and without what only builds the app.
        for line in re.findall(r"^- ((?:Update|Upgrade|Bump)\w* .+)", file.read_text(), re.M):
            text = " ".join(re.sub(r"\[([^\[\]]*)\]\([^)]*\)|\(?#\d+\)?", lambda link: "" if (link[1] or "").upper() == "CHANGELOG" else link[1] or "", line.split(" @")[0]).translate(SIGNS).split())
            # With the program and its version, and only once for each program.
            if (said := re.match(r"\w+ (.+?) to \D{0,12}\d", text)) and "workflows" not in text and said[1].lower() not in [name for name, _ in found]:
                found.append((said[1].lower(), text))
        for _, text in sorted(found, key=lambda one: hashlib.sha256(one[1].encode()).hexdigest())[:4]:
            yield text, "", ["CHANGELOG"], ["installed"]


def releases():
    """The notes of the projects that never train the model."""
    for row in map(json.loads, (ROOT / "data/raw/release-notes.jsonl").read_text().splitlines()):
        # The training texts are only in English too.
        if only_to_test(row["repo"]) and english(row["text"]):
            name = row["repo"].split("/")[1]
            yield row["license"], (row["tag"] if name.lower() in row["tag"].lower() else f"{name} {row['tag']}", row["text"], ["release"], ["available"])


READERS = {"cloud-incident-reports": cloud, "gravitational/teleport": teleport, "projectdiscovery/nuclei-templates": nuclei, "home-assistant/apps": home_assistant_apps,
           **{name: tool(name) for name in tomllib.loads((ROOT / "data/heldout.toml").read_text())}}


def missing() -> list[str]:
    """The messages of heldout.toml that aren't in the code of their tool. What is between braces is ours."""
    problems = []
    sources = {s["name"]: s for s in SOURCES["repository"]}
    for name, tool in tomllib.loads((ROOT / "data/heldout.toml").read_text()).items():
        text = "\n".join(file.read_text() for file in sorted(place(sources[name]).glob(tool["file"])))
        text = re.sub(r'"\)\s*\.(bold|text|code)\("', "", text)     # Komodo writes a sentence in pieces
        problems += [f"{name}: {part}" for title, summary, *_ in tool["rows"] for part in re.split(r"\{[^}]*\}", title) + re.split(r"\{[^}]*\}", summary)
                     if re.search(r"\w", part) and not written(part, text)]
    return problems


def rows() -> list[dict]:
    made = {}
    read = [("Emerging Threats", "BSD-3-Clause", rules()), *(("release-notes", license, [row]) for license, row in releases())]
    for source in SOURCES["repository"] + SOURCES["dataset"]:
        if source["use"] == "test":
            if not is_there(source):
                raise SystemExit(f"Run raw.py test first: {source['name']}")
            read.append((source["name"], source["license"], READERS[source["name"]](place(source))))
    for name, license, found in read:
        for title, summary, said, kinds in found:
            digest = hashlib.sha256(f"{name}/{title}/{summary}".encode()).hexdigest()[:12]
            # What their authors describe twice, with other labels, has all of them.
            if digest in made:
                said, kinds = [*said, *made[digest]["said"]], [*kinds, *made[digest]["kinds"]]
            made[digest] = {"id": digest, "source": name, "license": license, "title": title, "summary": summary,
                            "said": sorted(set(said)), "natures": sorted({NATURE[kind] for kind in kinds}), "kinds": sorted(set(kinds))}
    return sorted(made.values(), key=lambda row: row["id"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rules", action="store_true")
    if parser.parse_args().rules:
        download()
    made = rows()
    if problems := missing():
        raise SystemExit("Not in the code of the tool:\n" + "\n".join(problems))
    OUT.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in made))
    print(len(made), "alerts with labels of other people.", dict(Counter(row["source"] for row in made)))
    print("Natures:", dict(Counter(" or ".join(row["natures"]) for row in made)))
    print("Kinds:", dict(Counter(row["kinds"][0] for row in made if len(row["kinds"]) == 1)))


if __name__ == "__main__":
    main()
