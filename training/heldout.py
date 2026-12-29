"""Writes data/heldout.jsonl: alerts that other people labeled, only to test. No model learns from them.

Their labels are the authors' own, translated to our kinds. A source is for this when it says
use = "test" in data/sources.toml, and gather.py leaves out of the training texts what says the same.
"""

import csv
import hashlib
import io
import json
import re
import zipfile
from collections import Counter

from common import ROOT
from raw import SOURCES, is_there, place

OUT = ROOT / "data/heldout.jsonl"
# What the researchers call each symptom, and our nature and kinds for it. UNKNOWN and OTHERS say too little.
SYMPTOMS = {"UNAVIL": ("outage", ["down", "unreachable"]), "ERROR": ("degradation", ["errors"]),
            "DELAY": ("degradation", ["slow"]), "DEPERF": ("degradation", ["slow"])}
SPELLED = {"UNVAIL": "UNAVIL"}


def plain(text: str) -> str:
    return " ".join(re.sub(r"<[^>]+>|&nbsp;", " ", text).split())


def cloud(folder):
    """Incidents of AWS, Azure and Google Cloud. Three researchers wrote down the symptom of each and its category."""
    with zipfile.ZipFile(folder / "data.zip") as archive:
        for name in ("aws", "azure", "gcp"):
            for row in csv.DictReader(io.TextIOWrapper(archive.open(f"4_label_data/{name}_label.csv"), "utf-8")):
                said = [SPELLED.get(word, word) for word in re.findall(r"\w+", row["label_user_symptom_category"])]
                symptom = plain(row["label_user_symptom"])
                if not said or not set(said) <= set(SYMPTOMS) or symptom in ("", "UNKNOWN"):
                    continue
                heading = re.search(r"<h3[^>]*>(.*?)</h3>", row["description"], re.S)
                title = plain(re.sub(r"\[RESOLVED\]|\(Tracking ID.*?\)", "", row.get("status") or (heading[1] if heading else "")))
                title = title.rsplit(" | ", 1)[-1]     # some say it in Korean too, before the English
                yield (row["label_service_name"] if title in ("", "UNKNOWN") else title), symptom, said


READERS = {"cloud-incident-reports": cloud}


def rows() -> list[dict]:
    made = {}
    for source in SOURCES["repository"] + SOURCES["dataset"]:
        if source["use"] != "test":
            continue
        if not is_there(source):
            raise SystemExit(f"Run raw.py test first: {source['name']}")
        for title, summary, said in READERS[source["name"]](place(source)):
            natures, kinds = zip(*(SYMPTOMS[word] for word in said))
            digest = hashlib.sha256(f"{source['name']}/{title}/{summary}".encode()).hexdigest()[:12]
            made[digest] = {"id": digest, "source": source["name"], "license": source["license"], "title": title, "summary": summary,
                            "said": sorted(set(said)), "natures": sorted(set(natures)), "kinds": sorted({kind for some in kinds for kind in some})}
    return sorted(made.values(), key=lambda row: row["id"])


def main():
    made = rows()
    OUT.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in made))
    print(len(made), "alerts with labels of other people.", dict(Counter(" or ".join(row["natures"]) for row in made)))
    print("Of one symptom:", dict(Counter(row["said"][0] for row in made if len(row["said"]) == 1)))


if __name__ == "__main__":
    main()
