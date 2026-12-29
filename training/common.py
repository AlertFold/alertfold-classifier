import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).parent.parent
NATURES = ["outage", "degradation", "security", "vulnerability", "update", "task"]
QUESTION = "What kind of alert is this?"
DESCRIPTIONS = {
    "outage": "something is down, missing, unreachable or not working at all",
    "degradation": "it works but worse than it should or at risk: load, latency, errors, lag, restarts, full disk",
    "security": "an attack, a login, a blocked address, a suspicious change or a leaked secret",
    "vulnerability": "a known weakness in software or its configuration, such as a CVE",
    "update": "a new version is available or was installed",
    "task": "a job, backup, build or deployment failed, or a certificate or license is about to expire",
}


def load() -> list[dict]:
    return [json.loads(line) for line in (ROOT / "data/alerts.jsonl").open()]


def text(row: dict) -> str:
    """What the model reads. The service has to be the same: src/ builds it the same way."""
    return f"{row['title']}\n{row['summary']}".strip()


def tokenizer(path, length: int | None = None):
    """Reads a tokenizer.json. Returns a function from a text to its numbers, without padding."""
    from tokenizers import Tokenizer

    loaded = Tokenizer.from_file(str(path))
    loaded.no_padding()
    if length:
        loaded.enable_truncation(length)
    else:
        loaded.no_truncation()
    return lambda value, special=True: loaded.encode(value, add_special_tokens=special).ids


def only_to_test(project: str) -> bool:
    """One of ten projects with releases, always the same ones: their notes test the model, and never train it."""
    return int(hashlib.sha256(project.encode()).hexdigest(), 16) % 10 == 0
