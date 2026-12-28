"""The baseline to beat: what a few rules written by hand get right.

Written from data/LABELING.md before looking at the sample. Don't tune it with the test set.
"""

import re

RULES = [
    ("vulnerability", r"\bcve-\d|vulnerabilit|\bghsa-|security advisory|outdated and insecure"),
    ("security", r"brute.?force|attack|intrusion|unauthori[sz]ed|malware|\bbanned\b|\bban\b|suspicious"
                 r"|secret (leak|found|exposed)|leaked|new login|logged in|root login|\bsudo\b|port scan"
                 r"|privilege|tamper|\bwaf\b|exploit"),
    ("task", r"certificate|\bcert\b|\btls\b.*expir|expir(es|ed|y|ing|ation)|backup|snapshot.*fail|cron"
             r"|\bjobs? .*fail|fail.*\bjobs?\b|pipeline|build fail|deploy\w* fail|fail\w* deploy|rollout"
             r"|(config|configuration).*(reload|fail)|reload.*fail|renew|out of sync|not synced|sync fail"),
    ("update", r"new version|new release|update available|updates? (is|are) available|upgraded? to"
               r"|updated to|new image|\boutdated\b|newer version"),
    ("outage", r"\bdown\b|unreachable|\babsent\b|missing|disappeared|not running|offline|not responding"
               r"|unavailable|no (leader|primary|master)|has stopped|\bdead\b|cannot connect|can't connect"
               r"|connection refused|not ready"),
]
RULES = [(nature, re.compile(pattern, re.I)) for nature, pattern in RULES]


def predict(text: str) -> tuple[str, bool]:
    """The nature, and whether a rule matched. Without a match it is a degradation."""
    for nature, pattern in RULES:
        if pattern.search(text):
            return nature, True
    return "degradation", False
