"""Fills the placeholders of rules and templates with the names of an invented company, Acme."""

import hashlib
import re

HOSTS = ["edge-1", "app-1", "app-2", "db-1", "backup-1", "monitor-1"]
APPS = ["shop", "checkout", "billing", "wiki", "mail", "grafana"]
# The first that is in the name of the placeholder decides.
VALUES = [
    (r"minutes|hours|seconds|days|raw|cycle", ["3", "7", "12"]),
    (r"namespace|project|tenant|environment|^env", ["shop", "monitoring", "default"]),
    (r"pod", ["shop-7d9f8-x2k4p", "billing-5c6b7-q8r2t"]),
    (r"mount|path|dir|folder|filesystem|fsname", ["/", "/var", "/srv/data", "/srv/backup"]),
    (r"device|disk|drive|dev$", ["sda", "sdb", "nvme0n1"]),
    (r"interface|ifname|ifdescr|nic|port_?name", ["eth0", "eno1", "wg0"]),
    (r"region|zone|location|datacenter|^dc$", ["eu-west-1", "eu-central-1"]),
    (r"(^|_|\.)ip|address|addr", ["10.20.0.21", "10.20.0.31"]),
    (r"url|domain|fqdn|vhost|endpoint|website", ["example.com", "shop.example.com"]),
    (r"database|datname|schema|keyspace|^db", ["shop", "billing"]),
    (r"topic|queue|channel|stream", ["orders", "emails"]),
    (r"host|instance|node|server|machine|member|broker|resource_?name|entity|target|system", HOSTS),
    (r"version|release|tag$", ["2.8.0", "13.4.1"]),
    (r"user|owner|login|account|email", ["ana", "deploy"]),
    (r"error|reason|message|exception|stderr", ["connection timed out", "permission denied", "no space left on device"]),
    (r"time|date|duration|since|age|period|interval|window", ["12m", "3h", "2 days"]),
    (r"percent|ratio|utili[sz]ation|usage", ["93", "87"]),
    (r"value|count|number|total|size|threshold|limit|num|code|index|idx|^id$|_id$|port|slot|lastvalue", ["3", "7", "12", "93"]),
    (r"cluster", ["prod", "acme"]),
    (r"", APPS),
]
# Each kind of placeholder, with its name in a group.
FORMS = [
    r"\{\{-?(?P<n>.*?)-?\}\}",                         # Prometheus, Go templates, Handlebars
    r"<%=?(?P<n>.*?)%>",                               # ERB
    r"\$\{(?:label:)?(?P<n>[^}]*)\}",                  # Netdata
    r"%\((?P<n>\w+)\)[.\d]*[sdfgr]",                   # Python and Jsonnet
    r"\{[#$]?(?P<n>[A-Za-z][\w.:#$ ]*)\}\d?",          # Zabbix, Home Assistant
    r"\$(?P<n>[a-zA-Z_]\w*)",
]
LOGIC = re.compile(r"^\s*((if|else|end|range|with|define|include|template|each)\b|/|#|!|\$\w+\s*:=)", re.I)


def fill(text: str, key: str = "") -> str:
    """The same text and key always give the same values, and a name has the same value in all of it."""
    chosen = {}

    def one(match):
        inside = match["n"].strip(" -`'\"")
        if LOGIC.match(inside):
            return ""
        # The label, or the last word: the rest are functions.
        label = re.search(r"\$?\.?labels\.(\w+)", inside, re.I) or re.search(r"([A-Za-z_][\w.]*)[^A-Za-z_]*$", inside)
        name = (label[1] if label else "value").lower()
        if match.string[match.end():match.end() + 1] == "%" and not re.search(r"value|count|num", name):
            name = "percent"
        if "humanizepercentage" in inside.lower():
            return "93%"
        if "humanizeduration" in inside.lower():
            return "12m 4s"
        if name not in chosen:
            values = next(values for pattern, values in VALUES if re.search(pattern, name))
            chosen[name] = values[int(hashlib.sha256(f"{key}{name}".encode()).hexdigest(), 16) % len(values)]
        return chosen[name]

    text = re.sub(r"\{\{-?\s*`|`\s*-?\}\}", "", text)     # Helm around the placeholders of Prometheus
    for form in FORMS:
        text = re.sub(form, one, text, flags=re.S)
    return " ".join(re.sub(r"%[sdv]", "", text.replace("%%", "%")).replace("ENV_LABELS_ENV", "acme").split())
