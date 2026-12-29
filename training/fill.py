"""Fills the placeholders of rules and templates with the names of an invented company, Acme."""

import hashlib
import re

VALUES = {
    "namespace project tenant environment env": ["shop", "monitoring", "default"],
    "pod pods": ["shop-7d9f8-x2k4p", "billing-5c6b7-q8r2t"],
    "mount mountpoint path dir directory folder filesystem fs file": ["/", "/var", "/srv/data", "/srv/backup"],
    "device disk drive dev": ["sda", "sdb", "nvme0n1"],
    "interface if ifdescr ifalias nic": ["eth0", "eno1", "wg0"],
    "region zone location datacenter dc": ["eu-west-1", "eu-central-1"],
    "ip address addr": ["10.20.0.21", "10.20.0.31"],
    "url uri domain fqdn vhost endpoint website": ["example.com", "shop.example.com"],
    "database dat db schema keyspace": ["shop", "billing"],
    "topic queue channel stream": ["orders", "emails"],
    "host hosts instance node nodes server servers machine member broker resource entity target system peer hostsystem virtualmachine vcenter": [
        "edge-1", "app-1", "app-2", "db-1", "backup-1", "monitor-1"],
    "version release tag": ["2.8.0", "13.4.1"],
    "user username owner login account email": ["ana", "deploy"],
    "error errors err reason message msg exception stderr": ["connection timed out", "permission denied", "no space left on device"],
    "duration since age period interval window uptime elapsed time": ["12m", "3h", "2 days"],
    "date timestamp datetime": ["2026-12-01 04:12"],
    "percent percentage ratio utilization utilisation usage pct": ["93", "87"],
    "value lastvalue count number num total size threshold limit code index idx port slot minutes hours seconds days average avg rate"
    " max min sum current warning critical warn crit snmpvalue snmpindex latency ms length status state": ["3", "7", "12", "93"],
    "cluster": ["prod", "acme"],
    "volume persistentvolumeclaim pvc pool datastore bucket": ["data", "backups"],
    "type method action mode": ["default"],
    "labels": ["instance=app-1"],
}
WORDS = {word: values for words, values in VALUES.items() for word in words.split()}
APPS = ["shop", "checkout", "billing", "wiki", "mail", "grafana"]
# Each kind of placeholder, with what it holds in a group.
FORMS = [
    r"\$?\{\{-?(?P<n>.*?)-?\}\}",                      # Prometheus, Go templates, Handlebars
    r"<%=?(?P<n>.*?)%>",                               # ERB
    r"\$\{(?:label:)?(?P<n>[^}]*)\}",                  # Netdata
    r"%\((?P<n>\w+)\)[.\d]*[sdfgr]",                   # Python and Jsonnet
    r"\{[#$]?(?P<n>[A-Za-z][\w.:#$ ]*)\}\d?",          # Zabbix, Home Assistant
    r"\$(?P<n>[a-z_]\w*)",                             # not $PATH: that is a variable of the system
]
# In a macro of Zabbix, these tell a limit from a name like {$DATABASE}. Most of those that we don't know are limits too.
LIMITS = set("warn warning crit critical err error high low max min avg info disaster limit threshold trigger free used util rate alert alarm temperature".split())
LOGIC = re.compile(r"^\s*((if|else|end|range|with|define|include|template|each)\b|/|#|!|\$\w+\s*:=)", re.I)


def named(inside: str) -> str:
    """The name of what a placeholder holds, without the functions that it goes through."""
    for pattern in (r"labels\.(\w+)", r"labels\s+[\"'](\w+)", r"\$(\w+)", r"\(\s*[\"']([\w.]+)", r"(?<![\w])\.([A-Za-z_][\w.]*)", r"([A-Za-z_][\w.#]*)"):
        if found := re.search(pattern, inside.split("|")[0], re.I):
            return found[1]
    return "value"


def limit(placeholder: str, name: str) -> bool:
    """Whether it is a limit from the configuration, like alertsCriticalErrors in Jsonnet, or a macro of Zabbix like {$DISK.FREE.WARN}."""
    if placeholder.startswith("{$"):
        words = set(re.findall(r"[a-z]+", name.lower()))
        return bool(words & LIMITS) or values(name) is APPS and not re.search(r"name|sid$|srv$|site|scheme|community|comment", name, re.I)
    return bool(re.match(r"alerts[A-Z]\w*|\w*threshold", name))


def values(name: str) -> list[str]:
    """What can be there. The last word that we know decides: a disk_usage is a usage, and a db_host a host."""
    words = [w.lower() for w in re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+", name)]
    for word in reversed(words):
        for known in (word, word.removesuffix("name"), word.removesuffix("s")):
            if known in WORDS:
                return WORDS[known]
    return APPS


def fill(text: str, key: str | None = "") -> str:
    """The same text and key always give the same values, and a name has the same value in all of it.

    Without a key (None), it is the first value of each kind, to compare templates.
    """

    def one(match):
        inside = match["n"].strip(" -`'\"")
        if LOGIC.match(inside):
            return ""
        if "humanizepercentage" in inside.lower():
            return "93%"
        if "humanizeduration" in inside.lower():
            return "12m 4s"
        name = "timestamp" if "humanizetimestamp" in inside.lower() else named(inside)
        if re.search(r"[a-z]For$|\.(for|window)$", inside):
            name = "duration"
        some = values(name)
        if limit(match[0], name) and some in (APPS, *(WORDS[w] for w in ("error", "database", "device", "node", "volume", "interface", "topic"))):
            some = WORDS["value"]
        if match.string[match.end():match.end() + 1] == "%" and not some[0].isdigit():
            some = WORDS["percent"]
        if key is None:
            return some[0]
        return some[int(hashlib.sha256(f"{key}{name.lower()}".encode()).hexdigest(), 16) % len(some)]

    text = re.sub(r"\{\{-?\s*`|`\s*-?\}\}", "", text)     # Helm around the placeholders of Prometheus
    text = re.sub(r'^\{\{-?\s*"((?:\\.|[^"\\])*)"\s*-?\}\}$', r"\1", text.strip(), flags=re.S)
    text = re.sub(r"\{\{-?\s*with\b(?:(?!\}\}).)*\|\s*query\s*-?\}\}", "", text)     # what it asks: the value comes after it
    for form in FORMS:
        text = re.sub(form, one, text, flags=re.S)
    return " ".join(re.sub(r"%%|%[sdv]\b", lambda m: "%" if m[0] == "%%" else "", text).replace("ENV_LABELS_ENV", "acme").split())


def unfilled(text: str) -> bool:
    """Whether a placeholder is left. Braces and $ of a command or of JSON are fine.

    Nobody can tell what regsub() and the expressions of Zabbix, {?...}, stand for, so they always count.
    """
    return bool(re.search(r"\.i?regsub\(|\[\[ ?\.|%[a-z]+\.[a-z]|%s\w|\{\{|\}\}|\{[$#%?]|\{\d+:|\$\{|<%|\[%key|%\(\w|\{[A-Za-z_][\w.]*\}", text)) or text.count("{") != text.count("}")
