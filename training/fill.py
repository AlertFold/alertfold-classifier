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
    "process": ["nginx", "postgres", "bash", "python3"],
    "cmdline": ["curl -s example.com", "cat /etc/shadow", "ls -la /root"],
    "lesser": ["3", "4"],
    "greater": ["7", "12"],
    "greatest": ["93", "120"],
    "older": ["2.8.0"],
    "oldest": ["1.9.3"],
    "newer": ["13.4.1"],
    "cluster": ["prod", "acme"],
    "volume persistentvolumeclaim pvc pool datastore bucket": ["data", "backups"],
    "type method action mode": ["default"],
    "bytes": ["812 MiB", "3.4 GiB"],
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
LOGIC = re.compile(r"^\s*((if|if_p|else|end|range|with|define|include|template|each)\b|/|#|!|\$\w+\s*:=)", re.I)


STATES = {"state": ["failed", "degraded", "unknown"], "condition": ["DiskPressure", "MemoryPressure"], "http": ["503", "500"]}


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


HIGH = re.compile(r"\b(high|above|exceed\w*|more than|over(?! ?(?:\d|the\b))|full|filling|too (much|many)|greater)\b", re.I)
LOW = re.compile(r"\b(low|below|less|fewer|free|remaining|left)\b", re.I)
HELM = re.compile(r"\{\{-?\s*`|`\s*-?\}\}")     # around the placeholders of Prometheus
# After a percentage: what it is of.
SAID = re.compile(r"\s?%?\s(?:of \w+ )?(?:is |are )?(?:(free|left|remaining|available|idle)|full|used|usage|in use)\b", re.I)


def after(key: str, name: str) -> list[str]:
    """What comes after each placeholder of an alert with this name."""
    key = HELM.sub("", key)
    return [key[found.end():] for form in FORMS for found in re.finditer(form, key, re.S) if named(found["n"].strip(" -`'\"")).lower() == name.lower()]


def percents(key: str, rests: list[str], of_a_limit: bool) -> list[str] | None:
    """Percentages that fit what the alert says: a high usage isn't 3%. None if it says nothing, or both."""
    said = next(filter(None, (SAID.match(rest) for rest in rests)), None)
    alert = re.sub(r"([a-z])([A-Z])", r"\1 \2", re.sub(r"\{[^{}]*\}", " ", key))
    high, low = (not said[1], bool(said[1])) if said else (bool(HIGH.search(alert)), bool(LOW.search(alert)))
    if high == low:
        return None
    return (["80", "75"] if of_a_limit else ["96", "98"]) if high else (["10", "15"] if of_a_limit else ["3", "4"])


MORE = r"above|over|exceed\w*|(?:more|greater|higher|larger|longer|older) than|>=?"
LESS = r"below|under|(?:less|fewer|lower|smaller|shorter) than|<=?"


def beyond(number: str, key: str, rests: list[str], turn: int = 0) -> str:
    """The number, or another one when it contradicts a limit that the alert says in the same unit: 180% is above 150%.

    A second value of the same name, with another turn, is another number.
    """
    # "3 and 4 nodes" are both nodes.
    rests = [re.sub(r"^(?:(?:\s(?:and|or|to)|,)\s\{\{[^{}]*\}\})+", "", rest) for rest in rests]
    unit = next((found[1] for rest in rests if (found := re.match(r"\s?(%|[A-Za-z]+\b)", rest)) and found[1].lower() not in ("of", "in", "for", "on", "is", "and", "or", "at", "to", "from")), None)
    if not unit:
        return number
    alert = re.sub(r"\{\{.*?\}\}", " ", HELM.sub("", key), flags=re.S)

    def limits(words):
        # "above the defined threshold of 600secs", but not "over the last 5 minutes". The title comes after a "/" in the key.
        found = re.findall(rf"(?:^|(?<=[\s(/]))(?:{words})\s*(?:(?!last\b|past\b|prior\b|previous\b)[a-z]+ ){{0,4}}(\d+(?:\.\d+)?)\s?{re.escape(unit)}(?![A-Za-z])", alert, re.I)
        return [float(limit) for limit in found]

    more, less = limits(MORE), limits(LESS)
    # "Only 3% free; CPU usage is above 90%": that limit is of something else.
    said = next(filter(None, (SAID.match(rest) for rest in rests)), None)
    if said and (more if said[1] else less):
        return number
    if more and not less and float(number) <= max(more):
        limit = max(more)
        # A part of something isn't more than all of it, and there are no 2.4 nodes.
        part = unit.lower() in ("%", "percent") and limit < 100
        return f"{limit + (100 - limit) * (turn + 1) / (turn + 2) if part else max(limit + 1, round(limit * 1.2)) + turn if limit.is_integer() else limit * (1.2 + turn / 10):.4g}" if limit < 1000 else f"{round(limit * 1.2) + turn}"
    if less and not more and float(number) >= min(less) > 0:
        limit = min(less)
        # Fewer than one node is none, but less than 1% or 1 GB can be 0.8.
        if limit == 1 and not re.match(r"(%|percent|[a-z][a-z]?|[kmgt]ib|(kilo|mega|giga|tera)?bytes?|(milli|micro)?sec(ond)?s?|min(ute)?s?|hours?|days?|weeks?|cores?)$", unit, re.I):
            return "0"
        return f"{max(min(limit - 1, round(limit * 0.8)) - turn, 0) if limit.is_integer() and limit > 1 else limit * 0.8 / (turn + 1):.6g}"
    return number


def positional(text: str) -> str:
    """The %s of Jsonnet, whose values are in another place: a limit or a time. After a word, it is something optional."""
    text = re.sub(r"(?<![^\s(])%[sd](?=%%)", "80", text)
    text = re.sub(r"((?:for|in) (?:at least|more than|less than) |period of time \()%s", r"\g<1>15m", text)
    return re.sub(r"((?:than|above|below|last|threshold (?:of|is)|[(>]) ?)%[sd](?!\w{3})", r"\g<1>10", text)


def one_branch(text: str) -> str:
    """What a template says when its first condition holds: {{ if a }}x{{ else }}y{{ end }} never says both."""
    tag = r"\{\{-?\s*(?:end|else|if|with|range)\b"
    block = re.compile(rf"\{{\{{-?\s*(if|with|range)\s+((?:(?!\}}\}}).)*?)\s*-?\}}\}}((?:(?!{tag}).)*)(\{{\{{-?\s*else\b"
                       r"(?:(?!\{\{-?\s*(?:end|if|with|range)\b).)*)\{\{-?\s*end\s*-?\}\}", re.S)

    whole = re.compile(rf"\{{\{{-?\s*(if|with|range)\s+((?:(?!\}}\}}).)*?)\s*-?\}}\}}((?:(?!{tag}).)*)\{{\{{-?\s*end\s*-?\}}\}}", re.S)

    def inside(found):
        # Inside of "with", the dot is its value.
        return re.sub(r"\{\{-?\s*\.\s*-?\}\}", lambda _: f"{{{{ {found[2]} }}}}", found[3]) if found[1] == "with" and "query" not in found[2] else found[3]

    def one(found):
        first = inside(found)
        # Some say nothing in the first one: the next that says something.
        others = re.split(r"\{\{-?\s*else\b(?:(?!\}\}).)*\}\}", found[4])
        return next((branch for branch in (first, *others) if branch.strip()), "")

    # From the inside to the outside. A block without an else only matters inside of one that has it.
    while (less := block.sub(one, text)) != text or (re.search(r"\{\{-?\s*else\b", text) and (less := whole.sub(inside, text)) != text):
        text = less
    return text


def queries(text: str) -> str:
    """The value of each query is another one: "3 of 7 OSDs are down". The same query always gives the same value."""
    known = {}

    def one(block):
        number = known.setdefault(block[2], len(known) + 2)     # the first is the value of the alert itself
        return block[1] + re.sub(r"\{\{-?\s*\.\s*\|\s*first\s*\|\s*value\b((?:(?!\}\}).)*)\}\}", lambda value: value[0] if re.search("humanize(Percentage|Duration|Timestamp)", value[1]) else f"{{{{ value_again{number} }}}}" + "%" * ("%%" in value[1]), block[3])

    text = re.sub(r"(\{\{-?\s*(?:with|range)\b((?:(?!\}\}).)*)\|\s*query\s*-?\}\})((?:(?!\{\{-?\s*end\b).)*)", one, text, flags=re.S)
    text = re.sub(r"\{\{-?\s*(?:with|range)\b(?:(?!\}\}).)*\|\s*query\s*-?\}\}|\{\{-?\s*end\s*-?\}\}", "", text)
    return re.sub(r"\{\{ value_again\d+ \}\} of \{\{ value_again\d+ \}\}", "{{ lesser }} of {{ greater }}", text)


def fill(text: str, key: str | None = "") -> str:
    """The same text and key always give the same values, and a name has the same value in all of it.

    The key is the source, the title and the summary, so that a percentage fits what they say.
    Without a key (None), it is the first value of each kind, to compare templates.
    """

    def one(match):
        inside = match["n"].strip(" -`'\"")
        if LOGIC.match(inside):
            return ""
        rest = match.string[match.end():]
        if "humanizepercentage" in inside.lower():
            rests = [f"%{text}" for text in [*after(key or "", named(inside)), rest]]
            number = (percents(key or "", rests, False) or ["93"])[0]
            return (number if limit(match[0], named(inside)) else beyond(number, key or "", rests)) + "%"
        if "humanizeduration" in inside.lower():
            return "12m 4s"
        name = "timestamp" if "humanizetimestamp" in inside.lower() else named(inside)
        if re.search(r"[a-z]For$|\.(for|window)$", inside.split("|")[0].strip()):
            name = "duration"
        some = values(name)
        # In Prometheus, the state of something is a label, and never a number. All of its places decide if it is a code of HTTP.
        if state := re.search(r"labels\.\w*(state|status|phase|condition)$", inside.split("|")[0].strip(), re.I):
            some = STATES["http" if state[1].lower() == "status" and "HTTP" in f"{key} {match.string}" and not any(re.match(r"\s*(state|phase|condition)\b", part) for part in [*after(key or "", name), *after(match.string, name)]) else state[1].lower().replace("phase", "state").replace("status", "state")]
        if limit(match[0], name) and some in (APPS, *(WORDS[w] for w in ("error", "database", "device", "node", "volume", "interface", "topic"))):
            some = WORDS["value"]
        percent = re.match(r"%(?![sdv]\b|\()", rest)     # not %s, which is another placeholder
        if percent and not some[0].isdigit():
            some = WORDS["percent"]
        if key is None:
            return some[0]
        rests = [*after(key, name), rest]     # a name has one value, so all of its places decide
        if some is WORDS["percent"] or (some is WORDS["value"] and any(re.match(r" ?%(?![sdv]\b|\()", rest) for rest in rests)):
            some = percents(key, rests, limit(match[0], name) or bool(re.search("threshold|limit", name, re.I))) or some
        # The labels of an alert are of the same server as its instance, and what is there again is another value.
        start, of, which = ("instance=", WORDS["instance"], "instance") if some is WORDS["labels"] else ("", some, name.lower())
        again = re.fullmatch(r"([a-z]\w*?)_again(\d+)", which)
        number = int(hashlib.sha256(f"{key}{again[1] if again else which}".encode()).hexdigest(), 16) + (int(again[2]) - 1 if again else 0)
        value = start + of[number % len(of)]
        return beyond(value, key, rests, int(again[2]) - 1 if again else 0) if of[0].isdigit() and of is not STATES["http"] and not limit(match[0], name) and "threshold" not in which else value

    text = re.sub(r"<%=\s*'([^']*)'\s*%>", r"\1", HELM.sub("", text))     # and a text inside of ERB
    text = re.sub(r'^\{\{-?\s*"((?:\\.|[^"\\])*)"\s*-?\}\}$', lambda whole: re.sub(r'\\(["\\])', r"\1", whole[1]), text.strip(), flags=re.S)
    # What it asks for can have a usual value, after an else.
    text = re.sub(r'\{\{-?\s*with\b(?:(?!\}\}).)*\|\s*query\s*-?\}\}(?:(?!\{\{-?\s*(?:end|if|with|range)\b).)*\{\{-?\s*else\s*-?\}\}(?:\s*\{\{-?\s*"([^"]*)"\s*-?\}\}\s*|([^{}]*))\{\{-?\s*end\s*-?\}\}', r"\1\2", text, flags=re.S)
    text = one_branch(text)
    text = queries(text)
    parts = "{{ lesser }} of {{ greater }}" in text
    text = positional(re.sub(r"(\)[sdf])%%s\b", r"\1", text))     # some rules write %s once too often
    for form in FORMS:
        text = re.sub(form, one, text, flags=re.S)
    if parts:     # and the percentage before them is theirs: "43% or 3 of 7"
        text = re.sub(r"[\d.]+%( or | \()(\d+) of (\d+)\b", lambda found: f"{round(100 * int(found[2]) / int(found[3]))}%{found[1]}{found[2]} of {found[3]}", text)
    return " ".join(re.sub(r"%%|%[sdv]\b", lambda m: "%" if m[0] == "%%" else "", text).replace("ENV_LABELS_ENV", "acme").split())


def unfilled(text: str) -> bool:
    """Whether a placeholder is left. Braces and $ of a command or of JSON are fine.

    Nobody can tell what regsub() and the expressions of Zabbix, {?...}, stand for, so they always count.
    """
    return bool(re.search(r"\.i?regsub\(|\[\[ ?\.|%[a-z]+\.[a-z]|%s\w|\{\{|\}\}|\{[$#%?]|\{\d+:|\$\{|<%|\[%key|%\(\w|\{[A-Za-z_][\w.]*\}", text)) or text.count("{") != text.count("}")
