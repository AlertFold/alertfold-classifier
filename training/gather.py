"""Turns the raw sources into alerts, with a title and a summary: data/texts.jsonl

Reads what training/raw.py downloaded. Then it removes what isn't in English, what repeats and
what has no meaning, and marks as taken at most LIMIT texts of each source. Last, it adds the
formats of data/formats.toml and the alerts of data/written.toml. Nothing gets a label here: only
what we wrote says its kind.
"""

import ast
import csv
import hashlib
import html
import json
import re
from collections import Counter, defaultdict
from string import ascii_letters, digits

import yaml

from common import ROOT, only_to_test
from fill import APPS, WORDS, fill, unfilled, values
from formats import rows as formats
from raw import SOURCES, is_there, place, sources_version
from written import rows as our_own

LIMIT = 800
LENGTH = 320
csv.field_size_limit(10**9)
LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


def files(folder, *endings):
    return sorted(f for f in folder.rglob("*") if f.is_file() and f.name.endswith(endings))


# A text in quotes. YAML writes a single quote inside as two, and Jsonnet with a backslash.
DOUBLE = r'"(?:\\.|[^"\\])*"'
YAML = rf"(?:{DOUBLE}|'(?:''|[^'])*')"
JSONNET = rf"(?:{DOUBLE}|'(?:\\.|[^'\\])*')"


def unquote(text: str, jsonnet: bool) -> str:
    inside = text[1:-1]
    if text[0] == "'" and not jsonnet:
        return inside.replace("''", "'")
    return re.sub(r"\\([\"'\\nt])", lambda found: " " if found[1] in "nt" else found[1], inside)


def code(text: str) -> str:
    """Jsonnet without what its texts and comments say, with everything else in the same place."""
    def blank(match):
        # A text before a colon is the name of a field.
        return match[0] if re.search(r":$", match[0]) and match[0][0] in "'\"" else re.sub(r"[^\n]", " ", match[0])

    return re.sub(rf"\|\|\|.*?\|\|\||{JSONNET}(?:\s*:)?|//[^\n]*|#[^\n]*|/\*.*?\*/", blank, text, flags=re.S)


def value(block: str, *names: str, style: str = "yaml") -> str:
    """A field of a rule in a file that isn't valid YAML: a template (yaml), Jsonnet, or lines of NAME: TEXT (conf)."""
    jsonnet = style == "jsonnet"
    place = code(block) if jsonnet else block
    quoted = JSONNET if jsonnet else YAML
    colon = ":(?!:)" if jsonnet else ":"     # a field with :: is hidden
    for name in names:
        # In Jsonnet, several fields can be in one line.
        found = re.search(rf"^(?P<i>[ \t]*)(?P<item>- )?['\"]?{name}['\"]?[ \t]*{colon}(?P<v>)", place, re.M) or (
            jsonnet and re.search(rf"(?<=[{{,\s])(?P<i>)(?P<item>)['\"]?{name}['\"]?[ \t]*{colon}(?P<v>)", place))
        if not found:
            continue
        line, _, after = block[found.end():].partition("\n")
        text, rest = line.strip(), block[found.end():].lstrip()
        if jsonnet:
            # A text can be in parentheses, on the next line. Anything else without quotes is the name of a variable.
            rest = rest.lstrip("( \t\n")
            text = rest if rest.startswith(("'", '"', "|||")) else ""
            if not text:
                continue
        inside = further(after.split("\n"), len(found["i"]) + len(found["item"] or ""))
        if jsonnet and text.startswith("|||"):
            text = rest[3:].partition("|||")[0]
        elif not text or (style == "yaml" and re.match(r"[|>][-+]?\d?(\s|$)", text)):
            text = " ".join(inside)
        elif text[0] in "'\"" and style != "conf":
            # Jsonnet joins texts with +.
            parts = re.match(quoted + (rf"(?:\s*\+\s*{quoted})*" if jsonnet else ""), rest)
            text = "".join(unquote(m[0], jsonnet) for m in re.finditer(quoted, parts[0])) if parts else text.strip("'\", ")
        elif style == "conf" and re.fullmatch(quoted, text):
            text = unquote(text, jsonnet)
        elif style == "yaml":
            # A text without quotes goes on in the next lines that are further to the right.
            text = " ".join([text, *inside])
        if text.strip():
            return text.strip()
    return ""


def further(lines: list[str], indent: int) -> list[str]:
    """The first lines that are further to the right than indent."""
    inside = []
    for line in lines:
        if line.strip() and len(line) - len(line.lstrip()) <= indent:
            break
        inside.append(line.strip())
    return inside


def items(text: str) -> list[str]:
    """Each item of a YAML list with an alert, from its dash to the next line that isn't inside."""
    lines, starts = text.split("\n"), []
    for number, line in enumerate(lines):
        if not re.match(r"\s*(- )?['\"]?alert['\"]?\s*:", line):
            continue
        start = number
        indent = len(line) - len(line.lstrip())
        while start >= 0 and not (re.match(r"\s*- ", lines[start]) and len(lines[start]) - len(lines[start].lstrip()) < indent + (start == number)):
            start -= 1
        if start >= 0:
            starts.append(start)
    found = []
    for start, following in zip(starts, [*starts[1:], len(lines)]):
        dash = len(lines[start]) - len(lines[start].lstrip())
        end = start + 1
        while end < following and (not lines[end].strip() or lines[end].lstrip().startswith("{{") or len(lines[end]) - len(lines[end].lstrip()) > dash):
            end += 1
        # The dash is part of the indentation, so that the fields are all in one column.
        found.append("\n".join([lines[start].replace("- ", "  ", 1), *lines[start + 1:end]]))
    return found


def objects(text: str) -> list[str]:
    """Each object of Jsonnet with an alert as its own field, without the objects inside but annotations."""
    blank = code(text)
    opened, found = [], []
    for match in re.finditer(r"[{}]|(?<=[{,\s])['\"]?alert['\"]?\s*:(?!:)", blank):
        if match[0] == "{":
            opened.append([match.start(), False])
        elif match[0] == "}":
            if opened:
                start, alert = opened.pop()
                if alert:
                    found.append(text[start:match.end()])
        elif opened:
            opened[-1][1] = True
    return found


def rules(node):
    """Every rule with an alert in what a YAML file holds."""
    if isinstance(node, dict):
        if isinstance(node.get("alert"), str):
            yield node
        else:
            for inside in node.values():
                yield from rules(inside)
    elif isinstance(node, list):
        for inside in node:
            yield from rules(inside)


def rule_texts(name: str, text: str):
    """The name, the summary and the description of each alert in a file of rules."""
    if name.endswith(("sonnet", "libsonnet")):
        for block in objects(text):
            yield value(block, "alert", style="jsonnet"), value(block, "summary", style="jsonnet"), value(block, "description", "message", style="jsonnet")
        return
    # In a page of documentation, the rules are in blocks of code.
    parts = re.findall(r"^```\w*\n(.*?)^```", text, re.M | re.S) if name.endswith(".md") else [text]
    for part in parts:
        try:
            for rule in rules(list(yaml.load_all(part, LOADER))):
                notes = rule.get("annotations")
                notes = notes if isinstance(notes, dict) else {}
                yield rule["alert"], str(notes.get("summary") or ""), str(notes.get("description") or notes.get("message") or "")
        except yaml.YAMLError:
            for block in items(part):
                yield value(block, "alert"), value(block, "summary"), value(block, "description", "message")


def prometheus(folder):
    for file in files(folder, ".yaml", ".yml", ".alerts", ".tpl", ".libsonnet", ".jsonnet", ".md"):
        for name, summary, description in rule_texts(file.name, file.read_text(errors="ignore")):
            yield name, summary or description
            if summary and description:
                yield summary, description


def netdata(folder):
    for file in files(folder, ".conf"):
        for block in re.split(r"^(?=\s*(?:template|alarm):)", file.read_text(errors="ignore").replace("\\\n", " "), flags=re.M)[1:]:
            yield value(block, "summary", style="conf"), value(block, "info", style="conf")


def parameters(text: str) -> str:
    """Marks $1 to $9 as placeholders that can't be filled: in Zabbix they are parameters, elsewhere they can be prices."""
    return re.sub(r"\$([1-9])\b", r"{?\1}", text)


def zabbix(folder):
    def triggers(node):
        if isinstance(node, dict):
            for name, inside in node.items():
                if name in ("triggers", "trigger_prototypes"):
                    for trigger in inside or []:
                        yield parameters(str(trigger.get("name", ""))), parameters(str(trigger.get("description", "")))
                else:
                    yield from triggers(inside)
        elif isinstance(node, list):
            for inside in node:
                yield from triggers(inside)

    for file in files(folder, ".yaml"):
        try:
            yield from triggers(yaml.load(file.read_text(errors="ignore"), LOADER))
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


def message(node: ast.expr) -> str:
    """A text in Python, with the values that it puts inside as placeholders."""
    if isinstance(node, ast.Constant):
        return str(node.value)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return message(node.left) + message(node.right)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod) and isinstance(node.left, ast.Constant) and isinstance(node.left.value, str):
        given = node.right.elts if isinstance(node.right, ast.Tuple) else [node.right]
        return written(str(node.left.value), [ast.unparse(part) for part in given])
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "format" and isinstance(node.func.value, ast.Constant) and isinstance(node.func.value.value, str):
        given = [ast.unparse(part) for part in node.args]
        left = iter(given)

        def field(match):
            if match[1] is None:
                return match[0][0]     # {{ and }} are one of them
            name = re.split(r"[:!]", match[1])[0] or next(left, "value")
            return placeholder(given[int(name)] if name.isdigit() and int(name) < len(given) else name)

        return re.sub(r"\{\{|\}\}|\{([^{}]*)\}", field, node.func.value.value)
    if not isinstance(node, ast.JoinedStr):
        return "{{ value }}"
    text = ""
    for part in node.values:
        if isinstance(part, ast.Constant):
            # "3" and not "3 days", when the unit is in the text.
            text = re.sub(r"\{\{ [\w.]+ \}\}$", "{{ count }}", text) if re.match(r" (day|hour|minute|month)s?\b", part.value) else text
            text += part.value
        else:
            called = [n.func for n in ast.walk(part.value) if isinstance(n, ast.Call)]
            named = [ast.unparse(n) for n in ast.walk(part.value) if isinstance(n, (ast.Attribute, ast.Name)) and n not in called]
            counts = isinstance(part.value, ast.Call) and ast.unparse(part.value.func) == "len"
            text += "{{ " + ("count" if counts or not named else re.sub(r"[^\w.].*", "", named[0]) or "value") + " }}"
    return text


def says(text: str) -> bool:
    """Whether a message has words of its own, and not only values: some come whole from a function."""
    return len(re.findall(r"[A-Za-z]{2,}", re.sub(r"\{\{.*?\}\}", " ", text))) > 1


def failures(body: list[ast.stmt]) -> list[str]:
    """The message of each report of Prowler that ends with the status FAIL, in the order of the code.

    It follows each way through the code. A way is the status and the last message. What it says with
    the status PASS isn't the message of a later FAIL.
    """
    start, found = {(None, None)}, {}

    def end(ways):
        found.update({(said.lineno, said.col_offset): said for status, said in ways if status == "FAIL" and said})

    def follow(body, ways, jumps):
        here = None     # the message of this block that still waits for its status
        for step in body:
            target = step.targets[0] if isinstance(step, ast.Assign) else None
            if isinstance(target, ast.Name) and target.id.endswith("report"):
                end(ways)
                ways = start
            elif isinstance(target, ast.Attribute) and target.attr == "status":
                status = step.value.value if isinstance(step.value, ast.Constant) else "?"
                ways = {(status, said if before in (None, status) or (said and said is here) else False) for before, said in ways}
                here = None
            elif isinstance(target, ast.Attribute) and target.attr == "status_extended":
                ways, here = {(status, step.value) for status, _ in ways}, step.value
            elif isinstance(step, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                end(follow(step.body, start, set()))
            elif isinstance(step, ast.If):
                # A PASS that became a FAIL: after "if failed_containers:", the else is for the ones that didn't.
                other = ways - {("FAIL", False)} if isinstance(step.test, ast.Name) else ways
                if ast.unparse(step.test).endswith(".status == 'FAIL'"):
                    other = {way for way in ways if way[0] != "FAIL"}
                    ways = ways - other
                ways = follow(step.body, ways, jumps) | follow(step.orelse, other, jumps)
            elif isinstance(step, (ast.For, ast.While)):
                left = set()     # with break or continue
                ways = ways | follow(step.body, ways, left) | left
                ways = follow(step.orelse, ways, jumps) | left
            elif isinstance(step, ast.With):
                ways = follow(step.body, ways, jumps)
            elif isinstance(step, ast.Try):
                before, ways = ways, follow(step.body, ways, jumps)
                ways = follow(step.orelse, ways, jumps).union(*(follow(h.body, before, jumps) for h in step.handlers))
                ways = follow(step.finalbody, ways, jumps)
            elif isinstance(step, ast.Match):
                ways = ways.union(*(follow(case.body, ways, jumps) for case in step.cases))
            elif isinstance(step, (ast.Break, ast.Continue)):
                jumps |= ways
                return set()
            elif isinstance(step, (ast.Return, ast.Raise)):
                end(ways)
                return set()
        return ways

    end(follow(body, start, set()))
    return [message(found[place]) for place in sorted(found)]


def prowler(folder):
    """What each check says when it fails. Its title is how it should be, and that isn't an alert."""
    for file in files(folder, ".py"):
        about = file.with_name(file.stem + ".metadata.json")
        if about.exists():
            risk = json.loads(about.read_text()).get("Risk", "")
            for text in failures(ast.parse(file.read_text()).body):
                if says(text):
                    yield text, risk


def kics(folder):
    for file in files(folder, "metadata.json"):
        if "openAPI" in file.parts:     # how the documentation of an API is written
            continue
        about = json.loads(file.read_text())
        yield about.get("queryName", ""), about.get("descriptionText", "")


# Words of a title that is how a setting should be. That isn't an alert.
WANTED = re.compile(r"^(ensure|enable|disabl(e|ing)|disallow|do not|delete|manage|prevent|protecting|reduce|restrict|send|verify)\b|^no (plaintext|sensitive|unauthorized|wildcard)\b"
                    r"|\b(should|must|ensure|validate)\b|\buses (the )?latest\b", re.I)


def trivy(folder):
    for file in files(folder, ".rego"):
        lines = [line[2:] for line in file.read_text().split("# METADATA\n", 1)[-1].split("\npackage ")[0].split("\n") if line.startswith("# ")]
        try:
            about = yaml.load("\n".join(lines), LOADER)
        except yaml.YAMLError:
            continue
        if isinstance(about, dict) and not WANTED.search(str(about.get("title"))):
            yield str(about.get("title") or ""), str(about.get("description") or "")


# A text of Go in quotes, or between `.
GO = r'"(?:\\.|[^"\\\n])*"|`[^`]*`'
# And a single letter, like '}': it opens and closes nothing.
LETTER = rf"{GO}|'(?:\\[^\n][^'\n]*|[^'\\\n])'"


def arguments(text: str) -> list[str]:
    """What is between the parentheses at the start of a text of Go, by its commas."""
    parts, depth, last = [], 0, 1
    for found in re.finditer(rf"{LETTER}|//[^\n]*|[()\[\]{{}},]", text):
        sign = found[0]
        if sign in "([{":
            depth += 1
        elif sign in ")]}":
            depth -= 1
        if (sign == "," and depth == 1) or depth == 0:
            parts.append(text[last:found.start()].strip())
            last = found.end()
        if depth == 0:
            break
    return parts


def closes(text: str) -> int:
    """Where the first parenthesis of a text of Go closes. 0 if it doesn't."""
    depth = 0
    for found in re.finditer(rf"{LETTER}|[()]", text):
        depth += {"(": 1, ")": -1}.get(found[0], 0)
        if depth == 0 and found[0] == ")":
            return found.end()
    return 0


def go_text(node: str, names: dict[str, str]) -> str:
    """The text that an expression of Go gives, with a placeholder for each value. Empty if it isn't in the code."""
    node = node.strip()
    if call := re.match(r"(fmt\.Sprintf|string)\(", node):
        # Empty if something comes after it.
        given = arguments(node[call.end() - 1:]) if closes(node) == len(node) else []
        return "" if not given else written(go_text(given[0], names), given[1:]) if call[1] != "string" else go_text(given[0], names)
    pieces = [piece for piece in re.split(rf"({GO})|\+", node) if piece and piece.strip()]
    # A text that another function gets, like in errors.New("full"), isn't a part of ours.
    if any(piece[0] in '"`' for piece in pieces) and all(piece[0] in '"`' or piece.count("(") == piece.count(")") for piece in pieces):
        text = "".join(piece[1:-1].replace('\\"', '"') if piece[0] in '"`' else placeholder(piece) for piece in pieces)
        # The start of a word after a value: the value is a text that we don't know, with a space at its end.
        return "" if re.search(r"\}\}[A-Za-z]", text) else text
    return names.get(node, "") if re.fullmatch(r"[\w.]+", node) else ""


# What the last word of an expression gives, when its name doesn't say it.
MEANS = {"getMessage": "error", "friendlyBytes": "bytes", "cerr": "error", "lerr": "error", "rerr": "error", "Format": "timestamp", "Round": "duration", "dur": "duration", "delay": "duration", "len": "count", "int64": "count"}


def placeholder(node: str) -> str:
    """pod.Name is a pod, and err.Error() an error."""
    words = [word for word in re.findall(r"[A-Za-z_]\w*", re.sub(r"\([^()]*\)", "", node)) if word not in ("Name", "Namespace", "String", "Error", "GetName", "Spec", "Status", "ObjectMeta",
                                                                                                                        "getName", "getNamespace", "getMetadata", "getSpec", "getStatus")]
    # What Kubernetes does: up, and then from less to more, and create.
    if found := re.search(r"\b(scalingOperation|verb)\b", node):
        return {"scalingOperation": "up", "verb": "Create" if "Title" in node else "create"}[found[1]]
    words[-1:] = [MEANS.get(word, word) for word in words[-1:]]
    return "{{ " + (words[-1] if words else "error" if "Error" in node else "value") + " }}"


ONE = r"\{\{ (\w+) \}\}"
# Two values, where the first has to be the smaller one or the larger one.
SMALLER = re.compile(rf"\b(?:expand|increas|grow|scaled up|rais|(?<!down)(?<!un)upgrad)[^{{}}]*(?:{ONE}[^{{}}]*?){{0,3}}?\bfrom {ONE} (?:to|->) {ONE}|{ONE}[^{{}}]{{0,25}}\b(?:less than|lower than|smaller than|behind)\b[^{{}}]{{0,45}}{ONE}"
                     r"|\{\{ (count\w*) \}\}(?:/| of | out of )\{\{ (count\w*) \}\}", re.I)
LARGER = re.compile(rf"\b(?:shrink|decreas|downgrad|lowered|reduc|scaled down|deactivate)[^{{}}]*(?:{ONE}[^{{}}]*?){{0,3}}?{ONE} (?:to|->) {ONE}"
                    rf"|{ONE}[^{{}}]{{0,25}}\b(?:larger than|greater than|higher than|exceeds|past|ahead of)\b[^{{}}]{{0,45}}{ONE}|\bexpected {ONE}[^{{}}]{{0,15}}\bonly\b[^{{}}]{{0,15}}{ONE}", re.I)


NEWER = re.compile(rf"{ONE}[^{{}}]{{0,25}}\bnewer than\b[^{{}}]{{0,45}}{ONE}", re.I)


def ranked(pairs: set[tuple[str, str]]) -> dict[str, int]:
    """The place of each name, from pairs of a smaller and a larger one. Larger than all of them if the pairs contradict each other."""
    ranks = {name: 0 for pair in sorted(pairs) for name in pair}
    for _ in ranks:
        for less, more in sorted(pairs):
            ranks[more] = max(ranks[more], ranks[less] + 1)
    return ranks


def in_order(text: str) -> str:
    """Names that keep the values in the order that the text says: "expanded from {{ lesser }} to {{ greater }}"."""
    # All the pairs first, so that a value of two of them keeps its place in both.
    pairs = set()
    for order in (SMALLER, LARGER):
        for found in order.finditer(text):
            one, two = [name for name in found.groups() if name][-2:]
            if one != two and values(one)[0].isdigit() and values(two)[0].isdigit():
                pairs.add((one, two) if order is SMALLER else (two, one))
    ranks = ranked(pairs)
    levels = [[name for name in ranks if ranks[name] == level] for level in range(3)]
    # Each level has two values. What needs more, or contradicts itself, stays as it is.
    if max(ranks.values(), default=0) < 3 and all(len(level) < 3 for level in levels):
        new = {name: level + "_again2" * number for level, names in zip(("lesser", "greater", "greatest"), levels) for number, name in enumerate(names)}
        text = re.sub(ONE, lambda name: f"{{{{ {new.get(name[1], name[1])} }}}}", text)
    # The first version of each comparison is the new one.
    versions = ranked({found.groups() for found in NEWER.finditer(text) if all(values(name) is WORDS["version"] for name in found.groups())})
    if versions and max(versions.values()) < 3:
        age = ("newer", "older", "oldest")
        text = re.sub(ONE, lambda name: f"{{{{ {age[versions.get(name[1], 1)]} }}}}" if values(name[1]) is WORDS["version"] else name[0], text)
    # From a number to a number, and from a pod to a pod.
    if found := re.search(rf"\bfrom {ONE} (?:to|->) {ONE}", text):
        numbers = [name for name in found.groups() if values(name)[0].isdigit()]
        others = [name for name in found.groups() if name not in numbers]
        one, two = found.groups()
        # The name of the second says that it isn't the first: "from {{ local_path }} to {{ remote_path }}".
        if one == two:
            return text[:found.start()] + found[0][::-1].replace(f"{{{{ {two} }}}}"[::-1], f"{{{{ {two}_again2 }}}}"[::-1], 1)[::-1] + text[found.end():]
        if values(one) is values(two) and f"{{{{ {one}_again2 }}}}" not in text:
            return text.replace(f"{{{{ {two} }}}}", f"{{{{ {one}_again2 }}}}")
        # Only here: what comes later can be a number of attempts.
        old, new = "", ""
        if numbers and others and values(others[0]) is APPS:
            old, new = others[0], "count_again2" if "_again" in numbers[0] else f"{numbers[0]}_again2"
        elif numbers and others and values(others[0]) is not WORDS["error"]:
            old, new = numbers[0], f"{others[0]}_again2"
        if old:
            text = text[:found.start()] + found[0].replace(f"{{{{ {old} }}}}", f"{{{{ {new} }}}}") + text[found.end():]
    text = re.sub(rf"{ONE}(?= is (?:less(?: than)? zero|negative)\b)", "-1", text)
    return text


def written(text: str, given: list[str]) -> str:
    """A format like "Created pod %s" with the names of its values."""
    left, known, chosen = iter(given), {}, {}

    def one(sign):
        if sign[0] == "%%":     # before an s it stays: fill() takes %s for a value
            return "%%" if re.match(r"[sdv]\b", text[sign.end():]) else "%"
        if sign[0] == "%v%s":     # the second is a detail that can be empty
            value = next(left, "value")
            next(left, None)
            return placeholder(value)
        value = next(left, "value")
        name = "{{ count }}" if sign[1] == "d" else placeholder(value)
        # "took %.3fs" has its unit, and "after %s" can be an error or a number of attempts.
        words = f"{name} {value}".replace("_", " ")
        if sign[1] != "d" and re.search(r"\b(took|after) $", text[:sign.start()]) and not re.search(r"\b(err(or)?s?|\w+Err(or)?|reason|msg|message|ctx|cause)\b", words, re.I):
            name = "{{ count }}" if re.match(r" ?([mnuµ]?s|sec(ond)?s?|min(ute)?s?|hours?|days?|[kmgt]?i?b|bytes)\b| (attempt|retr|tri|block|failure|error|message|request)", text[sign.end():], re.I) or re.search(r"count|attempts|retries|tries\b", name, re.I) else "{{ duration }}"
        # An argument has one name in all of its places, and what they say about it decides: that it is a time, or a number.
        if value in given:
            chosen[value] = name = max(chosen.get(value, name), name, key=lambda some: ("{{ duration }}", "{{ count }}").index(some) if some in ("{{ duration }}", "{{ count }}") else -1)
        # "from 3 to 12", and not the same value for two different ones.
        same = known.setdefault(name, {})
        number = same.setdefault(value, len(same) + 1)
        return name if number == 1 else name.replace(" }}", f"_again{number} }}}}")

    # The first time only to choose the names.
    re.sub(r"%v%s|%%|%[-+#0-9.]*([a-zA-Z])", one, text)
    left, known = iter(given), {}
    return in_order(re.sub(r"%v%s|%%|%[-+#0-9.]*([a-zA-Z])", one, text).replace("}}{{", "}} {{"))


def calls(names: str, code: str):
    """The calls of these functions in a code of Go or Java, but not the ones inside of a text."""
    return (found for found in re.finditer(rf"{LETTER}|{names}\(", code) if found[0][0] not in "\"`'")


def of_a_value(code: str, start: int, inside: bool) -> bool:
    """Whether this brace opens a value like Pod{Name: "a"}, and not a block. Inside of one, {{A: 1}, {B: 2}} are values too."""
    if re.match(r"[\w\]}]", code[start - 1:start]):
        # In "if bad{" it is a block: there, Go wants a value in parentheses, except for one like []string{"a"}.
        line = re.sub(LETTER, "", code[code.rfind("\n", 0, start) + 1:start])
        # Such a value that is already closed is not where the block before this one ends.
        line = re.sub(r"(\([^(){}]{0,200}|\][\w.*]{0,200})\{[^{}]{0,200}\}", r"\1", line)
        header = line[max(line.rfind(sign) for sign in "{}") + 1:]
        return not re.search(r"(?:^|;)\s*(if|for|switch|select|else|func)\b", header) or header.count("(") > header.count(")") or bool(re.search(r"\][\w.*]*$|\b(struct|interface)$", header))
    before = start - 1
    while before > 0 and code[before].isspace():
        before -= 1
    return inside and code[before] in "{,:"


def assigned(before: str, shared: dict[str, str]) -> dict[str, str]:
    """The last text of each variable at the end of a piece of Go. Empty if the code doesn't say it.

    What a block declares ends with it. What it changes stays.
    """
    # In one line, what a long text says doesn't look like code.
    before = re.sub(GO, lambda text: text[0].replace("\n", " "), before)
    # What an if declares before its condition is there in its else too, but not what its blocks declare.
    scopes, following, chain, is_value = [{}], {}, [], []
    for found in re.finditer(rf"{LETTER}|[{{}}]|(?:^|(?<=[{{}};]))([\w, \t]+)([+:]?)=(?!=)", before, re.M):
        if found[0] == "{":
            is_value.append(of_a_value(before, found.start(), bool(is_value) and is_value[-1]))
            if is_value[-1]:
                continue
            chain.append(following)
            scopes += [dict(following), {}]
            following = {}
        elif found[0] == "}":
            if is_value and is_value.pop():
                continue
            scopes = scopes[:-2] or [{}]
            declared = chain.pop() if chain else {}
            following = declared if re.match(r"\s*else\b", before[found.end():]) else {}
        elif found[1] and found[1].strip():
            rest = before[found.end():].lstrip(" \t")
            # The values of Sprintf can be in the next lines. An if has its condition after the value, and a block in one line its end.
            whole = closes(rest) if rest.startswith("fmt.Sprintf(") else 0
            value = rest[:whole] if whole and not rest[whole:].lstrip().startswith("+") else re.match(rf"(?:{LETTER}|\{{[^{{}}\n]*\}}|\+\s*\n\s*|[^;\"`{{}}\n])*", rest)[0]
            left = [part.split() for part in found[1].split(",") if part.strip()]
            text = go_text(value, shared) if len(left) == 1 else ""
            new = found[2] == ":" or left[0][0] == "var"
            inside = following if left[0][0] in ("if", "for", "switch", "else") else scopes[-1]
            # "var message string" has its type at the end.
            for name in (name for words in left if (name := words[1] if words[0] == "var" and len(words) > 1 else words[-1])[0].islower()):
                scope = inside if new else next((scope for scope in reversed(scopes) if name in scope), inside)
                scope[name] = text if found[2] != "+" else scope[name] + text if text and scope.get(name) else ""
    return {name: text for scope in scopes for name, text in scope.items()}


def without_comments(code: str) -> str:
    """Go or Java without the comments, but with what looks like one inside of a text."""
    return re.sub(rf"({GO}|'(?:\\.|[^'\\\n])+')|//[^\n]*|/\*.*?\*/", lambda part: part[1] or " ", code, flags=re.S)


def go_files(folder) -> dict:
    """The code of each file, without the comments."""
    return {file: without_comments(file.read_text())
            for file in files(folder, ".go") if not file.name.endswith("_test.go") and "vendor" not in file.parts}


def pigsty(folder):
    """Its descriptions are only the numbers and a link."""
    for title, summary in prometheus(folder):
        if title and " " not in title:
            yield title, summary


# Of what a program only informs about, we take the work that finished. The rest is mostly what it's about to do.
DONE = re.compile(r"\b(success(ful(ly)?)?|succeeded|complete[d]?|finished|upgraded|updated to|installed|restored|renewed|rotated|promoted|recovered|migrated|resized|rolled back|reboot(ed|ing)|cordoned|"
                  r"drained|pruned|verified|new version|up.to.date|expir(ed|es|ing)|approv\w+|required|deprecated|no longer supported)\b", re.I)
# And of what it warns about, what other sources have few of: the logs of large programs are mostly errors.
RARE = re.compile(r"\b(backup|snapshot|restore|archiv|job|task|migration|deploy|upgrad|roll(ing)? ?(out|back)|failover|replica|quorum|standby|degraded|out of sync|heartbeat|stale|not report|no data|expir|deprecat|no longer supported|reboot|restart)", re.I)


def logs(folder, names=r"\.(?:\w*Warnf|\w*Errorf|\w*Warn|Error|warn|error)"):
    """What a server warns about in its log: a format with its values, or a text and the error."""
    codes = go_files(folder)
    # Some packages, which are the files of one folder, have a warn() of their own that takes a format, without the f in its name.
    own = defaultdict(set)
    for file, code in codes.items():
        own[file.parent].update(re.findall(r"^func (?:\([^)\n]*\) )?(\w+)\(format string, \w+ \.\.\.", code, re.M))
    for file, code in codes.items():
        for call in calls(r"(?<!\bfmt)(?<!\berrors)" + names, code):
            given = arguments(code[call.end() - 1:])
            if not given or not re.match(GO, given[0]):
                continue
            text = go_text(given[0], {})
            text = written(text, given[1:]) if call[0].endswith("f(") or call[0][1:-1] in own[file.parent] else text + ": {{ error }}" * any(part.startswith("zap.Error(") for part in given[1:])
            if says(text):
                yield re.sub(r"""['"`](\{\{ \w+ \}\})['"`]""", r"\1", text.strip()), ""


def renamed(before: str, words: str, name: str, text: str, known: dict | None = None, after: str = "") -> str:
    """With this name for the placeholders that have one of these whole words in theirs, and are between these: "path" has no "at"."""
    known = {} if known is None else known

    def one(value):
        parts = re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+", value[2])
        if not any(re.fullmatch(words, part, re.I) for part in parts):
            return value[0]
        # Two values with the same new name aren't the same value. Those that have it already keep their number.
        same = known.setdefault(name, {found[0]: int(found[1] or 1) for found in re.finditer(rf"\b{name}(?:_again(\d+))?\b(?= \}}\}})", text)})
        number = same.setdefault(value[2], max(same.values(), default=0) + 1)
        new = f"{name}_again{number}" if number > 1 else name
        same[new] = number
        return f"{value[1]}{{{{ {new} }}}}"

    return re.sub(rf"(?i)({before})\{{\{{ (\w+) \}}\}}{after}", one, text)


TIME = r"\w*time(?:out)?|elapsed|interval|duration|delay|age|period|ttl"


def fitting(text: str) -> str:
    """With names for the values that say what they are only by the words around them, like "expired at %s"."""
    known = {}
    # "after %d seconds" has its unit already.
    text = renamed("", r"\w+", "count", text, known, r"(?= ?(?:[mnuµ]s|secs?|seconds?|mins?|minutes?|hours?|days?|times)\b)")
    text = renamed("", TIME, "count", text, known, r"(?=s\b)")
    text = renamed(r"\b(?:at|until|since|on|expir\w+:?|now:|(?:start|end|begin|stop)\w* time:?) ", r"\w*time(?:stamp)?|date|at|expir\w*|until|now|value|unix", "timestamp", text, known)
    text = renamed(r"\b(?:after|in|within|took|for) ", TIME, "duration", text, known)
    return renamed("", r"(?!ac|dis)\w*counts?|num|numbers?|totals?|size|redundancy|attempts?|retries|\w*code|ports?|index", "count", text, known)


def go(folder):
    """What a program of Go reports to Kubernetes, warns about, and says that it finished."""
    yield from events(folder)
    yield from ((fitting(title), summary) for title, summary in logs(folder) if RARE.search(title))
    for title, summary in logs(folder, r"\.(?:Infof|Info|Noticef?|Printf|Successf?|info)"):
        # What it removes because it expired is its own cleaning, and nobody has to do anything.
        if DONE.search(title) and not re.search(r"clean|remov|delet|purg|evict", title, re.I):
            yield fitting(title), summary


# Something that happened to a cluster, and not a mistake in its settings or a step inside of it.
HAPPENED = re.compile("|".join((
    r"\b(lost|los(es|ing)|regain|gained|no longer|without|(has )?no) .{0,30}\b(quorum|leader(ship)?|master|primary|majority)\b|quorum .{0,20}\b(lost|reached|regained|not|dissolved|present)",
    r"\b(node|broker|server|replica|standby|primary|master|follower|slave|datanode|peer|member|we|this|it|i)\b.{0,40}\b(is|was|has been|been|became|becomes?|becoming|now) (\w+ )?(elected|promoted|demoted|dead|unhealthy|unreachable|down|lost|stale|behind|lagging|disconnected|out of sync|the (new )?(leader|master|primary))",
    r"under.?replicated|split.?brain|\bfail(ing|ed)? ?over (to|from|of|started|completed|has|is|in progress|succe)|\bfailover\b.{0,30}\b(start|complet|succe|trigger|timed out|abort|won|detected)|\belection\b.{0,30}\b(won|lost|timed out|timeout|complet|expired|fail)",
    r"(replica|replication|follower|slave|standby|mirror)\b.{0,40}\b(lag|behind|broken|stopped|lost|disconnected|terminated|missing|dead|fall)|(connection|contact) (with|to) .{0,15}\b(master|primary|leader|replica|standby|follower)\b.{0,15}\b(lost|closed|broken)|(insufficient|not enough|fewer|too few) .{0,25}\b(replicas|nodes|bookies|members|copies)",
    r"(missed|no|without|lost|late|overdue|expired|not (received|sent|seen|heard)|haven't \w+)( \w+){0,3} heartbeats?|heartbeats? .{0,25}\b(expired|timed out|timeout|missed|lost|too old|not received|overdue)|not (heard|received|reported|responded)\b.{0,40}\b(for|since|in|within|from)\b|(is|are|become|became|marked|as|to) (dead|stale)\b|rebuil(d|t|ding) .{0,20}(complet|finish|start)",
)), re.I)
INSIDE = re.compile(r"(?:^(?:failed to|could not|cannot|can't|unable to|invalid|skip|ignor|unknown|parse|usage))|(?:\b(?:option|setting|configur\w+|argument|parameter|parse|syntax|--\w+|\.conf)\b)", re.I)
JAVA = r"\b(?:LOG|LOGGER|log|logger|\w*[lL]og(?:ger)?)\.(?:warn|error|info|warning)"
# The functions of these programs, and of PostgreSQL its macros.
C = r"\b(?:serverLog|log_printf|LOGSYS_\w+|log_\w+|gf_log|gf_msg\w*|gf_smsg|proxy_\w+|errmsg\w*|elog|LogAndNotifyMessage)"


def of_c(text: str, given: list[str]) -> tuple[str, list[str]]:
    """A format of C as written() reads them, and its values without the lengths that each * takes."""
    given, number = list(given), 0

    def one(sign):
        nonlocal number
        if not sign[1]:     # %%
            return sign[0]
        del given[number:number + sign[0].count("*")]
        number += 1
        return "%d" if sign[1] in "diuxX" else "%v"

    return re.sub(r"%%|%[-+#\d.*]*(?:ll|l|z|h|j)?([a-zA-Z])", one, text), given


def cluster(folder):
    """What a program with several members says when they change, in Java or C."""
    for file in files(folder, ".java", ".c", ".cpp"):
        code = without_comments(file.read_text(errors="ignore"))
        for call in calls(JAVA if file.suffix == ".java" else C, code):
            given = arguments(code[call.end() - 1:call.end() + 3000])
            which = next((n for n, part in enumerate(given[:6]) if part.startswith('"')), None)
            # A text with a value in the middle, like "node " + name, or with a macro of C, isn't complete.
            if which is None or re.sub(r'"(?:[^"\\]|\\.)*"|[\s+]' if file.suffix == ".java" else r'"(?:[^"\\]|\\.)*"|\s', "", given[which]):
                continue
            text = "".join(re.findall(r'"((?:[^"\\]|\\.)*)"', given[which])).replace('\\"', '"').replace("\\n", " ")
            # In Java a % is only a sign.
            text, values = (text.replace("%", "%%").replace("{}", "%v"), given[which + 1:]) if file.suffix == ".java" else of_c(text, given[which + 1:])
            text = " ".join(fitting(written(text, values)).split())
            if says(text) and HAPPENED.search(text) and not INSIDE.search(text):
                yield re.sub(r"""['"`\[](\{\{ \w+ \}\})['"`\]]""", r"\1", text), ""


# What the values of OpenBMC are, by what is before and after each one. The first that fits.
BMC = [(re.compile(before + "$"), re.compile(after), value) for before, after, value in (
    ("(?i)version ", "", "{{ version }}"), ("(?i)(user|account)\\w* ", "", "{{ user }}"), ("serial number ", "", "ACME0142"), ("DIMM=", "", "A1"), ("Mode=", "", "Mirroring"),
    ("Error=", "", "0"), ("(?:Socket|Channel|Rank|Pair|Domain|Valid|Bus|Device|Function|Sensor Bus)[=:] ?", "", "1"), ("MUX Address: ", "", "0x70"),
    ("Power supply ", "", "PSU1"), ("fan ", "", "Fan 1"), ("Service ", "", "bmcweb.service"), ("(?i)code ?=? ", "", "0x13"), ("password attempted on ", "", "SSH"), ("uploaded to ", "", "/images"),
    ("(?:Power|Efficiency|power): ", "", "PSU"), ("asserted: ", "", "DIMM A1"), ("connected ", "", "over USB"), ("", " sensor crossed", "CPU1 Temp"), ("", " LAN", "eth0"), ("", " firmware", "BIOS"),
    ("", " (?:over temperature|Voltage Regulator)", "CPU1"), ("", r" %\d with serial", "Power supply"), ("", " with serial", "PSU1"), ("^", " (?:inserted|removed)", "Fan 3"))]
# How a sensor reads that crossed its threshold: which one, and to where.
READS = {("high", "high"): ("93", "90"), ("high", "low"): ("88", "90"), ("low", "low"): ("4", "5"), ("low", "high"): ("6", "5")}
REASONS = ["watchdog timeout", "image verification failed", "checksum mismatch", "authentication failure"]


def openbmc(folder):
    """The messages of the controller of a server: a name, and a text with its values by number. The registry says which are numbers."""
    code = (folder / "redfish-core/include/registries/openbmc_message_registry.hpp").read_text()
    part = r'"(?:[^"\\]|\\.)*"\s*'
    for name, text, types in re.findall(rf'MessageEntry\{{\s*"(\w+)",\s*\{{\s*(?:{part})+,\s*((?:{part})+),\s*"\w+",\s*\d+,\s*\{{([^}}]*)\}}', code):
        text = "".join(re.findall(r'"((?:[^"\\]|\\.)*)"', text))
        types = re.findall(r'"(\w+)"', types)
        crossed = re.search(r"(high|low) threshold going (high|low)", text)

        def one(sign, text=text, types=types, crossed=crossed, name=name):
            before, after = text[:sign.start()], text[sign.end():]
            if crossed and before.endswith(("Reading=", "Threshold=")):
                return READS[crossed[1], crossed[2]][before.endswith("Threshold=")]
            known = next((value for first, then, value in BMC if first.search(before) and then.match(after)), None)
            text_value = int(sign[1]) > len(types) or types[int(sign[1]) - 1] == "string"
            return known or (REASONS[len(name) % len(REASONS)] if text_value else "{{ count }}")

        yield name, re.sub(r"%(\d)", one, text)


# Of the thousands of messages of devices, the ones that other sources have few of.
FEW = re.compile(r"redundan|fail(ed)? ?over|switch ?over|take ?over|give ?back|quorum|standby|hot ?spare|heart ?beat|stale|no (data|response)|not (respond|receiv)|expir|(comm\w*|contact|connection|agent|peer|link to \w+) ?(is )?(lost|failure|timeout)|lost ?(comm|contact)|mirror ?(broken|fail)|out ?of ?sync", re.I)
STARLINGX = {"hostname": "app-1", "host_name": "app-1", "host name": "app-1", "instance_name": "shop", "tenant_name": "ana", "tenant": "ana", "reason_text": "no space left on device", "if-name": "eth0"}


def starlingx(folder):
    for event in yaml.safe_load((folder / "fm-doc/fm_doc/events.yaml").read_text()).values():
        said = event.get("Description")
        # One text, one for each severity, or several with an OR between them.
        for text in (said if isinstance(said, list) else said.values() if isinstance(said, dict) else re.split(r"\n\s*OR\s*\n", str(said or ""))):
            text = re.sub(r"\[, reason = [^\]]*\]{1,2}|<by [^|]*\|[^>]*>|\n *(?:CRITICAL|MAJOR|MINOR) *@.*", "", str(text), flags=re.S)
            text = re.sub(r"<([^<>]+)>", lambda value: STARLINGX.get(value[1].lower(), "{{ " + re.sub(r"\W+", "_", value[1]) + " }}"), text)
            if says(text) and "x%" not in text:
                yield in_order(" ".join(text.split())), ""


def without_name(text: str) -> str:
    """What is before "name=" at the end of a text. Without the sign it is a word of a sentence, and stays, like the one in "failure: "."""
    text = text.rstrip()
    return text[:-1].rstrip().rstrip(ascii_letters + digits + "_.-") if text.endswith("=") else text.removesuffix(":")


def opennms(folder):
    """Its own line about each message of a device. The long description comes from who made the device, so it stays out."""
    for file in files(folder, ".xml"):
        for text in re.findall(r"<logmsg[^>]*>(.*?)</logmsg>", file.read_text(errors="ignore"), re.S):
            text = re.sub(r"<[^>]*>", " ", html.unescape(re.sub(r"<!\[CDATA\[|\]\]>", "", text)))
            # Without the values, that are numbers of parameters here, and without the name before each one.
            *before, rest = re.split(r"%[^%\s]+%", text)
            text = " ".join(" ".join([*map(without_name, before), rest]).split()).strip(" .,;:-")
            if FEW.search(text):
                yield text, ""


def juniper(folder):
    for file in files(folder, ".rule"):
        for text in re.findall(r'message "([^"]+)"', file.read_text(errors="ignore")):
            if FEW.search(text):
                yield fitting(re.sub(r"\$([\w-]+)", lambda value: "{{ " + value[1].replace("-", "_") + " }}", text)), ""


def proxmox_ha(folder):
    for file in files(folder, ".pm"):
        for text in re.findall(r"""->log\(\s*['"]\w+['"],\s*"((?:[^"\\]|\\.)+)\"""", file.read_text()):
            text = re.sub(r"\$[@!]", "{{ error }}", text.replace("\\n", " ").replace('\\"', '"'))
            text = re.sub(r"\$(?:self->\{)?(\w+)\}?", lambda value: {"node": "{{ node }}", "sid": "vm:101", "nodename": "{{ node }}"}.get(value[1], "{{ " + value[1] + " }}"), text)
            if says(text) and "{" not in re.sub(r"\{\{ \w+ \}\}", "", text) and "->" not in text and text.count("(") == text.count(")"):
                yield " ".join(text.split()), ""


TRANSLATED = ("_", "_LW", "_LE", "_LI")     # the functions of Python around a text that can be in other languages


def python_text(node, given: list) -> str:
    """The text of an expression of Python, with a placeholder for each value. Empty if it isn't in the code."""
    known = {}

    def name(value, number=False) -> str:
        """Its name. src.name and dst.name are two values, so the second has a number."""
        said = "{{ count }}" if number or isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id in ("len", "sum") else last(value)
        same = known.setdefault(said, {})
        which = same.setdefault(ast.unparse(value) if isinstance(value, ast.AST) else f"value {len(same)}", len(same) + 1)
        return said if which == 1 else said.replace(" }}", f"_again{which} }}}}")

    def last(value) -> str:
        if isinstance(value, ast.Call):
            return last(value.args[0]) if value.args and isinstance(value.func, ast.Name) else last(value.func)
        word = getattr(value, "attr", None) or getattr(value, "id", None) or (value.slice.value if isinstance(value, ast.Subscript) and isinstance(getattr(value.slice, "value", None), str) else "value")
        return "{{ " + {"e": "error", "ex": "error", "exc": "error", "err": "error"}.get(word, re.sub(r"\W", "_", word)) + " }}"

    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Attribute) and node.func.attr == "format":
            values = iter(node.args)
            named = {word.arg: word.value for word in node.keywords} | {str(n): value for n, value in enumerate(node.args)}
            said = node.func.value
            if isinstance(said, ast.Call) and said.args and isinstance(said.func, ast.Name) and said.func.id in TRANSLATED:
                said = said.args[0]
            # A % is only a sign here, and {{ is one brace.
            if not isinstance(said, ast.Constant) or not isinstance(said.value, str):
                return ""
            return re.sub(r"\{\{|\}\}|\{([^}]*)\}", lambda m: m[0][0] if m[1] is None else name(named[word]) if (word := re.match(r"\w*", m[1])[0]) in named else name(next(values, None)), said.value)
        return python_text(node.args[0], given) if node.args and isinstance(node.func, ast.Name) and node.func.id in TRANSLATED else ""
    if isinstance(node, ast.JoinedStr):
        return "".join(part.value if isinstance(part, ast.Constant) else name(part.value) for part in node.values)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
        return python_text(node.left, node.right.elts if isinstance(node.right, ast.Tuple) else [node.right])
    if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
        return ""
    values = iter(given)

    def one(sign):
        if sign[2] == "%":
            return "%"
        value = ast.Name(sign[1]) if sign[1] else next(values, None)
        return name(value, sign[2] in "di")

    return re.sub(r"%(?:\((\w+)\))?[-+ #\d.]*([srdifxg%])", one, node.value)


def python(folder):
    """What a program of Python says in its log: what it finished, and of its warnings what other sources have few of."""
    for file in files(folder, ".py"):
        if {"tests", "test", "testing", "example_dags"} & set(file.relative_to(folder).parts):
            continue
        try:
            tree = ast.parse(file.read_text())
        except (SyntaxError, UnicodeDecodeError):     # a template, or Python 2
            continue
        for call in ast.walk(tree):
            if isinstance(call, ast.Call) and call.args and isinstance(call.func, ast.Attribute) and re.search(r"log", ast.unparse(call.func.value), re.I):
                level = call.func.attr
                if level in ("warning", "warn", "error", "critical", "exception", "info"):
                    text = " ".join(python_text(call.args[0], call.args[1:]).split())
                    if says(text) and (DONE if level == "info" else RARE).search(text):
                        yield in_order(fitting(re.sub(r"""['"`](\{\{ \w+ \}\})['"`]""", r"\1", text))), ""


def strimzi(folder):
    """Its rules, and what its operator warns about: in its log, and in the state of a cluster."""
    yield from prometheus(folder)
    for file in files(folder, ".java"):
        code = without_comments(file.read_text())
        for call in calls(r"(?:LOGGER\.(?:warn|error)(?:Cr|Op)|buildWarningCondition)", code):
            given = arguments(code[call.end() - 1:])
            state = call[0].startswith("build")
            texts = [go_text(part, {}) for part in given]
            message = next((n for n, text in enumerate(texts) if text and (n or not state)), None)
            if message is None or not says(texts[message]):
                continue
            # Both have only {}, so a %s is text: it stays one after written() and fill().
            text = texts[message].replace("%", "%%")
            text = written(text.replace("{}", "%s"), given[message + 1:])
            yield (texts[0], text) if state and texts[0] else (text, "")


def events(folder):
    """What a program reports to Kubernetes, from the calls in its code: a reason and a message."""
    found = go_files(folder)
    # The names of the reasons start with a capital, and belong to a package: the files of one folder.
    packages = {}
    for file, code in found.items():
        packages.setdefault(file.parent.relative_to(folder).as_posix(), {}).update(re.findall(r'^\s*(?:const\s+|var\s+)?([A-Z]\w*)(?:\s+[\w.]+)?\s*=\s*"([^"\n]+)"', code, re.M))
    for file, code in found.items():
        shared = dict(packages[file.parent.relative_to(folder).as_posix()])
        imports = "\n".join(one or many for one, many in re.findall(r"^import\s+(?:([^(\n]+)|\(([^)]*)\))", code, re.M))
        for alias, path in re.findall(r'^\s*(?:(\w+)\s+)?"([\w./-]+)"', imports, re.M):
            if package := max((name for name in packages if f"/{path}".endswith(f"/{name}")), key=len, default=None):
                shared |= {f"{alias or path.rsplit('/', 1)[-1]}.{name}": text for name, text in packages[package].items()}
        for call in calls(r"\.(?:Annotated)?(?:Event|Warn|Normal)f?", code):
            given = arguments(code[call.end() - 1:])
            kind = next((n for n, part in enumerate(given) if re.search(r'EventType(Normal|Warning)|EventOptions\{|^"(Normal|Warning)"$', part)), None)
            if kind is None:
                continue
            # A message can be a variable: its last value before the call, in the same function.
            names = shared | assigned(code[max(code.rfind("\nfunc ", 0, call.start()), 0):call.start()], shared)
            option = re.search(r"EventReason:\s*([^,}]+)", given[kind])
            texts = [go_text(part, names) for part in given[kind + 1:]]
            # The first is the reason, which can have several words too.
            some = [n for n, text in enumerate(texts) if " " in text or "%" in text]
            message = next((n for n in some if n or option), None)
            if message is None and some:     # the message can be one word, or a value that we don't know: then the reason says it
                message = 1 if texts[1:2] and texts[1] else 0
            if message is None:
                continue
            reason = go_text(option[1], names) if option else next((text for text in texts[:message] if text), "")
            text = re.sub(r"""['"`](\{\{ \w+ \}\})['"`]""", r"\1", written(texts[message], given[kind + 2 + message:]) if call[0].endswith("f(") else texts[message])
            # The values that we fill in don't fit what these say about them.
            if (says(text) or "{" not in text and says(f"{reason} {text}")) and not re.search("mismatching|below required", text, re.I):
                yield (reason, text) if re.search(r"[A-Za-z]{3}", reason) and "{" not in reason else (text, "")


def firewall(folder):
    """The message of each rule of the OWASP CRS. The ones that only count the points of other rules have placeholders."""
    for file in files(folder, ".conf"):
        for text in re.findall(r"msg:'([^']+)'", file.read_text()):
            if "%{" not in text:
                yield text, ""


ADDRESS = WORDS["ip"][0]
# What the names of ntopng's values mean, for fill.py. The ones about more than a limit are together, so that they fit.
NTOPNG = {"attacker": "198.51.100.77", "victim": "app-1", "entity": "app-2", "host": "app-2", "ip": ADDRESS, "numeric_ip": ADDRESS, "device": "edge-1", "port": "443", "iface": "eth0",
          "num_victims": "14", "domains": "37", "proto": "SMB", "l7_proto": "SMB", "service": "dns", "mac": "02:42:0a:14:00:15", "op": ">", "threshold_sign": ">", "value": "214", "threshold": "100",
          "value_cli": "214", "dyn_threshold_cli": "100", "value_srv": "160", "dyn_threshold_srv": "100", "ratio": "64", "score": "180", "attack": "SYN", "url": ""}


def ntopng(folder):
    """What a network monitor sends, from its English texts."""
    code = (folder / "scripts/locales/en.lua").read_text()
    for section in ("alert_messages", "alerts_dashboard", "flow_risk"):
        for name, text in re.findall(r'^    \["(\w+)"\] = "((?:[^"\\]|\\.)*)"', code.split(f'\n  ["{section}"] = {{\n', 1)[1].split("\n  }", 1)[0], re.M):
            # The explanation of a check, and the words of its page, aren't what it sends.
            if re.search(r"(?<!alert)_descr$|_description$|title$|_help$", name) or re.match(r"Trigger|Checks? |Enable|Do you|Please|Detects", text):
                continue
            text = re.sub(r"<[^>]*>", "", text.replace('\\"', '"').replace("%%", "%")).replace("&gt;", ">").replace("&lt;", "<")
            text = re.sub(r"%\{(\w+)\}", lambda value: NTOPNG.get(value[1], value[0]), text)
            if "%{" not in text and len(text.split()) > 2:
                yield " ".join(text.split()), ""


def phpids(folder):
    for rule in json.loads((folder / "lib/IDS/default_filter.json").read_text())["filters"]["filter"]:
        yield rule["description"], ""


def naxsi(folder):
    for file in files(folder, ".rules"):
        for text in re.findall(r'^[^#\n]*"msg:([^"]+)"', file.read_text(), re.M):
            # It has also copied rules of the OWASP CRS, that we take from there.
            if len(text.split()) > 2 and "CRS" not in text:
                yield text, ""


def zeek(folder):
    for file in files(folder, ".zeek"):
        code = file.read_text()
        for call in re.finditer(r"\b(?:msg|message)\s*=\s*fmt\(", code):
            given = arguments(code[call.end() - 1:])
            if given and re.fullmatch(r'"(?:[^"\\]|\\.)*"', given[0]):
                text = re.sub(r"%[\d.]*([a-zA-Z])", lambda sign: "%d" if sign[1] in "dfx" else "%v", given[0][1:-1].replace('\\"', '"'))
                text = written(text, given[1:])
                # Two phrases of its message about checksums, and not an address.
                text = text.replace("{{ packet_src }}", "interface is likely receiving").replace("{{ bad_checksum_msg }}", "TCP")
                text = renamed("", r"src|orig|scanner|attacker\w*", "attacker", fitting(text)).replace("{{ attacker }}", "198.51.100.77")
                if says(text):
                    yield text, ""


# Fields of an event that Falco puts inside of a sentence.
FIELDS = {"%fd.name": "{{ file }}", "%proc.name": "{{ process }}", "%proc.pname": "{{ process }}", "%proc.aname": "{{ process }}", "%proc.cmdline": "{{ cmdline }}"}


def falco(folder):
    """The name of each rule, and the start of its message: the rest are the fields of the event."""
    for file in files(folder, ".yaml"):
        for rule in yaml.load(file.read_text(), LOADER):
            if isinstance(rule, dict) and "rule" in rule and "output" in rule:
                yield rule["rule"], re.sub(r"(%[a-z]+\.[\w.]*\w)(?:\[\d+\])?", lambda field: FIELDS.get(field[1], "{{ value }}"), re.split(r" \((?=[^()]*%[a-z]+\.)", rule["output"].split(" | ")[0])[0])


def percona(folder):
    """The short name and the message of each template. What to do about it comes after an empty line."""
    for file in files(folder, ".yml"):
        for template in yaml.load(file.read_text(), LOADER)["templates"]:
            notes = template["annotations"]
            usual = {given["name"].strip(): str(given["value"]) for given in template.get("params") or [] if given.get("value") is not None}
            summary, description = (re.sub(r"\[\[-?\s*\.(\w+)\s*-?\]\]", lambda name: usual.get(name[1], name[0]), notes.get(name, "")) for name in ("summary", "description"))
            description = description.split("\n\n")[0]
            # Whether something is so: the alert always comes with a 1.
            if re.search(r"==\s*bool\b", str(template.get("expr"))):
                summary, description = (re.sub(r"\{\{-?\s*\$value\s*-?\}\}", "1", text) for text in (summary, description))
            yield template["summary"], description
            yield summary, description


def librenms(folder):
    for rule in json.loads((folder / "resources/definitions/alert_rules.json").read_text()):
        yield rule["name"], rule.get("notes") or ""


def sonarr(folder):
    for name, text in json.loads((folder / "src/NzbDrone.Core/Localization/Core/en.json").read_text()).items():
        if "HealthCheck" in name and says(text):
            # Its older texts only number their values.
            yield re.sub(r"(?<=folder: )\{\{ \w+ \}\}", "{{ path }}", named(text)), ""


def nextcloud(folder):
    for file in sorted((folder / "apps/settings/lib/SetupChecks").glob("*.php")):
        text = file.read_text()
        name = re.search(r"function getName\(\)[^{]*\{\s*return \$this->l10n->t\('([^']+)'", text)
        for said in re.findall(r"->t\(\s*'((?:[^'\\]|\\.)+)'", text.split("function run(")[-1]) if name else ():
            # Without its value, "PHP %1$s is deprecated" or "between {start} and {end}" says too little.
            if not re.search(r"%|\{\w+\}", said) and len(said.split()) > 3:
                yield name[1], said.replace("\\'", "'")


def ports(folder):
    for entry in re.split(r"^\d{8}:\n", (folder / "UPDATING").read_text(errors="ignore"), flags=re.M)[1:]:
        head, _, text = entry.partition("\n\n")
        who = re.search(r"AFFECTS:\s*(.+?)(?=\n\s*AUTHOR|\Z)", head, re.S)
        # The first paragraph says what changed or what to do. The others are mostly commands.
        if who and (said := " ".join(text.split("\n\n")[0].split())):
            yield " ".join(who[1].split()), Prose(re.sub(r"\$\{?(PREFIX|LOCALBASE)\}?", "/usr/local", said))
    # Why a program was removed: some, or there would be few of the notes above among those that we take.
    gone = {}
    for line in (folder / "MOVED").read_text().splitlines():
        port, _, _, why = (line.split("|") + ["", "", ""])[:4]
        if ENDED.search(why) and len(why.split()) > 3:
            gone.setdefault(same("", why), (port, why))
    yield from sorted(gone.values(), key=lambda row: hashlib.sha256(" ".join(row).encode()).hexdigest())[:400]


ENDED = re.compile(r"\beol|end.of.(life|support)|support (has )?(end|ceas)|(un|not |no longer )(maintain|support)|deprecat|abandon|obsolete|discontinu|dead upstream|archived", re.I)
# Of the notes about a new version, the ones for who runs the program: what to do, what changed its version, and what ends.
FOR_ADMINS = re.compile(r"\b(must|should|have to|needs? to|please|required?|manual\w*|migrat\w+|recommended|before upgrading|(updated|upgraded|bumped) (to|from))\b|" + ENDED.pattern, re.I)


class Prose(str):
    """What somebody wrote for people. It has no placeholders: a $out or {id} is part of it."""


def plain(text: str) -> Prose:
    """A note without the signs of Markdown and reStructuredText."""
    # "sites.<name>.port" is an option, and <name> not a tag.
    text = re.sub(r"(?<=[./-])<([\w-]+)>|<([\w-]+)>(?=[./-]\w)", lambda part: part[1] or part[2], html.unescape(text))
    # NixOS fills in the text of these links.
    text = re.sub(r"\[\]\(#opt-([^)\s]+)\)", r"\1", text)
    text = re.sub(r"(?<!\$)\{\w+\}(?=`)|:[\w:]+:(?=`)|\[\]\([^)]*\)", "", re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text))
    return Prose(" ".join(re.sub(r"[`*]+_*|\\(?=[#_\[\]<>])", "", re.sub(r"`([^`<]+)<[^>`]*>`_*", lambda link: link[1].rstrip(), text)).split()))


def notes(texts):
    for text in map(plain, texts):
        if 5 <= len(text.split()) and len(text) <= 400 and not text.endswith(":") and FOR_ADMINS.search(text):
            yield text, ""


def openstack(folder):
    """What its teams tell who upgrades, and for some projects what the program writes in its log."""
    for file in files(folder / "releasenotes", ".yaml"):
        found = yaml.safe_load(file.read_text()) or {}
        for part in ("upgrade", "deprecations", "critical"):
            said = found.get(part) or []
            # The first paragraph. The others are examples and details.
            yield from notes(re.split(r"\n\s*\n|::", text)[0] for text in ([said] if isinstance(said, str) else said) if isinstance(text, str))
    yield from python(folder)


def nixos(folder):
    for file in files(folder, ".md"):
        yield from notes(found[1] for found in re.finditer(r"^- (.*(?:\n  .*\S.*)*)", file.read_text(), re.M))


def linuxserver(folder):
    """What changed in each image, which its users see after an update."""
    for file in files(folder, ".md"):
        for text in re.findall(r"^\* \*\*[\d.]+:?\*\*:?(.+)", file.read_text(), re.M):
            # Two sentences: the rest are details.
            said = " ".join(re.split(r"(?<=[.!?])\s+(?=[A-Z])", plain(text.strip().removeprefix("-")))[:2])
            if len(said.split()) > 3 and not re.search(r"initial release|deprecat", said, re.I):
                yield file.stem.removeprefix("docker-") + " updated", Prose(said)


def hive(folder):
    """The reasons that it finds in the log of an installation that failed, and what it says itself."""
    text = (folder / "config/configmaps/install-log-regexes-configmap.yaml").read_text()
    for reason, message in re.findall(r"installFailingReason: *(\S+)\n\s*installFailingMessage: *(.+)", text):
        yield reason, message.strip("\"' ")
    yield from go(folder)


def releases(license: str):
    """What the feed of a project sends when there is a new version."""
    def read(_):
        for row in map(json.loads, (ROOT / "data/raw/release-notes.jsonl").read_text().splitlines()):
            if row["license"] == license and not only_to_test(row["repo"]):
                name = row["repo"].split("/")[1]
                yield row["tag"] if name.lower() in row["tag"].lower() else f"{name} {row['tag']}", Prose(row["text"])
    return read


def release_sources() -> list[dict]:
    """One for each license, because each text has the one of its project."""
    found = {json.loads(line)["license"] for line in (ROOT / "data/raw/release-notes.jsonl").read_text().splitlines()}
    return [{"name": "release-notes", "group": "Updates", "use": "alerts", "license": license, "read": releases(license)} for license in sorted(found)]


def wordpress(folder):
    text = (folder / "wp-admin/includes/class-wp-site-health.php").read_text()
    # Only the results: the names of the checks are labels too, but have no status.
    for said in re.findall(r"\$result\['label'\] += __\( '((?:[^'\\]|\\.)+)'|'label' +=> __\( '((?:[^'\\]|\\.)+)' \),\s*'status'", text):
        said = said[0] or said[1]
        yield said.replace("\\'", "'"), ""


# Values that only make sense together.
TOGETHER = {"space": "10 GB", "ipversion": "4", "free": "12 GB", "free_percent": "8", "total": "150 GB", "available": "0.3 GB", "available_percent": "8", "recommended": "512 MB", "this_ver": "v74", "latest_ver": "v75", "status": "down"}


# The totals of the memory: the one above is of a disk.
TOTALS = {"diagnosis_ram": "4 GB", "diagnosis_swap_notsomuch": "256 MB", "diagnosis_swap_ok": "2 GB"}


def named(text: str, total: str = TOGETHER["total"]) -> str:
    """The placeholders of a text like "{app} upgraded", for fill.py."""
    text = text.replace("IPv{failed}", "IPv6").replace("IPv{passed}", "IPv4")
    return re.sub(r"\{(\w+)\}", lambda name: (TOGETHER | {"total": total}).get(name[1]) or "{{ " + name[1] + " }}", text)


RESULTS = ("success", "succeeded", "failed", "failure", "upgraded", "updated", "created", "removed", "deleted", "renewed", "complete", "completed", "done",
           "started", "stopped", "enabled", "disabled", "required")
# What the daily check says about itself.
NOT_FOUND = ("_details", "_description", "_ignored_issues", "_cache_still_valid", "_no_cache", "_cant_run_because_of_dep")


def yunohost(folder):
    texts = json.loads((folder / "locales/en.json").read_text())
    for name, text in texts.items():
        # The results of its work, and what its daily check finds. The others are for its own pages.
        found = not name.endswith(NOT_FOUND) if name.startswith("diagnosis_") else name.endswith(RESULTS)
        if found and says(text):
            total = next((size for start, size in TOTALS.items() if name.startswith(start)), TOGETHER["total"])
            yield named(text, total), named(texts.get(f"{name}_details", ""), total)


# What is there and what should be there are never the same.
MAIL = {"PRIMARY_HOSTNAME": "box.example.com", "PUBLIC_IP": "203.0.113.10", "my_ips": "203.0.113.10", "expected": "203.0.113.10", "correct_ip": "203.0.113.10", "lookupaddress": "203.0.113.10",
        "ip": "203.0.113.77", "ns_ips": "203.0.113.77", "value": "203.0.113.77", "PUBLIC_IPV6": "2001:db8::10", "existing_rdns_v4": "host-10.example.net", "existing_rdns_v6": "host-6.example.net",
        "domain": "example.com", "correct_ns": "ns1.box.example.com; ns2.box.example.com", "existing_ns": "ns1.example.net; ns2.example.net", "ns": "ns2.example.net",
        "mx": "10 mail.example.net", "recommended_mx": "10 box.example.com", "tlsa25": "3 1 1 8cb0fc6c527506a0", "tlsa25_expected": "3 1 1 4f3a1d0b9c2e7758",
        "SOARecord": "2026122902", "SOASecondary": "2026122801", "rtype": "A", "lookuptype": "IPv4", "zen": "127.0.0.2", "dbl": "127.0.1.2"}


def mail_server(folder):
    for node in ast.walk(ast.parse((folder / "management/status_checks.py").read_text())):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in ("print_ok", "print_warning", "print_error") and node.args and says(text := message(node.args[0])):
            yield re.sub(r"\{\{ (\w+) \}\}", lambda name: (TOGETHER | MAIL).get(name[1], name[0]), text), ""


def discourse(folder):
    for text in yaml.load((folder / "config/locales/server.en.yml").read_text(), LOADER)["en"]["dashboard"]["problem"].values():
        text = text["other"] if isinstance(text, dict) else text
        yield named(re.sub(r"\{\{setting:(\w+)\}\}", r"\1", text).replace("%{", "{")), ""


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


def both(folder):
    yield from prometheus(folder)
    yield from events(folder)


OTHERS = {
    "netdata/netdata": netdata, "zabbix/community-templates": zabbix, "DataDog/integrations-core": datadog,
    "Azure/azure-monitor-baseline-alerts": fields("name", "description", "alerts.yaml"),
    "newrelic/newrelic-quickstarts": fields("name", "description", ".yml", ".yaml"),
    "Azure/Azure-Sentinel": fields("name", "description", ".yaml"), "splunk/security_content": fields("name", "description", ".yml"),
    "panther-labs/panther-analysis": fields("DisplayName", "Description", ".yml"), "crowdsecurity/hub": crowdsec,
    "chainguard-dev/osquery-defense-kit": osquery, "truenas/middleware": truenas, "home-assistant/core": home_assistant,
    "systemd/systemd": systemd, "status-pages": table("incidents.csv", "title", "vendor"),
    "world-outages-ledger": table("events.csv", "title", "provider"), "cve": cve,
    "prowler-cloud/prowler": prowler, "Checkmarx/kics": kics, "aquasecurity/trivy-checks": trivy, "coreruleset/coreruleset": firewall, "librenms/librenms": librenms, "falcosecurity/rules": falco, "percona/pmm": percona,
    "strimzi/strimzi-kafka-operator": strimzi, "nats-io/nats-server": logs, "pgsty/pigsty": pigsty, "etcd-io/etcd": logs, "Sonarr/Sonarr": sonarr, "Radarr/Radarr": sonarr, "Lidarr/Lidarr": sonarr, "Prowlarr/Prowlarr": sonarr, "Readarr/Readarr": sonarr, "freebsd/freebsd-ports": ports, "NixOS/nixpkgs": nixos, "openbmc/bmcweb": openbmc, "starlingx/fault": starlingx, "OpenNMS/opennms": opennms, "Juniper/healthbot-rules": juniper, "proxmox/pve-ha-manager": proxmox_ha, "ntop/ntopng": ntopng, "PHPIDS/PHPIDS": phpids, "wargio/naxsi": naxsi, "zeek/zeek": zeek,
    **dict.fromkeys(("apache/kafka", "apache/zookeeper", "apache/cassandra", "apache/hbase", "apache/hadoop", "apache/ozone", "apache/druid", "apache/pinot", "apache/rocketmq", "apache/bookkeeper", "apache/doris", "valkey-io/valkey", "corosync/corosync", "EnterpriseDB/repmgr", "hapostgres/pg_auto_failover", "sysown/proxysql", "postgres/postgres", "gluster/glusterfs"), cluster),
    "linuxserver/docker-documentation": linuxserver, "openshift/hive": hive, "saltstack/salt": python, "blakeblackshear/frigate": python, "freeipa/freeipa": python,
    **dict.fromkeys(("cilium/cilium", "rancher/rancher", "operator-framework/operator-lifecycle-manager", "kubernetes-sigs/cluster-api"), go),
    "apache/airflow": python, "EnterpriseDB/barman": python,
    **dict.fromkeys(("seaweedfs/seaweedfs", "kubevirt/kubevirt", "velero-io/velero", "argoproj/argo-cd", "goharbor/harbor", "kubernetes-csi/external-snapshotter", "vitessio/vitess", "k3s-io/k3s"), go),
    **{f"openstack/{name}": openstack for name in ("cinder", "nova", "neutron", "keystone", "glance", "ironic", "octavia", "manila", "kolla-ansible", "openstack-ansible")}, "nextcloud/server": nextcloud, "WordPress/WordPress": wordpress,
    "YunoHost/yunohost": yunohost, "mail-in-a-box/mailinabox": mail_server, "discourse/discourse": discourse, "cloudnative-pg/cloudnative-pg": both,
}


# Words that are never English, by how they start. One is enough: many titles are only two or three words.
FOREIGN = re.compile(r"\b(bateria|desconhecid|problema\b|temperatura?\b|alterad|alterou|reiniciad|abaixo|acima|gerador|alerta\b|baix[ao]\b|saida\b|saída|desligad|desconectad|conectad"
                     r"|muito|maior\b|menor\b|voltagem|vazio|dispositivo|utilizando|impressora|velocidade|leitura|combust[ií]vel|tens[aã]o\b|cr[ií]tic[ao]\b|indispon[ií]|pot[eê]ncia|unidade|energia"
                     r"|elevad[ao]\b|operacional|operando|erro\b|roteador|ser[aá]\b|disparad|ambiente\b|quando\b|pacotes?\b|perda\b|mem[oó]ria\b|alarme\b|rechazos|transacci|inconveniente|incidente\b|con la\b"
                     r"|serveur|[eé]tat du|[eé]tat de|batterie\b|probl[eè]mes?\b|supérieur|salle\b|connettivit|avviso|mehr als|h[oö]her|m[oö]glich|wochendurchschnitt|ausl[oö]s|mindestens"
                     r"|freigabedienst|angriff|minuten\b|für\b|eingeschränkt|störung|wartung|güncelle|ağ\b|muy\b|servidor|espacio|espaço)", re.I)


def english(text: str) -> bool:
    if FOREIGN.search(text):
        return False
    if sum(ord(c) > 0x24F and c.isalpha() for c in text) > 2:
        return False
    foreign = r"\b(de|da|em|está|esta|não|para|los|las|del|por|una|der|und|ist|nicht|auf|le|les|des|sur|il|che|di|na|jest)\b"
    return len(set(re.findall(foreign, text.lower()))) < 2 and not re.search(r"[ãõçñßąęłżş]", text, re.I)


# How a rule describes itself. The alert that it sends doesn't say this.
ABOUT = re.compile(r"^'?(The following analytic|This (rule|detection|query|alert|analytic|monitor)|Alert|Rule|Detection)?( is triggered (when|if)| triggers when"
                   r"| (detects?|identifies|monitors for|looks for|alerts (on|when)|generically detects)|^(Detects?|Identifies|Finds))( when)? ", re.I)


POINTS = re.compile(r"\b(check|see|find|found|look|refer|visit|read|more|details|information|explained|document\w*|ticket|conventions)\b", re.I)


# A whole sentence that only says where a link is.
POINTER = re.compile(r"(?:^|(?<=[.!?] ))(?:please )?(?:check|see|visit|read|refer to|look at|more info(?:rmation)?|details)(?: at| also| here)?:? \(?\0\)?(?: for (?:more|further|additional)(?: \w+)?)?(?:\.|$)(?: |$)", re.I)


def without_links(text: str) -> str:
    """Without the links, and without a sentence that only says where the link is, like "Check https://…"."""
    # What closes the sentence or the parenthesis isn't part of the link.
    text = re.sub(r"<?https?://\S+", lambda link: "\0" + "".join(sign for sign in link[0][len(link[0].rstrip(").,>")):] if sign in ").,"), text)
    # A comma stays only between words.
    text = re.sub(r"(?<=[-–—.!?:(,\0])( ?)\0,|\0,(?=(?: (?:and|or))? ?\0)", lambda found: (found[1] or "") + "\0", text)
    text = POINTER.sub("", text).strip() or text
    text = re.sub(r" ?\([^()]*\0\)", "", text)
    first, *others = re.split(r"(?<=[.!?\0]) ", text)
    others = [part for part in others if not (re.search(r"\b(check|see|at|in|the|here) \0\.?$", part, re.I) and POINTS.search(part))]
    return " ".join([first, *others]).replace("\0", "")


# What a file says when its rule is in another one now.
MOVED = re.compile(r"\W*As part of content migration", re.I)


def clean(text: str, key: str | None, template: bool = True) -> str:
    text = re.sub(r"</[^>]*>(?=[.,;:!?)])", "", re.sub(r"\\n|\\t(?=[\d\s{%])", " ", text))
    text = re.sub(r"<(?!https?:)[a-zA-Z/][^>]*>|\[([^\]]+)\]\([^)]*\)", lambda m: m[1] or " ", text)
    if MOVED.match(text):
        return ""
    text = fill(text, key) if template else " ".join(text.split())
    text = without_links(text)
    text = re.sub(r"(?<=[\w)]):? ([.,])(?=\s|$)", r"\1", re.sub(r"(?<=[.!?]) \.(?=\s|$)", "", " ".join(text.split()))).replace("`", "").replace("**", "").strip(" -:|")
    if about := ABOUT.match(text.lstrip("'")):
        text = text.lstrip("'")[about.end():]
        text = text[:1].upper() + text[1:]
    # A quote at the start or the end stays only with its other half, inside of the text.
    quotes = len(re.findall(r"(?<!\w)'|'(?!\w)", text))
    if quotes == 2 and text[0] == text[-1] == "'":
        text = text[1:-1]
    elif quotes % 2 and text[-1] == "'" and (text[0] != "'" or len(text) < 2 or text[-2] in ".:!?"):
        text = text[:-1]
    elif quotes % 2 and text[0] == "'":
        text = text[1:]
    text = text.strip(" -:|")
    if len(text) <= LENGTH:
        return text
    cut = text[:LENGTH]
    return cut[: cut.rfind(". ") + 1] or cut.rsplit(" ", 1)[0]


def same(title: str, summary: str) -> str:
    """What two alerts share when they only differ in numbers, names of servers and signs."""
    return re.sub(r"[\W\d_]+", "", re.sub(r"\b[\w-]*\d[\w.:-]*\b", "", f"{title} {summary}")).lower()


def tested(held: list[dict]):
    """Whether an alert says the same as one of the test."""
    # Without the empty ones: nearly half of the alerts have no summary, and they aren't the same because of that.
    # As they are, and as they would be in the training texts: shorter, and without links.
    def of_words(summary):     # "shop" or "Ticket 4187" can be the summary of any alert
        return len(re.findall(r"[^\W\d_]{2,}", summary)) > 2

    held = held + [{"title": clean(row["title"], None, False), "summary": clean(row["summary"], None, False)} for row in held]
    whole = {same(row["title"], row["summary"]) for row in held} | {same(row["summary"], "") for row in held if of_words(row["summary"])}
    titles = {same(row["title"], "") for row in held}
    whole.discard("")
    # "k9s v0.51.0" is only a name and a version: without them it is any title.
    titles.discard("")

    def check(title: str, summary: str) -> bool:
        shapes = {same(title, summary), same(title, "")} | ({same(summary, "")} if of_words(summary) else set())
        # An equal title is the same alert only if the summary says nothing more than a name.
        return bool(shapes & whole) or len(summary.split()) < 3 and same(title, "") in titles
    return check


def main():
    old = [s["name"] for s in SOURCES["repository"] + SOURCES["dataset"] if s["use"] == "alerts" and not is_there(s)]
    if old:
        raise SystemExit(f"Run raw.py first. Not what data/sources.toml asks for: {', '.join(old)}")
    # Without it, rough.py doesn't count: the texts aren't complete until the end.
    (ROOT / "data/texts.version").unlink(missing_ok=True)
    reasons, counts, kept, seen = Counter(), defaultdict(Counter), defaultdict(list), set()
    in_test = tested([json.loads(line) for line in (ROOT / "data/heldout.jsonl").read_text().splitlines()])
    for source in SOURCES["repository"] + SOURCES["dataset"] + release_sources():
        if source["use"] != "alerts" or not (read := source.get("read") or OTHERS.get(source["name"]) or {"Prometheus rules": prometheus, "Kubernetes events": events}.get(source["group"])):
            continue
        # Detections and incidents have no placeholders: what looks like one is part of the text.
        templates = source["group"] not in ("Security detections", "Incidents", "Vulnerabilities") or read is falco
        for title, summary in read(place(source)):
            counts[source["name"]]["found"] += 1
            template = templates and not isinstance(title, Prose) and not isinstance(summary, Prose)
            key = f"{source['name']}/{title}/{summary}"
            # Two rules with the same template are the same alert, whatever we fill in. So are two with the same result.
            shapes = {same(clean(title, None, template), clean(summary, None, template))}
            title, summary = clean(title, key, template), clean(summary, key, template)
            # Before the checks, so that they see what we write.
            summary = "" if summary == title else summary
            shapes.add(same(title, summary))
            whole = f"{title} {summary}"
            words = re.findall(r"[a-z]{3,}", re.sub(r"([a-z])([A-Z])", r"\1 \2", whole).lower())
            why = ("no title" if not re.search(r"[^\W\d_]", title) else "no meaning" if len(set(words)) < 2 else "placeholders" if template and unfilled(whole)
                   else "in the test" if in_test(title, summary) else "not English" if not english(whole) else "repeated" if shapes & seen else None)
            if why:
                reasons[why] += 1
                continue
            seen |= shapes
            digest = hashlib.sha256(key.encode()).hexdigest()
            kept[source["name"]].append({"id": digest[:12], "source": source["name"], "license": source["license"], "title": title, "summary": summary})
    rows = []
    # By name, because the notes of releases are there once for each license.
    for name, mine in kept.items():
        # By the digest: the same ones each time, from anywhere in the source.
        rows += [r | {"taken": number < LIMIT} for number, r in enumerate(sorted(mine, key=lambda r: r["id"]))]
        counts[name] |= {"kept": len(mine), "taken": min(len(mine), LIMIT)}
    made = [row for row in formats() if not in_test(row["title"], row["summary"])]
    # What we wrote also passes the same checks.
    ours = our_own(lambda title, summary: not in_test(title, summary) and english(f"{title} {summary}") and same(title, summary) not in seen and not seen.add(same(title, summary)))
    # Whatever is added here later: nothing of the test trains.
    if leaked := [row["title"] for row in rows + made + ours if in_test(row["title"], row["summary"])]:
        raise SystemExit(f"In the test too: {'; '.join(leaked[:9])}")
    # A source without texts would be on the page for nothing.
    if empty := {s["name"] for s in SOURCES["repository"] + SOURCES["dataset"] if s["use"] == "alerts"} - {r["source"] for r in rows + made}:
        raise SystemExit(f"No texts from {', '.join(sorted(empty))}. Write a reader, or take it out of data/sources.toml")
    (ROOT / "data/texts.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows + made + ours))
    (ROOT / "data/texts.version").write_text(sources_version() + "\n")
    for name, count in counts.items():
        print(f"{name:45} {count['found']:7} found {count['kept']:6} kept {count['taken']:5} taken")
    print(len(rows), "texts,", sum(r["taken"] for r in rows), "taken. Left out:", dict(reasons))
    print("And", len(made), "texts from", len({r["format"] for r in made}), "formats of data/formats.toml")
    print("And", len(ours), "of data/written.toml")


if __name__ == "__main__":
    main()
