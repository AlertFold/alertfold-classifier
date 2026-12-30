"""A rough count of each kind of data/KINDS.md in data/texts.jsonl, by typical words: rough.py [--examples]

Writes data/rough.json, for the table of data/RAW.md.

It only shows where texts are missing. It isn't a label, and nothing learns from it.
"""

import json
import re
import sys
from collections import Counter, defaultdict

from common import ROOT, load
from gather import ENDED
from raw import sources_version

SECURITY = {"falcosecurity/rules", "Azure/Azure-Sentinel", "splunk/security_content", "panther-labs/panther-analysis", "crowdsecurity/hub", "chainguard-dev/osquery-defense-kit"}
SETTINGS = {"prowler-cloud/prowler", "Checkmarx/kics", "aquasecurity/trivy-checks"}
# The first that fits. Each: kind, nature, words.
KINDS = [(kind, nature, re.compile(words, re.I)) for kind, nature, words in [
    ("success", "none", r"\[(restore|snapshot) complete\]|^OK \S+ OK:|^(?!.*\b(fail\w*|unable|cannot|could not|not|no)\b).*certificate (now )?(renewed|installed)(?!.{0,90}expir)|\bcert is (renewed|skipped)|auto-renewed certificate|^(?!.*\b(fail\w*|unable|cannot|could not|not)\b).*is up to date|^(?!.*\b(verify|check|ensure|make sure|confirm)\b.*correct).*(?<!not )\b(is|are) (set )?correct(ly)?\b"),
    ("other", "none", r"\belected \S+ of \d+ peers|leader elected|paused: true|\b(consumer|group|client)\b.{0,60}\bunpinned\b|^(?!.*\b(fail(ed|s|ures?|ing)?|unable|error)\b.{0,60}\bmaintenance\b|.*\bmaintenance\b.{0,60}\b(overdue|fail(ed|s|ures?|ing)?|error)\b).*\bmaintenance\b|test ?message event|live media mode|currently booting|bootup complete|(site|project|domain|service) .{0,40}has been enabled|\btest (message|notification|alert)\b|\bwatchdog\b|dead ?man"),
    ("software-flaw", "vulnerability", r"^CVE-|vulnerabilit(y|ies)\b.{0,60}(allow|found|in )|\bCVEs?\b(?!.*(exploit|attempt|attack))|^GHSA-"),
    ("end-of-support", "update", r"stopped receiving .{0,40}updates|support (has )?end(s|ed)\b|security only mode|end.of.(life|support)|\beol\b|no longer (be )?(supported|maintained)|deprecat|unsupported version|(is|will be|being|been) removed"),
    ("deadline", "task", r"scheduled (to be deleted|for deletion)|overdue for checkin|deadline approaching|coming up for audit|refresh overdue|(certificate|\bcerts?\b|\btls\b|\bssl\b).{0,40}(expir|valid|revoked|renew|days)|(licen[sc]e|domain|token|password|secret|key|subscription).{0,30}(expir|valid|renew)|expir(es|ing|ed|y|ation)\b"),
    ("deploy-failed", "task", r"(deploy|build|rollout|pipeline|upgrade|update|migration|helm ?release|config\w*|reload|provision\w*|reconcil\w*).{0,40}(fail|stuck|error|not (been )?(ready|loaded|applied|progress|success)|unsuccessful|mismatch|invalid)|(fail|unable|could not|error).{0,40}\b(deploy|build|roll ?out|upgrade|update|migrat|reload|provision|reconcil|sync application|config)"),
    ("job-failed", "task", r"(backup|snapshot|cron ?job|\bjobs?\b|\btask|replication task|scrub|compaction|archiv|restore|\bsync\b|cleanup|vacuum).{0,45}(fail|error|not (been )?(run|complet|success|finish|start|execut)|too old|missing|skipped|unsuccessful|overdue|hasn't|has not|never)|(fail|unable|no recent|no successful|missing|missed).{0,40}(backup|snapshot|cron|\bjobs?\b|archiv|compact|scrub)"),
    ("available", "update", r"\bis available\. please update|update to version \S+ advised|there is a newer version|waiting to be updated|update to \S+ is available|new update is available|(update|upgrade|new (version|release|image)|firmware|patch(es)?).{0,25}(available|required|pending|recommended|released)|outdated|out.of.date|can be (upgraded|updated)|new (tag|digest|software packages|[\w-]+:latest image)|(patches|updates) (are )?(available|downloaded)|\S+:[\d.]+ released"),
    ("installed", "update", r"version .{0,30}(was|has been) changed|^(successfully )?installed (package|\d+ packages)|^(app|package|plugin) (\S+ )?(installed|updated) successfully|updated successfully!$|successfully upgraded|successfully updated firmware|firmware update is complete|updates? (finished )?successful|apps? (was|were) updated|\bupdate succeeded|command line upgrade from|site has updated|have automatically updated|were automatically updated|(was|were|been|successfully) (updated|upgraded)|(updated|upgraded) (to|from) |version (has )?changed|firmware (has )?changed|updates (were |have been )?applied|updated to version|update success|upgrades? (to \S+( \S+)? is complete|installed)|new version .{0,40}(deployed|running)|[1-9]\d* updated"),
    ("action-needed", "task", r"you should (really )?(consider|upgrade|add|remove)|requires? a reboot|unaccepted items|pending approval|please (restart|reboot)|needs? to be (restarted|reconnected|reauthenticated)|you need to restart|manual intervention|please update your|please migrate|must be updated|must still be set|(is|are) (highly )?recommended|please check your|should be (allowed|configured) (in|at) |\bis pending$|manually re-?apply|user intervention required|preventive maintenance is overdue|(restart|reboot).{0,20}(required|needed|pending)|pending (kernel|processor)|to be restarted|outdated (binaries|hypervisor)|action required|no backup job|please insert|approv|\bcosts?\b|spend|budget|underutili|under-utili|orphan|unused|please (configure|reconfigure|migrate|remove)|needs? to be (re)?config"),
    ("no-data", "outage", r"last (delivery|ack|message) \S+ ago|\bno (acks|deliveries|messages)$|scrape too old|last .{0,40}scrape >|(health|status|state|condition) (is )?(in )?unknown|in unknown status|no update-check|absent|no (data|metrics|logs|samples)|stale|not (been )?(report|scrap|receiv\w* (data|metrics))|scrape (error|fail)|(data|metrics) (is |are )?missing|heartbeat|exporter.{0,25}(fail|error|down)|nodata|not collect"),
    ("hardware", "degradation", r"temperature|\bfans?\b|voltage|power supply|\bpsu\b|\bbatter(y|ies)\b|\braid\b|smart (status|error|attr)|bad (sector|block)|\bups\b|humidity|\becc\b|disk.{0,20}(fail|health|predict|broken)|hardware|chassis|sensor|cooling"),
    ("unreachable", "outage", r"unreachable|(network|vpn|tunnel|link|peer|bgp|interface|uplink|connectivity|dns|\bport).{0,35}(down|lost|loss|fail|not (connected|resolv|establish)|issue|error|drop)|packet loss|no route|can ?not (be )?(reach|connect)|not connected to|cannot resolve|icmp"),
    ("down", "outage", r"\bdown\b|no majority|not running|(is|are|was|has) (offline|unavailable|stopped|missing|dead)|unavailab|\boutage\b|no (leader|primary|master|quorum)|quorum|split.?brain|not available|crashed|all .{0,30}fail|not responding|unresponsive|completely"),
    ("redundancy", "degradation", r"quorum .{0,20}(lost|regained|dissolved)|(lost|no|without) .{0,20}(quorum|leadership|majority)|split.?brain|redundancy.{0,20}(lost|degraded|regained)|non.?redundant|(standby|replica) (was )?promoted|(connection|contact) (with|to) (\w+ )?(replica|master|primary|leader|standby)\b.{0,20}lost|\d+ (replicas|sources( are)?|peers) (offline|lagged|inactive|not current)|crit:\d+ (offline|lagged|inactive|not current)\b|expected \d+ replicas|peers of expected|degraded ?array|spares ?missing|fail ?spare|device ?disappeared|rebuild ?started|single (gateway|member)|resumed carp state|\bha\b.{0,30}(not (possible|configured|sync)|lost|fail)|(node|member|peer)s?.{0,20}(left|lost|missing) .{0,20}(cluster|group)|(peer|member|daemon|node) count is (lower|less)|does not have peers|(primary|master|standby|secondary).{0,25}(changed|switched|lost|missing)|(switch|fail)(ing|ed)? ?over\b|broken replication|replication (is )?(broken|stopped)|replicas?.{0,30}(mismatch|missing|unavailable|not|less|lower|fewer|broken)|under.?replicat|degraded (raid|cluster|array|pool|pg)|fewer|less than .{0,15}(nodes|replicas|members)|insufficient (member|replica)|not (in sync|synchroni)|out of sync|unassigned shard|redundan|unhealthy (pg|shard|node)|not ready"),
    ("capacity", "degradation", r"\d+% (storage|memory|streams|consumers)|exceed server limits|API limit|insufficient resources|exhaust|\btoo many (connections|parts|logs|files|clients)|(toner|cartridge|drum|\bink\b|paper|waste box).{0,30}(low|empty|almost|out|end|replace|reach)|(low|empty|replace|out of).{0,25}(toner|cartridge|drum|\bink\b|paper)|(disk|space|storage|memory|quota|connections?|inodes?|volume|filesystem|capacity|swap|file descriptors?|limit|pool|heap|ram)\b.{0,45}(full|high|low|usage|used|utili[sz]|exhaust|running out|run out|exceed|reach|left|over|fill|above|approach|critical)|(low|high|insufficient|exceed\w*|out of|running out).{0,25}(disk|space|memory|storage|quota|connections|inodes|capacity)|\boom|rate.?limit|throttl"),
    ("errors", "degradation", r"\babandoned batch\b"),
    ("slow", "degradation", r"ack pending|unprocessed messages|redelivered|waiting pulls|max deliveries|latenc|\bbloat|long running quer|slow|\blag|behind|delay|queue|backlog|\bcpu\b|load (average|is|high)|response time|took (too )?long|timeouts?|duration|high (cpu|load)|pending|contention|saturat|performance"),
    ("success", "none", r"(?<!not )(?<!not been )(?<!never )(?<!be )(?<![\w.-])(created|deleted|uninstalled|upgraded|started)!?$|\bhas passed!|\[✅ up\]|rebuild ?finished|spare ?active event|auto-renewed|was exported|succeeded|(?<!no )(?<!not )\bsuccessful(ly)?\b|: success\b|fresh snapshots|\brevived\b|completed\.?$|(has|have) been (completed|created|attached|rebuilt|recreated|resumed|verified|renewed|restored)|^(?!.*\b(no|not|never|fail\w*|unable|cannot)\b).*certificate.{0,12} issued|(is|are|becomes) ready( to use)?\b|\bcleanup completed"),
    ("errors", "degradation", r"corrupt|malformed|mismatch|(could|can|did|do|does) ?not\b|delivery (naked|terminated)|abandoned|unexpected|invalid|cannot|error|not (been )?able to|(not|n't) ok\b|fail|restart|crash|flap|\bissues?\b|problem|disrupt|partial|degrad|intermittent|incident|elevated|reject|dropp|abort|investigat|unhealthy|timed? ?out|interrupt|unable"),
    # Only when nothing says what ended: that keeps its kind.
    ("success", "none", r"\bre(solved|covered)\b(?! by)"),
]]
# Something that went well doesn't say any of this: "Unable to verify that the pod was created".
FAILED = re.compile(r"\b(fail(ed|s|ures?|ing)?|unable|cannot|could(n't| not)|(has|have|is|was|did|does)(n't| not)|expired|is down)\b", re.I)
# But "0 failed" and "without errors" are good, and say nothing else.
NOTHING = re.compile(r"\(?(?<![\w.])(no|0|without( any)?) (fail(ed|ures?)|errors?)\b(?! tolerance)[,)]?|, not expired\b", re.I)
ATTACK = re.compile(r"brute.?force|\bscan|probing|flood|dos\b|ddos|injection|exploit|phish|spray|crawl|attempt|traversal|failed (login|auth)|\bbf\b|enumerat", re.I)
CHANGE = re.compile(r"(disabl|creat|modif|delet|add|remov|chang|assign|grant|updat|attach|made public|expos|archiv|leak)(e|ed|es|ing|ion|ment|s)?\b|\b(secret|credential)s? (leak|expos|found)|\bmfa\b", re.I)
WEAK = re.compile(r"misconfig|publicly accessible|not (encrypted|enabled|enforced)|(tls|authentication) not required|without (encryption|mfa|authentication)|weak (cipher|encryption)|open to the internet|insecure|best practice|compliance", re.I)

# Every kind of the guide, so that one without any text is counted too.
ALL = {kind: nature or "none" for nature, kind in re.findall(r"^\| (?:`(\w+)`|none) \| `([\w-]+)` \|", (ROOT / "data/KINDS.md").read_text(), re.M)}


def kind(row: dict) -> tuple[str, str]:
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", f"{row['title']} | {row['summary']}")
    # The name of our server for backups says nothing about what happened.
    text = re.sub(r"\bbackup-1\b", "app-1", text)
    if row["source"] == "cve":
        return "software-flaw", "vulnerability"
    if row["source"] == "endoflife-date/endoflife.date":
        return "end-of-support", "update"
    # Why a program was removed. The notes start with who they are for.
    if row["source"] == "freebsd/freebsd-ports" and re.fullmatch(r"[\w+.-]+/[\w+.-]+", row["title"]) and ENDED.search(row["summary"]):
        return "end-of-support", "update"
    if row["source"] == "freebsd/freebsd-ports":     # notes for who updates: most say what to do then
        return ("action-needed", "task") if re.search(r"\b(must|needs?|should|have to|please|run|rebuil[dt]|reinstall|migrat\w*|manual\w*|require[sd]?)\b", text, re.I) else ("installed", "update") if re.search(r"(updated|upgraded) to", text) else ("other", "none")
    if row["source"] == "release-notes":     # what a feed sends when there is a new version
        return "available", "update"
    if row["source"] == "linuxserver/docker-documentation":
        return ("action-needed", "task") if re.search(r"\b(should|must|need to|please|manual\w*)\b", text, re.I) else ("installed", "update")
    if row["source"] == "NixOS/nixpkgs" or row["source"].startswith("openstack/") and not row["source"].endswith("-helm") and not re.search(r"\b(fail|error|unable|could not)", text, re.I):
        if re.search(r"\b(updated|upgraded|bumped) (to|from)\b", text):
            return "installed", "update"
        if re.search(r"\b(must|have to|needs? to|please|manual\w*|migrate|before upgrading|operators should|you should|users should|deployers should)\b", text, re.I):
            return "action-needed", "task"
    if row["source"] in ("PHPIDS/PHPIDS", "wargio/naxsi"):     # attacks on websites
        return "attack", "security"
    if row["source"] in ("ntop/ntopng", "zeek/zeek") and re.search(r"\b(flood(er)?|scan(ner|ned|ning)?|attacker|attack|probed|probing|victim|brute|guess\w*|injection|exploit\w*|dos|spoof\w*|heartbleed)\b", text, re.I):
        return "attack", "security"
    if row["source"] == "coreruleset/coreruleset":
        return "intrusion" if re.search(r"web ?shell|leakage|backdoor", text, re.I) else "attack", "security"
    if re.search(r"new device logged in|two-factor authentication disabled|access token has been created|^emergency access|two-step login from", text, re.I):
        return "sensitive-change", "security"
    if re.search(r"^\[Fail2Ban\] \S+ (started|stopped)", text.replace(":", "")):
        return "other", "none"
    if re.search(r"\bbanned by Fail2Ban|will get (ban|captcha) for", text, re.I):
        return "attack", "security"
    if row["source"] in SETTINGS:
        return "misconfiguration", "vulnerability"
    if row["source"] in SECURITY or re.search(r"attack|malware|intrusion|brute.?force|suspicious|unauthori[sz]ed (access|login)", text, re.I):
        if WEAK.search(text):
            return "misconfiguration", "vulnerability"
        title = f"{row['title']} | {text.split(' | ')[0]}"     # as it is too: DDoS isn't two words
        name = "attack" if ATTACK.search(title) else "sensitive-change" if CHANGE.search(title) else "intrusion"
        return name, "security"
    if WEAK.search(text):
        return "misconfiguration", "vulnerability"
    # As it is, because DDoS isn't two words.
    if re.search(r"\bddos protection (is blocking|has started)", f"{row['title']} | {row['summary']}", re.I):
        return "attack", "security"
    # The title says best what happened.
    for part in (NOTHING.sub("", some).strip() for some in (text.split(" | ")[0], text)):
        for name, nature, words in KINDS:
            if words.search(part) and not (name == "success" and FAILED.search(part)):
                return name, nature
    return "?", "?"


if __name__ == "__main__":
    made = ROOT / "data/texts.version"
    if not made.exists() or made.read_text().strip() != sources_version():
        raise SystemExit("data/texts.jsonl isn't from this data/sources.toml, data/formats.toml, data/written.toml and test: run gather.py first")
    gold = load()
    guesses = [(kind(r)[1], r["nature"], r.get("also")) for r in gold]
    print(f"right nature on the {len(gold)} labeled by hand: {sum(g in (a, b) for g, a, b in guesses) / len(gold):.0%}")
    for nature in dict.fromkeys(a for _, a, _ in guesses):
        print(f"  of {nature}, found {sum(g == a for g, a, _ in guesses if a == nature) / sum(a == nature for _, a, _ in guesses):.0%}", end="")
    rows = [json.loads(line) for line in (ROOT / "data/texts.jsonl").open()]
    counts, taken, sources, examples = Counter(dict.fromkeys(ALL.items(), 0)), Counter(), defaultdict(Counter), defaultdict(list)
    variations, formats, written = Counter(), {}, Counter()
    for row in rows:
        # We know the kind of what we wrote. Apart, because it says nothing about how many real ones there are.
        if "written" in row:
            written[row["written"]] += 1
            continue
        # What comes from one format is almost the same text: the first counts, with its kind for all of them.
        if row.get("format") in formats:
            variations[formats[row["format"]]] += 1
            continue
        found = kind(row)
        if "format" in row:
            formats[row["format"]] = found
        counts[found] += 1
        taken[found] += row["taken"]
        sources[found][row["source"]] += 1
        examples[found].append(row)
    print()
    right = sum(g in (a, b) for g, a, b in guesses) / len(gold)
    # raw.py compares it, so that the page doesn't show the counts of other sources.
    summary = {"sources": sources_version(), "texts": sum(counts.values()), "taken": sum(taken.values()), "formats": len(formats), "variations": sum(variations.values()), "unknown variations": variations["?", "?"], "written": dict(written), "right": round(right, 2), "unknown": counts.pop(("?", "?"), 0),
               "kinds": {k: {"nature": n, "texts": c, "variations": variations[k, n], "sources": len(sources[k, n])} for (k, n), c in sorted(counts.items(), key=lambda c: (c[1], c[0]))}}
    (ROOT / "data/rough.json").write_text(json.dumps(summary, indent=1) + "\n")
    for found, count in sorted(counts.items(), key=lambda c: (c[0][1], -c[1])):
        print(f"{found[1]:14} {found[0]:17} {count:6} {taken[found]:6} taken {variations[found]:5} variations  {len(sources[found]):2} sources, most from " + ", ".join(f"{s.split('/')[-1]} {n}" for s, n in sources[found].most_common(3)))
        if "--examples" in sys.argv:
            for row in sorted(examples[found], key=lambda r: r["id"])[:5]:
                print("       ", row["title"][:70], "|", row["summary"][:90])
