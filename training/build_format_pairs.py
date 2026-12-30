"""Seed dedup_pairs.jsonl (incl. Firing <-> Resolved) and issue_pairs.jsonl from data/formats.toml.

All generated rows are marked `synthetic_source = "formats.toml"` so they stay isolated
from held-out evaluation splits and pass through `split_dataset.py` group-aware assertions.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import tomllib
from pathlib import Path
from typing import Any

from log_preprocessor import LogPreprocessor, template_hash
from paths import safe_path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FORMATS_PATH = ROOT / "data/formats.toml"

# Explicit (tool_name, firing_file_or_prefix, firing_title_substr, resolved_file_or_prefix, resolved_title_substr)
FIRING_RESOLVED_SPECS: tuple[tuple[str, str, str, str, str], ...] = (
    ("proxmox/proxmox-backup", "gc-err-*", "failed", "gc-ok-*", "successful"),
    ("proxmox/proxmox-backup", "verify-err-*", "failed", "verify-ok-*", "successful"),
    ("proxmox/proxmox-backup", "prune-err-*", "failed", "prune-ok-*", "successful"),
    ("proxmox/proxmox-backup", "sync-err-*", "failed", "sync-ok-*", "successful"),
    ("proxmox/proxmox-backup", "tape-backup-err-*", "failed", "tape-backup-ok-*", "successful"),
    ("proxmox/pve-manager", "templates/default/vzdump-subject*", "{vzdump_bad}", "templates/default/vzdump-subject*", "{vzdump_ok}"),
    ("proxmox/pve-manager", "PVE/VZDump.pm", "Backup of VM {vm} failed", "PVE/VZDump.pm", "Finished Backup of VM {vm}"),
    ("proxmox/pve-manager", "PVE/VZDump.pm", "Backup job failed", "PVE/VZDump.pm", "Backup job finished successfully"),
    ("pbs-plus/pbs-plus", "d2d-backup-err-*", "failed", "d2d-backup-ok-*", "successful"),
    ("pbs-plus/pbs-plus", "d2d-restore-err-*", "failed", "d2d-restore-ok-*", "successful"),
    ("pbs-plus/pbs-plus", "d2d-verification-err-*", "failed", "d2d-verification-ok-*", "successful"),
    ("pbs-plus/pbs-plus", "d2d-batch-err-*", "failed", "d2d-batch-ok-*", "completed"),
    ("nicotsx/zerobyte", "notifications.service.ts", "failed", "notifications.service.ts", "completed successfully"),
    ("coollabsio/coolify", "Database/BackupFailed.php", "FAILED", "Database/BackupSuccess.php", "successfully done"),
    ("coollabsio/coolify", "ScheduledTask/TaskFailed.php", "Scheduled task ({job}) failed.", "ScheduledTask/TaskSuccess.php", "succeeded"),
    ("coollabsio/coolify", "Application/DeploymentFailed.php", "Deployment failed of {app}", "Application/DeploymentSuccess.php", "New version is deployed of {app}"),
    ("coollabsio/coolify", "Server/DockerCleanupFailed.php", "failed", "Server/DockerCleanupSuccess.php", "succeeded"),
    ("coollabsio/coolify", "Server/Unreachable.php", "unreachable", "Server/Reachable.php", "revived"),
    ("argoproj/argo-cd", "app-sync-failed.yaml", "Failed to sync", "app-sync-succeeded.yaml", "successfully synced"),
    ("jhuckaby/Cronicle", "job_fail.txt", "Failed", "job_success.txt", "Completed Successfully"),
    ("kopia/kopia", "testdata/snapshot-report.txt.default.expected", "Failed to create", "testdata/snapshot-report.txt.success.expected", "Successfully created"),
    ("rsnapshot/rsnapshot", "rsnapshot-program.pl", "with some errors", "rsnapshot-program.pl", "completed successfully"),
    ("mvo5/unattended-upgrades", "unattended-upgrade", "FAILURE", "unattended-upgrade", "result for {host}: SUCCESS"),
    ("getwud/wud", "Trigger.ts", "Update FAILED", "Trigger.ts", "Update SUCCESS"),
    ("jenkinsci/jenkins", "hudson/model/UpdateCenter/CoreUpdateMonitor/*", "failed", "hudson/model/UpdateCenter/CoreUpdateMonitor/*", "complete"),
)

# Tool-coherent cross-service incident groups: list of (tool_name, title_substr) sharing a root cause.
# Excludes `success`/`other` ("none" nature) formats from positive 0.75 pairs.
INCIDENT_THEMES: dict[str, list[tuple[str, str]]] = {
    "disk_full_storage": [
        ("coollabsio/coolify", "high disk usage"),
        ("proxmox/proxmox-backup", "Garbage Collect Datastore '{store}' failed"),
        ("pbs-plus/pbs-plus", "D2D Backup '{job}' failed"),
        ("jenkinsci/jenkins", "almost full"),
        ("EnterpriseDB/barman", "Archival of WAL file"),
    ],
    "network_unreachable": [
        ("coollabsio/coolify", "unreachable"),
        ("pbs-plus/pbs-plus", "offline"),
        ("proxmox/proxmox-backup", "Sync remote"),
        ("proxmox/pve-manager", "Replication Job"),
        ("nextcloud/server", "update server could not be reached"),
    ],
    "backup_snapshot_failure": [
        ("proxmox/pve-manager", "Backup of VM {vm} failed"),
        ("borgmatic-collective/borgmatic", "backup failed"),
        ("kopia/kopia", "Failed to create"),
        ("jimsalterjrs/sanoid", "no {period} snapshots"),
        ("coollabsio/coolify", "No recent backup"),
        ("pbs-plus/pbs-plus", "stale backup"),
    ],
    "deploy_rollout_failure": [
        ("argoproj/argo-cd", "Failed to sync"),
        ("coollabsio/coolify", "Deployment failed of {app}"),
        ("getwud/wud", "Update FAILED"),
        ("containrrr/watchtower", "Unable to update container"),
        ("mvo5/unattended-upgrades", "FAILURE"),
        ("jenkinsci/jenkins", "Upgrade to Jenkins {jenkins} failed"),
    ],
    "security_certs_tokens": [
        ("coollabsio/coolify", "SSH host key"),
        ("coollabsio/coolify", "API token"),
        ("proxmox/proxmox-backup", "Could not renew certificate"),
        ("jenkinsci/jenkins", "currently unsecured"),
        ("jenkinsci/jenkins", "CSRF"),
        ("jenkinsci/jenkins", "legacy API token"),
    ],
    "eol_patch_restart": [
        ("jenkinsci/jenkins", "end of life"),
        ("jenkinsci/jenkins", "deprecated"),
        ("liske/needrestart", "Pending kernel upgrade"),
        ("liske/needrestart", "Pending processor microcode"),
        ("mvo5/unattended-upgrades", "[reboot required]"),
        ("coollabsio/coolify", "server patches available"),
    ],
    "crash_restart_flapping": [
        ("coollabsio/coolify", "restart limit reached"),
        ("coollabsio/coolify", "has stopped"),
        ("jenkinsci/jenkins", "appears to have crashed"),
        ("jenkinsci/jenkins", "took some agents offline"),
        ("healthchecks/healthchecks", "Is Flapping"),
    ],
}

# Lock error-text placeholders per theme so unrelated causes (e.g. disk full vs auth failed)
# are never paired as the same incident (score 0.75).
THEME_ERROR_OVERRIDES: dict[str, dict[str, list[str]]] = {
    "disk_full_storage": {
        "store_error": ["unable to open chunk store - No space left on device (os error 28)"],
        "net_error": ["No space left on device"],
        "dump_error": ["no space left on device"],
        "repo_error": ["no space left on device"],
        "vm_error": ["no space left on device"],
    },
    "network_unreachable": {
        "net_error": ["connection timed out", "connection refused", "No route to host"],
        "repo_error": ["connection timed out"],
        "vm_error": ["command 'qmp backup' failed - got timeout"],
    },
    "backup_snapshot_failure": {
        "store_error": ["missing chunks", "I/O error"],
        "vm_error": ["unable to activate storage", "command 'qmp backup' failed - got timeout", "no space left on device"],
    },
    "deploy_rollout_failure": {
        "net_error": ["connection timed out", "connection refused"],
        "deploy_error": ["one or more objects failed to apply", "admission webhook denied the request", "image can't be pulled"],
        "docker_error": ["manifest unknown", "container is unhealthy"],
    },
    "security_certs_tokens": {
        "cert_error": ["the domain example.com doesn't point to this server", "order is invalid", "too many certificates already issued"],
    },
}

_PLACEHOLDER_RE = re.compile(r"\{([a-zA-Z0-9_.]+)\}")


def _lookup_value(values: dict[str, Any], dotted: str, rng: random.Random) -> str:
    node: Any = values
    for part in dotted.split("."):
        if isinstance(node, dict) and part in node:
            node = node[part]
        else:
            return f"val-{part}"
    if isinstance(node, list) and node:
        return str(rng.choice(node))
    return str(node)


def _sample_bindings(placeholders: list[str], values: dict[str, Any], rng: random.Random) -> dict[str, str]:
    # Pick coherent object indexes (package/rpm/image/kernel/microcode/snapshot/os/java) when present.
    obj_idx: dict[str, int] = {}
    out: dict[str, str] = {}
    for ph in placeholders:
        if "." in ph:
            grp, field = ph.split(".", 1)
            sub = values.get(grp, {})
            if isinstance(sub, dict) and field in sub and isinstance(sub[field], list) and sub[field]:
                if grp not in obj_idx:
                    obj_idx[grp] = rng.randrange(len(sub[field]))
                lst = sub[field]
                out[ph] = str(lst[obj_idx[grp] % len(lst)])
                continue
        out[ph] = _lookup_value(values, ph, rng)
    return out


def _render_template(title: str, summary: str, bindings: dict[str, str]) -> str:
    raw = f"{title}\n{summary}".strip() if summary.strip() else title.strip()
    def _sub(m: re.Match[str]) -> str:
        return bindings.get(m.group(1), m.group(0))
    return re.sub(r"\s+", " ", _PLACEHOLDER_RE.sub(_sub, raw)).strip()


def _placeholders(title: str, summary: str) -> list[str]:
    return sorted(set(_PLACEHOLDER_RE.findall(f"{title} {summary}")))


def _is_none_nature_format(title: str, summary: str) -> bool:
    txt = f"{title} {summary}".lower()
    return any(
        tok in txt
        for tok in ("test notification", "test message", "completed successfully", "was successful", "backup successful", "verification successful", "pruning successful", "synchronization successful", "garbage collect datastore '{store}' successful", "task ({job}) succeeded", "cleanup job succeeded")
    )


def _load_formats(path: Path) -> tuple[dict[str, list[tuple[str, str, str]]], dict[str, Any]]:
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    by_tool: dict[str, list[tuple[str, str, str]]] = {}
    for tool in data.get("tool", []):
        name = tool["name"]
        by_tool[name] = [(str(f), str(t), str(s)) for f, t, s in tool.get("formats", [])]
    # Include endoflife.date templates as a synthetic tool group.
    sup = data.get("support", {})
    if sup:
        sup_entries: list[tuple[str, str, str]] = []
        for t, s in sup.get("before", []):
            sup_entries.append(("support-before", str(t), str(s)))
        for t, s in sup.get("after", []):
            sup_entries.append(("support-after", str(t), str(s)))
        if sup_entries:
            by_tool[sup.get("name", "endoflife-date/endoflife.date")] = sup_entries
    return by_tool, dict(data.get("values", {}))


def _find_format(
    formats: list[tuple[str, str, str]], file_pat: str, title_substr: str
) -> tuple[str, str, str] | None:
    for f, t, s in formats:
        if f == file_pat and title_substr in t:
            return (f, t, s)
    return None


def _counterparts(by_tool: dict[str, list[tuple[str, str, str]]]) -> set[frozenset[str]]:
    """The template groups that are the firing and the resolved message of one alert."""
    pairs: set[frozenset[str]] = set()
    for tool, ff, ft, rf, rt in FIRING_RESOLVED_SPECS:
        fmts = by_tool.get(tool, [])
        firing, resolved = _find_format(fmts, ff, ft), _find_format(fmts, rf, rt)
        if firing and resolved:
            pairs.add(frozenset(f"{tool}#{fmts.index(fmt)}" for fmt in (firing, resolved)))
    return pairs


def _find_by_title(
    formats: list[tuple[str, str, str]], title_substr: str
) -> tuple[str, str, str] | None:
    needle = title_substr.lower()
    for f, t, s in formats:
        if needle in t.lower():
            return (f, t, s)
    return None


def build_pairs(
    formats_path: Path,
    seed: int = 42,
    samples_per_format: int = 4,
    samples_per_fr_pair: int = 6,
    incidents_per_theme: int = 12,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    rng = random.Random(seed)
    pp = LogPreprocessor()
    by_tool, values = _load_formats(formats_path)

    dedup_pairs: list[dict[str, Any]] = []
    issue_pairs: list[dict[str, Any]] = []
    counterparts = _counterparts(by_tool)
    fr_matched = 0
    fr_missing: list[str] = []

    # 1a. Exact / masked-value paraphrase pairs (score = 1.0) & same-tool distinct negatives (score = 0.0)
    all_rendered_by_tool: dict[str, list[tuple[str, str]]] = {}
    for tool_name, fmts in sorted(by_tool.items()):
        rendered_list: list[tuple[str, str]] = []
        for idx, (_, title, summary) in enumerate(fmts):
            phs = _placeholders(title, summary)
            for _ in range(samples_per_format):
                b1 = _sample_bindings(phs, values, rng)
                b2 = _sample_bindings(phs, values, rng)
                t1 = pp.scrub_secrets(_render_template(title, summary, b1))
                # Use title+summary vs slightly different value fill (or title-only paraphrase when summary exists).
                t2 = pp.scrub_secrets(
                    _render_template(title, "" if (summary.strip() and rng.random() < 0.35) else summary, b2)
                )
                if t1 and t2 and t1 != t2:
                    dedup_pairs.append({
                        "a": t1,
                        "b": t2,
                        "score": 1.0,
                        "pair_type": "paraphrase",
                        "source_system": tool_name,
                        "template_group": f"{tool_name}#{idx}",
                        "synthetic_source": "formats.toml",
                    })
                    rendered_list.append((f"{tool_name}#{idx}", t1))
        all_rendered_by_tool[tool_name] = rendered_list

        # Same-tool distinct alert negatives (score = 0.0)
        groups = sorted({g for g, _ in rendered_list})
        if len(groups) >= 2:
            by_g: dict[str, list[str]] = {}
            for g, txt in rendered_list:
                by_g.setdefault(g, []).append(txt)
            neg_target = min(len(fmts) * 2, 24)
            for _ in range(neg_target):
                ga, gb = rng.sample(groups, 2)
                if frozenset((ga, gb)) in counterparts:
                    continue
                dedup_pairs.append({
                    "a": rng.choice(by_g[ga]),
                    "b": rng.choice(by_g[gb]),
                    "score": 0.0,
                    "pair_type": "same_tool_distinct",
                    "source_system": tool_name,
                    "synthetic_source": "formats.toml",
                })

    # 1b. Firing <-> Resolved pairs sharing identical entity bindings (score = 0.9)
    for tool_name, ff, ft, rf, rt in FIRING_RESOLVED_SPECS:
        fmts = by_tool.get(tool_name, [])
        firing = _find_format(fmts, ff, ft)
        resolved = _find_format(fmts, rf, rt)
        if not firing or not resolved:
            fr_missing.append(f"{tool_name}: {ft} <-> {rt}")
            continue
        fr_matched += 1
        shared_phs = sorted(set(_placeholders(firing[1], firing[2])) | set(_placeholders(resolved[1], resolved[2])))
        for _ in range(samples_per_fr_pair):
            bindings = _sample_bindings(shared_phs, values, rng)
            fa = pp.scrub_secrets(_render_template(firing[1], firing[2], bindings))
            rb = pp.scrub_secrets(_render_template(resolved[1], resolved[2], bindings))
            if fa and rb and fa != rb:
                dedup_pairs.append({
                    "a": fa,
                    "b": rb,
                    "score": 0.9,
                    "pair_type": "firing_resolved",
                    "source_system": tool_name,
                    "synthetic_source": "formats.toml",
                })

    # 2. Cross-service issue pairs (0.75 same incident, 0.15 same-tool hard neg, 0.0 cross-theme)
    theme_events: dict[str, list[tuple[str, str, str]]] = {}
    for theme, specs in INCIDENT_THEMES.items():
        resolved_specs: list[tuple[str, str, str, str]] = []
        for tool_name, title_sub in specs:
            fmt = _find_by_title(by_tool.get(tool_name, []), title_sub)
            if fmt and not _is_none_nature_format(fmt[1], fmt[2]):
                resolved_specs.append((tool_name, fmt[0], fmt[1], fmt[2]))
        if len(resolved_specs) < 2:
            continue

        theme_pool: list[tuple[str, str, str]] = []
        for inc_idx in range(incidents_per_theme):
            inc_id = f"fmt_{theme}_{inc_idx:03d}"
            # Shared host/app/store binding so texts within one scenario refer to the same environment.
            shared_keys = ["host", "app", "store", "job", "database", "volume", "dataset", "folder", "vm", "period", "days", "percent", "date", "jenkins", "store_error", "net_error", "repo_error", "vm_error", "deploy_error", "apt_error", "cert_error", "docker_error"]
            shared_b = _sample_bindings(shared_keys, values, rng)
            for err_key, choices in THEME_ERROR_OVERRIDES.get(theme, {}).items():
                shared_b[err_key] = rng.choice(choices)
            inc_items: list[tuple[str, str]] = []
            for tool_name, _, title, summary in resolved_specs:
                phs = _placeholders(title, summary)
                b = dict(shared_b)
                for ph in phs:
                    if ph not in b:
                        b.update(_sample_bindings([ph], values, rng))
                txt = pp.scrub_secrets(_render_template(title, summary, b))
                if txt:
                    inc_items.append((tool_name, txt))
                    theme_pool.append((inc_id, tool_name, txt))

            # Positive cross-tool incident pairs (0.75)
            for i in range(len(inc_items)):
                for j in range(i + 1, len(inc_items)):
                    if inc_items[i][0] != inc_items[j][0]:
                        issue_pairs.append({
                            "a": inc_items[i][1],
                            "b": inc_items[j][1],
                            "score": 0.75,
                            "pair_type": "same_incident",
                            "incident_id": inc_id,
                            "synthetic_source": "formats.toml",
                        })

            # Hard negatives: same tool, format outside this theme (0.15)
            theme_titles = {title_sub.lower() for _, title_sub in specs}
            for tool_name, txt in inc_items:
                other_fmts = [
                    (t, s) for _, t, s in by_tool.get(tool_name, [])
                    if not _is_none_nature_format(t, s) and all(sub not in t.lower() for sub in theme_titles)
                ]
                if other_fmts:
                    nt, ns = rng.choice(other_fmts)
                    nb = _sample_bindings(_placeholders(nt, ns), values, rng)
                    neg_txt = pp.scrub_secrets(_render_template(nt, ns, nb))
                    if neg_txt and neg_txt != txt:
                        issue_pairs.append({
                            "a": txt,
                            "b": neg_txt,
                            "score": 0.15,
                            "pair_type": "hard_negative_same_tool",
                            "incident_id": inc_id,
                            "source_system": tool_name,
                            "synthetic_source": "formats.toml",
                        })
        theme_events[theme] = theme_pool

    # Random cross-theme unrelated negatives (0.0), balanced to ~25% of issue pairs.
    themes = sorted(theme_events)
    if len(themes) >= 2:
        target_zero = max(len(issue_pairs) // 3, 1)
        for _ in range(target_zero):
            ta, tb = rng.sample(themes, 2)
            _, _, xa = rng.choice(theme_events[ta])
            _, _, xb = rng.choice(theme_events[tb])
            if xa != xb:
                issue_pairs.append({
                    "a": xa,
                    "b": xb,
                    "score": 0.0,
                    "pair_type": "cross_theme_negative",
                    "synthetic_source": "formats.toml",
                })

    # Deduplicate identical masked pairs cleanly.
    def _dedup_pairs(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        seen: set[tuple[str, str, float]] = set()
        kept: list[dict[str, Any]] = []
        for it in items:
            ha = template_hash(pp.mask_message(it["a"]))
            hb = template_hash(pp.mask_message(it["b"]))
            key = (min(ha, hb), max(ha, hb), float(it["score"]))
            if ha == hb and float(it["score"]) < 0.9:
                continue
            if key in seen:
                continue
            seen.add(key)
            kept.append(it)
        return kept

    dedup_pairs = _dedup_pairs(dedup_pairs)
    issue_pairs = _dedup_pairs(issue_pairs)

    def _score_counts(items: list[dict[str, Any]]) -> dict[str, int]:
        out: dict[str, int] = {}
        for it in items:
            k = str(it["score"])
            out[k] = out.get(k, 0) + 1
        return dict(sorted(out.items()))

    stats = {
        "tools": len(by_tool),
        "firing_resolved_specs_matched": fr_matched,
        "firing_resolved_specs_missing": fr_missing,
        "dedup_pairs_total": len(dedup_pairs),
        "dedup_by_score": _score_counts(dedup_pairs),
        "issue_pairs_total": len(issue_pairs),
        "issue_by_score": _score_counts(issue_pairs),
        "themes": {k: len(v) for k, v in sorted(theme_events.items())},
    }
    return dedup_pairs, issue_pairs, stats


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--formats", default=str(DEFAULT_FORMATS_PATH))
    p.add_argument("--out-dedup", default="data/format_dedup_pairs.jsonl")
    p.add_argument("--out-issue", default="data/format_issue_pairs.jsonl")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--samples-per-format", type=int, default=4)
    p.add_argument("--samples-per-fr-pair", type=int, default=6)
    p.add_argument("--incidents-per-theme", type=int, default=12)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    dedup, issue, stats = build_pairs(
        safe_path(args.formats),
        seed=args.seed,
        samples_per_format=args.samples_per_format,
        samples_per_fr_pair=args.samples_per_fr_pair,
        incidents_per_theme=args.incidents_per_theme,
    )
    if args.self_test:
        assert stats["firing_resolved_specs_missing"] == [], f"Missing F/R specs: {stats['firing_resolved_specs_missing']}"
        assert stats["dedup_by_score"].get("1.0", 0) > 0
        assert stats["dedup_by_score"].get("0.9", 0) > 0
        assert stats["dedup_by_score"].get("0.0", 0) > 0
        assert stats["issue_by_score"].get("0.75", 0) > 0
        assert stats["issue_by_score"].get("0.15", 0) > 0
        assert stats["issue_by_score"].get("0.0", 0) > 0
        # Ensure zero unrendered placeholders or obvious leaked tokens.
        for row in dedup + issue:
            assert "{" not in row["a"] and "{" not in row["b"], f"Unrendered placeholder: {row}"
        print(f"build_format_pairs self-test OK: {json.dumps(stats)}")
        return

    print(json.dumps(stats, indent=2))
    if not args.dry_run:
        _write_jsonl(safe_path(args.out_dedup), dedup)
        _write_jsonl(safe_path(args.out_issue), issue)
        print(f"Wrote {len(dedup)} dedup pairs -> {args.out_dedup}")
        print(f"Wrote {len(issue)} issue pairs -> {args.out_issue}")


if __name__ == "__main__":
    main()
