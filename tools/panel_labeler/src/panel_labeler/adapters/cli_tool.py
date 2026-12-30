"""Generic headless CLI subprocess adapter with presets for claude, opencode, codex, gemini."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import shutil
import signal
import tempfile
import time
from pathlib import Path
from typing import Any

from panel_labeler.adapters.base import (
    AdapterError,
    AnnotatorResult,
    BaseAdapter,
    parse_label_json,
    strip_fenced_json,
)

KILL_GRACE_S = 5.0

# Built-in presets capturing each CLI's headless quirks:
# - claude: no tools, since the alert texts are not trusted; omit --bare so logged-in OAuth works; check `is_error` before reading `.result`
# - opencode: prompt is positional (`-p` is --password); emits JSONL events
# - codex: `codex exec` read-only sandbox; clean final message on stdout
# - gemini: non-interactive JSON output mode
CLI_PRESETS: dict[str, dict[str, Any]] = {
    "claude": {
        "cmd": ["claude", "-p", "--output-format", "json", "--permission-mode", "dontAsk", "--tools", ""],
        "stdin_mode": True,
        "parser": "json_field",
        "json_field": "result",
        "unset_env": ["ANTHROPIC_API_KEY"],
    },
    "opencode": {
        "cmd": ["opencode", "run", "{prompt}", "--format", "json"],
        "stdin_mode": False,
        "parser": "jsonl_events",
        "unset_env": [],
    },
    "codex": {
        "cmd": ["codex", "exec", "--skip-git-repo-check", "--ephemeral", "--sandbox", "read-only", "-"],
        "stdin_mode": True,
        "parser": "fenced_json",
        "unset_env": ["OPENAI_API_KEY"],
    },
    "gemini": {
        "cmd": ["gemini", "-p", "{prompt}", "--output-format", "json"],
        "stdin_mode": False,
        "parser": "json_field",
        "json_field": "response",
        "unset_env": [],
    },
}


def _extract_opencode_text(stdout: str) -> str:
    """Extract the final assistant text from OpenCode JSONL event output."""
    last_text = ""
    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            evt = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(evt, dict):
            continue
        part = evt.get("part")
        if isinstance(part, dict) and isinstance(part.get("text"), str) and part["text"].strip():
            last_text = part["text"]
        elif evt.get("type") in ("text", "message", "assistant") and isinstance(evt.get("text"), str):
            last_text = evt["text"]
        elif isinstance(evt.get("content"), str) and evt["content"].strip():
            last_text = evt["content"]
    return last_text or stdout


def parse_cli_stdout(
    stdout: str,
    parser: str,
    *,
    json_field: str | None = None,
    regex_pattern: str | None = None,
    preset: str | None = None,
) -> tuple[str, dict[str, int]]:
    """Parse CLI stdout into (model_text, usage)."""
    usage: dict[str, int] = {}
    if parser == "json_field":
        try:
            obj = json.loads(stdout.strip())
        except json.JSONDecodeError as exc:
            raise AdapterError(f"Expected JSON envelope from CLI: {exc}: {stdout[:200]}", retryable=True) from exc
        if isinstance(obj, dict):
            if preset == "claude" and obj.get("is_error"):
                raise AdapterError(f"claude returned is_error=true: {str(obj.get('result'))[:250]}", retryable=False)
            raw_u = obj.get("usage")
            if isinstance(raw_u, dict):
                for src_k, dst_k in (("input_tokens", "prompt_tokens"), ("output_tokens", "completion_tokens")):
                    if isinstance(raw_u.get(src_k), (int, float)):
                        usage[dst_k] = int(raw_u[src_k])
            if preset == "claude" and isinstance(obj.get("structured_output"), dict):
                return json.dumps(obj["structured_output"]), usage
            field = json_field or "result"
            if field in obj:
                val = obj[field]
                return (val if isinstance(val, str) else json.dumps(val)), usage
        return stdout, usage

    if parser == "jsonl_events":
        return _extract_opencode_text(stdout), usage

    if parser == "jsonl_last":
        lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()]
        if not lines:
            raise AdapterError("Empty JSONL stdout from CLI", retryable=True)
        return lines[-1], usage

    if parser == "regex_json":
        if not regex_pattern:
            return strip_fenced_json(stdout), usage
        m = re.search(regex_pattern, stdout, re.DOTALL)
        if not m:
            raise AdapterError(f"regex_pattern {regex_pattern!r} matched nothing in CLI stdout", retryable=True)
        return (m.group(1) if m.groups() else m.group(0)), usage

    # Default: fenced_json
    return strip_fenced_json(stdout), usage


async def _kill_process_tree(proc: asyncio.subprocess.Process) -> None:
    """Kill the CLI and its descendants (it leads its own session), then reap it within a bound."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        if proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
    # A descendant that left the session may still hold the pipes open: never wait for it.
    with contextlib.suppress(asyncio.TimeoutError):
        await asyncio.wait_for(proc.wait(), timeout=KILL_GRACE_S)


def _write_schema_file(schema: dict[str, Any]) -> Path:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as sf:
        json.dump(schema, sf)
        return Path(sf.name)


class CliToolAdapter(BaseAdapter):
    def _resolved_spec(self) -> dict[str, Any]:
        base = dict(CLI_PRESETS.get(self.cfg.preset or "", {}))
        cmd = list(self.cfg.cmd) if self.cfg.cmd else list(base.get("cmd", []))
        stdin_mode = self.cfg.stdin_mode if self.cfg.stdin_mode is not None else bool(base.get("stdin_mode", True))
        parser = self.cfg.parser or str(base.get("parser", "fenced_json"))
        json_field = self.cfg.json_field or base.get("json_field")
        unset_env = list(dict.fromkeys([*base.get("unset_env", []), *self.cfg.unset_env]))
        return {
            "cmd": cmd,
            "stdin_mode": stdin_mode,
            "parser": parser,
            "json_field": json_field,
            "unset_env": unset_env,
        }

    def check_ready(self) -> tuple[bool, str]:
        spec = self._resolved_spec()
        if not spec["cmd"]:
            return False, "empty CLI command"
        binary = spec["cmd"][0]
        found = shutil.which(binary)
        if not found:
            return False, f"CLI binary not found on PATH: {binary}"
        return True, f"binary={found}"

    async def label(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: dict[str, Any],
        *,
        is_arbiter: bool = False,
    ) -> AnnotatorResult:
        spec = self._resolved_spec()
        full_prompt = (
            f"{system_prompt}\n\n"
            f"Respond with ONLY a single JSON object matching this schema (no markdown, no prose):\n"
            f"{json.dumps(schema)}\n\n"
            f"{user_prompt}"
        )

        schema_file: Path | None = None
        cmd = [part.replace("{prompt}", full_prompt) for part in spec["cmd"]]
        if self.cfg.preset == "claude" and self.cfg.use_json_schema and "--json-schema" not in cmd:
            cmd.extend(["--json-schema", json.dumps(schema)])
        elif self.cfg.preset == "codex" and self.cfg.use_json_schema and "--output-schema" not in cmd:
            schema_file = await asyncio.to_thread(_write_schema_file, schema)
            # Place --output-schema before trailing "-" stdin marker if present.
            if cmd and cmd[-1] == "-":
                cmd = [*cmd[:-1], "--output-schema", str(schema_file), "-"]
            else:
                cmd.extend(["--output-schema", str(schema_file)])

        env = dict(os.environ)
        for var in spec["unset_env"]:
            env.pop(var, None)
        env.update(self.cfg.env)

        stdin_bytes = full_prompt.encode("utf-8") if spec["stdin_mode"] else None
        t0 = time.monotonic()
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdin=asyncio.subprocess.PIPE if stdin_bytes is not None else asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
                start_new_session=True,
            )
            try:
                stdout_b, stderr_b = await asyncio.wait_for(
                    proc.communicate(stdin_bytes), timeout=self.cfg.timeout_s
                )
            except asyncio.TimeoutError as exc:
                await _kill_process_tree(proc)
                raise AdapterError(f"CLI timed out after {self.cfg.timeout_s}s: {cmd[0]}", retryable=True) from exc
            except asyncio.CancelledError:
                await _kill_process_tree(proc)
                raise
        except FileNotFoundError as exc:
            raise AdapterError(f"CLI binary not found: {cmd[0]}", retryable=False) from exc
        finally:
            if schema_file is not None:
                await asyncio.to_thread(schema_file.unlink, missing_ok=True)

        latency_ms = (time.monotonic() - t0) * 1000.0
        stdout = stdout_b.decode("utf-8", errors="replace")
        stderr = stderr_b.decode("utf-8", errors="replace")
        if proc.returncode != 0:
            raise AdapterError(
                f"CLI {cmd[0]} exited {proc.returncode}: {(stderr or stdout)[:250]}",
                retryable=False,
            )

        text, usage = parse_cli_stdout(
            stdout,
            spec["parser"],
            json_field=spec["json_field"],
            regex_pattern=self.cfg.regex_pattern,
            preset=self.cfg.preset,
        )
        return parse_label_json(
            text,
            self.task.choices,
            self.task.secondary_choices,
            probs=None,
            usage=usage,
            latency_ms=latency_ms,
            raw_response={"stdout": stdout[:4000], "stderr": stderr[:1000]},
        )
