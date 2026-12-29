"""TOML configuration loader and Pydantic schema validation for panel-labeler."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

AdapterType = Literal["openai_compat", "gemini_native", "decider", "cli"]
CliParserType = Literal["json_field", "jsonl_events", "fenced_json", "jsonl_last", "regex_json"]


class TaskConfig(BaseModel):
    name: str = "classification"
    choices: list[str] = Field(min_length=2)
    secondary_choices: list[str] | None = None
    system_prompt: str | None = None
    system_prompt_file: str | None = None
    prompt_tag: str = "v1"
    user_template: str = "Text:\n{text}"
    choice_descriptions: dict[str, str] = Field(default_factory=dict)
    output_schema: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _validate_choices(self) -> "TaskConfig":
        if len(set(self.choices)) != len(self.choices):
            raise ValueError("task.choices must not contain duplicates")
        if self.secondary_choices is not None and len(set(self.secondary_choices)) != len(self.secondary_choices):
            raise ValueError("task.secondary_choices must not contain duplicates")
        return self

    def resolved_system_prompt(self, config_dir: Path) -> str:
        parts: list[str] = []
        if self.system_prompt_file:
            p = (config_dir / self.system_prompt_file).resolve()
            if not p.exists():
                raise FileNotFoundError(f"system_prompt_file not found: {p}")
            parts.append(p.read_text(encoding="utf-8").strip())
        if self.system_prompt:
            parts.append(self.system_prompt.strip())
        if not parts:
            choices_txt = ", ".join(self.choices)
            return f"Classify the input text into exactly one label from: {choices_txt}. Output JSON only."
        return "\n\n".join(parts)

    def resolved_schema(self, include_arbiter_fields: bool = False) -> dict[str, Any]:
        if self.output_schema is not None and not include_arbiter_fields:
            return self.output_schema

        props: dict[str, Any] = {
            "rationale": {
                "type": "string",
                "description": "Concise reasoning before committing to the label.",
            },
            "label": {
                "type": "string",
                "enum": list(self.choices),
            },
        }
        required = ["rationale", "label"]

        if self.secondary_choices:
            props["secondary"] = {
                "type": ["string", "null"],
                "enum": [*self.secondary_choices, None],
            }
            required.append("secondary")

        props["confidence"] = {
            "type": "string",
            "enum": ["low", "medium", "high"],
        }
        required.append("confidence")

        if include_arbiter_fields:
            props["winning_annotator"] = {"type": "string"}
            props["drop_item"] = {"type": "boolean"}
            required.extend(["winning_annotator", "drop_item"])

        return {
            "type": "object",
            "additionalProperties": False,
            "required": required,
            "properties": props,
        }


class AnnotatorConfig(BaseModel):
    adapter: AdapterType
    model: str
    base_url: str | None = None
    api_key_env: str | None = None
    weight: float = Field(default=1.0, gt=0.0)
    parallel: int = Field(default=4, ge=1)
    rpm_limit: float | None = Field(default=None, gt=0.0)
    timeout_s: float = Field(default=60.0, gt=0.0)
    retries: int = Field(default=3, ge=0)
    temperature: float = Field(default=0.0, ge=0.0)
    max_tokens: int = Field(default=512, ge=16)
    logprobs: bool = False
    top_logprobs: int = Field(default=10, ge=1, le=20)
    response_format: str = "json_schema"  # json_schema | json_object | none
    extra_body: dict[str, Any] = Field(default_factory=dict)
    headers: dict[str, str] = Field(default_factory=dict)
    pricing_id: str | None = None  # optional models.dev provider/model_id override

    # Decider / choice-probability specific
    endpoint_path: str | None = None
    choice_key: str = "label"

    # CLI adapter specific
    preset: Literal["claude", "opencode", "codex", "gemini"] | None = None
    cmd: list[str] | None = None
    stdin_mode: bool | None = None
    unset_env: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    parser: CliParserType | None = None
    json_field: str | None = None
    regex_pattern: str | None = None
    use_json_schema: bool = True

    @model_validator(mode="after")
    def _validate_adapter(self) -> "AnnotatorConfig":
        if self.adapter == "cli" and not (self.preset or self.cmd):
            raise ValueError("cli adapter requires either `preset` or `cmd`")
        if self.adapter in ("openai_compat", "decider") and not self.base_url:
            if self.adapter == "openai_compat":
                self.base_url = "https://api.openai.com/v1"
        return self


class PanelConfig(BaseModel):
    annotators: list[str] = Field(min_length=1)
    arbiter: str | None = None
    min_consensus_ratio: float = Field(default=0.8, gt=0.0, le=1.0)
    arbitrate_splits: bool = True
    arbitrate_3_2: bool = True
    human_overrides: bool = True
    priority_choices: list[str] = Field(default_factory=list)
    blend_mode: Literal["weighted", "equal"] = "weighted"
    arbiter_prompt_tag: str | None = None


class LabelerConfig(BaseModel):
    task: TaskConfig
    annotators: dict[str, AnnotatorConfig]
    panel: PanelConfig
    config_dir: Path = Field(default_factory=Path.cwd, exclude=True)

    @model_validator(mode="after")
    def _validate_refs(self) -> "LabelerConfig":
        missing = [name for name in self.panel.annotators if name not in self.annotators]
        if missing:
            raise ValueError(f"panel.annotators references undefined annotator(s): {missing}")
        if self.panel.arbiter and self.panel.arbiter not in self.annotators:
            raise ValueError(f"panel.arbiter {self.panel.arbiter!r} is not defined in [annotators]")
        bad_prio = [c for c in self.panel.priority_choices if c not in self.task.choices]
        if bad_prio:
            raise ValueError(f"panel.priority_choices contains unknown choice(s): {bad_prio}")
        return self


def apply_panel_overrides(
    cfg: LabelerConfig,
    *,
    annotators: str | None = None,
    arbiter: str | None = None,
) -> LabelerConfig:
    """Filter `cfg.panel.annotators` and optionally override `cfg.panel.arbiter` in place.

    Raises `SystemExit` with a clear message listing available annotator names on invalid input.
    """
    available = sorted(cfg.annotators)
    if annotators is not None:
        picked = list(dict.fromkeys(a.strip() for a in annotators.split(",") if a.strip()))
        if not picked:
            raise SystemExit(
                f"--annotators resolved to an empty list; available annotators: {available}"
            )
        bad = [a for a in picked if a not in cfg.annotators]
        if bad:
            raise SystemExit(
                f"Unknown annotator(s) in --annotators: {bad}; available annotators: {available}"
            )
        cfg.panel.annotators = picked

    if arbiter is not None:
        arb = arbiter.strip()
        if arb.lower() in ("none", "off", ""):
            cfg.panel.arbiter = None
        elif arb not in cfg.annotators:
            raise SystemExit(f"Unknown arbiter: {arb!r}; available annotators: {available}")
        else:
            cfg.panel.arbiter = arb

    return cfg


def load_config(path: str | Path) -> LabelerConfig:
    cfg_path = Path(path).expanduser().resolve()
    raw = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
    raw["config_dir"] = cfg_path.parent
    return LabelerConfig.model_validate(raw)
