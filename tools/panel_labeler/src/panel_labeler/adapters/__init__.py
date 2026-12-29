"""Adapter factory for panel-labeler."""

from __future__ import annotations

from panel_labeler.adapters.base import AnnotatorResult, BaseAdapter
from panel_labeler.adapters.cli_tool import CliToolAdapter
from panel_labeler.adapters.decider import DeciderAdapter
from panel_labeler.adapters.gemini_native import GeminiNativeAdapter
from panel_labeler.adapters.openai_compat import OpenAICompatAdapter
from panel_labeler.config import AnnotatorConfig, TaskConfig

ADAPTER_CLASSES: dict[str, type[BaseAdapter]] = {
    "openai_compat": OpenAICompatAdapter,
    "gemini_native": GeminiNativeAdapter,
    "decider": DeciderAdapter,
    "cli": CliToolAdapter,
}


def build_adapter(name: str, cfg: AnnotatorConfig, task: TaskConfig) -> BaseAdapter:
    cls = ADAPTER_CLASSES.get(cfg.adapter)
    if cls is None:
        raise ValueError(f"Unknown adapter type: {cfg.adapter!r}")
    return cls(name, cfg, task)


__all__ = ["ADAPTER_CLASSES", "AnnotatorResult", "BaseAdapter", "build_adapter"]
