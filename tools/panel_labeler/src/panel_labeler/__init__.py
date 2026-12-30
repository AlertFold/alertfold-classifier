"""Standalone, taxonomy-agnostic multi-model consensus labeler."""

from panel_labeler.adapters.base import AnnotatorResult
from panel_labeler.config import LabelerConfig, load_config

__version__ = "0.1.0"
__all__ = ["AnnotatorResult", "LabelerConfig", "load_config", "__version__"]
