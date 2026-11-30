"""Layer 2: KataGo Analysis Engine adapter, fallback engine, and neuro-symbolic feature extractor."""

from .base import AnalysisEngine, EngineAnalysis, MoveInfo
from .features import (
    assess_weak_groups,
    compute_9_region_ownership,
    diff_9_region_ownership,
    summarize_position_facts,
)
from .katago import KataGoAnalysisEngine, build_katago_env, ensure_katago_executable
from .mock import HeuristicFallbackEngine

__all__ = [
    "AnalysisEngine",
    "EngineAnalysis",
    "MoveInfo",
    "KataGoAnalysisEngine",
    "build_katago_env",
    "ensure_katago_executable",
    "HeuristicFallbackEngine",
    "compute_9_region_ownership",
    "diff_9_region_ownership",
    "assess_weak_groups",
    "summarize_position_facts",
]
