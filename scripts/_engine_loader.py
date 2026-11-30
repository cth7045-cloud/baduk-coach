"""Helper to resolve KataGo engine or fallback cleanly across scripts."""

from __future__ import annotations

import json
import os
from pathlib import Path

from baduk_coach.engine.base import AnalysisEngine
from baduk_coach.engine.katago import KataGoAnalysisEngine
from baduk_coach.engine.mock import HeuristicFallbackEngine

ROOT = Path(__file__).resolve().parent.parent


def load_engine(mode: str = "auto") -> AnalysisEngine:
    manifest = ROOT / "bin" / "katago_paths.json"
    if mode == "mock":
        return HeuristicFallbackEngine()

    if mode in ("auto", "katago"):
        bin_p = os.environ.get("KATAGO_BIN")
        mod_p = os.environ.get("KATAGO_MODEL")
        cfg_p = os.environ.get("KATAGO_CFG")
        if bin_p and mod_p and cfg_p:
            return KataGoAnalysisEngine(bin_p, mod_p, cfg_p)
        if manifest.exists():
            data = json.loads(manifest.read_text(encoding="utf-8"))
            return KataGoAnalysisEngine(data["binary_path"], data["model_path"], data["config_path"])
        if mode == "katago":
            raise FileNotFoundError(
                "KataGo manifest bin/katago_paths.json not found. Run scripts/setup_katago.py first."
            )
    return HeuristicFallbackEngine()
