"""Abstract AnalysisEngine interface and normalized BLACK-perspective data structures."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from baduk_coach.core.board import GoBoard


@dataclass
class MoveInfo:
    move: str
    visits: int
    winrate_black: float
    score_lead_black: float
    prior: float = 0.0
    utility: float = 0.0
    pv: list[str] = field(default_factory=list)
    ownership: list[float] | None = None

    def winrate_for(self, color: str) -> float:
        return self.winrate_black if color.upper().startswith("B") else 1.0 - self.winrate_black

    def score_lead_for(self, color: str) -> float:
        return self.score_lead_black if color.upper().startswith("B") else -self.score_lead_black

    def to_dict(self, perspective: str = "B") -> dict[str, Any]:
        return {
            "move": self.move,
            "visits": self.visits,
            "winrate": round(self.winrate_for(perspective), 4),
            "winrate_black": round(self.winrate_black, 4),
            "score_lead": round(self.score_lead_for(perspective), 2),
            "score_lead_black": round(self.score_lead_black, 2),
            "prior": round(self.prior, 4),
            "pv": list(self.pv),
        }


@dataclass
class EngineAnalysis:
    turn_number: int
    current_player: str
    visits: int
    winrate_black: float
    score_lead_black: float
    move_infos: list[MoveInfo] = field(default_factory=list)
    ownership: list[float] | None = None  # len = size*size, row-major A19->T1, BLACK perspective (+1 B, -1 W)
    ownership_stdev: list[float] | None = None
    policy: list[float] | None = None
    raw_response: dict[str, Any] = field(default_factory=dict)

    def winrate_for(self, color: str) -> float:
        return self.winrate_black if color.upper().startswith("B") else 1.0 - self.winrate_black

    def score_lead_for(self, color: str) -> float:
        return self.score_lead_black if color.upper().startswith("B") else -self.score_lead_black


class AnalysisEngine(ABC):
    """Abstract base class for Go evaluation engines."""

    @abstractmethod
    def analyze(
        self,
        board: GoBoard,
        max_visits: int = 100,
        include_ownership: bool = True,
        include_ownership_stdev: bool = True,
        include_policy: bool = True,
        include_moves_ownership: bool = False,
        allow_moves: list[dict[str, Any]] | None = None,
        avoid_moves: list[dict[str, Any]] | None = None,
        override_settings: dict[str, Any] | None = None,
    ) -> EngineAnalysis:
        """Analyze the given board position and return normalized BLACK-perspective results."""

    def close(self) -> None:
        """Cleanly release engine resources."""
        return None
