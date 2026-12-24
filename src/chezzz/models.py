"""Domain models and cache key types for the chezzz analyzer."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Literal, Protocol


class Classification(str, Enum):
    """Move quality classifications (Brilliant deferred until SEE is implemented)."""

    BOOK = "Book"
    BEST = "Best"
    GREAT = "Great"
    EXCELLENT = "Excellent"
    GOOD = "Good"
    INACCURACY = "Inaccuracy"
    MISTAKE = "Mistake"
    BLUNDER = "Blunder"
    MISS = "Miss"


class SpeedPreset(str, Enum):
    """Node-limit presets for game analysis."""

    FAST = "fast"
    BALANCED = "balanced"
    DEEP = "deep"


PRESET_NODE_LIMITS: dict[SpeedPreset, int] = {
    SpeedPreset.FAST: 200_000,
    SpeedPreset.BALANCED: 1_000_000,
    SpeedPreset.DEEP: 4_000_000,
}


@dataclass(frozen=True)
class SearchLimit:
    """Engine search limit expressed in nodes or depth."""

    kind: Literal["nodes", "depth"]
    value: int

    def __post_init__(self) -> None:
        if self.value <= 0:
            raise ValueError(f"SearchLimit value must be positive, got {self.value}")

    @classmethod
    def from_preset(cls, preset: SpeedPreset) -> SearchLimit:
        return cls(kind="nodes", value=PRESET_NODE_LIMITS[preset])


_MANAGED_UCI_KEY_NAMES = frozenset({"uci_chess960", "uci_variant", "multipv", "ponder"})


@dataclass(frozen=True)
class EngineEvalSettings:
    """Canonicalizable UCI engine evaluation settings used in cache keys."""

    threads: int = 1
    hash_mb: int = 128
    extra_uci: tuple[tuple[str, str], ...] = ()

    def canonical_key(self) -> str:
        """Return a deterministic string representation of all evaluation settings."""
        filtered_extra = (
            (str(k), str(v))
            for k, v in self.extra_uci
            if str(k).lower() not in _MANAGED_UCI_KEY_NAMES
        )
        payload = {
            "threads": self.threads,
            "hash_mb": self.hash_mb,
            "extra_uci": sorted(filtered_extra, key=lambda item: (item[0], item[1])),
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":"))


@dataclass(frozen=True)
class EvalCacheKey:
    """Cache key for engine evaluations: FEN (EPD), variant, engine version, limit, MultiPV, settings."""

    fen_epd: str
    engine_version: str
    limit_kind: Literal["nodes", "depth"]
    limit_value: int
    multipv: int
    eval_settings: str
    chess960: bool = False


class EvalCache(Protocol):
    """Protocol implemented by dict caches and SQLiteEvalCache."""

    def get(self, key: EvalCacheKey) -> PositionEval | None: ...

    def __setitem__(self, key: EvalCacheKey, value: PositionEval) -> None: ...


@dataclass(frozen=True)
class PVLine:
    """A single principal variation line from an engine evaluation (White POV)."""

    rank: int
    score_cp: int | None
    mate_in: int | None
    win_prob_white: float
    moves_uci: tuple[str, ...]
    depth: int | None = None
    nodes: int | None = None


@dataclass(frozen=True)
class PositionEval:
    """Evaluation result for a single chess position."""

    fen: str
    pvs: tuple[PVLine, ...]
    is_terminal: bool = False
    terminal_outcome: Literal["white_win", "black_win", "draw"] | None = None

    def top_win_prob_white(self) -> float:
        """Return White's win probability (0-100) for the top line or terminal outcome."""
        if self.is_terminal:
            if self.terminal_outcome == "white_win":
                return 100.0
            if self.terminal_outcome == "black_win":
                return 0.0
            if self.terminal_outcome == "draw":
                return 50.0
            raise ValueError("Terminal position missing terminal_outcome")
        if not self.pvs:
            raise ValueError("Non-terminal PositionEval has no PV lines")
        return self.pvs[0].win_prob_white

    def top_move_uci(self) -> str | None:
        """Return the top PV's first move in UCI notation, if available."""
        if not self.pvs or not self.pvs[0].moves_uci:
            return None
        return self.pvs[0].moves_uci[0]


@dataclass(frozen=True)
class PlyAnalysis:
    """Analysis result for a single half-move (ply) in a game."""

    ply: int
    move_number: int
    color: Literal["white", "black"]
    fen_before: str
    move_uci: str
    move_san: str
    best_move_uci: str | None
    best_move_san: str | None
    score_cp_after: int | None
    mate_in_after: int | None
    win_prob_before: float
    win_prob_after: float
    win_prob_loss: float
    move_accuracy: float
    classification: Classification
    second_best_gap: float | None
    pvs_before: tuple[PVLine, ...]


@dataclass(frozen=True)
class AnalysisStats:
    """Execution and cache statistics for a game analysis run."""

    elapsed_seconds: float
    pass1_engine_calls: int
    pass2_engine_calls: int
    cache_hits: int
    total_nodes: int


@dataclass(frozen=True)
class GameAnalysis:
    """Complete post-game analysis result."""

    white: str
    black: str
    result: str
    event: str
    date: str
    eco: str
    engine_version: str
    limit: SearchLimit
    white_accuracy: float
    black_accuracy: float
    white_counts: dict[str, int]
    black_counts: dict[str, int]
    plies: tuple[PlyAnalysis, ...]
    stats: AnalysisStats
    opening_name: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize analysis into a JSON-compatible dictionary."""
        data = asdict(self)
        for ply_item in data["plies"]:
            ply_item["classification"] = (
                ply_item["classification"].value
                if isinstance(ply_item["classification"], Classification)
                else str(ply_item["classification"])
            )
        return data
