"""chezzz: Local post-game chess analyzer."""

from chezzz.analyzer import analyze_game, analyze_pgn_file, analyze_pgn_text, make_cache_key
from chezzz.api import create_app
from chezzz.db import Database, SQLiteEvalCache
from chezzz.models import (
    AnalysisStats,
    Classification,
    EngineEvalSettings,
    EvalCache,
    EvalCacheKey,
    GameAnalysis,
    PRESET_NODE_LIMITS,
    PVLine,
    PlyAnalysis,
    PositionEval,
    SearchLimit,
    SpeedPreset,
)
from chezzz.openings import Opening, OpeningBook
from chezzz.pool import (
    EnginePool,
    default_worker_count,
    detect_physical_cores,
    max_worker_count,
    resolve_worker_count,
)

__all__ = [
    "AnalysisStats",
    "Classification",
    "Database",
    "EngineEvalSettings",
    "EnginePool",
    "EvalCache",
    "EvalCacheKey",
    "GameAnalysis",
    "Opening",
    "OpeningBook",
    "PRESET_NODE_LIMITS",
    "PVLine",
    "PlyAnalysis",
    "PositionEval",
    "SQLiteEvalCache",
    "SearchLimit",
    "SpeedPreset",
    "analyze_game",
    "analyze_pgn_file",
    "analyze_pgn_text",
    "create_app",
    "default_worker_count",
    "detect_physical_cores",
    "make_cache_key",
    "max_worker_count",
    "resolve_worker_count",
]
