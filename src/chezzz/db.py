"""SQLite WAL persistence for analyzed games and engine evaluation cache."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from chezzz.models import (
    EvalCacheKey,
    GameAnalysis,
    PVLine,
    PositionEval,
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS eval_cache (
    fen_epd TEXT NOT NULL,
    chess960 INTEGER NOT NULL,
    engine_version TEXT NOT NULL,
    limit_kind TEXT NOT NULL,
    limit_value INTEGER NOT NULL,
    multipv INTEGER NOT NULL,
    eval_settings TEXT NOT NULL,
    eval_json TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (fen_epd, chess960, engine_version, limit_kind, limit_value, multipv, eval_settings)
);

CREATE TABLE IF NOT EXISTS games (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL DEFAULT 'pgn',
    external_id TEXT,
    pgn TEXT NOT NULL,
    white TEXT NOT NULL,
    black TEXT NOT NULL,
    result TEXT NOT NULL,
    event TEXT NOT NULL,
    date TEXT NOT NULL,
    eco TEXT NOT NULL DEFAULT '',
    opening_name TEXT NOT NULL DEFAULT '',
    engine_version TEXT NOT NULL,
    limit_kind TEXT NOT NULL,
    limit_value INTEGER NOT NULL,
    white_accuracy REAL NOT NULL,
    black_accuracy REAL NOT NULL,
    white_counts_json TEXT NOT NULL,
    black_counts_json TEXT NOT NULL,
    stats_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ply_analyses (
    game_id INTEGER NOT NULL REFERENCES games(id) ON DELETE CASCADE,
    ply INTEGER NOT NULL,
    move_number INTEGER NOT NULL,
    color TEXT NOT NULL,
    fen_before TEXT NOT NULL,
    move_uci TEXT NOT NULL,
    move_san TEXT NOT NULL,
    best_move_uci TEXT,
    best_move_san TEXT,
    score_cp_after INTEGER,
    mate_in_after INTEGER,
    win_prob_before REAL NOT NULL,
    win_prob_after REAL NOT NULL,
    win_prob_loss REAL NOT NULL,
    move_accuracy REAL NOT NULL,
    classification TEXT NOT NULL,
    second_best_gap REAL,
    pvs_before_json TEXT NOT NULL,
    PRIMARY KEY (game_id, ply)
);
"""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _serialize_pv(pv: PVLine) -> dict[str, Any]:
    return {
        "rank": pv.rank,
        "score_cp": pv.score_cp,
        "mate_in": pv.mate_in,
        "win_prob_white": pv.win_prob_white,
        "moves_uci": list(pv.moves_uci),
        "depth": pv.depth,
        "nodes": pv.nodes,
    }


def _deserialize_pv(data: dict[str, Any]) -> PVLine:
    return PVLine(
        rank=int(data["rank"]),
        score_cp=data.get("score_cp"),
        mate_in=data.get("mate_in"),
        win_prob_white=float(data["win_prob_white"]),
        moves_uci=tuple(data.get("moves_uci", ())),
        depth=data.get("depth"),
        nodes=data.get("nodes"),
    )


def _serialize_position_eval(ev: PositionEval) -> str:
    return json.dumps(
        {
            "fen": ev.fen,
            "pvs": [_serialize_pv(pv) for pv in ev.pvs],
            "is_terminal": ev.is_terminal,
            "terminal_outcome": ev.terminal_outcome,
        },
        separators=(",", ":"),
    )


def _deserialize_position_eval(raw: str) -> PositionEval:
    data = json.loads(raw)
    return PositionEval(
        fen=data["fen"],
        pvs=tuple(_deserialize_pv(item) for item in data.get("pvs", ())),
        is_terminal=bool(data.get("is_terminal", False)),
        terminal_outcome=data.get("terminal_outcome"),
    )


class SQLiteEvalCache:
    """EvalCache implementation backed by the SQLite `eval_cache` table."""

    def __init__(self, db: Database) -> None:
        self._db = db

    def get(self, key: EvalCacheKey) -> PositionEval | None:
        with self._db._lock:
            row = self._db._conn.execute(
                """
                SELECT eval_json FROM eval_cache
                WHERE fen_epd = ? AND chess960 = ? AND engine_version = ?
                  AND limit_kind = ? AND limit_value = ? AND multipv = ? AND eval_settings = ?
                """,
                (
                    key.fen_epd,
                    1 if key.chess960 else 0,
                    key.engine_version,
                    key.limit_kind,
                    key.limit_value,
                    key.multipv,
                    key.eval_settings,
                ),
            ).fetchone()
        if row is None:
            return None
        return _deserialize_position_eval(row["eval_json"])

    def __setitem__(self, key: EvalCacheKey, value: PositionEval) -> None:
        encoded = _serialize_position_eval(value)
        now = _utc_now_iso()
        with self._db._lock:
            self._db._conn.execute(
                """
                INSERT INTO eval_cache (
                    fen_epd, chess960, engine_version, limit_kind, limit_value,
                    multipv, eval_settings, eval_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(
                    fen_epd, chess960, engine_version, limit_kind, limit_value,
                    multipv, eval_settings
                ) DO UPDATE SET
                    eval_json = excluded.eval_json,
                    updated_at = excluded.updated_at
                """,
                (
                    key.fen_epd,
                    1 if key.chess960 else 0,
                    key.engine_version,
                    key.limit_kind,
                    key.limit_value,
                    key.multipv,
                    key.eval_settings,
                    encoded,
                    now,
                ),
            )
            self._db._conn.commit()

    def count(self) -> int:
        with self._db._lock:
            row = self._db._conn.execute("SELECT COUNT(*) AS n FROM eval_cache").fetchone()
        return int(row["n"])


class Database:
    """Thread-safe SQLite database wrapper for chezzz."""

    def __init__(self, db_path: Path | str = "chezzz.db") -> None:
        self._is_memory = str(db_path) == ":memory:"
        self._lock = threading.Lock()
        if self._is_memory:
            self._db_path = ":memory:"
        else:
            path = Path(db_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            self._db_path = str(path)

        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            if not self._is_memory:
                self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.executescript(_SCHEMA_SQL)
            self._conn.commit()

    def eval_cache(self) -> SQLiteEvalCache:
        """Return a SQLiteEvalCache backed by this database."""
        return SQLiteEvalCache(self)

    def save_game(
        self,
        pgn: str,
        analysis: GameAnalysis,
        source: str = "pgn",
        external_id: str | None = None,
    ) -> int:
        """Persist a GameAnalysis and all its plies in a single transaction."""
        created_at = _utc_now_iso()
        serialized = analysis.to_dict()
        with self._lock:
            with self._conn:
                cur = self._conn.execute(
                    """
                    INSERT INTO games (
                        source, external_id, pgn, white, black, result, event, date,
                        eco, opening_name, engine_version, limit_kind, limit_value,
                        white_accuracy, black_accuracy, white_counts_json,
                        black_counts_json, stats_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        source,
                        external_id,
                        pgn,
                        analysis.white,
                        analysis.black,
                        analysis.result,
                        analysis.event,
                        analysis.date,
                        analysis.eco,
                        analysis.opening_name,
                        analysis.engine_version,
                        analysis.limit.kind,
                        analysis.limit.value,
                        analysis.white_accuracy,
                        analysis.black_accuracy,
                        json.dumps(serialized["white_counts"]),
                        json.dumps(serialized["black_counts"]),
                        json.dumps(serialized["stats"]),
                        created_at,
                    ),
                )
                game_id = int(cur.lastrowid)
                ply_rows = [
                    (
                        game_id,
                        p.ply,
                        p.move_number,
                        p.color,
                        p.fen_before,
                        p.move_uci,
                        p.move_san,
                        p.best_move_uci,
                        p.best_move_san,
                        p.score_cp_after,
                        p.mate_in_after,
                        p.win_prob_before,
                        p.win_prob_after,
                        p.win_prob_loss,
                        p.move_accuracy,
                        p.classification.value,
                        p.second_best_gap,
                        json.dumps([_serialize_pv(pv) for pv in p.pvs_before]),
                    )
                    for p in analysis.plies
                ]
                self._conn.executemany(
                    """
                    INSERT INTO ply_analyses (
                        game_id, ply, move_number, color, fen_before, move_uci, move_san,
                        best_move_uci, best_move_san, score_cp_after, mate_in_after,
                        win_prob_before, win_prob_after, win_prob_loss, move_accuracy,
                        classification, second_best_gap, pvs_before_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    ply_rows,
                )
        return game_id

    def _row_to_summary(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": int(row["id"]),
            "source": row["source"],
            "external_id": row["external_id"],
            "white": row["white"],
            "black": row["black"],
            "result": row["result"],
            "event": row["event"],
            "date": row["date"],
            "eco": row["eco"],
            "opening_name": row["opening_name"],
            "engine_version": row["engine_version"],
            "limit": {"kind": row["limit_kind"], "value": int(row["limit_value"])},
            "white_accuracy": float(row["white_accuracy"]),
            "black_accuracy": float(row["black_accuracy"]),
            "white_counts": json.loads(row["white_counts_json"]),
            "black_counts": json.loads(row["black_counts_json"]),
            "stats": json.loads(row["stats_json"]),
            "created_at": row["created_at"],
        }

    def get_game(self, game_id: int) -> dict[str, Any] | None:
        """Fetch full game metadata, PGN, stats, and ordered ply analyses."""
        with self._lock:
            row = self._conn.execute("SELECT * FROM games WHERE id = ?", (game_id,)).fetchone()
            if row is None:
                return None
            ply_rows = self._conn.execute(
                "SELECT * FROM ply_analyses WHERE game_id = ? ORDER BY ply ASC",
                (game_id,),
            ).fetchall()

        detail = self._row_to_summary(row)
        detail["pgn"] = row["pgn"]
        detail["plies"] = [
            {
                "ply": int(p["ply"]),
                "move_number": int(p["move_number"]),
                "color": p["color"],
                "fen_before": p["fen_before"],
                "move_uci": p["move_uci"],
                "move_san": p["move_san"],
                "best_move_uci": p["best_move_uci"],
                "best_move_san": p["best_move_san"],
                "score_cp_after": p["score_cp_after"],
                "mate_in_after": p["mate_in_after"],
                "win_prob_before": float(p["win_prob_before"]),
                "win_prob_after": float(p["win_prob_after"]),
                "win_prob_loss": float(p["win_prob_loss"]),
                "move_accuracy": float(p["move_accuracy"]),
                "classification": p["classification"],
                "second_best_gap": p["second_best_gap"],
                "pvs_before": json.loads(p["pvs_before_json"]),
            }
            for p in ply_rows
        ]
        return detail

    def list_games(
        self,
        limit: int = 50,
        offset: int = 0,
        query: str | None = None,
    ) -> tuple[list[dict[str, Any]], int]:
        """List game summaries ordered newest-first with optional substring search."""
        safe_limit = max(1, min(200, int(limit)))
        safe_offset = max(0, int(offset))
        where_sql = ""
        params: list[object] = []
        if query and query.strip():
            pattern = f"%{query.strip()}%"
            where_sql = (
                "WHERE white LIKE ? OR black LIKE ? OR event LIKE ? "
                "OR eco LIKE ? OR opening_name LIKE ?"
            )
            params.extend([pattern, pattern, pattern, pattern, pattern])

        with self._lock:
            total_row = self._conn.execute(
                f"SELECT COUNT(*) AS n FROM games {where_sql}",
                params,
            ).fetchone()
            rows = self._conn.execute(
                f"SELECT * FROM games {where_sql} ORDER BY id DESC LIMIT ? OFFSET ?",
                [*params, safe_limit, safe_offset],
            ).fetchall()

        return [self._row_to_summary(r) for r in rows], int(total_row["n"])

    def delete_game(self, game_id: int) -> bool:
        """Delete a game and cascade-delete its ply_analyses rows."""
        with self._lock:
            with self._conn:
                cur = self._conn.execute("DELETE FROM games WHERE id = ?", (game_id,))
        return cur.rowcount > 0

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> Database:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
