"""FastAPI backend exposing game analysis, SQLite library, and opening lookup."""

from __future__ import annotations

import io
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import chess
import chess.pgn
from fastapi import FastAPI, HTTPException, Query, Response, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, model_validator

from chezzz.analyzer import analyze_game
from chezzz.db import Database
from chezzz.engine import ChessEngine, StockfishEngine, find_stockfish_binary
from chezzz.models import EngineEvalSettings, SearchLimit, SpeedPreset
from chezzz.openings import OpeningBook


class AnalyzeGameRequest(BaseModel):
    """Request payload for POST /api/games/analyze."""

    pgn: str = Field(..., min_length=1)
    preset: SpeedPreset = SpeedPreset.BALANCED
    nodes: int | None = Field(default=None, gt=0)
    depth: int | None = Field(default=None, gt=0)
    threads: int = Field(default=1, ge=1, le=64)
    hash_mb: int = Field(default=128, ge=16, le=4096)
    source: str = "pgn"
    external_id: str | None = None

    @model_validator(mode="after")
    def _validate_limit_exclusivity(self) -> AnalyzeGameRequest:
        if self.nodes is not None and self.depth is not None:
            raise ValueError("Specify at most one of 'nodes' or 'depth', not both.")
        return self

    def to_search_limit(self) -> SearchLimit:
        if self.nodes is not None:
            return SearchLimit(kind="nodes", value=self.nodes)
        if self.depth is not None:
            return SearchLimit(kind="depth", value=self.depth)
        return SearchLimit.from_preset(self.preset)


def create_app(
    db_path: Path | str = "chezzz.db",
    engine_binary: str | None = None,
    engine_factory: Callable[[EngineEvalSettings], ChessEngine] | None = None,
    opening_book: OpeningBook | None = None,
) -> FastAPI:
    """Create and configure the chezzz FastAPI application."""
    db = Database(db_path)
    book = opening_book if opening_book is not None else OpeningBook.load_default()
    eval_cache = db.eval_cache()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            db.close()

    app = FastAPI(title="chezzz API", version="0.1.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.db = db
    app.state.opening_book = book

    def _stockfish_available() -> bool:
        if engine_factory is not None:
            return True
        try:
            find_stockfish_binary(engine_binary)
            return True
        except FileNotFoundError:
            return False

    def _make_engine(settings: EngineEvalSettings) -> ChessEngine:
        if engine_factory is not None:
            return engine_factory(settings)
        return StockfishEngine(binary_path=engine_binary, settings=settings)

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "stockfish_available": _stockfish_available(),
            "openings_loaded": len(book),
            "cached_evals": eval_cache.count(),
        }

    @app.post("/api/games/analyze", status_code=status.HTTP_201_CREATED)
    def analyze_and_store_game(payload: AnalyzeGameRequest) -> dict[str, Any]:
        pgn_text = payload.pgn.strip()
        if not pgn_text:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="PGN text cannot be empty.",
            )

        game = chess.pgn.read_game(io.StringIO(pgn_text))
        if game is None or next(iter(game.mainline_moves()), None) is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No valid mainline moves found in PGN.",
            )

        limit = payload.to_search_limit()
        settings = EngineEvalSettings(threads=payload.threads, hash_mb=payload.hash_mb)
        try:
            engine = _make_engine(settings)
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc

        try:
            analysis = analyze_game(
                game,
                engine,
                limit,
                cache=eval_cache,
                opening_book=book,
            )
        finally:
            engine.close()

        game_id = db.save_game(
            pgn=pgn_text,
            analysis=analysis,
            source=payload.source,
            external_id=payload.external_id,
        )
        stored = db.get_game(game_id)
        assert stored is not None
        return stored

    @app.get("/api/games")
    def list_games(
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
        q: str | None = Query(default=None),
    ) -> dict[str, Any]:
        games, total = db.list_games(limit=limit, offset=offset, query=q)
        return {"games": games, "total": total}

    @app.get("/api/games/{game_id}")
    def get_game(game_id: int) -> dict[str, Any]:
        item = db.get_game(game_id)
        if item is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Game {game_id} not found.",
            )
        return item

    @app.delete("/api/games/{game_id}", status_code=status.HTTP_204_NO_CONTENT)
    def delete_game(game_id: int) -> Response:
        deleted = db.delete_game(game_id)
        if not deleted:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Game {game_id} not found.",
            )
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    @app.get("/api/openings/lookup")
    def lookup_opening(fen: str = Query(..., min_length=1)) -> dict[str, Any]:
        try:
            board = chess.Board(fen)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid FEN: {exc}",
            ) from exc

        opening = book.lookup_board(board)
        return {
            "epd": board.epd(),
            "in_book": book.is_book_position(board),
            "opening": {"eco": opening.eco, "name": opening.name} if opening is not None else None,
        }

    return app
