"""ECO opening book lookup backed by Lichess CC0 chess-openings."""

from __future__ import annotations

import csv
import functools
import io
from dataclasses import dataclass
from pathlib import Path

import chess
import chess.pgn

_DEFAULT_TSV_PATH = Path(__file__).parent / "data" / "openings.tsv"


@dataclass(frozen=True)
class Opening:
    """ECO code and opening name for a position."""

    eco: str
    name: str


class OpeningBook:
    """EPD-indexed opening book supporting transpositions and prefix checks."""

    def __init__(
        self,
        exact_openings: dict[str, Opening],
        book_positions: frozenset[str],
    ) -> None:
        self._exact = exact_openings
        self._positions = book_positions

    def __len__(self) -> int:
        return len(self._exact)

    @property
    def book_position_count(self) -> int:
        return len(self._positions)

    def lookup_epd(self, epd: str) -> Opening | None:
        """Return the exact Opening matching an EPD, or None."""
        return self._exact.get(epd)

    def lookup_board(self, board: chess.Board) -> Opening | None:
        """Return the exact Opening for a standard chess board (None for Chess960)."""
        if board.chess960:
            return None
        return self._exact.get(board.epd())

    def is_book_position(self, board: chess.Board) -> bool:
        """Return True if the board position is a known book position (exact or prefix)."""
        if board.chess960:
            return False
        return board.epd() in self._positions

    @classmethod
    def from_precomputed_tsv(cls, path: Path) -> OpeningBook:
        """Load a precomputed `epd\\teco\\tname\\tis_exact` TSV file."""
        exact: dict[str, Opening] = {}
        positions: set[str] = set()
        with path.open("r", encoding="utf-8") as f:
            header_seen = False
            for raw_line in f:
                line = raw_line.rstrip("\r\n")
                if not line or line.startswith("#"):
                    continue
                if not header_seen:
                    header_seen = True
                    if line.startswith("epd\t"):
                        continue
                parts = line.split("\t")
                if len(parts) < 4:
                    continue
                epd, eco, name, is_exact = parts[0], parts[1], parts[2], parts[3]
                if not epd:
                    continue
                positions.add(epd)
                if is_exact == "1" and eco and name and epd not in exact:
                    exact[epd] = Opening(eco=eco, name=name)
        return cls(exact_openings=exact, book_positions=frozenset(positions))

    @classmethod
    def from_pgn_tsv(cls, text: str) -> OpeningBook:
        """Build an OpeningBook from raw Lichess `eco\\tname\\tpgn` TSV text."""
        exact: dict[str, Opening] = {}
        positions: set[str] = set()
        reader = csv.DictReader(io.StringIO(text), delimiter="\t")
        for row in reader:
            eco = (row.get("eco") or "").strip()
            name = (row.get("name") or "").strip()
            pgn = (row.get("pgn") or "").strip()
            if not eco or not name or not pgn:
                continue
            game = chess.pgn.read_game(io.StringIO(pgn))
            if game is None:
                continue
            board = game.board()
            moves = list(game.mainline_moves())
            if not moves:
                continue
            for move in moves:
                board.push(move)
                positions.add(board.epd())
            epd = board.epd()
            if epd not in exact:
                exact[epd] = Opening(eco=eco, name=name)
        return cls(exact_openings=exact, book_positions=frozenset(positions))

    @classmethod
    @functools.lru_cache(maxsize=1)
    def load_default(cls) -> OpeningBook:
        """Load and cache the bundled ECO openings dataset."""
        return cls.from_precomputed_tsv(_DEFAULT_TSV_PATH)
