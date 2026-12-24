"""Command-line interface for chezzz."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from chezzz.analyzer import analyze_pgn_text
from chezzz.db import Database
from chezzz.engine import StockfishEngine
from chezzz.models import (
    EngineEvalSettings,
    EvalCache,
    GameAnalysis,
    SearchLimit,
    SpeedPreset,
)
from chezzz.openings import OpeningBook
from chezzz.pool import EnginePool, resolve_worker_count


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="chezzz",
        description="Local post-game chess analyzer powered by Stockfish",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    analyze_p = subparsers.add_parser("analyze", help="Analyze a PGN file (or '-' for stdin)")
    analyze_p.add_argument("pgn_file", help="Path to PGN file, or '-' to read from stdin")
    analyze_p.add_argument(
        "--preset",
        choices=[p.value for p in SpeedPreset],
        default=SpeedPreset.BALANCED.value,
        help="Node-limit speed preset (default: balanced = 1,000,000 nodes)",
    )
    limit_group = analyze_p.add_mutually_exclusive_group()
    limit_group.add_argument("--nodes", type=int, help="Override node limit per position")
    limit_group.add_argument("--depth", type=int, help="Override search depth per position")
    analyze_p.add_argument("--engine", help="Path to Stockfish binary")
    analyze_p.add_argument("--threads", type=int, default=1, help="Engine Threads option (default: 1)")
    analyze_p.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Parallel single-thread Stockfish workers (default: 4, capped by available cores - 1)",
    )
    analyze_p.add_argument("--hash", type=int, default=128, help="Engine Hash MB option (default: 128)")
    analyze_p.add_argument("--db", help="Optional SQLite DB path for persistent eval caching")
    analyze_p.add_argument("--no-book", action="store_true", help="Disable ECO opening book detection")
    analyze_p.add_argument("--json", action="store_true", help="Output analysis as JSON")

    serve_p = subparsers.add_parser("serve", help="Run the local FastAPI backend server")
    serve_p.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    serve_p.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    serve_p.add_argument("--db", default="chezzz.db", help="SQLite DB path (default: chezzz.db)")
    serve_p.add_argument("--engine", help="Path to Stockfish binary")
    serve_p.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Default parallel single-thread Stockfish workers (default: 4, capped by available cores - 1)",
    )

    return parser


def resolve_limit(args: argparse.Namespace) -> SearchLimit:
    """Resolve SearchLimit from CLI arguments (--nodes, --depth, or --preset)."""
    if getattr(args, "nodes", None) is not None:
        return SearchLimit(kind="nodes", value=args.nodes)
    if getattr(args, "depth", None) is not None:
        return SearchLimit(kind="depth", value=args.depth)
    return SearchLimit.from_preset(SpeedPreset(args.preset))


def _format_eval(score_cp: int | None, mate_in: int | None) -> str:
    if mate_in is not None:
        return f"#{mate_in:+d}"
    if score_cp is not None:
        return f"{score_cp / 100.0:+.2f}"
    return "term"


def format_analysis_text(analysis: GameAnalysis) -> str:
    """Format a GameAnalysis as a human-readable summary and move table."""
    lines: list[str] = []
    lines.append(f"{analysis.white} vs {analysis.black} ({analysis.result})")
    if analysis.opening_name:
        eco_prefix = f"{analysis.eco} " if analysis.eco else ""
        lines.append(f"Opening: {eco_prefix}{analysis.opening_name}")
    lines.append(
        f"Engine: {analysis.engine_version} | Limit: {analysis.limit.kind}={analysis.limit.value:,}"
    )
    lines.append(
        f"Accuracy: White {analysis.white_accuracy:.1f}% | Black {analysis.black_accuracy:.1f}%"
    )

    w_summary = ", ".join(f"{k}:{v}" for k, v in analysis.white_counts.items() if v > 0)
    b_summary = ", ".join(f"{k}:{v}" for k, v in analysis.black_counts.items() if v > 0)
    lines.append(f"White: {w_summary or 'none'}")
    lines.append(f"Black: {b_summary or 'none'}")
    lines.append("")
    lines.append(
        f"{'Ply':>4} {'Move':<8} {'Eval':>7} {'dWin%':>7} {'Acc%':>6} {'Class':<11} {'Best':<8}"
    )
    lines.append("-" * 58)
    for ply in analysis.plies:
        num_label = f"{ply.move_number}." if ply.color == "white" else f"{ply.move_number}..."
        move_col = f"{num_label}{ply.move_san}"
        eval_col = _format_eval(ply.score_cp_after, ply.mate_in_after)
        best_col = ply.best_move_san or ply.best_move_uci or "-"
        lines.append(
            f"{ply.ply:>4} {move_col:<8} {eval_col:>7} {ply.win_prob_loss:>6.1f}% "
            f"{ply.move_accuracy:>5.1f} {ply.classification.value:<11} {best_col:<8}"
        )

    s = analysis.stats
    nps = (s.total_nodes / s.elapsed_seconds) if s.elapsed_seconds > 0 else 0.0
    lines.append("")
    lines.append(
        f"Stats: {s.elapsed_seconds:.2f}s | Pass1 calls: {s.pass1_engine_calls} | "
        f"Pass2 calls: {s.pass2_engine_calls} | Cache hits: {s.cache_hits} | "
        f"Nodes: {s.total_nodes:,} ({nps:,.0f} nps)"
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "analyze":
        try:
            limit = resolve_limit(args)
            workers = resolve_worker_count(args.workers)
            if workers > 1 and args.threads > 1:
                raise ValueError(
                    "Cannot combine --workers > 1 with --threads > 1; pool workers are single-threaded."
                )
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2

        if args.pgn_file == "-":
            pgn_text = sys.stdin.read()
        else:
            pgn_path = Path(args.pgn_file)
            if not pgn_path.is_file():
                print(f"Error: PGN file not found: {pgn_path}", file=sys.stderr)
                return 1
            pgn_text = pgn_path.read_text(encoding="utf-8")

        opening_book = None if args.no_book else OpeningBook.load_default()
        db: Database | None = None
        try:
            cache: EvalCache
            if args.db:
                db = Database(args.db)
                cache = db.eval_cache()
            else:
                cache = {}
            if workers == 1 and args.threads > 1:
                settings = EngineEvalSettings(threads=args.threads, hash_mb=args.hash)
                with StockfishEngine(binary_path=args.engine, settings=settings) as engine:
                    results = analyze_pgn_text(
                        pgn_text,
                        engine,
                        limit,
                        cache=cache,
                        opening_book=opening_book,
                    )
            else:
                pool_settings = EngineEvalSettings(threads=1, hash_mb=args.hash)
                with EnginePool(
                    workers=workers,
                    binary_path=args.engine,
                    settings=pool_settings,
                    engine_factory=lambda s: StockfishEngine(binary_path=args.engine, settings=s),
                ) as pool:
                    results = analyze_pgn_text(
                        pgn_text,
                        pool,
                        limit,
                        cache=cache,
                        opening_book=opening_book,
                    )
        except FileNotFoundError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        finally:
            if db is not None:
                db.close()

        if not results:
            print("Error: No games found in PGN input.", file=sys.stderr)
            return 1

        if args.json:
            print(json.dumps([g.to_dict() for g in results], indent=2))
        else:
            print("\n\n".join(format_analysis_text(g) for g in results))
        return 0

    if args.command == "serve":
        import uvicorn
        from chezzz.api import create_app

        try:
            workers = resolve_worker_count(args.workers)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2

        app = create_app(db_path=args.db, engine_binary=args.engine, workers=workers)
        uvicorn.run(app, host=args.host, port=args.port)
        return 0

    return 2
