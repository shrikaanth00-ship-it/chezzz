"""Parallel pool of single-thread UCI Stockfish processes."""

from __future__ import annotations

import os
import queue
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import chess

from chezzz.engine import ChessEngine, StockfishEngine
from chezzz.models import EngineEvalSettings, PositionEval, SearchLimit


def detect_physical_cores() -> int:
    """Detect physical CPU core count on Linux, with a safe fallback."""
    topology_root = Path("/sys/devices/system/cpu")
    cores: set[tuple[str, str]] = set()
    if topology_root.is_dir():
        for cpu_dir in topology_root.glob("cpu[0-9]*"):
            core_file = cpu_dir / "topology" / "core_id"
            pkg_file = cpu_dir / "topology" / "physical_package_id"
            if core_file.is_file() and pkg_file.is_file():
                try:
                    cores.add((pkg_file.read_text().strip(), core_file.read_text().strip()))
                except OSError:
                    continue
    if cores:
        return len(cores)
    return max(1, (os.cpu_count() or 2) // 2)


DEFAULT_WORKERS = 4


def max_worker_count() -> int:
    """Maximum allowed worker count that leaves at least one CPU core free."""
    return max(1, (os.cpu_count() or 2) - 1)


def default_worker_count() -> int:
    """Default worker count (4, capped by available cores minus one)."""
    return max(1, min(DEFAULT_WORKERS, max_worker_count()))


def resolve_worker_count(workers: int | None) -> int:
    """Validate or resolve a requested worker count against available CPU cores."""
    if workers is None:
        return default_worker_count()
    limit = max_worker_count()
    if workers < 1 or workers > limit:
        raise ValueError(
            f"Worker count must be between 1 and {limit} (leaving at least one core free), "
            f"got {workers}."
        )
    return workers


class EnginePool:
    """Pool of N separate single-thread Stockfish processes."""

    def __init__(
        self,
        workers: int | None = None,
        binary_path: str | None = None,
        settings: EngineEvalSettings | None = None,
        engine_factory: Callable[[EngineEvalSettings], ChessEngine] | None = None,
    ) -> None:
        self._workers = resolve_worker_count(workers)
        base_settings = settings or EngineEvalSettings()
        if base_settings.threads != 1:
            raise ValueError("EnginePool workers must be single-threaded (threads=1).")
        self._settings = base_settings

        factory = engine_factory or (
            lambda s: StockfishEngine(binary_path=binary_path, settings=s)
        )

        self._all_engines: list[ChessEngine] = []
        self._available: queue.Queue[ChessEngine] = queue.Queue()
        try:
            for _ in range(self._workers):
                eng = factory(self._settings)
                self._all_engines.append(eng)
                self._available.put(eng)
        except Exception:
            for eng in self._all_engines:
                try:
                    eng.close()
                except Exception:
                    pass
            self._all_engines.clear()
            raise

        self._version = self._all_engines[0].version
        self._executor = ThreadPoolExecutor(
            max_workers=self._workers,
            thread_name_prefix="chezzz-worker",
        )
        self._closed = False

    @property
    def worker_count(self) -> int:
        return self._workers

    @property
    def version(self) -> str:
        return self._version

    @property
    def settings(self) -> EngineEvalSettings:
        return self._settings

    def evaluate(
        self,
        board: chess.Board,
        limit: SearchLimit,
        multipv: int = 1,
    ) -> PositionEval:
        """Evaluate a single position using one checked-out worker."""
        eng = self._available.get()
        try:
            return eng.evaluate(board, limit, multipv=multipv)
        finally:
            self._available.put(eng)

    def evaluate_batch(
        self,
        tasks: Sequence[tuple[chess.Board, SearchLimit, int]],
    ) -> list[PositionEval]:
        """Evaluate a batch of `(board, limit, multipv)` tasks, preserving input order."""
        if not tasks:
            return []
        if len(tasks) == 1 or self._workers == 1:
            return [self.evaluate(board, limit, multipv) for board, limit, multipv in tasks]

        futures: list[Future[PositionEval]] = [
            self._executor.submit(self.evaluate, board, limit, multipv)
            for board, limit, multipv in tasks
        ]
        return [fut.result() for fut in futures]

    def close(self) -> None:
        """Shut down the worker executor and close all underlying engine processes."""
        if self._closed:
            return
        self._closed = True
        self._executor.shutdown(wait=True)
        for eng in self._all_engines:
            try:
                eng.close()
            except Exception:
                pass

    def __enter__(self) -> EnginePool:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
