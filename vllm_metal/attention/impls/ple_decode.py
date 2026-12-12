# SPDX-License-Identifier: Apache-2.0
"""One outstanding, read-only mmap gather for the next Qwen4 decode row."""

from __future__ import annotations

import logging
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from copy import copy
from typing import Any

import numpy as np

from vllm_metal.attention.impls.ple_batch import packed_ngram_ids

logger = logging.getLogger(__name__)
type Columns = tuple[np.ndarray, ...]


class DecodeRows:
    """One producer (the runner), one worker. Never queue behind a stale read."""

    def __init__(self, table: Any) -> None:
        # Only immutable mappings are shared. Keep mlx-vlm's counters and LRU
        # on the main thread, even if an abandoned gather is still running.
        self._reader = copy(table)
        self._reader._cache = table._cache.copy()
        self._ends = np.array([end for _, end, _ in table._shards])
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ple-decode")
        self._pending: Future[tuple[np.ndarray, Columns]] | None = None
        self._closed = False

    def _read(self, ids: np.ndarray) -> Columns:
        reader = self._reader
        if not self._ends.size:
            return reader._read_rows(ids)
        # A singleton usually hits 16 of 128 shards. Keep mlx-vlm's byte
        # gathering code but only visit shards containing sorted unique IDs.
        selected = np.unique(np.searchsorted(self._ends, ids, side="right"))
        view = copy(reader)
        view._shards = [reader._shards[i] for i in selected]
        return view._read_rows(ids)

    def _gather(self, read_token, token, history, params, eos, heads, width):
        try:
            value = read_token()
        except BaseException as exc:
            # The caller waits on this future independently of the pool's future.
            token.set_exception(exc)
            raise
        token.set_result(value)
        hashed = packed_ngram_ids(
            np.array([[value]], dtype=np.int64),
            [history],
            [0, 1],
            params,
            eos,
            heads,
            width,
        )
        ids = np.unique(hashed)
        return ids, self._read(ids)

    def submit(
        self,
        read_token: Callable[[], int],
        history: list[int],
        params: tuple[np.ndarray, ...],
        eos: int,
        heads: int,
        width: int,
    ) -> Future[int] | None:
        if self._closed or (self._pending is not None and not self._pending.done()):
            return None
        token: Future[int] = Future()
        self._pending = self._pool.submit(
            self._gather, read_token, token, history.copy(), params, eos, heads, width
        )
        return token

    def take(self, ids: np.ndarray) -> Columns | None:
        pending = self._pending
        if pending is None:
            return None
        try:
            expected, columns = pending.result()
        except Exception:
            logger.warning(
                "Qwen4 PLE decode gather failed, retrying synchronously", exc_info=True
            )
            return None
        finally:
            self._pending = None
        return columns if np.array_equal(ids, expected) else None

    def close(self) -> None:
        self._closed = True
        self._pool.shutdown(wait=True)
        self._pending = None
