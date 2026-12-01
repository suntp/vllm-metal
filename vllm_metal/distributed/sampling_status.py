# SPDX-License-Identifier: Apache-2.0
"""Failed-exchange marker shared by the TP token broadcasts of both Metal backends."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager

import torch

logger = logging.getLogger(__name__)


def raise_if_sample_failed(payload: torch.Tensor, *, src: int) -> None:
    """Raise on a receiving rank whose output rank failed to sample.

    A failed exchange carries ``-1`` in its last cell: the last request's
    ``num_rejected``, never negative, on MPS, and the last row's valid token
    length, 0 or 1, on MLX. Call it on the CPU payload, before any device copy.
    """
    if int(payload.view(-1)[-1]) < 0:
        raise RuntimeError(
            f"TP output rank {src} failed to sample this step, so no tokens were "
            "committed; its worker log holds the original error."
        )


@contextmanager
def reporting_sample_failure() -> Iterator[None]:
    """Log, never raise, whatever fails while the output rank reports a failure.

    The output rank enters this with its own sampling error pending and
    re-raises that error afterwards, because it came first. The report is one
    plain ``dist.broadcast``, so a failed report cannot start another one.
    """
    try:
        yield
    except Exception:
        logger.exception("Reporting the TP sampling failure to its peers failed")
