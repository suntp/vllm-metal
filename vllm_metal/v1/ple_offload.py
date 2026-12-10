# SPDX-License-Identifier: Apache-2.0
"""Temporary mlx-vlm config overrides for Qwen4 PLE SSD offloading."""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from safetensors import safe_open
from vllm.logger import init_logger

logger = init_logger(__name__)

_PLE_DTYPE_BYTES = {"U32": 4, "BF16": 2, "U8": 1}


def _has_ple_tensors(model_path: Path, marker: str) -> bool:
    index_path = model_path / "model.safetensors.index.json"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text())["weight_map"]
        return any(marker in key for key in weight_map)
    for shard_path in model_path.glob("*.safetensors"):
        with safe_open(shard_path, framework="numpy") as shard:
            if any(marker in key for key in shard.keys()):
                return True
    return False


@contextmanager
def ple_offload_config(model_path: Path, cache_rows: int | None) -> Iterator[None]:
    """Override config only while mlx-vlm constructs the mmap-backed PLE table."""
    if cache_rows is None:
        yield
        return

    from mlx_vlm import utils
    from mlx_vlm.models.qwen4_exp.ple_storage import (
        PLE_MARKER,
        build_quantized_ple_manifest,
    )

    model_path = model_path.resolve()
    config = json.loads((model_path / "config.json").read_text())
    if config.get("text_config", {}).get("ple_storage"):
        logger.info(
            "PLE offload: loading existing ple_storage unchanged: %s", model_path
        )
        yield
        return
    if not _has_ple_tensors(model_path, PLE_MARKER):
        logger.warning(
            "ple_offload has no effect for this model: no PLE tensors in %s", model_path
        )
        yield
        return

    with TemporaryDirectory(prefix="vllm-metal-ple-") as tmpdir:
        manifest_path = Path(tmpdir).resolve() / "ple-manifest.json"
        manifest = build_quantized_ple_manifest(
            model_path, manifest_path, cache_rows=cache_rows
        )
        ple_bytes = sum(
            math.prod(shard[name]["shape"]) * _PLE_DTYPE_BYTES[shard[name]["dtype"]]
            for shard in manifest["shards"]
            for name in ("weight", "scales", "biases")
            if name in shard
        )
        logger.info(
            "PLE offload enabled: %d PLE bytes left on SSD, cache_rows=%d",
            ple_bytes,
            cache_rows,
        )
        load_config = utils.load_config

        def load_config_with_ple(path: str | Path, **kwargs: Any) -> dict[str, Any]:
            config = load_config(path, **kwargs)
            if Path(path).resolve() == model_path:
                config["text_config"]["ple_storage"] = {
                    "manifest": str(manifest_path),
                    "cache_rows": cache_rows,
                }
                for key in ("quantization", "quantization_config"):
                    if config.get(key) is not None:
                        config[key] = {
                            name: value
                            for name, value in config[key].items()
                            if PLE_MARKER not in name
                        }
            return config

        utils.load_config = load_config_with_ple
        try:
            yield
        finally:
            utils.load_config = load_config
