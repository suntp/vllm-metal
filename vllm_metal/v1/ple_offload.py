# SPDX-License-Identifier: Apache-2.0
"""PLE storage decisions and scoped mlx-vlm config overrides."""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import struct
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal

from vllm.logger import init_logger

from vllm_metal.config import PleOffloadOptions

logger = init_logger(__name__)

# Match mlx-vlm's wired_limit warning threshold.
PLE_WORKING_SET_FRACTION = 0.9
# Match mlx-vlm's PLE_MARKER without importing MLX for header inspection.
_PLE_MARKER = ".ple.ple_embedding.ngram_embedding.shards."
# mlx-vlm also normalizes original shard_<n> and unsplit float weights.
_FLOAT_PLE_WEIGHT_RE = re.compile(
    r"\.ple\.ple_embedding\.ngram_embedding\.(?:shard_\d+\.)?weight$"
)
_PLE_DTYPE_BYTES = {"U32": 4, "BF16": 2, "U8": 1}


@dataclass(frozen=True)
class PleCheckpointFacts:
    kind: Literal["none", "float", "quantized"] = "none"
    resident_bytes: int = 0
    ple_bytes: int = 0
    shard_paths: tuple[Path, ...] = ()
    external_storage: dict[str, Any] | None = None


@dataclass(frozen=True)
class PleOffloadDecision:
    action: Literal["unchanged", "native_float", "external", "offload"]
    cache_rows: int | None = None


def decide_ple_offload(
    options: PleOffloadOptions,
    facts: PleCheckpointFacts,
    working_set_bytes: int,
) -> PleOffloadDecision:
    """Choose storage without I/O; external views always retain their manifest."""
    if facts.external_storage:
        return PleOffloadDecision(
            "external", options.cache_rows if options.cache_rows_explicit else None
        )
    if facts.kind == "float":
        return PleOffloadDecision("native_float")
    if facts.kind == "none" or options.mode == "off":
        return PleOffloadDecision("unchanged")
    if (
        options.mode == "on"
        or options.store_dir is not None
        or facts.resident_bytes > PLE_WORKING_SET_FRACTION * working_set_bytes
    ):
        return PleOffloadDecision("offload", options.cache_rows)
    return PleOffloadDecision("unchanged")


def _is_ple_table_tensor(name: str) -> bool:
    return _PLE_MARKER in name or _FLOAT_PLE_WEIGHT_RE.search(name) is not None


def inspect_ple_checkpoint(model_path: Path) -> PleCheckpointFacts:
    """Read headers only, skipping non-PLE indexed checkpoints immediately."""
    config_path = model_path / "config.json"
    config = json.loads(config_path.read_text()) if config_path.is_file() else {}
    storage = (config.get("text_config") or {}).get("ple_storage")
    if storage:
        return PleCheckpointFacts(external_storage=storage)

    index_path = model_path / "model.safetensors.index.json"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text())["weight_map"]
        if not any(
            _is_ple_table_tensor(key) and "mtp." not in key for key in weight_map
        ):
            return PleCheckpointFacts()
        shard_paths = sorted({model_path / name for name in weight_map.values()})
    else:
        shard_paths = sorted(model_path.glob("*.safetensors"))

    tensors = {}
    ple_shards = []
    for path in shard_paths:
        with path.open("rb") as stream:
            (header_size,) = struct.unpack("<Q", stream.read(8))
            header = json.loads(stream.read(header_size))
        header = {
            key: value
            for key, value in header.items()
            if key != "__metadata__" and "mtp." not in key
        }
        tensors.update(header)
        if any(_is_ple_table_tensor(key) for key in header):
            ple_shards.append(path)
    ple_tensors = {
        key: value for key, value in tensors.items() if _is_ple_table_tensor(key)
    }
    if not ple_tensors:
        return PleCheckpointFacts()
    float_ple = all(
        value["dtype"] in {"BF16", "F16", "F32"}
        and key.removesuffix(".weight") + ".scales" not in tensors
        for key, value in ple_tensors.items()
        if key.endswith(".weight")
    )
    return PleCheckpointFacts(
        kind="float" if float_ple else "quantized",
        resident_bytes=sum(
            value["data_offsets"][1] - value["data_offsets"][0]
            for value in tensors.values()
        ),
        ple_bytes=sum(
            value["data_offsets"][1] - value["data_offsets"][0]
            for value in ple_tensors.values()
        ),
        shard_paths=tuple(ple_shards),
    )


def _ple_manifest_bytes(manifest: dict[str, Any]) -> int:
    if manifest.get("layout") == "interleaved_q4":
        return manifest["row_count"] * manifest["row_stride"]
    return sum(
        math.prod(shard[name]["shape"]) * _PLE_DTYPE_BYTES[shard[name]["dtype"]]
        for shard in manifest["shards"]
        for name in ("weight", "scales", "biases")
        if name in shard
    )


def _valid_interleaved_store(
    manifest_path: Path, model_path: Path, expected_table_bytes: int
) -> bool:
    from mlx_vlm.models.qwen4_exp.ple_storage import QuantizedMMapNGramEmbedding

    try:
        manifest = json.loads(manifest_path.read_text())
        if not isinstance(manifest, dict) or manifest.get("layout") != "interleaved_q4":
            return False
        if not isinstance(manifest.get("quantization"), dict):
            return False
        if _ple_manifest_bytes(manifest) != expected_table_bytes:
            return False
        if (manifest_path.parent / manifest["source_root"]).resolve() != model_path:
            return False
        # Reuse mlx-vlm's schema, quantization, stride and file-size validation.
        QuantizedMMapNGramEmbedding(manifest_path, cache_rows=0)
    except (FileNotFoundError, ValueError, KeyError, TypeError):
        return False
    return True


def _interleaved_store(
    model_path: Path,
    facts: PleCheckpointFacts,
    options: PleOffloadOptions,
    table_bytes: int,
) -> Path:
    from mlx_vlm.models.qwen4_exp.ple_storage import materialize_interleaved_ple_store

    fingerprints = []
    for path in facts.shard_paths:
        stat = path.stat()
        fingerprints.append(
            (str(path.relative_to(model_path)), stat.st_size, stat.st_mtime_ns)
        )
    key = hashlib.sha256(
        json.dumps([str(model_path), fingerprints]).encode()
    ).hexdigest()[:24]
    assert options.store_dir is not None
    store_root = Path(options.store_dir).expanduser().resolve()
    store_path = store_root / key
    manifest_path = store_path / "ple-store.json"
    logger.info(
        "PLE interleaved store: %s; keeps an extra copy of the PLE table (%d bytes) on disk",
        store_path,
        table_bytes,
    )
    if _valid_interleaved_store(manifest_path, model_path, table_bytes):
        return manifest_path

    store_root.mkdir(parents=True, exist_ok=True)
    free_bytes = shutil.disk_usage(store_root).free
    if free_bytes < table_bytes:
        raise OSError(
            f"Insufficient disk space for PLE store in {store_root}: "
            f"need {table_bytes} bytes for an extra copy, have {free_bytes} bytes free"
        )
    # A sibling keeps source_root's relative path valid after publication.
    with TemporaryDirectory(prefix=f".{key}-", dir=store_root) as tmpdir:
        temporary_path = Path(tmpdir)
        temporary_manifest = temporary_path / manifest_path.name
        materialize_interleaved_ple_store(
            model_path, temporary_manifest, cache_rows=options.cache_rows
        )
        if not _valid_interleaved_store(temporary_manifest, model_path, table_bytes):
            raise ValueError(
                f"Invalid interleaved PLE store built at {temporary_manifest}"
            )
        if not _valid_interleaved_store(manifest_path, model_path, table_bytes):
            if store_path.exists():
                shutil.rmtree(store_path)
            temporary_path.rename(store_path)
    return manifest_path


@contextmanager
def ple_offload_config(
    model_path: Path, options: PleOffloadOptions
) -> Iterator[Path | None]:
    """Override config only while mlx-vlm constructs the mmap-backed PLE table."""
    model_path = model_path.resolve()
    facts = inspect_ple_checkpoint(model_path)
    working_set = 0
    auto_quantized = (
        options.mode == "auto"
        and options.store_dir is None
        and facts.kind == "quantized"
        and not facts.external_storage
    )
    if auto_quantized:
        import mlx.core as mx

        working_set = mx.device_info()["max_recommended_working_set_size"]
    decision = decide_ple_offload(options, facts, working_set)
    if auto_quantized:
        logger.info(
            "PLE auto: %s; resident=%.3f GiB, PLE=%.3f GiB, working-set=%.3f GiB, "
            "threshold=%.2f (%.3f GiB)",
            "offload enabled" if decision.action == "offload" else "load resident",
            facts.resident_bytes / 2**30,
            facts.ple_bytes / 2**30,
            working_set / 2**30,
            PLE_WORKING_SET_FRACTION,
            PLE_WORKING_SET_FRACTION * working_set / 2**30,
        )
    if decision.action == "native_float":
        if options.mode == "off":
            logger.warning(
                "mlx-vlm offloads float PLE natively; ple_offload mode 'off' "
                "cannot keep float PLE resident"
            )
        else:
            logger.info("mlx-vlm offloads float PLE natively; loading unchanged")
    if decision.action in {"unchanged", "native_float"}:
        yield None
        return

    from mlx_vlm import utils
    from mlx_vlm.models.qwen4_exp.ple_storage import build_quantized_ple_manifest

    with ExitStack() as stack:
        if decision.action == "external":
            storage = dict(facts.external_storage)
            manifest_path = (model_path / storage["manifest"]).resolve()
            logger.info(
                "PLE offload: using external view storage as-is: %s", manifest_path
            )
            if decision.cache_rows is None:
                yield manifest_path
                return
            storage["cache_rows"] = decision.cache_rows
        else:
            tmpdir = stack.enter_context(TemporaryDirectory(prefix="vllm-metal-ple-"))
            manifest_path = Path(tmpdir).resolve() / "ple-manifest.json"
            manifest = build_quantized_ple_manifest(
                model_path, manifest_path, cache_rows=options.cache_rows
            )
            if options.store_dir is not None:
                manifest_path = _interleaved_store(
                    model_path, facts, options, _ple_manifest_bytes(manifest)
                )
            storage = {"manifest": str(manifest_path), "cache_rows": options.cache_rows}
        load_config = utils.load_config

        def load_config_with_ple(path: str | Path, **kwargs: Any) -> dict[str, Any]:
            config = load_config(path, **kwargs)
            if Path(path).resolve() == model_path:
                config["text_config"]["ple_storage"] = storage.copy()
                if decision.action == "offload":
                    for key in ("quantization", "quantization_config"):
                        if config.get(key) is not None:
                            config[key] = {
                                name: value
                                for name, value in config[key].items()
                                if _PLE_MARKER not in name
                            }
            return config

        utils.load_config = load_config_with_ple
        try:
            yield manifest_path
        finally:
            utils.load_config = load_config


def log_ple_offload(model: Any, manifest_path: Path | None) -> None:
    """Report actual quantized mmap layers once, after successful construction."""
    if manifest_path is None:
        return
    from mlx_vlm.models.qwen4_exp.ple_storage import QuantizedMMapNGramEmbedding

    tables = []
    for layer in getattr(getattr(model, "language_model", None), "layers", ()):
        embedding = getattr(getattr(layer, "ple", None), "ple_embedding", None)
        table = getattr(embedding, "ngram_embedding", None)
        if isinstance(table, QuantizedMMapNGramEmbedding):
            tables.append(table)
    if not tables:
        return
    manifest = json.loads(manifest_path.read_text())
    layout = manifest.get("layout", "safetensors_ranges")
    logger.info(
        "PLE offloaded: layers=%d, layout=%s, cache_rows=%d, PLE bytes on SSD=%d",
        len(tables),
        layout,
        tables[0].cache_rows,
        _ple_manifest_bytes(manifest),
    )
