# SPDX-License-Identifier: Apache-2.0
"""PLE storage decisions and scoped mlx-vlm config overrides."""

from __future__ import annotations

import json
import math
import re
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

_PLE_MARKER = ".ple.ple_embedding.ngram_embedding.shards."
_PLE_TABLE_RE = re.compile(
    r"\.ple\.ple_embedding\.ngram_embedding\.(?:shards\.|(?:shard_\d+\.)?weight$)"
)
_PLE_DTYPE_BYTES = {"U32": 4, "BF16": 2, "U8": 1}
# Match ExpertStore's stacked and per-expert projection/component layouts.
_EXPERT_RE = re.compile(
    r"\.(?:switch_mlp|experts\.\d+)\.(?:gate_proj|up_proj|down_proj)\.(?:weight|scales|biases|bias)$"
)


@dataclass(frozen=True)
class PleCheckpointFacts:
    kind: Literal["none", "float", "quantized"] = "none"
    resident_bytes: int = 0
    ple_bytes: int = 0
    external_storage: dict[str, Any] | None = None
    expert_bytes: int = 0
    text_config: dict[str, Any] | None = None


@dataclass(frozen=True)
class PleAutoBudget:
    working_set_bytes: int
    memory_fraction: float
    resident_bytes: int
    expert_bytes: int
    expert_resident_bytes: int
    request_kv_bytes: int
    kv_reserve_bytes: int

    @property
    def budget_bytes(self) -> int:
        return int(self.memory_fraction * self.working_set_bytes)

    @property
    def weights_bytes(self) -> int:
        return self.resident_bytes - self.expert_bytes + self.expert_resident_bytes

    @property
    def offload(self) -> bool:
        return self.weights_bytes + self.kv_reserve_bytes > self.budget_bytes


def ple_auto_budget(
    facts: PleCheckpointFacts,
    working_set_bytes: int,
    *,
    memory_fraction: float = 0.9,
    max_model_len: int = 0,
    moe_expert_cache_bytes: int = 0,
    kv_cache_memory_bytes: int | None = None,
) -> PleAutoBudget:
    """Reserve full-length 16-bit K/V plus max(10% working set, 1 GiB).

    K/V = 4 * kv_layers * KV heads * head dim * max_model_len. kv_layers counts
    layer_types entries other than "linear_attention", or num_hidden_layers if absent.
    The floor covers fixed-size linear/GDN state and prompt workspace; without
    text cache geometry it is the entire reserve.
    """
    config = facts.text_config or {}
    head_dim = config.get("head_dim") or config.get("hidden_size", 0) // max(
        config.get("num_attention_heads", 1), 1
    )
    layer_types = config.get("layer_types")
    kv_layers = (
        sum(layer_type != "linear_attention" for layer_type in layer_types)
        if layer_types is not None
        else config.get("num_hidden_layers", 0)
    )
    kv_heads = config.get("num_key_value_heads", config.get("num_attention_heads", 0))
    request_kv = 4 * kv_layers * kv_heads * head_dim * max_model_len
    # The pool includes the request, and in hybrid models also its state.
    # Charge the larger estimate only, before allocating resident PLE.
    reserve = request_kv + max(int(0.1 * working_set_bytes), 1 << 30)
    if kv_cache_memory_bytes:
        from vllm_metal.utils import kv_commit_reserve_bytes

        reserve = max(
            reserve, kv_cache_memory_bytes + kv_commit_reserve_bytes(working_set_bytes)
        )
    experts = facts.expert_bytes
    return PleAutoBudget(
        working_set_bytes,
        memory_fraction,
        facts.resident_bytes,
        experts,
        min(experts, moe_expert_cache_bytes) if moe_expert_cache_bytes > 0 else experts,
        request_kv,
        reserve,
    )


def decide_ple_offload(
    options: PleOffloadOptions,
    facts: PleCheckpointFacts,
    budget: PleAutoBudget,
) -> Literal["unchanged", "native_float", "external", "offload"]:
    """Choose storage without I/O; external views always retain their manifest."""
    if facts.external_storage:
        return "external"
    if facts.kind == "float":
        return "native_float"
    if facts.kind == "none" or options.mode == "off":
        return "unchanged"
    if options.mode == "on" or budget.offload:
        return "offload"
    return "unchanged"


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
            _PLE_TABLE_RE.search(key) and "mtp." not in key for key in weight_map
        ):
            return PleCheckpointFacts()
        shard_paths = sorted({model_path / name for name in weight_map.values()})
    else:
        shard_paths = sorted(model_path.glob("*.safetensors"))

    tensors = {}
    for path in shard_paths:
        with path.open("rb") as stream:
            (header_size,) = struct.unpack("<Q", stream.read(8))
            header = json.loads(stream.read(header_size))
        tensors.update(
            (key, value)
            for key, value in header.items()
            if key != "__metadata__" and "mtp." not in key
        )
    ple_tensors = {
        key: value for key, value in tensors.items() if _PLE_TABLE_RE.search(key)
    }
    if not ple_tensors:
        return PleCheckpointFacts()
    float_ple = all(
        value["dtype"] in {"BF16", "F16", "F32"}
        and key.removesuffix(".weight") + ".scales" not in tensors
        for key, value in ple_tensors.items()
        if key.endswith(".weight")
    )
    sizes = {
        key: v["data_offsets"][1] - v["data_offsets"][0] for key, v in tensors.items()
    }
    return PleCheckpointFacts(
        kind="float" if float_ple else "quantized",
        resident_bytes=sum(sizes.values()),
        ple_bytes=sum(sizes[key] for key in ple_tensors),
        expert_bytes=sum(size for key, size in sizes.items() if _EXPERT_RE.search(key)),
        text_config=config.get("text_config"),
    )


@contextmanager
def ple_offload_config(
    model_path: Path,
    options: PleOffloadOptions,
    *,
    working_set_bytes: int,
    facts: PleCheckpointFacts | None = None,
    memory_fraction: float = 0.9,
    max_model_len: int = 0,
    moe_expert_cache_bytes: int = 0,
    kv_cache_memory_bytes: int | None = None,
) -> Iterator[Path | None]:
    """Override config only while mlx-vlm constructs the mmap-backed PLE table."""
    model_path = model_path.resolve()
    facts = facts if facts is not None else inspect_ple_checkpoint(model_path)
    budget = ple_auto_budget(
        facts,
        working_set_bytes,
        memory_fraction=memory_fraction,
        max_model_len=max_model_len,
        moe_expert_cache_bytes=moe_expert_cache_bytes,
        kv_cache_memory_bytes=kv_cache_memory_bytes,
    )
    action = decide_ple_offload(options, facts, budget)
    if options.mode == "auto" and facts.kind == "quantized":
        logger.info(
            "PLE auto: %s; working-set=%.3f GiB, fraction=%.3f, budget=%.3f GiB, "
            "resident=%.3f GiB, PLE=%.3f GiB, experts=%.3f GiB, "
            "expert-cache-cap=%.3f GiB, expert-resident=%.3f GiB, weights=%.3f GiB, "
            "request-KV=%.3f GiB, explicit-KV=%.3f GiB, KV-reserve=%.3f GiB",
            "offload enabled" if action == "offload" else "load resident",
            working_set_bytes / 2**30,
            memory_fraction,
            budget.budget_bytes / 2**30,
            facts.resident_bytes / 2**30,
            facts.ple_bytes / 2**30,
            facts.expert_bytes / 2**30,
            moe_expert_cache_bytes / 2**30,
            budget.expert_resident_bytes / 2**30,
            budget.weights_bytes / 2**30,
            budget.request_kv_bytes / 2**30,
            (kv_cache_memory_bytes or 0) / 2**30,
            budget.kv_reserve_bytes / 2**30,
        )
    if action == "native_float":
        if options.mode == "off":
            logger.warning(
                "mlx-vlm offloads float PLE natively; ple_offload mode 'off' "
                "cannot keep float PLE resident"
            )
        else:
            logger.info("mlx-vlm offloads float PLE natively; loading unchanged")
    if action in {"unchanged", "native_float"}:
        yield None
        return

    from mlx_vlm import utils
    from mlx_vlm.models.qwen4_exp.ple_storage import build_quantized_ple_manifest

    with ExitStack() as stack:
        if action == "external":
            storage = dict(facts.external_storage)
            manifest_path = (model_path / storage["manifest"]).resolve()
            logger.info(
                "PLE offload: using external view storage as-is: %s", manifest_path
            )
            if not options.cache_rows_explicit:
                yield manifest_path
                return
            storage["cache_rows"] = options.cache_rows
        else:
            tmpdir = stack.enter_context(TemporaryDirectory(prefix="vllm-metal-ple-"))
            manifest_path = Path(tmpdir).resolve() / "ple-manifest.json"
            build_quantized_ple_manifest(
                model_path, manifest_path, cache_rows=options.cache_rows
            )
            storage = {"manifest": str(manifest_path), "cache_rows": options.cache_rows}
        load_config = utils.load_config

        def load_config_with_ple(path: str | Path, **kwargs: Any) -> dict[str, Any]:
            config = load_config(path, **kwargs)
            if Path(path).resolve() == model_path:
                config["text_config"]["ple_storage"] = storage.copy()
                if action == "offload":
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
    if layout == "interleaved_q4":
        disk_bytes = manifest["row_count"] * manifest["row_stride"]
    else:
        disk_bytes = sum(
            math.prod(shard[name]["shape"]) * _PLE_DTYPE_BYTES[shard[name]["dtype"]]
            for shard in manifest["shards"]
            for name in ("weight", "scales", "biases")
            if name in shard
        )
    logger.info(
        "PLE offloaded: layers=%d, layout=%s, cache_rows=%d, PLE bytes on SSD=%d",
        len(tables),
        layout,
        tables[0].cache_rows,
        disk_bytes,
    )
