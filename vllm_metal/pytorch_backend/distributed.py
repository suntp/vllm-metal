# SPDX-License-Identifier: Apache-2.0
"""Experimental MPS collectives over the worker's existing MLX/JACCL group."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NoReturn

import torch
from vllm.distributed.device_communicators.base_device_communicator import (
    DeviceCommunicatorBase,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from vllm_metal.distributed.tensor_parallel import TensorParallelGroup


def validate_mps_tensor_parallel_config(config: VllmConfig) -> None:
    """Keep the prototype to the ordinary BF16 Qwen3 two-Mac path."""
    from vllm_metal.distributed.tensor_parallel import (
        tensor_parallel_options,
        validate_tensor_parallel_config,
    )

    parallel = config.parallel_config
    if parallel.enable_batch_sharded_sampling:
        raise NotImplementedError(
            "MPS TP samples once on the output rank; explicitly requested "
            "batch-sharded sampling is not supported"
        )
    validate_tensor_parallel_config(parallel)
    model = config.model_config
    if (
        getattr(model.hf_config, "model_type", None) != "qwen3"
        or model.dtype != torch.bfloat16
        or model.quantization is not None
        or getattr(model, "is_multimodal_model", False)
        or parallel.tensor_parallel_size != 2
        or not parallel.use_ray
        or config.scheduler_config.async_scheduling
        or config.lora_config is not None
        or config.speculative_config is not None
        or config.kv_transfer_config is not None
        or config.load_config.load_format not in ("auto", "safetensors")
    ):
        raise NotImplementedError(
            "MPS TP requires unquantized Qwen3 BF16 text, TP=2, synchronous Ray, "
            "and no LoRA, speculation or KV transfer"
        )
    backend, _ = tensor_parallel_options(config.additional_config)
    if backend != "jaccl":
        raise NotImplementedError(
            "The MPS TP prototype requires the JACCL RDMA backend"
        )


class MPSDeviceCommunicator(DeviceCommunicatorBase):
    """Bridge model tensors while vLLM retains group and worker ownership.

    GroupCoordinator constructs this object before native JACCL initialization.
    The worker binds the validated native group afterwards. No default MLX
    group is initialized here. Inputs stay alive through synchronous evaluation
    and are included as evaluation roots to prevent buffer donation.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if self.use_all2all:
            raise NotImplementedError("MPS TP does not support expert parallelism")
        self._tp: TensorParallelGroup | None = None
        self.copy_inputs = False

    def bind(self, tp: TensorParallelGroup) -> None:
        from vllm_metal.distributed.bootstrap import validate_group

        if (
            tp.rank != self.rank_in_group
            or tp.size != self.world_size
            or tp.ranks != tuple(self.ranks)
        ):
            raise ValueError("MPS communicator and native TP group identities differ")
        if self._tp is not None and self._tp is not tp:
            raise RuntimeError("MPS communicator is already bound to a native group")
        validate_group(tp.group, tp.rank, tp.size, "jaccl")
        self._tp = tp

    def _prepare(self, tensor: torch.Tensor) -> torch.Tensor:
        if self._tp is None:
            raise RuntimeError("MPS collective called before native TP group binding")
        if tensor.device.type != "mps":
            raise ValueError("MPS model collectives require an MPS tensor")
        if tensor.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise NotImplementedError(
                "MPS TP supports FP16/BF16/FP32 model collectives"
            )
        if tensor.ndim == 0 or tensor.numel() == 0:
            raise ValueError("MPS TP requires nonempty model tensors with a batch axis")
        return tensor.contiguous()

    def all_reduce(self, input_: torch.Tensor) -> torch.Tensor:
        import mlx.core as mx

        from vllm_metal.tensor_bridge import mlx_to_torch, torch_to_mlx

        source = self._prepare(input_)
        assert self._tp is not None
        shared = torch_to_mlx(source, copy=self.copy_inputs)
        # JACCL accesses unified-memory buffers from its CPU execution stream.
        output = mx.distributed.all_sum(shared, group=self._tp.group, stream=mx.cpu)
        # Keep the bridged input alive and observable until native work finishes.
        # The returned Torch tensor retains the evaluated output's DLPack owner.
        mx.eval(output, shared)
        return mlx_to_torch(output, device=input_.device)

    def broadcast_sample_payload(self, payload: torch.Tensor) -> torch.Tensor:
        """Send the packed CPU sampling result from TP rank 0 to rank 1.

        The follower supplies an empty tensor of the agreed shape and dtype.
        Only the output rank's tensor contents are sent.
        """
        import mlx.core as mx

        from vllm_metal.tensor_bridge import mlx_to_torch, torch_to_mlx

        tp = self._tp
        if tp is None or tp.size != 2:
            raise RuntimeError("MPS sampling broadcast requires a bound TP2 group")
        if (
            payload.device.type != "cpu"
            or payload.dtype != torch.int64
            or payload.ndim != 1
            or payload.numel() == 0
            or not payload.is_contiguous()
        ):
            raise ValueError(
                "MPS sampling broadcast requires a contiguous CPU int64 row"
            )
        if tp.rank == 0:
            shared = torch_to_mlx(payload)
            sent = mx.distributed.send(shared, 1, group=tp.group, stream=mx.cpu)
            mx.eval(sent, shared)
            return payload

        received = mx.distributed.recv(
            payload.shape, mx.int64, 0, group=tp.group, stream=mx.cpu
        )
        mx.eval(received)
        return mlx_to_torch(received, device="cpu")

    def all_gather(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        output = self._gather(input_, dim=dim, dst=None)
        assert output is not None
        return output

    def gather(
        self, input_: torch.Tensor, dst: int = 0, dim: int = -1
    ) -> torch.Tensor | None:
        if not 0 <= dst < self.world_size:
            raise ValueError("Invalid MPS gather destination rank")
        return self._gather(input_, dim=dim, dst=dst)

    def _gather(
        self, input_: torch.Tensor, *, dim: int, dst: int | None
    ) -> torch.Tensor | None:
        import mlx.core as mx

        from vllm_metal.tensor_bridge import mlx_to_torch, torch_to_mlx

        source = self._prepare(input_)
        if not -source.ndim <= dim < source.ndim:
            raise ValueError("Invalid MPS all_gather dimension")
        dim %= source.ndim
        assert self._tp is not None
        shared = torch_to_mlx(source, copy=self.copy_inputs)
        output = mx.distributed.all_gather(shared, group=self._tp.group, stream=mx.cpu)
        if dst is not None and self.rank_in_group != dst:
            # MLX is lazy. The peer must finish its collective even without a result.
            mx.eval(output, shared)
            return None
        if dim:
            shape = tuple(source.shape)
            output = mx.moveaxis(output.reshape((self.world_size, *shape)), 0, dim)
            output = output.reshape(
                (*shape[:dim], self.world_size * shape[dim], *shape[dim + 1 :])
            )
        mx.eval(output, shared)
        return mlx_to_torch(output, device=input_.device)

    def _unsupported(self, *args: Any, **kwargs: Any) -> NoReturn:
        raise NotImplementedError(
            "The MPS RDMA prototype supports all_reduce, all_gather and gather only"
        )

    all_to_all_single = _unsupported
    all_gatherv = _unsupported
    reduce_scatter = _unsupported
    reduce_scatterv = _unsupported
    reduce_scatterv_into_output = _unsupported
    send = _unsupported
    recv = _unsupported
    broadcast = _unsupported
    batch_isend_irecv = _unsupported

    def destroy(self) -> None:
        # Native MLX groups have process lifetime and no Python destroy API.
        self._tp = None
        super().destroy()
