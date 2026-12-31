# SPDX-License-Identifier: Apache-2.0
"""Metal Platform implementation for vLLM."""

import os
import platform as py_platform
from copy import copy
from typing import TYPE_CHECKING, ClassVar, cast

import psutil
import torch
from vllm.logger import init_logger
from vllm.platforms.interface import Platform, PlatformEnum

import vllm_metal.envs as envs
from vllm_metal import platform_config
from vllm_metal.config import (
    ADAPTIVE_CHUNK_SCHEDULER,
    ASYNC_ADAPTIVE_CHUNK_SCHEDULER,
    ASYNC_MTP_CHUNK_SCHEDULER,
    INTERLEAVED_NGRAM_SCHEDULER,
    get_config,
    non_affine_quantization_paths,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.config.kernel import IrOpPriorityConfig
    from vllm.v1.attention.backend import AttentionBackend
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm.v1.attention.selector import AttentionSelectorConfig

logger = init_logger(__name__)


# Large command buffers cut per-step decode commit overhead but inflate the
# transient profile peak that profile_run charges against the KV budget, so
# the default applies only where its measured overhead stays a small share of
# the usable budget, and never for #585's large-batch shape. Measurements in
# PR #637.
_MB_BUFFER_DEFAULT = "2000"
_MB_BUFFER_MIN_USABLE_GIB = 90
_MB_BUFFER_MAX_BATCHED_TOKENS = 4096
# Only the local executors share this process's memory and inherit its
# environment; Ray workers must not receive a driver-derived value.
_MB_BUFFER_LOCAL_BACKENDS = ("uni", "mp")
_METAL_DENSE_KV_CACHE_DTYPES: dict[str, torch.dtype] = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}
_METAL_DENSE_KV_CACHE_DTYPE_NAMES: dict[torch.dtype, str] = {
    dtype: name for name, dtype in _METAL_DENSE_KV_CACHE_DTYPES.items()
}


def _pick_mb_buffer_default(
    *,
    total_memory_bytes: int,
    memory_fraction: float,
    max_num_batched_tokens: int,
    executor_backend: str | None,
) -> str | None:
    """Return the ``MLX_MAX_MB_PER_BUFFER`` default for this shape, or ``None``."""
    if executor_backend not in _MB_BUFFER_LOCAL_BACKENDS:
        return None
    if max_num_batched_tokens > _MB_BUFFER_MAX_BATCHED_TOKENS:
        return None
    usable_gib = total_memory_bytes / (1 << 30) * memory_fraction
    if usable_gib >= _MB_BUFFER_MIN_USABLE_GIB:
        return _MB_BUFFER_DEFAULT
    return None


def _mlx_default(name: str, installed: str | None, desired: str | None) -> str | None:
    """Only replace defaults we installed, preserving manual overrides."""
    current = os.environ.get(name)
    if current is not None and current != installed:
        return None
    if desired is None:
        os.environ.pop(name, None)
    elif current != desired:
        os.environ[name] = desired
        logger.info(
            "Metal: defaulting %s=%s (export it explicitly to override).", name, desired
        )
    return desired


class MetalPlatform(Platform):
    """Platform implementation for Apple Silicon Metal/MLX.

    This class provides vLLM with information about the Metal platform
    capabilities and handles device management.
    """

    _enum: PlatformEnum = PlatformEnum.OOT  # Out-of-tree platform
    device_name: str = "cpu"  # PyTorch device name (use CPU for compatibility)
    device_type: str = "cpu"  # PyTorch device type (use CPU for compatibility)
    dispatch_key: str = "CPU"  # PyTorch dispatch key

    # The MLX_MAX_MB_PER_BUFFER value this plugin installed, or ``None`` —
    # distinguishes a plugin default from a user export so reconfiguration
    # recomputes instead of sticking (#585 shape via a second engine).
    _mb_default_installed: ClassVar[str | None] = None
    _refresh_installed: ClassVar[str | None] = None

    # Whether the configured model is a block-diffusion LM, whose runner has
    # its own sampler; set by check_and_update_config for validate_request.
    _serves_diffusion: ClassVar[bool] = False
    # Its served canvas_length, recorded by _check_diffusion_config.
    _diffusion_canvas_length: ClassVar[int | None] = None
    _serves_omni: ClassVar[bool] = False
    _mps_speculative: ClassVar[bool] = False

    # --- Ray distributed executor support (Phase 1) ---
    # Advertise the Apple GPU as a custom Ray resource named "mlx".  Because this
    # is not "GPU", vLLM's Ray executor uses the generic
    # resources={ray_device_key: n} placement path instead of the CUDA num_gpus
    # path.  Each node must be launched with `ray start --resources='{"mlx": 1}'`.
    ray_device_key: str = "mlx"
    # Per-worker visible-device env var (the CUDA_VISIBLE_DEVICES analog).  With
    # one Apple GPU per node this is effectively a no-op, but it must be a unique
    # name that does not collide with CUDA_VISIBLE_DEVICES.
    device_control_env_var: str = "VLLM_METAL_VISIBLE_DEVICES"

    # Dotted path of the worker setup hook that patches RayWorkerProc to read the
    # custom "mlx" resource (see compat._patch_ray_distributed). Installed both via
    # the executor ray_runtime_env (single-stage) and, for data parallelism, at the
    # Ray job level (_register_dp_ray_worker_setup_hook).
    _RAY_WORKER_SETUP_HOOK: str = "vllm_metal.compat._patch_ray_distributed"
    # Set once this process has initialized Ray with the job-level worker hook, so
    # the DP registration is idempotent across repeated check_and_update_config calls.
    _dp_ray_hook_registered: bool = False

    @classmethod
    def get_device_communicator_cls(cls) -> str:
        if envs.VLLM_METAL_BACKEND == "mps":
            return "vllm_metal.pytorch_backend.distributed.MPSDeviceCommunicator"
        return super().get_device_communicator_cls()

    @classmethod
    def import_ir_kernels(cls) -> None:
        super().import_ir_kernels()
        if envs.VLLM_METAL_BACKEND == "mps":
            import vllm_metal.pytorch_backend.normalization  # noqa: F401

    @classmethod
    def register_triton_kernel_overrides(cls) -> None:
        if envs.VLLM_METAL_BACKEND == "mps":
            from vllm_metal.pytorch_backend.bindings import (
                register_kernel_overrides,
            )

            register_kernel_overrides()

    @classmethod
    def get_default_ir_op_priority(
        cls, vllm_config: "VllmConfig"
    ) -> "IrOpPriorityConfig":
        if envs.VLLM_METAL_BACKEND != "mps":
            return super().get_default_ir_op_priority(vllm_config)

        from vllm.config.kernel import IrOpPriorityConfig

        return IrOpPriorityConfig.with_default(
            ["native"],
            rms_norm=["torch_mps", "native"],
            fused_add_rms_norm=["torch_mps", "native"],
        )

    @classmethod
    def get_device_name(cls, device_id: int = 0) -> str:
        """Get the name of the Metal device.

        Args:
            device_id: Device index (ignored for Metal, single GPU)

        Returns:
            Device name string
        """
        try:
            import mlx.core as mx

            device = mx.default_device()
            return f"Apple Silicon ({device})"
        except ImportError:
            return "Apple Silicon (MLX not available)"

    @classmethod
    def get_current_memory_usage(cls, device=None) -> float:
        if envs.VLLM_METAL_BACKEND == "mps":
            import torch

            torch.mps.synchronize()
            return torch.mps.current_allocated_memory()
        return super().get_current_memory_usage(device)

    @classmethod
    def get_device_total_memory(cls, device_id: int = 0) -> int:
        """Get total memory available for the device.

        On Apple Silicon this is the unified memory size; the paged KV
        budget carved out of it follows ``--gpu-memory-utilization``.

        Args:
            device_id: Device index (ignored for Metal)

        Returns:
            Total memory in bytes
        """
        return int(psutil.virtual_memory().total)

    @classmethod
    def get_device_available_memory(cls, device_id: int = 0) -> int:
        """Get available memory for the device.

        Args:
            device_id: Device index (ignored for Metal)

        Returns:
            Available memory in bytes
        """
        return int(psutil.virtual_memory().available)

    @classmethod
    def is_available(cls) -> bool:
        """Check if Metal platform is available.

        Returns:
            True if running on Apple Silicon with MLX support
        """
        # Check architecture
        if py_platform.machine() != "arm64":
            return False

        # Check OS
        if py_platform.system() != "Darwin":
            return False

        # Check MLX availability without mutating global device state
        try:
            import mlx.core as mx

            return bool(mx.metal.is_available())
        except (ImportError, AttributeError, RuntimeError):
            return False

    @classmethod
    def log_warnings(cls) -> None:
        """Mirror vLLM's logging onto vllm_metal once vLLM has configured it."""
        from vllm_metal import _configure_logging

        _configure_logging()

    @classmethod
    def get_device_count(cls) -> int:
        """Get number of available devices.

        Apple Silicon has unified memory, so we expose a single device.

        Returns:
            Always 1 for Metal
        """
        return 1

    @classmethod
    def set_device(cls, device: "torch.device | int | None" = 0) -> None:
        """Set the current device.

        vLLM's base contract (and the Ray compiled-DAG path) passes a
        ``torch.device``; some internal callers pass an int index.  Apple
        Silicon exposes a single GPU, so anything other than index 0 (or a
        deviceless ``torch.device("cpu")`` whose index is ``None``) is invalid.

        Args:
            device: A ``torch.device`` or integer index; must resolve to 0.
        """
        index = device.index if isinstance(device, torch.device) else device
        if index not in (0, None):
            msg = f"Metal only supports device 0, got {device!r}"
            raise ValueError(msg)

        config = get_config()
        import mlx.core as mx

        device_type = (
            mx.DeviceType.gpu if config.mlx_device == "gpu" else mx.DeviceType.cpu
        )
        mx.set_default_device(mx.Device(device_type))

    @classmethod
    def current_device(cls) -> int:
        """Get the current device index.

        Returns:
            Always 0 for Metal
        """
        return 0

    @classmethod
    def synchronize(cls, device_id: int = 0) -> None:
        """Synchronize the device.

        Args:
            device_id: Device index (ignored)
        """
        import mlx.core as mx

        mx.synchronize()

        if torch.backends.mps.is_available():
            torch.mps.synchronize()

    @classmethod
    def manual_seed_all(cls, seed: int) -> None:
        """Seed the Metal-side RNG (MLX) for this platform.

        Called from ``vllm.utils.torch_utils.set_random_seed`` after Python
        ``random``, NumPy, and PyTorch (which reaches MPS via its default
        generator) have all been seeded.  MLX maintains its own global PRNG
        that does not auto-seed and is not reached by ``torch.manual_seed``,
        so we seed it explicitly here.
        """
        import mlx.core as mx

        mx.random.seed(seed)

    @classmethod
    def validate_request(cls, processed_inputs: object, params: object) -> None:
        """Reject request options that Metal cannot apply correctly."""
        # Keep this import out of module scope: platform discovery imports this
        # module before vLLM finishes selecting the active platform.
        from vllm.exceptions import VLLMValidationError
        from vllm.pooling_params import PoolingParams
        from vllm.sampling_params import SamplingParams

        from vllm_metal.v1.pooling.options import unsupported_pooling_option

        # The model runner also rejects these, but by then an exception is
        # fatal to the engine; reject them here so the request gets a 400.
        if isinstance(params, PoolingParams):
            option = unsupported_pooling_option(params)
            if option is not None:
                parameter, description = option
                raise VLLMValidationError(
                    f"Metal pooling does not support {description}.",
                    parameter=parameter,
                )
            return
        if not isinstance(params, SamplingParams):
            return

        if params.prompt_logprob_token_ids is not None:
            raise VLLMValidationError(
                "prompt_logprob_token_ids is not supported on Metal.",
                parameter="prompt_logprob_token_ids",
            )
        if envs.VLLM_METAL_BACKEND == "mlx":
            from vllm_metal.v1.sampling_policy import unsupported_mlx_scoring_option

            option = unsupported_mlx_scoring_option(params)
            if option is not None:
                parameter, description = option
                raise VLLMValidationError(
                    f"{description} is not supported on the MLX backend.",
                    parameter=parameter,
                )

        unsupported_controls = [
            name
            for name, enabled in (
                (
                    "thinking_token_budget",
                    getattr(params, "thinking_token_budget", None) is not None,
                ),
            )
            if enabled
        ]
        if envs.VLLM_METAL_BACKEND == "mps":
            # MPS routes sampling through upstream MRv2 kernels; the shared
            # policy lists the logits-processor-backed controls that still
            # need Metal-side overrides (e.g. MRv2's logit-bias kernel,
            # https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/worker/gpu/sample/logit_bias.py#L225-L246).
            from vllm_metal.v1.sampling_policy import unsupported_request_controls

            unsupported_controls += unsupported_request_controls(
                params,
                speculative=cls._mps_speculative,
                allow_repetition_penalty=cls._serves_omni,
            )
        if unsupported_controls:
            controls = ", ".join(unsupported_controls)
            raise VLLMValidationError(
                "vllm-metal does not support sampling controls backed by "
                f"vLLM logits processors ({controls}).",
                parameter=unsupported_controls[0],
            )
        # Upstream's diffusion sampler applies top_k/top_p to the canvas; the
        # Metal one does not, so refuse them rather than ignore them.
        if cls._serves_diffusion:
            for name, enabled in (
                ("prompt_logprobs", params.prompt_logprobs is not None),
                ("top_k", params.top_k > 0),
                ("top_p", params.top_p < 1.0),
                ("logit_bias", bool(params.logit_bias)),
                ("min_tokens", params.min_tokens > 0),
            ):
                if enabled:
                    raise VLLMValidationError(
                        f"{name} is not supported for diffusion models on Metal yet.",
                        parameter=name,
                    )
            # DiffusionGemmaRuntime always denoises the served canvas, and since
            # vllm#59107 vLLM no longer refuses a smaller one without async scheduling.
            width = (params.extra_args or {}).get("diffusion_canvas_length")
            if width is not None and width < cls._diffusion_canvas_length:
                raise VLLMValidationError(
                    "A diffusion_canvas_length smaller than the served canvas is "
                    "not supported for diffusion models on Metal.",
                    parameter="diffusion_canvas_length",
                )

    @classmethod
    def get_torch_device(cls, device_id: int = 0) -> torch.device:
        """Get the corresponding PyTorch device.

        Args:
            device_id: Device index (ignored)

        Returns:
            PyTorch device (MPS or CPU)
        """
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    @classmethod
    def _ray_runtime_env_with_metal_hook(
        cls, ray_runtime_env: object = None
    ) -> dict[str, object]:
        """Return a runtime_env dict that installs the Apple-GPU worker setup hook.

        The single source of the hook-install rule, shared by the single-stage Ray
        executor and the DP job-level ``ray.init`` so the two cannot drift: it
        preserves the caller's ``ray_runtime_env`` keys (``working_dir`` /
        ``py_modules`` / ``env_vars``) and rejects a conflicting foreign
        ``worker_process_setup_hook`` (chaining is unsupported) rather than silently
        replacing it.
        """
        runtime_env: dict[str, object] = (
            dict(ray_runtime_env) if isinstance(ray_runtime_env, dict) else {}
        )
        existing = runtime_env.get("worker_process_setup_hook")
        if existing not in (None, cls._RAY_WORKER_SETUP_HOOK):
            raise ValueError(
                "Metal must install a Ray worker_process_setup_hook, but one is "
                f"already set ({existing!r}); chaining is not supported. Unset "
                "ray_runtime_env's worker_process_setup_hook."
            )
        runtime_env["worker_process_setup_hook"] = cls._RAY_WORKER_SETUP_HOOK
        return runtime_env

    @classmethod
    def _register_dp_ray_worker_setup_hook(cls, ray_runtime_env: object = None) -> None:
        """Register the Apple-GPU worker patch at the Ray JOB level for DP.

        ``ray_runtime_env`` is the user's ``parallel_config.ray_runtime_env`` (or
        ``None``): its keys are preserved and merged with the worker hook so a DP
        serve that ships a ``working_dir`` / ``py_modules`` / ``env_vars`` still
        reaches the remote Macs.

        Ray only runs a ``worker_process_setup_hook`` from the JOB runtime_env
        (``ray.init``), not from a per-actor runtime_env. The data-parallel engine
        manager connects to Ray without forwarding ``parallel_config.ray_runtime_env``
        to ``ray.init`` (see ``vllm/v1/engine/utils.py``), so the hook wired into
        ``ray_runtime_env`` for the single-stage Ray executor never reaches the
        per-replica ``RayWorkerProc`` workers, and
        ``get_node_and_physical_gpu_ids`` would ``KeyError`` on the custom "mlx"
        resource. We initialize Ray ourselves with
        the hook in the job runtime_env before the engine connects; the engine's
        later ``ray.init`` reuses this session.

        Ordering contract: this must run before anything else initializes Ray in
        this process. ``address="auto"`` connects to the cluster the documented
        launch points at via ``RAY_ADDRESS=auto`` and fails loud (ConnectionError)
        if no cluster is reachable — DP requires a running Ray cluster.

        Fails loud if Ray was already initialized by something other than this hook
        (its job runtime_env is then fixed without our setup hook, which would
        silently re-break the DP workers). Idempotent while our Ray session is live;
        if that session was shut down, the now-stale flag is cleared and the hook is
        re-registered so a second in-process DP engine still gets the patch.
        """
        # SCAFFOLDING: remove when upstream CoreEngineActorManager forwards
        # parallel_config.ray_runtime_env into its ray.init (vllm/v1/engine/utils.py),
        # mirroring the single-stage initialize_ray_cluster path; the executor-level
        # hook set in check_and_update_config would then reach the DP RayWorkerProc
        # workers and this job-level registration could be dropped.
        import ray

        if ray.is_initialized():
            if cls._dp_ray_hook_registered:
                # Our hook is already in the live Ray session — idempotent no-op.
                return
            raise RuntimeError(
                "Ray is already initialized before vllm-metal could register the "
                "Apple-GPU worker setup hook at the Ray job level, which data "
                "parallelism requires (Ray honors worker_process_setup_hook only "
                "from the job runtime_env). Do not initialize Ray before serving — "
                "let vllm-metal own ray.init (remove any manual ray.init)."
            )
        # Ray is not initialized: a fresh start, or our previous session was shut
        # down in this process (a now-stale registered flag). Clear the flag so a
        # second in-process DP engine re-registers instead of skipping the hook.
        cls._dp_ray_hook_registered = False
        # Install the worker hook by the same rule as the single-stage Ray path
        # (_ray_runtime_env_with_metal_hook): preserve the user's ray_runtime_env
        # (working_dir / py_modules / env_vars the remote Macs may need) and reject a
        # conflicting foreign hook rather than silently replacing it. The DP manager
        # reuses this job session without re-applying ray_runtime_env, so this is the
        # one place the user's env reaches the remote actors.
        ray.init(
            address="auto",
            runtime_env=cls._ray_runtime_env_with_metal_hook(ray_runtime_env),
        )
        cls._dp_ray_hook_registered = True

    @classmethod
    def _configure_worker_backend(
        cls,
        vllm_config: "VllmConfig",
        backend: str,
        use_tp: bool,
        fast_synch: str | None,
    ) -> None:
        model_config = vllm_config.model_config
        parallel_config = vllm_config.parallel_config
        # Set worker class for Metal
        # vLLM-Omni builds diffusion-stage configs before attaching a model.
        if backend == "mps" and model_config is not None:
            from vllm_metal.pytorch_backend.worker import configure_mps

            cls._serves_omni = getattr(model_config, "model_stage", None) is not None
            cls._mps_speculative = vllm_config.speculative_config is not None
            configure_mps(vllm_config, omni=cls._serves_omni)
        if parallel_config.worker_cls == "auto":
            parallel_config.worker_cls = (
                "vllm_metal.pytorch_backend.worker.MPSWorker"
                if backend == "mps"
                else "vllm_metal.v1.worker.MetalWorker"
            )

        # Resolve the executor backend. vLLM's ParallelConfig already defaults an
        # unset backend to "mp" when world_size > 1 on non-CUDA/Ray/TPU (see
        # config/parallel.py), so for the common PP>1 case mp is selected upstream
        # before this hook runs. This branch only covers what vLLM leaves unset:
        # the PP==1 default of "uni" (a single in-process worker), and the
        # explicit "auto" string ("uni" cannot host PP's per-stage processes).
        if parallel_config.distributed_executor_backend in ("auto", None):
            if parallel_config.pipeline_parallel_size > 1:
                parallel_config.distributed_executor_backend = "mp"
            else:
                parallel_config.distributed_executor_backend = "uni"
        elif (
            parallel_config.distributed_executor_backend == "uni"
            and parallel_config.pipeline_parallel_size > 1
        ):
            # uni builds only rank 0, but PP needs one worker per stage. vLLM's
            # UniProcExecutor does not reject this, so the lone worker would hang
            # in gloo/ring rendezvous waiting for a stage that never spawns. Fail
            # loud rather than silently flip the user's explicit executor choice.
            raise NotImplementedError(
                "Pipeline parallelism (pipeline_parallel_size > 1) requires the "
                "'mp' or 'ray' executor; 'uni' runs a single process and cannot "
                "place per-stage workers. Re-run with "
                "--distributed-executor-backend mp (single node) or ray."
            )
        elif parallel_config.distributed_executor_backend == "ray" or use_tp:
            # Apple GPUs are not a Ray accelerator family, so the Ray worker
            # actor's get_node_and_physical_gpu_ids would KeyError on
            # get_accelerator_ids()[ray_device_key].  Install our override (see
            # vllm_metal.compat._patch_ray_distributed) in every Ray worker via a
            # worker_process_setup_hook, which runs at worker startup before the
            # first actor call (the lazy plugin-load path is too late).  Fail
            # loud rather than warn-and-continue: the user asked for Ray.
            from ray.runtime_env import RuntimeEnv

            runtime_env = cls._ray_runtime_env_with_metal_hook(
                parallel_config.ray_runtime_env
            )
            if fast_synch is not None:
                # Ray V2 copies driver envs in initialize_worker, after actor
                # imports. runtime_env applies before imports/device creation.
                # Worker imports allocate MLX arrays (e.g. TurboQuant tables),
                # which can create the Metal allocator before __init__.
                # Copy the nested dict and preserve explicit actor overrides.
                runtime_env["env_vars"] = dict(
                    cast(dict[str, str], runtime_env.get("env_vars", {}))
                )
                runtime_env["env_vars"].setdefault("MLX_METAL_FAST_SYNCH", fast_synch)
            parallel_config.ray_runtime_env = RuntimeEnv(**runtime_env)

        # Disable features not supported on Metal
        parallel_config.disable_custom_all_reduce = True

    @classmethod
    def _configure_cache_dtype_and_diffusion(cls, vllm_config: "VllmConfig") -> None:
        model_config = vllm_config.model_config
        speculative_config = vllm_config.speculative_config
        # Upstream aligns block sizes across heterogeneous KV dtypes inside
        # update_block_size_for_backend, which would rewrite the block size behind
        # Metal's own TurboQuant sizing. Reject at config time rather than fail
        # inside a spawned worker. Metal's TurboQuant runs off --additional-config,
        # which leaves this empty.
        if vllm_config.cache_config.kv_cache_dtype_skip_layers:
            raise NotImplementedError(
                "vllm-metal does not support heterogeneous KV cache dtypes "
                "(--kv-cache-dtype-skip-layers, or --kv-cache-dtype turboquant_*, "
                "which populates skip layers upstream). Enable TurboQuant with "
                "--additional-config '{\"turboquant\": true}' instead."
            )

        # vLLM accepts quantized KV cache dtypes and logs them as in use, but the
        # Metal paged KV cache is always stored in the model dtype, so the
        # requested memory saving would silently never happen. TurboQuant is
        # Metal's quantized KV cache.
        cache_dtype = vllm_config.cache_config.cache_dtype
        if cache_dtype != "auto":
            model_dtype = vllm_config.model_config.dtype
            model_cache_dtype = _METAL_DENSE_KV_CACHE_DTYPE_NAMES.get(model_dtype)
            if cache_dtype in _METAL_DENSE_KV_CACHE_DTYPES:
                if _METAL_DENSE_KV_CACHE_DTYPES[cache_dtype] != model_dtype:
                    dtype_detail = model_cache_dtype or str(model_dtype)
                    raise NotImplementedError(
                        f"vllm-metal does not support --kv-cache-dtype {cache_dtype} "
                        f"with model dtype {dtype_detail}: the paged KV cache is "
                        "stored in the model dtype."
                    )
            else:
                dense_dtype_hint = (
                    f"--kv-cache-dtype {model_cache_dtype}"
                    if model_cache_dtype is not None
                    else "--kv-cache-dtype auto"
                )
                raise NotImplementedError(
                    f"vllm-metal does not support --kv-cache-dtype {cache_dtype}: "
                    "the paged KV cache is stored in the model dtype. Use "
                    f"{dense_dtype_hint}, or enable TurboQuant with "
                    "--additional-config '{\"turboquant\": true}'."
                )

        # Upstream's scheduler pads a newly admitted decode request to the uniform
        # speculative width, then still clips it to long_prefill_token_threshold,
        # leaving num_speculative_tokens placeholder drafts against fewer scheduled
        # tokens; its own num_computed_tokens accounting drifts on that handoff.
        if (
            speculative_config is not None
            and 0
            < vllm_config.scheduler_config.long_prefill_token_threshold
            < 1 + speculative_config.num_speculative_tokens
        ):
            raise NotImplementedError(
                "vllm-metal does not support speculative decoding with "
                "--long-prefill-token-threshold below the speculative width: the "
                "scheduler clips a padded decode request below its placeholder "
                "draft count. Raise the threshold to at least "
                "1 + num_speculative_tokens, or leave it unset."
            )

        cls._serves_diffusion = model_config is not None and getattr(
            model_config, "is_diffusion", False
        )
        if cls._serves_diffusion:
            cls._check_diffusion_config(vllm_config)

    @classmethod
    def _validate_hybrid_cache(cls, vllm_config: "VllmConfig") -> None:
        model_config = vllm_config.model_config
        if model_config is not None and model_config.is_hybrid:
            cache_config = vllm_config.cache_config
            from vllm_metal.attention.runtime.factory import (
                state_family_for_model_type,
            )

            state_family = state_family_for_model_type(
                model_config.hf_text_config.model_type
            )
            if vllm_config.speculative_config is not None:
                from vllm_metal.patches.qwen4_registry import uses_qwen4_verifier
                from vllm_metal.v1.model_provider import is_qwen4_moe
                from vllm_metal.v1.qwen_mtp_proposer import is_qwen_mtp

                if uses_qwen4_verifier(
                    vllm_config.speculative_config
                ) and not is_qwen4_moe(getattr(model_config, "hf_config", None)):
                    raise NotImplementedError(
                        "Native Qwen4 MTP requires a Qwen4 MoE target."
                    )
                spec_method = vllm_config.speculative_config.method
                hybrid_validated = (
                    spec_method == "ngram"
                    or uses_qwen4_verifier(vllm_config.speculative_config)
                    or is_qwen_mtp(vllm_config.speculative_config)
                )
                if not hybrid_validated or state_family.label != "gdn":
                    # The verified hybrid targets use the GDN state wrapper.
                    # Other hybrid state families
                    # (mamba2, KDA, shortconv) would silently corrupt their
                    # recurrent state on a partial accept, and the other
                    # speculators are not validated on any hybrid target.
                    # Reject at config time rather than at the first verify
                    # forward.
                    raise NotImplementedError(
                        "Speculative decoding on hybrid models on Metal is "
                        "implemented for the ngram method and native Qwen MTP on "
                        "GDN-family targets only; this configuration pairs "
                        f"method {spec_method!r} with the "
                        f"{state_family.label!r} state family."
                    )
                if not envs.VLLM_METAL_GDN_LAZY_KERNELS:
                    # Hybrid GDN verification runs multi-token spans through
                    # the variable-length lazy scan kernels; the eager path
                    # only implements single-row decode.
                    raise NotImplementedError(
                        "Speculative decoding on hybrid GDN targets "
                        "requires the lazy GDN kernels "
                        "(VLLM_METAL_GDN_LAZY_KERNELS=0 disables them)."
                    )
            if cache_config.enable_prefix_caching:
                if not state_family.supports_prefix_caching:
                    cls._disable_hybrid_prefix_caching(
                        vllm_config,
                        f"the {state_family.label!r} state family does not "
                        "support prefix caching",
                    )
                # ngram and native Qwen MTP on GDN keep align-mode prefix caching:
                # verification stages GDN state per verify span and both
                # proposers cap drafts at the state-block boundary (gdn_spec),
                # keeping align-mode checkpoints exact. Every other
                # hybrid+speculative combination was rejected above, so no
                # APC downgrade for speculators remains here.

            # NB: the Ray job-level hook is registered only AFTER the remaining DP
            # rejections (multimodal, STT) further below, so an unsupported DP
            # config fails fast before any ray.init side effect.

    @classmethod
    def _configure_decode_scheduler(
        cls, vllm_config: "VllmConfig", backend: str
    ) -> None:
        scheduler_config = vllm_config.scheduler_config
        parallel_config = vllm_config.parallel_config
        speculative_config = vllm_config.speculative_config
        # Worker-owned drafts can fill AsyncScheduler placeholders locally.
        # Other MLX proposers still use the synchronous draft handoff.
        if (
            speculative_config is not None
            and backend == "mlx"
            and scheduler_config.async_scheduling
        ):
            if cls._supports_async_qwen4_mtp(vllm_config):
                logger.info("Qwen4 MTP asynchronous scheduling with worker draft slots")
                if (
                    scheduler_config.enable_chunked_prefill
                    and scheduler_config.policy == "fcfs"
                    and not scheduler_config.long_prefill_token_threshold
                    and scheduler_config.max_num_seqs > 1
                ):
                    scheduler_config.scheduler_cls = ASYNC_MTP_CHUNK_SCHEDULER
            elif not cls._supports_async_ngram(vllm_config):
                scheduler_config.async_scheduling = False
                logger.warning(
                    "This speculative decoding configuration on Metal requires "
                    "synchronous scheduling; disabled async_scheduling."
                )
            elif (
                envs.VLLM_METAL_NGRAM_INTERLEAVE
                and scheduler_config.enable_chunked_prefill
                and not vllm_config.cache_config.enable_prefix_caching
                and scheduler_config.policy == "fcfs"
                and not scheduler_config.long_prefill_token_threshold
                and any(
                    width == 0
                    for _, _, width in (
                        speculative_config.num_speculative_tokens_per_batch_size or ()
                    )
                )
            ):
                scheduler_config.scheduler_cls = INTERLEAVED_NGRAM_SCHEDULER

        # Pipeline parallelism relays each sampled token to the first stage via the
        # scheduler's CachedRequestData.new_token_ids — the first stage has no
        # sampler and rebuilds the token stream from the scheduler (see
        # MetalModelRunner._update_pp_stage_states). Async scheduling instead routes
        # those tokens through a GPU broadcast we do not implement, which leaves
        # new_token_ids empty.
        if (
            parallel_config.pipeline_parallel_size > 1
            and scheduler_config.async_scheduling
        ):
            # vLLM auto-enables async before this hook; an explicit True is
            # indistinguishable by now, so both must be overridden.
            logger.warning(
                "Pipeline parallelism on Metal requires synchronous scheduling; "
                "disabled async_scheduling."
            )
            scheduler_config.async_scheduling = False

        # Speculative decoding is not implemented under pipeline parallelism:
        # the PP forward path produces no target hidden states and draft
        # proposal runs only on the sampling (last) stage; no method has been
        # validated. Reject loudly rather than run an untested combination.
        if (
            parallel_config.pipeline_parallel_size > 1
            and vllm_config.speculative_config is not None
        ):
            raise NotImplementedError(
                "Pipeline parallelism on Metal does not support speculative "
                "decoding; remove --speculative-config or run with "
                "pipeline_parallel_size=1."
            )

        # LoRA is not supported under pipeline parallelism: non-last stages
        # rebuild RequestState from the scheduler broadcast without lora_id
        # (see MetalModelRunner._update_pp_stage_states), so per-step LoRA
        # decode routing would silently run their layer slices without the
        # adapter while the last stage applies it. The LoRA runtime is also
        # wired to the full model before the stage slice. Reject loudly.
        if (
            parallel_config.pipeline_parallel_size > 1
            and vllm_config.lora_config is not None
        ):
            raise NotImplementedError(
                "Pipeline parallelism on Metal does not support LoRA; "
                "remove --enable-lora or run with pipeline_parallel_size=1."
            )

        if scheduler_config.enable_chunked_prefill:
            # The paged path uses a unified varlen Metal kernel that
            # handles mixed prefill + decode in a single forward pass,
            # so chunked prefill works correctly.
            logger.info(
                "Metal: chunked prefill enabled (paged attention), "
                "max_num_batched_tokens=%d",
                scheduler_config.max_num_batched_tokens,
            )

    @classmethod
    def check_and_update_config(cls, vllm_config: "VllmConfig") -> None:
        """Check and update vLLM configuration for Metal compatibility.

        Args:
            vllm_config: vLLM configuration object
        """
        envs.validate_environment()

        backend = envs.VLLM_METAL_BACKEND

        from vllm_metal.compat import ensure_vllm_bytelevel_tokenizer_patch

        # Retry after vLLM is fully imported, before serving tokenizers are built.
        ensure_vllm_bytelevel_tokenizer_patch()

        # vLLM leaves AuxOutput validation to out-of-tree platforms, and
        # MetalModelRunner produces no auxiliary outputs.
        if vllm_config.aux_output_config.enabled:
            raise NotImplementedError(
                "--enable-return-routed-experts is not supported on Metal: "
                "MetalModelRunner does not return routed experts."
            )

        config = get_config()
        parallel_config = vllm_config.parallel_config
        model_config = vllm_config.model_config

        if backend == "mlx":
            if getattr(model_config, "masked_token_ids", None):
                raise NotImplementedError(
                    "Metal MLX does not support masked_token_ids."
                )
            scheduler = vllm_config.scheduler_config
            if scheduler.async_scheduling and scheduler.async_scheduling_depth > 2:
                raise NotImplementedError(
                    "Metal MLX does not support async_scheduling_depth > 2."
                )
        platform_config.configure_metal_options(vllm_config, config)
        cache_config = vllm_config.cache_config

        speculative_config = vllm_config.speculative_config
        from vllm_metal.patches.qwen4_registry import uses_private_mtp

        # vLLM moves a plugin's method name to custom_method and sets method to
        # its base, if any (vllm#63205).
        if (
            backend == "mlx"
            and speculative_config is not None
            and speculative_config.custom_method is not None
            and not uses_private_mtp(speculative_config)
        ):
            raise NotImplementedError(
                "vllm-metal does not support custom speculative method "
                f"{speculative_config.custom_method!r}: the MLX backend runs only "
                "its own drafters, never a plugin's speculator. Use a built-in "
                "method such as ngram or draft_model."
            )

        from vllm_metal.v1.kv_offload.config import configure_kv_offloading

        # Consume zero (or reject contradictory flags) before TP and MPS
        # check for unsupported KV transfers.
        offload_size = cache_config.kv_offloading_size
        has_kv_options = (
            offload_size is not None or vllm_config.kv_transfer_config is not None
        )
        if offload_size == 0:
            configure_kv_offloading(vllm_config)

        use_tp = parallel_config.tensor_parallel_size > 1
        fast_synch = None
        if use_tp:
            cls._check_tensor_parallel_config(vllm_config, backend)
            # The frontend's Metal availability probe does not create fences.
            # Ray applies the mode to fresh workers before they import MLX.
            fast_synch = envs.configure_mlx_fast_synch(
                parallel_config.tensor_parallel_size, warn_if_imported=False
            )
        if model_config is not None and model_config.enable_sleep_mode:
            cls._check_sleep_mode_config(vllm_config, backend)
        if config.moe_expert_cache_bytes:
            cls._check_moe_expert_offload_config(vllm_config, backend)

        cls._configure_worker_backend(vllm_config, backend, use_tp, fast_synch)

        cls._configure_cache_dtype_and_diffusion(vllm_config)

        cls._validate_hybrid_cache(vllm_config)

        platform_config.validate_parallel_layout(vllm_config)

        # Explicit connectors must be visible to async ngram admission below.
        if has_kv_options and offload_size != 0:
            configure_kv_offloading(vllm_config)

        scheduler_config = vllm_config.scheduler_config
        cls._configure_decode_scheduler(vllm_config, backend)

        serves_stt_model = platform_config.configure_model_modalities(
            vllm_config, config, backend
        )

        if envs.VLLM_METAL_ADAPTIVE_PREFILL_CHUNK and backend == "mlx":
            if speculative_config is not None:
                logger.debug(
                    "Skipping adaptive prefill chunks for speculative decoding"
                )
            elif (
                scheduler_config.enable_chunked_prefill
                and scheduler_config.scheduler_cls is None
                and model_config is not None
                and not serves_stt_model
                and not cls._serves_diffusion
                and model_config.runner_type == "generate"
            ):
                scheduler_config.scheduler_cls = (
                    ASYNC_ADAPTIVE_CHUNK_SCHEDULER
                    if scheduler_config.async_scheduling
                    else ADAPTIVE_CHUNK_SCHEDULER
                )
                logger.info_once(
                    "Metal enabled adaptive prefill chunks with %s",
                    scheduler_config.scheduler_cls,
                )

        # The text AWQ and GGUF loaders materialize the full checkpoint before
        # stage slicing. Multimodal and STT models take different loader paths.
        if (
            parallel_config.pipeline_parallel_size > 1
            and model_config is not None
            and model_config.multimodal_config is None
            and model_config.quantization in ("auto_awq", "gguf")
        ):
            raise NotImplementedError(
                "Pipeline parallelism does not support AWQ or GGUF checkpoints "
                "because their loaders materialize the complete model on every "
                "stage before stage slicing. Use "
                "pipeline_parallel_size=1 or an MLX-LM safetensors checkpoint."
            )

        # LoRA cannot wrap the GGUFLinear layers the GGUF loader installs.
        if vllm_config.lora_config is not None and model_config.quantization == "gguf":
            raise NotImplementedError(
                "Metal does not support LoRA with GGUF checkpoints; remove "
                "--enable-lora or use an MLX-LM safetensors checkpoint."
            )

        # Data parallelism passed every admission guard above (including the
        # multimodal and STT rejections). Only now — after all fail-fasts, before
        # the engine connects — register the Apple-GPU worker patch at the Ray job
        # level so it reaches the per-replica RayWorkerProc workers (the
        # executor-level ray_runtime_env hook does not propagate on the DP path).
        if parallel_config.data_parallel_size > 1:
            cls._register_dp_ray_worker_setup_hook(parallel_config.ray_runtime_env)

        if use_tp:
            from vllm_metal.distributed.ray_executor import (
                MetalTPRayExecutor,
                configure_tp_ray_shutdown_grace,
            )

            configure_tp_ray_shutdown_grace()
            parallel_config.distributed_executor_backend = MetalTPRayExecutor

        # STT can disable prefix caching and TP can replace the executor.
        if not has_kv_options:
            configure_kv_offloading(vllm_config)

        # Last, after every fail-fast: default the MLX command-buffer memory
        # limit where the memory trade is safe (policy on the class constants
        # above; spawned engine workers inherit the environment).
        cls._default_mb_per_buffer(vllm_config)
        cls._default_residency_refresh(vllm_config)

        # Log memory configuration
        total_mem = cls.get_device_total_memory()
        available_mem = cls.get_device_available_memory()
        logger.info(
            f"Metal memory: {total_mem / 1e9:.1f}GB total, "
            f"{available_mem / 1e9:.1f}GB available"
        )

    @staticmethod
    def _supports_async_qwen4_mtp(vllm_config: "VllmConfig") -> bool:
        from vllm_metal.patches.qwen4_registry import uses_qwen4_verifier
        from vllm_metal.v1.kv_offload.config import supports_async_mtp_transfer

        spec = vllm_config.speculative_config
        return (
            uses_qwen4_verifier(spec)
            and (spec.num_speculative_tokens or 0) > 0
            and vllm_config.parallel_config.distributed_executor_backend == "uni"
            and vllm_config.scheduler_config.scheduler_cls
            in (None, ASYNC_MTP_CHUNK_SCHEDULER)
            and supports_async_mtp_transfer(vllm_config)
        )

    @staticmethod
    def _supports_async_ngram(vllm_config: "VllmConfig") -> bool:
        spec = vllm_config.speculative_config
        model = vllm_config.model_config
        return (
            spec is not None
            and spec.method == "ngram"
            and model is not None
            and not (
                model.is_hybrid
                or model.has_inner_state
                or model.is_attention_free
                or model.is_encoder_decoder
                or model.is_multimodal_model
                or model.is_moe
                or model.use_mla
                or model.get_sliding_window() is not None
            )
            and model.runner_type == "generate"
            and vllm_config.parallel_config.distributed_executor_backend == "uni"
            and vllm_config.scheduler_config.scheduler_cls
            in (None, INTERLEAVED_NGRAM_SCHEDULER)
            and vllm_config.kv_transfer_config is None
        )

    @classmethod
    def _check_tensor_parallel_config(
        cls, vllm_config: "VllmConfig", backend: str
    ) -> None:
        """Admit qualified synchronous models before either backend starts workers."""
        from vllm_metal.distributed.tensor_parallel import (
            tensor_parallel_options,
            validate_tensor_parallel_config,
        )

        parallel = vllm_config.parallel_config
        if parallel.tensor_parallel_size != 2:
            raise NotImplementedError("Metal TP serving currently supports TP=2")
        validate_tensor_parallel_config(parallel)
        if backend not in ("mlx", "mps"):
            raise NotImplementedError("Metal TP requires the MLX or MPS backend")
        executor = parallel.distributed_executor_backend
        if executor == "mp":
            raise NotImplementedError(
                "Metal TP serving requires --distributed-executor-backend ray; "
                "multi-node mp serving has not been verified."
            )
        if isinstance(executor, type):
            from vllm_metal.distributed.ray_executor import MetalTPRayExecutor

            if executor is not MetalTPRayExecutor:
                raise NotImplementedError("Metal TP requires the Metal TP Ray executor")
        tensor_parallel_options(vllm_config.additional_config)
        if parallel.enable_expert_parallel:
            raise NotImplementedError("Metal TP does not support expert parallelism")
        if vllm_config.scheduler_config.async_scheduling:
            raise NotImplementedError(
                "Metal TP requires synchronous scheduling; use --no-async-scheduling."
            )
        vllm_config.scheduler_config.async_scheduling = False
        model = vllm_config.model_config
        if backend == "mlx":
            from vllm_metal.distributed.models import (
                validate_tensor_parallel_model_type,
            )
            from vllm_metal.v1.model_provider import generation_model_provider

            if parallel.enable_batch_sharded_sampling:
                raise NotImplementedError(
                    "MLX TP does not support batch-sharded sampling"
                )
            # Admission runs before multimodal normalization. Only the text
            # backbone can be admitted here, regardless of the checkpoint wrapper.
            hf_config = getattr(model, "hf_config", None)
            validate_tensor_parallel_model_type(
                getattr(hf_config, "model_type", None),
                provider=generation_model_provider(hf_config, is_multimodal=False),
            )
        else:
            from vllm_metal.pytorch_backend.distributed import (
                validate_mps_tensor_parallel_config,
            )

            validate_mps_tensor_parallel_config(vllm_config)
        if model.runner_type != "generate":
            raise NotImplementedError("Metal TP supports text generation only")
        unsupported = []
        if vllm_config.speculative_config is not None:
            unsupported.append("speculative decoding")
        if model.enable_sleep_mode:
            unsupported.append("sleep mode")
        if vllm_config.lora_config is not None:
            unsupported.append("LoRA")
        if vllm_config.kv_transfer_config is not None:
            unsupported.append("KV connectors")
        if vllm_config.cache_config.kv_offloading_size is not None:
            unsupported.append("KV offload")
        offload = vllm_config.offload_config
        if (
            get_config().moe_expert_cache_bytes
            or offload.uva.cpu_offload_gb
            or offload.prefetch.offload_group_size
        ):
            unsupported.append("weight offload")
        if unsupported:
            raise NotImplementedError(
                "Metal TP does not support " + ", ".join(unsupported)
            )
        load_format = vllm_config.load_config.load_format
        quant = getattr(model.hf_config, "quantization", None) or {}
        if model.quantization is not None or load_format not in ("auto", "safetensors"):
            raise NotImplementedError(
                "Metal TP requires MLX safetensors (dense or affine quantized); "
                "GGUF, AWQ and other quantization/load formats are unsupported."
            )
        if isinstance(quant, dict) and (paths := non_affine_quantization_paths(quant)):
            raise NotImplementedError(
                "Metal TP requires affine quantized MLX safetensors; "
                "unsupported modes at " + ", ".join(paths)
            )

    @classmethod
    def _check_moe_expert_offload_config(
        cls, vllm_config: "VllmConfig", backend: str
    ) -> None:
        """Expert offloading streams weights into mlx-lm's SwitchGLU layers of
        one in-process generation model. Features that reshape those layers or
        split the model are not covered, and the PyTorch MPS runner loads no
        mlx-lm model.
        """
        if backend != "mlx":
            raise NotImplementedError(
                "MoE expert offloading is supported on the MLX backend only "
                f"(VLLM_METAL_BACKEND={backend!r})."
            )
        unsupported = None
        if vllm_config.model_config.runner_type != "generate":
            unsupported = f"runner type {vllm_config.model_config.runner_type!r}"
        elif vllm_config.parallel_config.pipeline_parallel_size > 1:
            unsupported = "pipeline parallelism"
        elif vllm_config.lora_config is not None:
            unsupported = "LoRA"
        elif vllm_config.speculative_config is not None:
            unsupported = "speculative decoding"
        if unsupported is not None:
            raise NotImplementedError(
                f"MoE expert offloading does not support {unsupported} on Metal."
            )

    @classmethod
    def _check_sleep_mode_config(cls, vllm_config: "VllmConfig", backend: str) -> None:
        """Sleep mode re-creates the MLX runner's shared KV storage in place.
        Only drafters verified to keep no KV or only views of that storage are
        allowed, and the PyTorch MPS runner has no such storage.
        """
        if backend != "mlx":
            raise NotImplementedError(
                "Sleep mode is supported on the MLX backend only "
                f"(VLLM_METAL_BACKEND={backend!r})."
            )
        speculative_config = vllm_config.speculative_config
        if speculative_config is not None and speculative_config.method not in (
            "ngram",
            "draft_model",
            "dflash",
            "dspark",
        ):
            raise NotImplementedError(
                "Sleep mode on Metal does not support speculative decoding with "
                f"method={speculative_config.method!r}."
            )

    @classmethod
    def _check_diffusion_config(cls, vllm_config: "VllmConfig") -> None:
        """Constrain a block-diffusion LM to what ``DiffusionGemmaRuntime`` serves.

        The canvas travels as draft tokens (``num_speculative_tokens ==
        canvas_length``) and each step's new canvas reaches the scheduler
        through ``take_draft_token_ids()``, which only the synchronous engine
        loop calls; async scheduling would schedule placeholder drafts.
        """
        from vllm_metal.v1.diffusion import SUPPORTED_DIFFUSION_MODEL_TYPES

        model_type = vllm_config.model_config.hf_config.model_type
        if model_type not in SUPPORTED_DIFFUSION_MODEL_TYPES:
            raise NotImplementedError(
                f"Diffusion model type {model_type!r} is not supported on Metal "
                f"(supported: {sorted(SUPPORTED_DIFFUSION_MODEL_TYPES)})."
            )
        diffusion_config = vllm_config.diffusion_config
        if diffusion_config is None or diffusion_config.canvas_length is None:
            raise ValueError(
                "Diffusion models on Metal require --diffusion-config with a "
                "canvas_length, e.g. --diffusion-config '{\"canvas_length\": 32}'."
            )
        cls._diffusion_canvas_length = diffusion_config.canvas_length
        if vllm_config.speculative_config is not None:
            raise NotImplementedError(
                "Speculative decoding is not supported with diffusion models."
            )
        # The scheduler clips every denoising step to the threshold, so a
        # lower one would denoise a shorter canvas than configured.
        threshold = vllm_config.scheduler_config.long_prefill_token_threshold
        if 0 < threshold < diffusion_config.canvas_length:
            raise NotImplementedError(
                "Diffusion models on Metal do not support "
                f"--long-prefill-token-threshold ({threshold}) below the "
                f"canvas_length ({diffusion_config.canvas_length}); raise it "
                "or leave it unset."
            )
        if vllm_config.parallel_config.pipeline_parallel_size > 1:
            raise NotImplementedError(
                "Pipeline parallelism is not supported with diffusion models on Metal."
            )
        if vllm_config.lora_config is not None:
            raise NotImplementedError(
                "LoRA is not supported with diffusion models on Metal."
            )
        # The decoder's bidirectional canvas needs the mm_prefix kernel or the
        # recompute, and neither reads a TurboQuant cache: the first denoising
        # step would fail the engine step.
        if get_config().turboquant:
            raise NotImplementedError(
                "TurboQuant KV cache is not supported with diffusion models on "
                'Metal; drop "turboquant" from --additional-config.'
            )
        # The diffusion runtime is text-only. Zero modality limits turn an
        # image/video request into a per-request validation error instead of an
        # encoder input that would fail the whole engine step. Not
        # language_model_only: that routes the load to the mlx_lm text
        # backbone, which has no DiffusionGemma.
        multimodal_config = vllm_config.model_config.multimodal_config
        if multimodal_config is not None:
            from vllm.config.multimodal import (
                AudioDummyOptions,
                ImageDummyOptions,
                VideoDummyOptions,
            )

            multimodal_config.limit_per_prompt.update(
                image=ImageDummyOptions(count=0),
                video=VideoDummyOptions(count=0),
                audio=AudioDummyOptions(count=0),
            )
            logger.warning(
                "Diffusion models on Metal are text-only; image, video and "
                "audio inputs are refused."
            )
        if vllm_config.scheduler_config.async_scheduling:
            vllm_config.scheduler_config.async_scheduling = False
            logger.warning(
                "Diffusion models on Metal require synchronous scheduling; "
                "disabled async_scheduling."
            )

    @staticmethod
    def _disable_hybrid_prefix_caching(vllm_config: "VllmConfig", reason: str) -> None:
        """Downgrade default-on prefix caching for a hybrid model.

        vLLM 0.28.0 enables prefix caching by default for hybrid models
        (vllm#50991) and resolves ``mamba_block_size`` for the APC-on case
        before this platform hook runs. For hybrid combinations Metal cannot
        serve, restore the APC-off resolution (``mamba_block_size=max_model_len``)
        the way upstream's ``MambaModelConfig.verify_and_update_config``
        else-branch would have, instead of failing a default launch.
        """
        cache_config = vllm_config.cache_config
        # With prefix caching on, vLLM fills an unset mamba_block_size with
        # block_size before this hook, so any other value is the user's.
        if cache_config.mamba_block_size != cache_config.block_size:
            raise NotImplementedError(
                "Prefix caching for hybrid models on Metal cannot serve "
                f"this configuration ({reason}), and --mamba-block-size "
                "requires prefix caching. Drop --mamba-block-size or the "
                "conflicting option."
            )
        logger.warning(
            "Disabling prefix caching for this hybrid model: %s. "
            "(vLLM enables prefix caching by default for hybrid models; "
            "pass --no-enable-prefix-caching to make this explicit.)",
            reason,
        )
        cache_config.enable_prefix_caching = False
        # Restore upstream's APC-off resolution; validate_mamba_block_size
        # (a pydantic after-validator, so it runs after this hook) rejects
        # any other value once prefix caching is off.
        cache_config.mamba_block_size = vllm_config.model_config.max_model_len

    @classmethod
    def support_hybrid_kv_cache(cls) -> bool:
        """Metal supports the hybrid KV cache manager for hybrid models."""
        return True

    @classmethod
    def _find_non_ssm_backends(
        cls, vllm_config: "VllmConfig"
    ) -> "list[type[AttentionBackend]]":
        """Return the Metal-specific backend for block_size calculation.

        Since MLX models don't populate static_forward_context, the default
        Platform._find_non_ssm_backends (which walks attention layers via
        get_layers_from_vllm_config) returns nothing. We override to return
        the synthetic MetalBackend, which advertises Metal's MultipleOf(16)
        kernel alignment to the framework's hybrid-block-size math.
        """
        from vllm_metal.attention.synthetic_backend import MetalBackend

        return [MetalBackend]

    @classmethod
    def _default_residency_refresh(cls, vllm_config: "VllmConfig") -> None:
        # MLX reads this once when the worker creates its Metal device. After
        # about a second idle macOS may drop residency of the wired weights.
        # Renew the existing request without dispatching GPU work or raising
        # the wired limit. An explicit 0 lets idle servers relinquish residency.
        from vllm_metal.patches.qwen4_registry import is_qwen4_dflash

        local = (
            vllm_config.parallel_config.distributed_executor_backend
            in _MB_BUFFER_LOCAL_BACKENDS
        )
        active = local and is_qwen4_dflash(vllm_config.speculative_config)
        cls._refresh_installed = _mlx_default(
            "MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS",
            cls._refresh_installed,
            "500" if active else None,
        )

    @classmethod
    def _default_mb_per_buffer(cls, vllm_config: "VllmConfig") -> None:
        """Install or remove the plugin's MB-per-buffer default.

        A manual export always wins. The plugin's own previously installed
        default is recomputed for the new config and removed when the new
        shape does not qualify, so a later engine cannot inherit a stale
        value (#585 shape). Known limit: a process whose MLX is already
        initialized (in-process engines) keeps MLX's earlier setting.
        """
        desired = _pick_mb_buffer_default(
            total_memory_bytes=psutil.virtual_memory().total,
            memory_fraction=vllm_config.cache_config.resolved_gpu_memory_utilization,
            max_num_batched_tokens=(
                vllm_config.scheduler_config.max_num_batched_tokens
            ),
            executor_backend=(vllm_config.parallel_config.distributed_executor_backend),
        )
        cls._mb_default_installed = _mlx_default(
            "MLX_MAX_MB_PER_BUFFER", cls._mb_default_installed, desired
        )

    @classmethod
    def update_block_size_for_backend(cls, vllm_config: "VllmConfig") -> None:
        """Update block_size for Metal platform.

        Delegates to vLLM's base implementation, which reads the Metal kernel
        alignment (MultipleOf(16)) from our :meth:`_find_non_ssm_backends`
        override. Adds a one-time warning when paged attention is enabled for
        a hybrid model, explaining the cache-block-size translation mechanism
        (PR #235).
        """
        model_config = vllm_config.model_config

        if not model_config:
            return

        # For hybrid models with paged attention, log a warning explaining the
        # block-size translation mechanism.
        #
        # Background:
        # - vLLM requires block_size=160 (or larger) for hybrid models to satisfy
        #   page size divisibility validation between SDPA and Mamba layers.
        #
        # Solution (PR #235):
        # - vLLM sees a large block_size (e.g., 144 = 16 * 9) for its scheduler
        #   validation.
        # - The Metal kernel uses a translated block_size (16, the kernel sweet
        #   spot) that it supports.
        # - Each vLLM block is split into ratio = cache_block_size / kernel_block_size
        #   kernel blocks. For example, one vLLM block of 144 tokens becomes 9 kernel
        #   blocks of 16 tokens each.
        # - The KV cache is reshaped (zero-copy) to match: [num_blocks, 144, ...] →
        #   [num_blocks*9, 16, ...]. The physical memory layout is unchanged.
        # - Block tables are expanded so the kernel reads the correct blocks.
        #
        # This is a logical transformation only — the computation is identical, just
        # the kernel sees more, smaller blocks.
        if model_config.is_hybrid:
            logger.warning(
                "Hybrid model with paged attention enabled. "
                "Using block-size translation (PR #235) to convert vLLM's large "
                "block_size to a Metal kernel-compatible size.\n"
                "  Mechanism: Each vLLM block is split into multiple kernel blocks.\n"
                "  Example: vLLM block_size=144 → kernel block_size=16 (ratio=9).\n"
                "  The KV cache is reshaped (zero-copy) and block tables are expanded.\n"
                "  This is a logical transformation — physical memory is unchanged."
            )

        # Delegate the rest to upstream. With our ``_find_non_ssm_backends``
        # returning ``[MetalBackend]`` (which advertises ``MultipleOf(16)`` and
        # prefers 16), vLLM's Phase 1 picks 16 for non-hybrid models (the kernel
        # sweet spot), and Phase 2 (``_align_hybrid_block_size``) handles hybrid
        # alignment. The kernel layer (``pick_kernel_block_size``) validates the
        # final ``block_size`` at request time.
        cache_config = vllm_config.cache_config
        user_block_size = (
            cache_config.block_size if cache_config.user_specified_block_size else None
        )
        hash_block_size = cache_config.prefix_match_unit
        super().update_block_size_for_backend(vllm_config)

        cls._realign_hybrid_block_size_for_turboquant(
            vllm_config,
            user_block_size=user_block_size,
            hash_block_size=hash_block_size,
        )

        cls._retain_qwen4_prefill_checkpoints(vllm_config)

    @classmethod
    def _align_hybrid_block_size(cls, vllm_config: "VllmConfig", backend_cls) -> None:
        from vllm_metal.patches.qwen4_registry import uses_qwen4_verifier

        if envs.VLLM_METAL_BACKEND == "mlx" and uses_qwen4_verifier(
            vllm_config.speculative_config
        ):
            # vLLM includes speculative convolution tails in its state pages.
            # Metal keeps those in private verification buffers. Size the
            # shared pages for committed GDN/PLE state only. The shallow copy
            # shares cache_config, so upstream still publishes the layout.
            vllm_config = copy(vllm_config)
            vllm_config.speculative_config = None
        super()._align_hybrid_block_size(vllm_config, backend_cls)

    @staticmethod
    def _retain_qwen4_prefill_checkpoints(vllm_config: "VllmConfig") -> None:
        """Ask vLLM to keep aligned chunk boundaries for new prefix branches."""
        from math import lcm

        from vllm_metal.patches.qwen4_registry import uses_qwen4_verifier
        from vllm_metal.v1.kv_offload.config import supports_async_mtp_transfer
        from vllm_metal.v1.model_provider import is_qwen4_moe

        cache = vllm_config.cache_config
        model = vllm_config.model_config
        if (
            not model.is_hybrid
            or not is_qwen4_moe(getattr(model, "hf_config", None))
            or not cache.enable_prefix_caching
            or cache.prefix_cache_retention_interval != 0
            or (
                vllm_config.kv_transfer_config is not None
                and not (
                    supports_async_mtp_transfer(vllm_config)
                    and uses_qwen4_verifier(
                        getattr(vllm_config, "speculative_config", None)
                    )
                )
            )
            or cache.kv_offloading_size
        ):
            return

        # An align checkpoint can live inside a physical page. vLLM
        # splits the last prefill there and forks the partial page on
        # append, including the compressed index and operator states.
        from vllm_metal.attention.synthetic_backend import MetalBackend

        ratio = getattr(
            getattr(model, "hf_text_config", None), "indexer_compress_ratio", None
        )
        if (
            ratio
            and not cache.prefix_match_unit
            and vllm_config.kv_events_config is None
        ):
            # Hash two attention tiles together to bound the CPU cost
            # of long cache hits while keeping partial checkpoints.
            unit = lcm(2 * MetalBackend.PREFERRED_BLOCK_SIZE, ratio)
            if (
                cache.block_size % unit == 0
                and cache.mamba_block_size == cache.block_size
            ):
                cache.prefix_match_unit = unit
                logger.info(
                    "Qwen4 prefix match unit %d within %d-token pages",
                    unit,
                    cache.block_size,
                )

        # The vLLM 0.36 Mamba connector requires default retention. It can
        # still use finer prefix hashes without periodic extra checkpoints.
        if vllm_config.kv_transfer_config is not None:
            return

        # Match the scheduler's chunk budget after hybrid page alignment.
        # Only vLLM decides which materialized states to keep and evict.
        scheduler = vllm_config.scheduler_config
        budget = scheduler.max_num_scheduled_tokens or scheduler.max_num_batched_tokens
        if scheduler.long_prefill_token_threshold > 0:
            budget = min(budget, scheduler.long_prefill_token_threshold)
        block = lcm(cache.block_size, cache.mamba_block_size or cache.block_size)
        interval = max(1, budget // block) * block
        cache.prefix_cache_retention_interval = interval
        logger.info("Qwen4 prefix cache retains checkpoints every %d tokens", interval)

    @classmethod
    def _realign_hybrid_block_size_for_turboquant(
        cls,
        vllm_config: "VllmConfig",
        *,
        user_block_size: int | None,
        hash_block_size: int | None,
    ) -> None:
        """Redo hybrid alignment with TurboQuant's packed SDPA page size."""
        metal_config = get_config()
        model_config = vllm_config.model_config
        cache_config = vllm_config.cache_config

        turboquant = metal_config.turboquant
        k_quant = metal_config.k_quant
        v_quant = metal_config.v_quant

        if not turboquant or not model_config or not model_config.is_hybrid:
            return

        from math import lcm

        from vllm.model_executor.models import ModelRegistry
        from vllm.utils.math_utils import cdiv
        from vllm.v1.attention.backend import MultipleOf
        from vllm.v1.kv_cache_interface import MambaSpec

        from vllm_metal.v1.cache_policy import turboquant_page_size_bytes

        model_cls, _ = ModelRegistry.resolve_model_cls(
            model_config.architecture,
            model_config=model_config,
        )
        mamba_page_size = MambaSpec(
            shapes=model_cls.get_mamba_state_shape_from_config(vllm_config),
            dtypes=model_cls.get_mamba_state_dtype_from_config(vllm_config),
            block_size=-1,
        ).page_size_bytes
        if mamba_page_size == 0:
            return

        tq_page_size_1_token = turboquant_page_size_bytes(
            block_size=1,
            num_kv_heads=model_config.get_num_kv_heads(vllm_config.parallel_config),
            head_dim=model_config.get_head_size(),
            k_quant=k_quant,
            v_quant=v_quant,
        )

        backend_cls = cls._find_non_ssm_backends(vllm_config)[0]
        backend_block_alignment_size = min(
            s.base if isinstance(s, MultipleOf) else s
            for s in backend_cls.get_supported_kernel_block_sizes()
        )
        kernel_block_alignment_size = lcm(
            backend_block_alignment_size,
            user_block_size or 1,
            hash_block_size or 1,
        )

        attn_block_size = kernel_block_alignment_size * cdiv(
            mamba_page_size,
            kernel_block_alignment_size * tq_page_size_1_token,
        )

        if cache_config.block_size < attn_block_size:
            logger.info(
                "TurboQuant hybrid alignment: attention block size %s -> %d "
                "tokens so the packed attention page (%d B/token) still "
                "covers the mamba page (%d B).",
                cache_config.block_size,
                attn_block_size,
                tq_page_size_1_token,
                mamba_page_size,
            )
            cache_config.block_size = attn_block_size

        # vLLM pins mamba_block_size = block_size under align mode before this
        # hook runs; re-sync it after the TurboQuant realign grows the block
        # size, or the hybrid KV coordinator's divisibility asserts fail at
        # startup (mirrors upstream's own re-sync in
        # Platform.update_block_size_for_backend).
        if cache_config.enable_prefix_caching:
            cache_config.mamba_block_size = cache_config.block_size

        # Pad mamba page size to exactly match the packed attention page.
        attn_page_size = cache_config.block_size * tq_page_size_1_token
        assert attn_page_size >= mamba_page_size
        if attn_page_size == mamba_page_size:
            cache_config.mamba_page_size_padded = None
            return
        cache_config.mamba_page_size_padded = attn_page_size

    @classmethod
    def get_attn_backend_cls(
        cls,
        selected_backend: "AttentionBackendEnum",
        attn_selector_config: "AttentionSelectorConfig",
        num_heads: int | None = None,
    ) -> str:
        """Get the attention backend class for Metal."""
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        if envs.VLLM_METAL_BACKEND == "mps":
            return "vllm_metal.pytorch_backend.attention.MPSAttentionBackend"
        if selected_backend and selected_backend != AttentionBackendEnum.CPU_ATTN:
            logger.info(f"Cannot use {selected_backend} backend on Metal/MLX.")
        if attn_selector_config.use_mla:
            # MLA attention is handled by the vllm-metal model runner (MLAPagedAttentionWrapper),
            # not by vLLM's attention backend selector. Continue to return CPU_ATTN below.
            logger.info(
                "MLA model detected; attention handled by vllm-metal model runner"
            )
        if attn_selector_config.use_sparse:
            raise NotImplementedError("Sparse Attention is not supported on Metal/MLX.")
        return AttentionBackendEnum.CPU_ATTN.get_path()

    @classmethod
    def is_sleep_mode_available(cls) -> bool:
        return True

    @classmethod
    def is_pin_memory_available(cls) -> bool:
        """Check if pin_memory is available for Metal platform.

        Returns:
            False - pin_memory is not needed/supported on Metal/MLX

        Note:
            Although MLX uses unified memory (which theoretically could benefit
            from pin_memory), we disable it because:
            1. PyTorch's pin_memory is primarily designed for CUDA
            2. In our architecture, PyTorch tensors are on CPU for MLX interop
            3. pin_memory on CPU can cause issues or errors
            4. Unified memory already provides fast CPU-GPU transfers without pinning
        """
        return False
