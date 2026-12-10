# PLE SSD Offloading

Qwen4 (`mlx-vlm`'s `qwen4_exp`) checkpoints can contain a large quantized
PLE (n-gram embedding) table. PLE offloading keeps that table in the original
safetensors files on SSD and reads only the rows needed for each token.
The rest of the model stays resident in unified memory.

## Quick Start

```bash
vllm serve <path-to>/Qwen4-35B-A3B-oQ4e-mtp \
  --trust-remote-code \
  --additional-config '{"ple_offload": {}}'
```

| Key | Default | Description |
|-----|---------|-------------|
| `ple_offload` | Disabled | An empty object enables PLE SSD offloading. |
| `ple_offload.cache_rows` | `0` | Non-negative integer limiting cached rows per PLE table. `0` disables the explicit row cache. |

For example, use `--additional-config '{"ple_offload": {"cache_rows": 65536}}'`
to retain recently used rows in memory.

## Notes

- Rows are read via mmap and the OS page cache, so first-touch prefill can be
  slower than subsequent requests. A row cache also consumes memory.
- No weights are copied or hard-linked, and the checkpoint is not modified.
  The byte-range manifest is temporary and removed after model construction,
  including when loading fails.
- Already-prepared external views with `text_config.ple_storage` are loaded
  as-is, retaining their configured manifest and cache size.
- Models without PLE tensors on the mlx-vlm loading path are unaffected and
  log a warning. GGUF, mlx-lm and AWQ loading paths reject this option.
