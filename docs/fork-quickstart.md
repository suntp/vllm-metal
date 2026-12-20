# Installing and serving Qwen4 on this fork

This checkout uses the vLLM OpenAI-compatible server with the Metal MLX
backend. Start with ordinary decoding, then enable the embedded Qwen4 MTP
head if it benefits your workload. An MTP checkpoint by itself does not
enable speculative decoding.

## Install from source

Use an Apple Silicon Mac, macOS 15 or later and full Xcode with the macOS
26.2 SDK or newer. Check that Xcode is selected and the Metal compiler is
available. Run the install script from the cloned fork to build its native
modules. The upstream release packages follow a different release cycle.

```bash
git clone https://github.com/suntp/vllm-metal.git
cd vllm-metal
uname -m
xcode-select -p
xcrun --sdk macosx --show-sdk-version
xcrun -sdk macosx metal --version
VLLM_METAL_PYTHON=3.12 ./install.sh
source .venv-vllm-metal/bin/activate
python - <<'PY'
from importlib.metadata import version
import vllm_metal
print(vllm_metal.__file__)
for name in ("vllm-metal", "vllm", "mlx", "mlx-lm", "mlx-vlm"):
    print(name, version(name))
PY
```

The module path should point into the checkout. Activate the same environment
in each new terminal. If you set `VLLM_METAL_VENV`, activate that environment
instead. This revision uses vLLM 0.34.0, MLX 0.32.5, mlx-vlm 0.8.3 and the
mlx-lm revision pinned in [pyproject.toml](../pyproject.toml). The CPU tag
on the macOS vLLM core wheel is expected. MLX executes on the Apple GPU.

After updating the checkout, rerun `./install.sh`. For local C++ or Metal
edits, run `python -m vllm_metal.metal.build` and restart the server.

## Start a text server

Set `MODEL` to a trusted, complete local Qwen4-35B-A3B oQ4e checkpoint in
MLX-VLM layout, including the tokenizer and all weight shards. For MTP,
use a checkpoint with the embedded draft layer. The example allows model
code to run and listens only on the local machine.

```bash
export MODEL="/absolute/path/to/Qwen4-35B-A3B-oQ4e-mtp"
test -r "$MODEL/config.json"
serve_qwen4_metal() {
  VLLM_METAL_BACKEND=mlx \
    python -m vllm.entrypoints.cli.main serve "$MODEL" \
      --host 127.0.0.1 --port 8000 --served-model-name bench \
      --trust-remote-code --generation-config vllm --seed 0 \
      --limit-mm-per-prompt '{"image":0,"video":0}' \
      --max-model-len "${CONTEXT:-8192}" --max-num-seqs 4 \
      --max-num-batched-tokens 2112 --mamba-ssm-cache-dtype float32 \
      --enable-prefix-caching --enable-prompt-tokens-details \
      --async-scheduling "$@"
}
```

Define the function once and run one command below. Stop the server with
Ctrl+C before selecting another mode.

### Ordinary decoding

```bash
serve_qwen4_metal
```

### One MTP draft

```bash
serve_qwen4_metal --speculative-config '{"method":"mtp","num_speculative_tokens":1}'
```

### Adaptive depth, verification and copying

```bash
serve_qwen4_metal --speculative-config '{"method":"mtp","num_speculative_tokens":127}'
```

Here 127 reserves space for a long match. The worker can use a much
smaller recursive MTP depth. Verification adapts to acceptance, remaining
output length, batch capacity and recurrent checkpoints. A matching suffix
can supply a longer candidate from the request's own history. Reuse of
other completed requests requires a separately configured capacity and a
trusted scope. See [Qwen4 speculative decoding](speculative_decoding.md#qwen4-moe).

### Random sampling

With the default greedy draft, the target can still sample. To use a
probabilistic draft as well, restart the server with the following command.

```bash
serve_qwen4_metal --speculative-config '{"method":"mtp","num_speculative_tokens":1,"draft_sample_method":"probabilistic"}'
```

Use a nonzero temperature on the client for sampling. See
[sampling and request admission](speculative_decoding.md#sampling-and-request-admission)
for restrictions.

## Check the server

In another terminal, try the following smoke request. Set `temperature`
to 0.7 and add `"top_p":0.95` to try sampling.

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"bench","prompt":"Explain prefix caching in one sentence.","temperature":0,"max_tokens":64,"add_special_tokens":false}'
curl -fsS http://127.0.0.1:8000/metrics | grep -E '^vllm:(spec_decode|prompt_tokens|num_preemptions|num_requests_)'
```

Check the startup log for `Qwen4 MTP asynchronous scheduling with worker draft slots`.
For a nonzero draft count, divide the increase in
`spec_decode_num_accepted_tokens_total` by the increase in
`spec_decode_num_draft_tokens_total` over the same interval. Also compare
first-token latency and throughput on the same prompts. High acceptance
alone does not guarantee lower latency.

## PLE, context length and memory

KV offload and per-layer embedding (PLE) placement are independent.
The helper leaves both on their automatic settings. Set `VLLM_METAL_KV_OFFLOAD=0`
to keep eligible prefixes in memory only.
To request SSD-backed PLE explicitly, pass the option once with the other
server arguments.

```bash
serve_qwen4_metal --speculative-config '{"method":"mtp","num_speculative_tokens":1}' \
  --additional-config '{"ple_offload":{"mode":"on"}}'
```

Eligible async MTP servers automatically use a private disk tier. To move
the tier, keep the same directory for later runs with the same model.

```bash
VLLM_METAL_KV_OFFLOAD_DIR="$HOME/.cache/qwen4-kv" \
  serve_qwen4_metal --speculative-config '{"method":"mtp","num_speculative_tokens":1}' \
  --additional-config '{"ple_offload":{"mode":"on"}}'
```

Persistence is best effort. Check for completed writes before expecting
a restart hit. Disk I/O can affect latency. See [MTP checkpoints](kv_offloading.md#asynchronous-qwen4-mtp)
for recovery limits and the metrics that distinguish disk from memory hits.

- Check the PLE placement and KV capacity in the startup log. Short sharded
  lookups can use the native parallel reader. Verification can prefetch rows
  when the worker already has the resolved input IDs. See [PLE offload](ple_offload.md).
- Set `CONTEXT` before starting the server. Allow space for both input and
  output. For example, `CONTEXT=135168` leaves room beyond a 131,072-token
  prompt if the model and memory budget allow it. The batch token limit
  controls work per scheduler step, so a long prompt can span many steps.
- Start with the automatic KV budget. A fixed `--kv-cache-memory-bytes` limit
  changes how many independent sequences fit. If requests queue or preempt,
  check the KV allocation, prefix sharing and actual concurrent request count.
- For a cold-input measurement confirm zero cached tokens. For a continuation,
  report the full prompt length and `usage.prompt_tokens_details.cached_tokens`
  separately. See [benchmarking on macOS](benchmarking-macos.md).
