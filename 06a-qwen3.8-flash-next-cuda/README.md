# Flash Next CUDA text inference

From this directory on Linux with NASM, NumPy and the NVIDIA driver:

```sh
make check
model="$HOME/models/flash-next.asmbin"
python3 export_flash_next.py --model-dir "$HOME/models/Qwen3.8-Flash-Next" --out "$model"
./build/flash-next-gpu -m "$model" --ple "$model.ple.bin" --dual-gpu -c 2048 \
  -p 'List the first five prime numbers, separated by commas.' -n 24
```

Export once. Allow about 175 GB beyond the source checkpoint for the Q4_0
model with host-backed experts and the FP16 PLE table.

Single GPU is the default. `--dual-gpu` requires CUDA peer access from GPU 1
to GPU 0 and a host-expert export. GPU 0 executes layers 0-23 and the output
head; GPU 1 executes layers 24-47. GPU 0 owns permanent weights, recurrent
state, residual stream and PLE input. Each GPU has local prefill scratch
and a separate expert cache;
`--expert-cache-mb` limits each cache individually. The banner reports their
combined capacity, not the number of populated slots. Cold disk reads can
dominate latency. `--profile-prefill` reports the first dual-GPU chunk in
device order (GPU 0 then GPU 1). Single GPU samples at position 49152.

## Fully resident Q2_0 experts

Pass the first [GSQ-RCO Q2_0 GGUF shard](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF)
alongside the existing host-expert export. The GGUF replaces only routed
experts, not the tokenizer, dense weights, shared experts or PLE. No second
GGUF shard or additional conversion is required.

```sh
gguf="$HOME/models/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf"
./build/flash-next-gpu -m "$model" --ple "$model.ple.bin" --q2-gguf "$gguf" \
  -c 8192 --bench-prefill 8192 -n 1
./build/flash-next-worker "$model" "$model.ple.bin" --q2-gguf "$gguf"
```

`--q2-gguf` defaults to 262144 tokens. Use CLI `-c 524288` or worker
`--q2-gguf-512k` for experimental static 2x NTK scaling across the entire
session. On two RTX 3090s, `python3 test_long_context.py MODEL PLE GGUF`
retrieved the initial word at 131056, 262128 and 524272 tokens in 62.49,
125.60 and 258.63 seconds respectively (prefill to first token, excluding
startup and tokenization). This repeated-log test does not establish general
retrieval accuracy beyond native context.

`--q2-gguf` implies dual GPU and cannot
be combined with `--expert-cache-mb`. Use two peer-connected GPUs with
24 GiB each available. Each holds 24 layers of compressed experts, a local
partition of dense weights, six attention layers of KV and temporary space
for one expanded prefill layer. Decode reads Q2 blocks directly and widens
codes in registers for the existing DP4A dot product. Three CUDA graphs
cover the primary layers, peer layers and optional output head. The peer
keeps decode scratch and its DeltaNet matrices local; checkpoint operations
synchronize those matrices with the contiguous GPU 0 snapshot layout.
Q2 weights differ from the original
Q4 weights, so generated answers and quality can change. Omit `--q2-gguf`
to return to the original model. Benchmarks exclude startup weight uploads.

## Host-cached Q4 benchmarking

Keep the `.asmbin` on local NVMe. Dual-GPU Tensor Core prefill uses up to
4096 tokens per chunk, limited by context and memory. Measure the full
prompt including expert transfers with:

```sh
./build/flash-next-gpu -m "$model" --ple "$model.ple.bin" --dual-gpu \
  -c 8192 --bench-prefill 4096 -n 1
```

Report first and repeat runs separately: each invocation creates empty GPU
caches, but filesystem pages can survive between runs.

For the binary worker, append `--dual-gpu` after any protocol selector:
`./build/flash-next-worker "$model" "$model.ple.bin" --dual-gpu`.

Run `python3 test_flash_next_parity.py` and `python3 test_expert_cache.py --dual-gpu`
after `make check`. The cache suite also exports a temporary four-layer model
when the source checkpoint is present at the path above.
