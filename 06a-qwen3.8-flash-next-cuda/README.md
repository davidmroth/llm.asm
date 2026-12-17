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
dominate latency. Use single GPU for `--profile-prefill`.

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
