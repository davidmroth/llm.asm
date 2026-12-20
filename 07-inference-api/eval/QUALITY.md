# Quality checks

Run these when a change can affect generated text or prefill. The greedy
edit benchmark is the accuracy gate for a worker or API change. The CPU
check covers the prefill scheduler without the GPUs. The GPU bench records
speed and is separate from the accuracy gate.

The greedy script restores the live service before it exits. While the
candidate half runs, port 8080 is down and the new worker listens on port
18080. Expect about half an hour for both halves.

## 23-task greedy edit benchmark

```sh
07-inference-api/eval/run-greedy-2way.sh
07-inference-api/eval/run-greedy-2way.sh --preflight
```

Run it from the machine that has the `dev-env` container. The baseline is
the live `inference-api` on `ai.home.arpa:8080`. The candidate is a
`flash-next-worker` built from this tree, launched with the same API binary,
model, and PLE, on port 18080. Both halves use regime `greedy` and the 23
tasks in `fixtures/` (5 incidents, 12 variants, 6 held-out).

The run passes when all 23 tasks pair and the candidate loses no exact pass.
A tie is a pass. Latency is printed by the scorecards and is not part of
the pass rule. Keep the last accepted worker as the live service until this
gate passes.

One task is `task:greedy:seed0`. A loss is a task the baseline got exact and
the candidate did not. The compare record lists wins, losses, and ties.

### Recorded 2-way run, 2026-12-20

Live baseline: release `a111613`, Q4, `--dual-gpu`, serial worker (the
prefill pipeline was not in that binary). Candidate: the worker built from
this tree with rare-miss CPU, layer-major expert reuse, the fused gate-up
and down wave, and the 8192 chunk cap.

| Metric | Serial `a111613` | New prefill |
|---|---:|---:|
| Run ID | `run-20261220T000554Z-9ab629f6` | `run-20261220T001733Z-dd168186` |
| Final exact | 20 / 23 (87.0%) | 20 / 23 (87.0%) |
| First-attempt exact | 8 / 23 (34.8%) | 8 / 23 (34.8%) |
| Functional | 21 / 23 (91.3%) | 21 / 23 (91.3%) |
| Latency p50 / p95 | 25,675 / 38,167 ms | 26,860 / 40,433 ms |
| Completion tokens | 6,443 | 6,443 |
| Prompt tokens | 34,561 | 34,561 |
| Cache hit rate | 41.5% (14,336 / 34,561) | 41.5% (14,336 / 34,561) |

Compare `run-20261220T011744Z-cf5b6876`: 0 wins, 0 losses, 23 ties, 0
held-out regressions.

The same three tasks missed on both sides, each `exact_copy_mismatch` after
3 attempts:

- `inc-02-indent-2to3` (functional fail)
- `var-spaces-08` (functional fail)
- `var-generics-quotes-unicode` (functional pass, trailing newline)

`whitespace_indent_mismatch` was 0. Cohorts matched: incidents 4/5, variants
10/12, held-out 6/6. Production `a111613` was restored afterward
(`GET /v1/models` on port 8080 returned 200, both GPUs at 23,874 MiB).

### Recorded 2-way run, 2026-12-20, batch path

Live baseline: release `40e9b9f`, Q4, `--dual-gpu`. Candidate: the worker
built from this tree with the 32-token CPU batches on top of that release.
The candidate was not installed. Production `40e9b9f` was restored
(`GET /v1/models` on port 8080 returned 200).

| Metric | Live `40e9b9f` | Batch-path worker |
|---|---:|---:|
| Run ID | `run-20261220T205807Z-9597aa40` | `run-20261220T210812Z-4ed58897` |
| Final exact | 19 / 23 (82.6%) | 20 / 23 (87.0%) |
| First-attempt exact | 8 / 23 (34.8%) | 8 / 23 (34.8%) |
| Functional | 20 / 23 (87.0%) | 21 / 23 (91.3%) |
| Latency p50 / p95 | 15,200 / 71,526 ms | 15,539 / 33,146 ms |
| Completion tokens | 6,211 | 6,443 |
| Prompt tokens | 33,202 | 34,561 |
| Cache hit rate | 39.3% (13,056 / 33,202) | 41.5% (14,336 / 34,561) |

Compare: 23 paired trials, 1 win, 0 losses, 22 ties. The win is
`inc-01-indent-6to7`, which timed out on the live service and was exact on
the candidate. The same three tasks missed on the candidate, each
`exact_copy_mismatch`:

- `inc-02-indent-2to3`
- `var-spaces-08`
- `var-generics-quotes-unicode`

Cohorts on the candidate: incidents 4/5, variants 10/12, held-out 6/6.
The gate passes. This binary is not the live service.

## CPU prefill parity and schedule

```sh
make -C 06a-qwen3.8-flash-next-cuda test-cpu
```

`test_prefill_cpu.asm` checks the Q4 dot (zero row, ones row, mixed nibbles),
SiLU, the window cut, and the rare-miss partition. A 6,144-token chunk splits
into 3,072 and 3,072. `test_prefill_cpu.py` then counts expert loads against
a small LRU.

Recorded schedule, one GPU half (24 layers, 512 experts, 387 slots, two
windows):

| Schedule | Expert loads |
|---|---:|
| Serial, one window | 12,288 |
| Layer-major, cached experts first | 15,288 |
| Old two-window order | 24,576 |

A second id-order pass over one layer reloads all 512 experts. Keeping the
down projection in the same wave adds 125 loads (512 − 387). A 6,144-token
prompt is one chunk at the 8,192 cap and two chunks (4,096 then 2,048) at
the old 4,096 cap.

## GPU token match and prefill speed

These commands run the CLI on the GPU host, not the HTTP benchmark. They
were measured with `--gpu-experts-only` and `--expert-cache-mb 512` after
the two-window residual fix, and before the greedy run above scored the
four prefill changes.

```text
flash-next-gpu -m <asmbin> --ple <ple.bin> --dual-gpu --bench-prefill 65 --gpu-experts-only
flash-next-gpu -m <asmbin> --ple <ple.bin> --dual-gpu --bench-prefill 65 --gpu-experts-only --serial-prefill
```

Both 65-token paths decoded UTF-8 `b4 80`. Residuals matched at the layer
split and after the last layer.

Cold ~4,096-token prefill, same flags, Q4, both RTX 3090s:

| Path | Prefill | Expert loads | First token |
|---|---:|---:|---|
| Serial, GPU experts only | 170 tok/s | 37,687 | end token |
| Two-window, GPU experts only | 166 tok/s | 58,006 | end token |

A tok/s figure from a run whose first token disagrees with `--serial-prefill`
is not a result. The earlier 222 and 367 tok/s runs decoded the wrong token
and stay off this record.

### Layer-sized cache, 2026-12-20

Same 4,096-token CLI, Q4, both RTX 3090s, `--expert-cache-mb 1350`. The
banner was `1024/24576` experts and `2700.00 MiB`, which is 512 slots on
each GPU, one layer. The bench prints `First token:` before decode. All
four paths returned token `248046`.

| Path | Prefill | TTFT | HtoD loads | First token |
|---|---:|---:|---:|---|
| Serial, GPU experts only | 184.33 tok/s | 22,221 ms | 19,389 | 248046 |
| Pipeline, GPU experts only | 290.36 tok/s | 14,107 ms | 19,332 | 248046 |
| Serial, rare-miss CPU on | 301.24 tok/s | 13,597 ms | 19,374 | 248046 |
| Pipeline, rare-miss CPU on | 297.38 tok/s | 13,774 ms | 19,377 | 248046 |

`--expert-cache-mb 768` held 291 slots per GPU (`582/24576`). That run is
not a speed result: serial with rare-miss returned an end token and the
GPU-only paths returned a different token.

A profiled serial rare-miss pass of the 4,095-token chunk (`--profile-prefill`)
put `expert_down` at 3,628 ms and 3,462 ms on the two GPU halves (7.1 s
combined) and `projections` at 178 ms and 2,785 ms. `expert_gate_up` stayed
0 because the cached path records the whole wave under `expert_down`. The
wave already runs gate-up, the activation quant, and down before the next
wave can evict the slots. Resident Q2 on this same prompt, measured in the
same session, was 929.21 tok/s with all 24,576 experts resident.

The 2,785 ms projection time was the second GPU reading the dense slab from
the first GPU. Q2 already keeps the second half of that slab local. The Q4
dual-GPU path now does the same, and copies the residual across at layer 24
before the second half reads it. After that change the same profile shows
projections at 178 ms and 179 ms. Two warm serial rare-miss runs, same
4,096-token bench and 1,350 MB cache, scored 502.37 tok/s and 526.57 tok/s.
Both returned first token 248046. An earlier run that copied the weights
without waiting for the residual returned token 196 and is not a result.

The cached expert wave now reports the weight upload separately from the
GPU math. On the same 4,096-token serial rare-miss bench, 1,350 MB cache,
the profiled pass scored 550.53 tok/s, TTFT 7,440 ms, first token 248046.
That pass is the same path as the 502 and 527 tok/s runs; the new lines are
timers. Per GPU half:

| Stage | GPU 0 | GPU 1 |
|---|---:|---:|
| expert_upload | 2,828.65 ms | 2,818.82 ms |
| expert_math | 171.43 ms | 172.14 ms |
| expert_down | 12.88 ms | 12.88 ms |
| expert_conversion | 2.56 ms | 2.56 ms |

The upload is the host staging copy plus the HtoD of each missed expert.
The math line is gate-up, the activation quant, and down. The down line is
the CPU rare-miss join and the weighted sum. Production `a111613` was
restored after the run (HTTP 200, both GPUs at 23,874 MiB).

Direct DMA from pinned memory is faster per byte (about 1.2 s versus 2.8 s
for one GPU half), but this host has 62 GiB of RAM and the expert slab is
about 63 GiB. Two attempts on the idle cards, both with first token 248046,
were slower than the 550 tok/s bounce:

| Path | tok/s | TTFT | Upload GPU 0 | Upload GPU 1 |
|---|---:|---:|---:|---:|
| 42 GiB prefix pin | 302.97 | 13,519 ms | 1,165 ms | 8,464 ms |
| Full-layer pin, warm | 233.17 | 17,566 ms | 1,205 ms | 1,165 ms |

The prefix pin made the second half miss RAM and come from disk. Copying
every expert in a layer, including ones the prompt never runs, thrashed the
page cache. Neither path is in the prefill loop. Strata was stopped for the
idle-card runs and was still stopped after production `a111613` was restored.

### Resident Q2 expand split, 2026-12-20

Same 4,096-token CLI with `--q2-gguf`. Both runs returned first token
248046. The two-window path turns the profiler off, so the stage split is
the serial pass. Production `a111613` was restored after each run (HTTP 200,
both GPUs at 23,874 MiB).

| Path | Prefill | TTFT | First token |
|---|---:|---:|---|
| Two-window Q2 | 946.91 tok/s | 4,326 ms | 248046 |
| Serial Q2, profiled | 2,168.71 tok/s | 1,889 ms | 248046 |

The profile sums to 1,876 ms, matching the serial TTFT. Per GPU half:

| Stage | GPU 0 | GPU 1 |
|---|---:|---:|
| expert_expand | 60.63 ms | 60.63 ms |
| expert_gate_up | 126.68 ms | 124.41 ms |
| expert_math (down GEMM) | 73.49 ms | 70.17 ms |
| projections | 196.78 ms | 194.10 ms |
| routing | 124.75 ms | 122.86 ms |

Expand is 121 ms of 1,876 ms (6.5%). The two GEMMs are 395 ms (21%).
Projections are 391 ms (21%). A native Q2 GEMM that only removes the
expand is not the wait, so it was not written. The live worker stays
`a111613`.

## Earlier greedy matrix, 2026-12-19

Same 23 tasks and greedy regime, from the tokenizer and quant comparison.
The on-demand script does not repeat this matrix. It is here so those run
ids stay with the test.

| Engine | Run ID | Final exact | First-attempt exact |
|---|---|---:|---:|
| ASM baseline `64d5ce7` | `run-20261219T033011Z-20e2b616` | 10 / 23 (43.5%) | 4 / 23 (17.4%) |
| ASM Q2 `pretokenize.rs` | `run-20261219T034431Z-ead389c2` | 21 / 23 (91.3%) | 17 / 23 (73.9%) |
| ASM Q4 `pretokenize.rs`, `--dual-gpu` | `run-20261219T043003Z-3c441e3d` | 20 / 23 (87.0%) | 8 / 23 (34.8%) |
| Strata `UD-IQ4_XS-v31` | `run-20261219T040137Z-7b883828` | 22 / 23 (95.7%) | 18 / 23 (78.3%) |

The Q4 column is the same shape as the 2026-12-20 serial column: 20/23 exact,
8/23 first-attempt, and the same three `exact_copy_mismatch` tasks.
