# Quality checks

Run these when a change can affect generated text or prefill. The greedy
edit benchmark is the accuracy gate for a worker or API change. The CPU
check covers the prefill scheduler without the GPUs. The GPU bench records
speed and is separate from the accuracy gate.

The greedy script restores the live service before it exits. While the
candidate half runs, port 8080 is down and the new worker listens on port
18080. Expect about half an hour for both halves.

The split timing script is the speed check for the two-half schedule.
It reads the same 4,096-token prompt once with the half schedule off,
then once with it on. A new record requires token 248046 on both passes
and a split warm speed above 1,035.61 tok/s.

```sh
07-inference-api/eval/run-split-timing.sh
07-inference-api/eval/run-split-timing.sh --check-logs UNSPLIT SPLIT
```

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

### Paired Q4 editing check, 2026-12-21, layered prefill

**Passed the no-regression check, not all 23 edits.** Comparison
`run-20261221T060748Z-f0e59fb2` paired all 23 greedy trials: 23 ties,
zero gains, zero losses and no held-out regressions. Exact, first-attempt
and functional outcomes matched per task. Neither run had an HTTP error
or timeout. Both individual scorecards report `failed` because each
missed the same three exact edits.

| Metric | Production `queued-579735a.VnbqaIJA` | Layered worker `0359eaed` (SHA-256 prefix) |
|---|---:|---:|
| Run ID | `run-20261221T055034Z-9158305a` | `run-20261221T055849Z-32ff21fe` |
| Final exact | 20/23 | 20/23 |
| First-attempt exact | 8/23 | 8/23 |
| Functional | 21/23 | 21/23 |
| Held-out exact | 6/6 | 6/6 |
| Latency p50 / p95 | 16.88 s / 46.24 s | 16.93 s / 36.93 s |
| Prompt / cached / generated tokens | 34,561 / 14,336 / 6,443 | 34,561 / 14,336 / 6,443 |

`inc-02-indent-2to3` and `var-spaces-08` failed both checks;
`var-generics-quotes-unicode` was functional but not exact. All three
exhausted three attempts on each worker.

The largest trial used 2,605 prompt tokens across all attempts. None
could exercise two full 4,096-token chunks. This validates short editing
behavior only; it does not resolve the differing outputs in the five-case
prefill replay. The comparison used the same API, model, PLE and Pi
checker on both workers. The original release was restored at 06:06:15 UTC
with its binary hash and service lock verified, HTTP 200 and readiness on
8080, and the temporary listener on 18080 closed. No deployment followed.


### Paired Q4 editing check, 2026-12-21, layered overlap

**Passed the no-regression check.** Comparison `run-20261221T092756Z-755b950a` paired 23 greedy trials: 23 ties, 0 wins, 0 losses. Gate failures: none. Wins: none. Losses: none.

The live baseline was `layered-0359eaed` on port 8080. The candidate was the already-built layered-overlap worker (async specialist uploads, with each batch converting only its own rows) on port 18080.

| Metric | Live `layered-0359eaed` | Layered overlap |
|---|---:|---:|
| Run ID | `run-20261221T085531Z-7b09f57b` | `run-20261221T091058Z-584cb37f` |
| Final exact | 20/23 | 20/23 |
| First-attempt exact | 8/23 | 8/23 |
| Functional | 21/23 | 21/23 |
| Held-out exact | 6/6 | 6/6 |
| Latency p50 / p95 | 16.81 s / 31.22 s | 16.58 s / 38.47 s |
| Prompt / cached / generated tokens | 34,561 / 14,336 / 6,443 | 34,561 / 14,336 / 6,443 |

Candidate misses: `inc-02-indent-2to3`, `var-spaces-08`, `var-generics-quotes-unicode`. The largest recorded prompt was 2,605 tokens, so this run does not exercise the 8,192-token layered pairing. The original layered release was restored on port 8080 after the comparison. Port 18080 returned 000.

That same tested worker (`sha256 a29886f3…`, checksum matched the scored binary) was later installed as `releases/overlap-a29886f3` and is the live launcher. The API and vision binaries are the copies from `layered-0359eaed`. Rollback is `run.previous`, which still starts `layered-0359eaed`. A short reply returned `pong`, and `/ready` and `/v1/models` returned 200. GitHub was not changed.

### Paired Q4 editing check, 2026-12-21, two-half overlap

**Passed the no-regression check.** Comparison `run-20261222T025015Z-2fe81bb9` paired 23 greedy trials: 1 win, 0 losses, 22 ties. Gate failures: none. The win is `inc-01-indent-6to7`, which timed out on the live worker and was exact on the candidate.

The live baseline was release `eea79cbd` on port 8080. The candidate was the layered-overlap worker built from this tree, including the two-half schedule, on port 18080.

| Metric | Live `eea79cbd` | Two-half candidate |
|---|---:|---:|
| Run ID | `run-20261222T023250Z-12a266e2` | `run-20261222T024210Z-d5e49e57` |
| Final exact | 19/23 | 20/23 |
| First-attempt exact | 8/23 | 8/23 |
| Functional | 20/23 | 21/23 |
| Held-out exact | 6/6 | 6/6 |
| Latency p50 / p95 | 16.64 s / 62.83 s | 18.33 s / 36.75 s |
| Prompt / cached / generated tokens | 33,202 / 13,824 / 6,211 | 34,561 / 14,336 / 6,443 |

Candidate misses: `inc-02-indent-2to3`, `var-spaces-08`, `var-generics-quotes-unicode`. The live misses were those three plus the `inc-01-indent-6to7` timeout. The original release was restored on port 8080 after the comparison. Health, models, and ready returned 200. Port 18080 returned 000. Nothing was deployed.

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

### Q4 chat regression replay, 2026-12-21

The service journal places request 1594 on December 19 at 17:xx UTC,
after `a111613` added host-cached Q4. The previous Flash Next API only
accepted resident Q2. Release `579735a` started December 20 at 23:37 UTC;
its first logged completion was request 1841. Do not use 1594 as the
before/after boundary for `579735a`.

`test-cpu` also builds `shared/cuda/test_expert_cache.c` with a C compiler
and pthreads. It links the actual NASM cache, partition and CPU workers.
CUDA transfers use host memory, with one identifiable weight row per
expert. The clock fixture selects either zero CPU capacity or a fast CPU.
The 4,096-token fixture routes eight experts per token across 24 layers
on one simulated card, with 512 experts per layer and 7,916 base slots.

| Cache and replay schedule | Warm prompt uploads | First hot decode token uploads |
|---|---:|---:|
| `579735a`, two windows | 8,744 | 64 |
| `579735a`, one window | 4,372 | 64 |
| Candidate, two windows | 9,072 | 0 |
| Candidate, one window | 4,536 | 0 |

The reduction in prompt transfers comes from processing the chunk once.
Ranking by use costs 164 extra transfers on the one-window fixture but
preserves the experts used by the next token. These counts are not timing
results. The separate peer completion case timed out on `579735a`.

### Paired Q4 GPU check, 2026-12-21

**Failed the speed check.** On two RTX 3090s, the installed `579735a`
worker and then the candidate each ran the same invoice-validation chats
once, in order, using Q4D3, `--dual-gpu` and a 524,288-token context.
Each worker started fresh for the short chat and stayed up for the long
history and follow-up. Each response used 96 greedy tokens. These are
direct worker timings, not HTTP requests or averages.

| Chat (input / reused tokens) | Worker | First token (s) | New input tok/s | Decode tok/s | Total (s) |
|---|---|---:|---:|---:|---:|
| Short (614 / 0) | `579735a` | 14.994 | 40.95 | 16.87 | 20.627 |
| Short | Candidate | 13.029 | 47.12 | 17.78 | 18.373 |
| Long (36,419 / 0) | `579735a` | 58.924 | 618.07 | 17.82 | 64.255 |
| Long | Candidate | 48.059 | 757.80 | 21.45 | 52.489 |
| Follow-up (37,026 / 36,352) | `579735a` | 4.870 | 138.41 | 27.76 | 8.292 |
| Follow-up | Candidate | 7.128 | 94.55 | 23.53 | 11.165 |

New input tok/s divides uncached tokens by time to first token, including
tokenization and prefix handling. Decode measures the 95 intervals after
the first token. The long chat finished 18.3% sooner, but the follow-up
took 34.6% longer despite identical prefix reuse. Only the short response
matched byte for byte (SHA-256). Different responses do not establish an
accuracy loss, but the two longer runs did not decode identical text.

The separate 4,096-token CLI check used `--serial-prefill -c 8192` on
both GPUs. Both returned `248046` but neither warm pass exceeded the
required 1,035.61 tok/s. The candidate reduced warm expert copies from
3,728 to 3,539; that was insufficient to pass. The conditional 23-task
edit comparison did not run. Production returned to `579735a` with the
service lock held by the API and `/health` returning HTTP 200 on port 8080.

### Three Q4 prefill experiments — 2026-12-21, 04:00 UTC

**No score.** The first replay stopped before it saved a reference row.
The client requested one more decode after the 96-token limit. Q4D3
requires a zero grant at that boundary and sends no acknowledgement.
The controller restored `queued-579735a.VnbqaIJA` at 04:02 UTC; the worker
hash, service lock, readiness and HTTP 200 health check were verified.
No experimental worker or editing comparison ran in this window.

The corrected `prefill_replay.py` passed five consecutive requests through
the assembly worker protocol with a simulated model, including 96 traced
tokens per request and reuse of 36,352 and 79,872 tokens on the two
follow-ups. This checks framing and checkpoint boundaries, not GPU speed
or model accuracy.

### Corrected Q4 prefill comparison — 2026-12-21, 04:44–05:05 UTC

**No variant passed the output check.** All four workers finished all five
cases on both RTX 3090s. The original `queued-579735a.VnbqaIJA` release
restarted at 05:05:52 UTC. Its worker SHA-256, API lock ownership, readiness
and HTTP 200 health check were verified before scoring. No deployment or
conditional editing/long-context accuracy window followed.

`prefill_replay.py` used Q4D3, `--dual-gpu`, 524,288 context and one pass
per build in the order shown. Each worker stayed up across its five cases.
Input hashes, prompt lengths and reused prefixes matched the live reference
in all comparisons. Times run from the first prefill grant to the last
prefill completion, excluding tokenization and generation. Rates below are
**new prefill tokens/s**: `(prompt - reused - 1) / seconds`. The final
prompt token is processed during decode.

| Input / reused tokens | Live | Stream | Pipeline | Layered |
|---|---:|---:|---:|---:|
| 4,096 / 0 | 107.25 | 63.55 | 141.58 | 172.77 |
| 36,419 / 0 | 467.17 | 384.60 | 336.89 | 469.00 |
| 44,971 / 36,352 | 476.80 | 368.92 | 347.72 | 442.89 |
| 80,003 / 0 | 822.29 | 806.89 | 865.55 | 954.14 |
| 88,555 / 79,872 | 509.85 | 461.04 | 612.26 | 638.60 |
| Total prefill seconds | 248.53 | 300.47 | 268.41 | 218.25 |
| Exact 96-token replies vs live | — | 0/5 | 1/5 | 0/5 |

Layered used 12.2% less total prefill time in this run. The 80K prompt
took 83.85 instead of 97.29 seconds and its follow-up took 13.60 instead
of 17.03 seconds. The smaller follow-up regressed from 18.07 to 19.46
seconds. Pipeline matched only the 36,419-token reply. In table order, the
first differing output positions (one-based) were `49, 2, 2, 5, 21` for
stream, `40, match, 21, 5, 67` for pipeline, and `49, 10, 81, 5, 67` for
layered. Differences do not prove worse answers, but preclude claiming
unchanged outputs. Both paired builds used 2, 6, 3, 12, 3 prefill grants
versus 2, 10, 4, 21, 4 for live and stream. The first case differed even
without a pair. Repeat the live worker against itself before attributing
the differences to scheduling.

Separate synthetic CLI runs used `--serial-prefill -c 8192 --bench-prefill
4096 -n 1`. Every run returned `248046`. Only pipeline and layered cleared
1,035.61 tokens/s among the candidates, but this single-chunk serial check
does **not** exercise either paired schedule.

| Build | Cold fill (s) | Warm tokens/s | Warm transfers |
|---|---:|---:|---:|
| Baseline CLI | 17.477 | 618.59 | 3,546 |
| Stream | 17.665 | 645.41 | 4,948 |
| Pipeline | 45.892 | 1,255.85 | 3,636 |
| Layered | 8.984 | 1,383.38 | 3,659 |
| Baseline CLI with profiling, run last | 8.641 | 1,439.75 | 3,543 |

The profiled baseline's two warm upload intervals totaled 1,133.42 ms
versus 384.02 ms for expert math. On cold fill those totals were 6,971.33
and 347.42 ms. These are stream intervals, including possible stalls.
The baseline timing varied substantially across the two runs; the serial
scores are not evidence of a causal speedup from either paired schedule.

## Two-half timing check

```sh
07-inference-api/eval/run-split-timing.sh
```

The unsplit pass is the control. The split pass is the candidate. Cold
fill is printed separately from the warm tok/s. The check fails if either
pass returns a token other than 248046, if the split pass did not run
both cards, or if the split warm speed is not above 1,035.61 tok/s.

### Recorded timing run, 2026-12-22, two-half overlap

**No score.** `run-split-timing.sh` built the layered-overlap worker and
paused release `eea79cbd`. The unsplit control returned token 248046 on
both the cold and warm passes. Cold fill was 106,730 ms. Warm speed was
269.81 tok/s with 3,587 specialist copies. The split pass started and
then the GPU host dropped off the network. After reboot, `/tmp` logs
were gone, so no split token or warm speed was saved. The restore
attempt logged `cuInit` result 999. The host then did a clean shutdown
at 22:05:04 CST. `nct5525d-watchdog.service` reboots the machine after
three failed GPU probes, and CUDA init was already failing. Production
came back on release `eea79cbd`. Health, models, and ready returned 200.
Port 18080 returned 000. Nothing was deployed.

### Recorded timing retry, 2026-12-22, two-half overlap

**New record.** The retry kept logs in `/home/bot/asm-split-timing-logs`.
Both passes returned token 248046. The split pass ran both cards.

| Pass | Cold fill | Warm speed | Copies |
|---|---:|---:|---:|
| Unsplit control | 105,470 ms | 791.88 tok/s | 3,607 |
| Two-half split | 8,497 ms | 1,152.38 tok/s | 3,629 |
| Previous record | — | 1,035.61 tok/s | — |

The split warm speed is above 1,035.61 tok/s. Production was restored on
release `eea79cbd`. Health, models, and ready returned 200. Port 18080
returned 000. Nothing was deployed.

### Deployed two-half worker, 2026-12-22

The tested two-half worker is now serving port 8080 as
`releases/twohalf-7f2de065`. The rebuilt GPU binary matched the timing
binary (`sha256 5050faec…`). The installed worker is `sha256 7f2de065…`.
The API and vision binaries are the copies from `eea79cbd`. Rollback is
`run.previous`, which still starts `eea79cbd`. Health, models, and ready
returned 200. A short reply returned `pong`. Port 18080 returned 000.
GitHub was not changed.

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
