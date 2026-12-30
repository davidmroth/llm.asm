# Quality checks

The official test suite is the live scorecard at
`http://ai.home.arpa:8081/dashboard/scorecard`. Every test must be visible
there as its own named row. A local unit-test run that never publishes to
the scorecard is not part of the official suite. The page has one suite
dropdown. Choose **All tests** or one suite, then click **Run**. All tests
starts every official suite together.

Eval checks publishes each Python eval test that belongs to that suite,
each prefill replay check, and each harness CI check as its own row.
Tool calling Python tests stay in the Tool calling suite. The GPU check
reads the 4,096-token prompt serial and split, and publishes token and
speed rows as each pass finishes. The dashboard stays up during that
check so the scorecard can show the live run. Fast suite runs the Eval checks rows, then the quick 23
greedy edits. Greedy 23 publishes the original 12 variants, 5 incidents,
and 6 held-out tasks.
One Run click is one trigger. Every test from that click stays in one
collapsed group, and the group header shows the date and time of the click.

```sh
07-inference-api/eval/run-eval-checks.sh
07-inference-api/eval/run-greedy-23.sh
```

Run these when a change can affect generated text or prefill. The greedy
edit benchmark is the short exact-copy check. The agent-loop gate is the
production-shaped check: a tool-using repair turn must finish without a
phrase loop, an output-cap cutoff, exhausted thinking and zero tool calls,
stalled re-reads, or an unfinished repair. The CPU check covers the
prefill scheduler without the GPUs. The GPU check is the official dual-GPU
prefill gate: cold and warm token 248046, both cards on the split pass,
and warm speed above 550 tok/s.

```sh
07-inference-api/eval/run-gpu-check.sh
```

```sh
07-inference-api/eval/run-agent-loop.sh --transcript CHAT.json
07-inference-api/eval/run-agent-loop.sh --dashboard dashboard.json --conversation ID
07-inference-api/eval/run-agent-loop.sh --endpoint http://127.0.0.1:18080
```

Score a recorded MobileCode transcript or dashboard history without the
GPUs. The endpoint form runs the duplicate-export fixture against a
candidate listener. Do not point it at a live chat on port 8080.

The greedy script restores the live service before it exits. While the
candidate half runs, port 8080 is down and the new worker listens on port
18080. Expect about half an hour for both halves.

Tool-calling checks cover the model and engine, not harness routing.
They require a valid read or bash call after wrap-up, one correction for
an unexpected argument, intact quotes and offsets, and a failed score
when wrap-up ends in visible text with zero tool calls. The engine
returns HTTP 502 for that length-capped stall. The runner publishes each
check to the scorecard as the Tool calling suite.

```sh
07-inference-api/eval/run-tool-calling.sh
07-inference-api/eval/run-tool-calling.sh --transcript CHAT.json
07-inference-api/eval/run-tool-calling.sh --dashboard dashboard.json --conversation ID
07-inference-api/eval/run-tool-calling.sh --live --endpoint http://127.0.0.1:18080
```

The default run is CPU-only and publishes to the scorecard. `--live`
talks to a candidate listener. Do not point it at a live chat on port 8080.

The fail-fast loop runs the cheap checks first, then the quick 23 greedy
edits. Thinking stays off. A read is fed back so the model can edit on
the next turn. A missed edit is fed back with the current file text.
The live scorecard page is `/dashboard/scorecard`.

```sh
07-inference-api/eval/run-fast-suite.sh
07-inference-api/eval/run-quick-greedy.sh
```

## Quick 23 greedy check

Recorded on the live worker, 2026-12-24, thinking off, read-then-edit
loop: **23/23 exact in 249.9 s**. Run `quick-20261224T015159Z-85da84ad`.
`quick-mixed` now names the assignment indented with a tab followed by
two spaces, and asks to leave `let flag = false;` unchanged. The earlier
prompt said only `flag = false;`, and the model edited both matching
lines. Production stayed on port 8080.

The 2026-12-23 recording was **22/23 exact in 232.6 s**. The miss was
`quick-mixed` (`whitespace_indent_mismatch`).

The split timing script is the speed check for the two-half schedule.
It reads the same 4,096-token prompt once with the half schedule off,
then once with it on. A new record requires token 248046 on both passes
and a split warm speed above 1,035.61 tok/s.

The decode timing script prefills that same 4,096-token prompt, then
writes 64 tokens and records both cards' write stages. Token 248046 is
end of reply, so the timing pass uses `--force-tokens` and keeps writing
after that first token. The check fails if the first token is not 248046,
if fewer than 32 tokens were timed, or if either card is missing its
write-stage line. Those stage lines name the wait. They are activity,
not elapsed time.

```sh
07-inference-api/eval/run-decode-timing.sh
07-inference-api/eval/run-decode-timing.sh --check-log DECODE
```

The 4,096-token GPU and decode checks are not the live chat rate. Score a
future candidate on a live-shaped turn: about 110K cached tokens, about
1K new prompt tokens, then thousands of generated tokens. Grouped Q4
checking must match serial decode before any speculative speed counts.
On 2026-12-29 the grouped checker was switched to the serial decode
kernels and matched 64/64 and 256/256 at 4,096 context. That lab match
still does not count as live speed.
Exclusive GPU pauses stay blocked while the live chat is active unless
`ASM_ALLOW_LIVE_PAUSE=1`.

```sh
07-inference-api/eval/run-live-turn.sh
07-inference-api/eval/grouped_decode_gate.py --check-log GROUPED.log
```

### Recorded decode timing, 2026-12-22, host-cached Q4

**Baseline.** The timing CLI prefills the known 4,096-token prompt, then
writes 64 tokens with `--force-tokens`. First token was 248046. Cold token
was also 248046. Decode speed was **7.64 tok/s** (130.97 ms/tok, 64 tokens).
Expert hits were 90.84% (56,628 / 62,335, 5,707 HtoD loads). This CLI is
the timing binary with write-stage accounting. It is not the live chat
write rate, and the 721.53 tok/s prefill on this pass is not a two-half
record.

Write stages are activity, not elapsed time. The other card's turn is
counted as card wait.

| Card | Drive wait | Memory copy | Copy to GPU | Specialist math | Card wait |
|---|---:|---:|---:|---:|---:|
| GPU 0 | 3.101 s | 0.685 s | 0.195 s | 0.066 s | 3.812 s |
| GPU 1 | 2.345 s | 0.457 s | 0.124 s | 0.087 s | 4.566 s |

Card wait is the largest stage on both cards: 48.5% on GPU 0 and 60.2%
on GPU 1. Drive wait is the next largest: 39.5% and 30.9%. Specialist
math is about 1% on each card. Production was restored on
`twohalf-7f2de065`. Health, models, and ready returned 200. Port 18080
returned 000. Nothing was deployed.

**On-card hit path.** The same timing pass kept first token 248046 and
wrote at **6.48 tok/s** (154.32 ms/tok, 64 tokens). Expert hits were
90.63% (56,605 / 62,458, 5,853 HtoD loads). GPU 0 memory copy rose from
0.685 s to 1.466 s, and GPU 1 from 0.457 s to 1.119 s. The host still
waited on every layer for the miss count. That path is slower than the
7.64 tok/s baseline, so it is not kept. Production was restored on
`twohalf-7f2de065`. Health, models, and ready returned 200. Port 18080
returned 000. Nothing was deployed.

**RAM reuse, first try.** A 2,046 MiB store kept recent decode bundles
in RAM. First token stayed 248046. Write speed was **6.77 tok/s**
(147.82 ms/tok, 64 tokens). Expert hits were 90.79% (56,685 / 62,438,
5,753 HtoD loads). GPU 0 drive wait was 3.063 s against 3.101 s on the
baseline, and memory copy rose from 0.685 s to 0.765 s. Each miss copied
the bundle into the staging ring and again into the RAM store. That path
is slower than 7.64 tok/s, so it is not kept as measured. Production was
restored on `twohalf-7f2de065`. Health, models, and ready returned 200.
Port 18080 returned 000. Nothing was deployed.

**RAM reuse, single copy.** Each decode miss copied the bundle into the
RAM store once, then staged from that copy. First token stayed 248046.
Write speed was **6.40 tok/s** (156.23 ms/tok, 64 tokens). Expert hits
were 90.74% (56,641 / 62,418, 5,777 HtoD loads). Drive wait fell to 0 on
both cards. GPU 0 card wait rose to 89.1% and GPU 1 to 93.2%. The drive
fetches stopped, and the serial card handoff still set the write time.
That path is slower than 7.64 tok/s, so it is not kept. Production was
restored on `twohalf-7f2de065`. Health, models, and ready returned 200.
Port 18080 returned 000. Nothing was deployed.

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

### Prompt-sized prefill chunk, 2026-12-22

The cards had room for a larger scratch, but a permanent 8,192-token
scratch shrank the expert cache and slowed the 4,096-token read. The
engine now keeps a 4,096-token chunk for a 4,096-token prompt and raises
the chunk to 8,192 only when the prompt is longer. Top-k is 10, so the
quantize grid spills extra rows into Z. The two-half handoff is reserved
before the expert cache takes leftover VRAM.

All three reads below returned token 248046 on the cold and warm passes.
The split reads ran both cards.

| Prompt | Chunk | Cache | Warm tok/s | Hits |
|---|---:|---:|---:|---:|
| 4,096 serial | 4,096 | 15,696 | 1,476.24 | 81.12% |
| 4,096 two-half | 4,096 | 15,696 | 1,308.67 | 88.59% |
| 8,192 two-half | 8,192 | 14,470 | 943.49 | 82.59% |
| Previous 8,192 two-half, 4,096 chunk | 4,096 | 15,757 | 783.03 | 87.26% |

The 8,192 warm stages were drive 2.10 s, memory copy 2.91 s, card copy
11.41 s, math 11.04 s, and card wait 3.42 s. Card copy is still the
largest stage. Token 196 still appeared on some earlier retries of this
same candidate, so this is not a deploy. Production was restored on
`twohalf-7f2de065`. Health, models, and ready returned 200. Port 18080
returned 000. Nothing was deployed.

### Deploy validation, 2026-12-22, prompt-sized chunk

The candidate CLI and worker were rebuilt from this tree, then the speed
check and the 23-task greedy comparison were run. Production stayed on
`twohalf-7f2de065` until a candidate is proven.

The first split 4,096 read returned token 196 on the cold and warm
passes, so that attempt was rejected. The retry returned token 248046
on every cold and warm pass. Both split reads ran both cards.

| Prompt | Chunk | Cache | Warm tok/s | Hits |
|---|---:|---:|---:|---:|
| 4,096 serial | 4,096 | 15,696 | 1,206.59 | 80.86% |
| 4,096 two-half | 4,096 | 15,696 | 1,244.43 | 88.51% |
| 8,192 two-half | 8,192 | 14,470 | 835.04 | 82.68% |

The 4,096 two-half retry is above the live 1,152.38 tok/s record. The
8,192 retry is above the earlier 783.03 tok/s reading with a 4,096
chunk. Both retries are slower than the earlier clean candidate run
(1,308.67 and 943.49 tok/s).

**Passed the no-regression check.** Comparison `run-20261222T213032Z-7e825e5b`
paired 23 greedy trials: 0 wins, 0 losses, 23 ties. Gate failures: none.
Live `twohalf-7f2de065` was `run-20261222T211623Z-776e74b5`. The candidate
was `run-20261222T212353Z-9b3f1616`. Both scored 20/23 exact, 8/23
first-attempt, and 21/23 functional. Both missed `inc-02-indent-2to3`,
`var-spaces-08`, and `var-generics-quotes-unicode`.

Token 196 on the first split read keeps this candidate off production.
The live worker also still sizes the chunk at 4,096, so a deploy would
not carry the 8,192 path. Production was restored on `twohalf-7f2de065`.
Health, models, and ready returned 200. Port 18080 returned 000. Nothing
was deployed.

### Token 196 count, 2026-12-22

The same prompt-sized candidate was read six times with the half
schedule off and eight times with it on. Each read is a new process.
A correct pass returns 248046 on both the cold and warm tokens.

| Path | Correct reads | Token 196 |
|---|---:|---:|
| One-card 4,096 | 3 / 6 | 3 / 6 |
| Two-card 4,096 | 4 / 8 | 4 / 8 |

One-card misses: serial-1 warm 196, serial-3 cold and warm 196,
serial-4 warm 196. Two-card misses: split-3 cold and warm 196,
split-4 warm 196, split-5 warm 196, split-8 cold 196. Hits stayed
near 81% one-card and 88.5% two-card on both the good and bad reads.
The miss is common, and it is not only the two-card path. Production
was restored on `twohalf-7f2de065`. Health, models, and ready returned
200. Port 18080 returned 000. Nothing was deployed.

### Token 196 isolation, 2026-12-22

The same candidate was read again with rare specialists kept on the
cards (`--gpu-experts-only`). The earlier pre-chunk binary was also
read on the one-card path with the CPU specialist share on.

| Path | Correct reads | Token 196 |
|---|---:|---:|
| Candidate one-card, GPU experts only | 4 / 4 | 0 / 4 |
| Candidate two-card, GPU experts only | 3 / 4 | 1 / 4 |
| Pre-chunk one-card, CPU specialists on | 3 / 4 | 1 / 4 |

GPU-only one-card reads all returned 248046. GPU-only two-card
`gpu-split-3` returned warm token 196. Pre-chunk `clean-serial-1`
returned warm token 196. A candidate one-card dump also returned
warm token 196. Hits stayed near 81% one-card and 88.5% two-card.

These samples do not establish that the CPU path caused the serial
misses. CPU participation is calibrated at startup. The two-card
path can still miss with that share off, and the earlier binary
also missed before prompt-dependent sizing. Production was
restored on `twohalf-7f2de065`. Health, models, and ready returned
200. Port 18080 returned 000. Nothing was deployed.

### Specialist queue and deterministic sparse attention, 2026-12-22

The `successive` cache regression failed before the CPU fix: `pack_batch`
clobbered the register holding the resume position, so later groups could
be skipped. Clear the position between tiles and let both cards enqueue
their full assignment budgets. Separately, the sparse attention kernels
allocated output slots by atomic arrival order, including at the cutoff.
They now emit qualifying groups in context order, taking the earliest
ties. Three CUDA tests checked this ordering against known results.
Neither fix disables copying during computation. The combined run does
not attribute all earlier failures to a single cause.

CLI `06ae5457`, layered overlap, `-c 8192`, logs under
`/home/bot/asm-prefill-fix.ARqWoYrQ/{proof1,timing}`. Each correctness
run used a new process. The serial control still uses `--dual-gpu` but
does not split the prompt. Timing was separate from the four repeats.

| Prompt / schedule | Cold 248046 | Warm 248046 | Dedicated warm tok/s |
|---|---:|---:|---:|
| 4,096 serial | 4/4 | 4/4 | 1,222.62 |
| 4,096 split | 4/4 | 4/4 | 1,420.66 |
| 8,192 split | 4/4 | 4/4 | 1,472.11 |

The dedicated run also passed all six answers. The 4K split was 23.3%
above the live 1,152.38 reference. These are CLI numbers, not measured
worker throughput. The worker's variable-length paired windows require
separate verification and a fresh 23-task comparison before release.

### Worker prompt-sized chunk, 2026-12-22

The live worker now sizes the prefill chunk to the prompt. Growing from
4,096 to 8,192 used to crash: resize swapped in the second card's freed
pointers before building the new second-card addresses, then the 8,192
read hit CUDA illegal address 700. Setup now switches only the CUDA
context, rebases the second card, then swaps. Stack alignment is kept
through bind. Temporary debug markers are gone.

Worker `4791e3bd` passed `test_worker_prefill.py`. Stderr printed
`Prefill chunk` 4096, 8192, then 4096. Each request consumed the full
prompt in one Q4W4 grant with zero reuse. Logs:
`/home/bot/asm-worker-chunk-logs/check-controller.txt` and
`worker-chunk.txt`. Production was restored on `twohalf-7f2de065`.
Health, models, and ready returned 200. Port 18080 returned 000.
Nothing was deployed.

### Rebuilt worker proof and 23 edits, 2026-12-22

CLI `45261087` and worker `4791e3bd` were rechecked after the resize
fix. `ASM_PREFILL_READS=3` logs are in
`/home/bot/asm-prefill-rebuild-proof`. Serial 4,096, split 4,096, split
8,192, and GPU-only repeats each returned 248046 on cold and warm
passes: 15/15. Split reads used both cards. The 8,192 reads used chunk
8,192. The worker chunk check passed again.

The rebuilt worker then scored the 23 greedy edits on port 18080.
Candidate run `run-20261223T043153Z-c406f044` scored 20/23 exact, the
same as live baseline `run-20261222T222524Z-974c2a78`. Compare: 0 wins,
0 losses, 23 ties. `quality_gate_failures` was empty. Both sides missed
`inc-02-indent-2to3`, `var-spaces-08`, and
`var-generics-quotes-unicode`. Production was restored on
`twohalf-7f2de065`. Health, models, and ready returned 200. Port 18080
returned 000. Nothing was deployed. A dedicated speed recheck on the
rebuilt CLI is still required before release.

### Rebuilt CLI dedicated timing, 2026-12-22

The dedicated timing run used CLI `45261087` with logs in
`/home/bot/asm-prefill-rebuild-timing`. All three reads returned token
248046. Token 196 did not appear. Split reads used both cards.

| Pass | Chunk | Warm speed | TTFT | Expert hits |
|---|---:|---:|---:|---:|
| 4,096 serial | 4,096 | 715.58 tok/s | 5,724.01 ms | 81.08% |
| 4,096 split | 4,096 | 1,411.58 tok/s | 2,901.71 ms | 88.58% |
| 8,192 split | 8,192 | 1,460.27 tok/s | 5,609.91 ms | 82.71% |

The 4,096 split warm speed is above the live 1,152.38 tok/s record.
These are CLI numbers, not measured worker throughput. Production was
restored on `twohalf-7f2de065`. Health, models, and ready returned 200.
Port 18080 returned 000. The deploy gates now hold: consecutive 248046
reads, no lost exact matches on the 23 edits, a worker that sizes the
chunk to the prompt, and split 4,096 speed above the live record.

### Deployed rebuilt worker, 2026-12-22

The tested worker is now serving port 8080 as
`releases/chunk-4791e3bd`. The installed worker is `sha256 4791e3bd…`,
matching the scored binary. The API is the copy from `groups-59df699`.
Vision is the copy from `twohalf-7f2de065`. Rollback is `run.previous`,
which still starts the `twohalf-7f2de065` worker. Health, models, and
ready returned 200. A short reply returned `pong`. Port 18080 returned
000. GitHub was not changed.

### Agent-loop gate, 2026-12-23, linked production chat

The 23 greedy edits still scored 20/23 exact on worker `4791e3bd`, and
the dashboard marked every retained request OK. That is not enough.
The linked production chat
`01a2a15f-bfb4-7ca8-813a-acf6b36695d8` is TotalWar Clone, “Make this
game better”, on `qwen3.8-flash-next`.

Turn “please make this game better.” ran 43m 32s, re-read the same
files, and applied no edits. Turn “proceed” ran 15m 46s, wrote
`FleeRecovery.ts`, then emitted a 37,171-character reply that repeats
“the tree is in a half-broken state and the build is failing” hundreds
of times and claims the refactor is finished. Dashboard request 2538
generated 16,384 tokens, exhausted the 8,192 thinking budget, and made
0 tool calls. Turn “what's the status?” then contradicted a file it
had just read, and its thinking also entered the same phrase loop.

The agent-loop scorer fails all three turns of that transcript and
request 2538. The 23 edits stay in place for short exact copies.

### Live 23-edit recovery, 2026-12-24, retry feedback

**Passed.** Live score `run-20261224T014304Z-e5d956f8` finished
**23/23 exact** on worker `4791e3bd` with the thinking-limit API still
serving port 8080. Thinking stayed on. After a missed edit, the harness
now returns the current file text, or the exact path when the file is
unchanged. Each trial also stores the tool name, path, and arguments.

The previous live score on the same worker was 19/23. Those four misses
kept reading because a retry only said `edited file did not match
expected bytes`. A four-task replay after the feedback change passed
4/4, then the full live run passed 23/23. The medium thinking sentence
was left unchanged: the traces showed stalled reads, not extra thinking.

| Metric | Live 19/23 before retry feedback | Live 23/23 after |
|---|---:|---:|
| Run ID | `run-20261223T222633Z-78104c5f` | `run-20261224T014304Z-e5d956f8` |
| Final exact | 19/23 | 23/23 |
| First-attempt exact | 12/23 | 12/23 |
| Recovered exact | 7 | 11 |
| Functional | 20/23 | 23/23 |
| Held-out exact | 5/6 | 6/6 |
| Latency p50 / p95 | 14.12 s / 32.79 s | 11.65 s / 25.71 s |
| Prompt / cached / generated tokens | 32,035 / 17,664 / 7,766 | 23,920 / 13,824 / 6,262 |

The four recovered misses were `inc-01-indent-6to7`,
`inc-04-indent-2to3-adjacent`, `var-blank-trailing`, and
`held-read-to-edit-journey`. The older 20/23 misses
`inc-02-indent-2to3`, `var-spaces-08`, and
`var-generics-quotes-unicode` also passed. Production stayed on
`releases/thinking-limit/inference-api` and worker `4791e3bd`. Health,
models, and ready returned 200. Port 18080 returned 000. Nothing was
deployed.

## API and engine crash safeguards, 2026-12-24

The wrap-up crash had two faults. After a tool round spent the shared
thinking budget, the API sent a forced wrap-up token before the worker
had finished reading the next prompt. The worker treated that decode-only
grant as fatal and exited, which produced `worker error: unexpected end
of file` and HTTP 502.

The Q4W4 contract now has two phases. While the prompt is being read,
the API may send a normal grant or cancel. After the last prompt chunk,
the engine replies ready-to-write `0xfffffffb`. Only then may the API
send a decode grant or a forced token. An illegal grant replies
`0xfffffffa`, ends that request, and leaves the worker in the request
loop.

The API worker session tracks that phase and will not send a force grant
during prompt reading. The thinking policy still chooses wrap-up tokens
and `</think>`, and it emits them only after the session is ready to
write. The engine request session rejects a bad grant instead of calling
`fail`.

| Check | Result |
|---|---|
| `exhausted_turn_budget_does_not_force_token_before_prefill` | Passed. Round 2 with budget 0 returned 200 |
| `force_grant_during_prompt_reading_does_not_stop_the_worker` | Passed. Early force grant returned protocol error; next request still worked |
| `wrap_up_tokens_wait_until_the_session_is_ready_to_write` | Passed. Wrap-up stayed gated until writing |
| Existing thinking-limit tests | Passed, including wrap-up, re-arm, and shared turn budget |
| `cargo test --locked` | 106 passed, 1 ignored |

These checks ran in Docker against a fake Q4W4 worker and the Rust
suite. The CUDA worker source now sends ready-to-write and rejects a bad
grant, but that binary was not rebuilt or deployed. Production stayed on
`releases/thinking-limit/inference-api` and worker `4791e3bd`. Port 8080
was left running.
