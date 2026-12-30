# Flash Next Q4_0 Prefill & Decode Performance Roadmap

Measured on `ai.home.arpa:8080` (dual RTX 3090, host-cached Q4_0). We stay on Q4_0 rather than switching to Q2 so editing quality is preserved.

## Current Baseline (2026-12-28)

Live production chat `01a2a420-136a-7043-a505-e5335c358e19` (`releases/snapshot-lockstep-tool-hint/inference-api` + `releases/ram-prefetch-fixed/flash-next-worker`):

| Workload | Prefill | Decode | First output | Notes |
|---|---:|---:|---:|---|
| Uninterrupted chat (`#4621`, `#4624`) | 1.7–2.4 s (60–123 tok/s) | 32.1–32.2 tok/s | 29–39 s | Warm GPU KV cache |
| Partial rebuild during eval (`#4626`) | 100.7 s / 18,950 tok (188 tok/s) | 29.0 tok/s | 161.7 s | Summary rewrite invalidated ~19k tokens |
| Eval-interleaved follow-ups (`#4629`, `#4632`) | 17–30 s (47–84 tok/s) | 29.5 tok/s | 198–200 s | ~10–14 s disk restore + 19–28 s queue + 95–98% reasoning |

Measured Q4 decode write stages (`07-inference-api/eval/QUALITY.md`):
- **Card wait:** 48.5% (GPU 0), 60.2% (GPU 1)
- **Drive wait:** 39.5% (GPU 0), 30.9% (GPU 1)
- **Specialist math:** ~1% per card

Measured 8,192-token two-half warm prefill stages (`07-inference-api/eval/QUALITY.md`):
- **Card copy:** 11.41 s (largest)
- **Math:** 11.04 s
- **Card wait:** 3.42 s
- **Memory copy:** 2.91 s
- **Drive wait:** 2.10 s

---

## Prefill Improvements (Q4_0)

### Four-window experiment, 2026-12-28 — not deployed

`PREFILL=layered OVERLAP=1 SUPERCHUNK=1` keeps 8K kernel scratch and
groups up to four windows per layer. GPU 0 records a completion event per
window; GPU 1 waits on the host before consuming that window. After the
first window the scheduler requests bounded RAM readahead for the next
layer on the same card. The inner layer-range loop cannot do this itself:
the layered schedule gives it only one layer at a time.

One matched run of `07-inference-api/eval/worker_prefill_compare.py` on
both 3090s, installed `bb039f3f` first, experimental `c2517b2f` second:

| Synthetic Q4D3 request | Live | Four windows | Expert uploads, live → candidate |
|---|---:|---:|---:|
| 65,536 input, no prefix | 65.92 s (994 tok/s) | 53.58 s (1,223 tok/s) | 51,031 → 35,514 |
| 66,304 input, 65,280 reused | 4.12 s | 4.46 s | 8,750 → 9,759 |

The first request used 5 vs 3 grants; the final token is handled by decode.
Greedy IDs matched including stop: `[248046]`, then `[404,405,406,248046]`.
These short traces check continuation at the measured boundaries, not broad
model quality. The filesystem cache was not flushed. A prior reverse-order
run **without** next-layer readahead gave 974 vs 931 tok/s and 6.15 vs
4.36 s on the follow-up. Do not pool those builds or attribute the final
gain solely to readahead. In a 32K control the wide LRU and frequency-aware
builds needed 25,763 and 25,765 uploads respectively.

Official `gpu-check-wide-1135d2ba`: 4/4, token 248046 cold and warm,
1,050.98 serial and 1,284.25 split warm tok/s at 4K. Logs on the GPU host:
`/home/bot/asm-3x-oracle-logs/prefill-{65536-20261228-102758,65536-20261228-102046,32768-20261228-102332}.jsonl`.
Keep this opt-in: the 1,500 tok/s target and follow-up non-regression both
remain unmet.

### Returning four-window memory to experts, 2026-12-28 — not deployed

`2d35d7ad` replaces the permanent extra buffers in `c2517b2f` with a
temporary loan from both expert caches plus the idle snapshot space.
For this Q4 model, 800 MiB on GPU 0 and 640 MiB on GPU 1 are available
to size the caches again. This changes how VRAM is used, not how much
the process holds. Each loan removes whole slots even though only their
gate plane is scratch; returning the slots does not restore evicted weights.

Two matched comparisons on both 3090s, with three cached follow-ups each:

| Run order | Cold tok/s, reserved → loan | Three follow-ups, reserved → loan |
|---|---:|---:|
| Loan first | 1,192 → 1,102 | 12.69 → 14.15 s |
| Reserved first | 1,198 → 1,200 | 12.44 → 12.29 s |

Across all six follow-ups, uploads fell 58,918 → 53,433 and evictions
60,534 → 54,882, but total time rose 25.13 → 26.43 s. Recorded faults
rose 5,317 → 10,912 and drive time rose 1.41 → 2.52 s. The filesystem
cache was not flushed. Check storage stalls under controlled cache
conditions before attributing a latency change to the loan.

All four traces matched greedy IDs through stop and reused the same
prefix lengths (0, 65,280, 66,048, 66,816). The cold input was 65,536
tokens with 768 added each turn. Logs on the GPU host:
`/home/bot/asm-3x-oracle-logs/prefill-65536-20261228-{110443,110730}.jsonl`.

1. **Avoid evicting the active chat during evals / keep a small RAM checkpoint tier** *(pending)*
   - Single GPU KV slot means any small eval request forces a ~10–14 s disk checkpoint restore on the next chat turn.
   - Keep eval runs off the live GPU during active chats, or cache the top 1–2 recent checkpoints in RAM before falling back to disk.

2. **Preserve prefix reuse across follow-ups** *(pending)*
   - Replaying exact prior thinking/tool bytes instead of dropping or rewriting them avoids 19k–60k-token rebuilds (~100 s+ each).

3. **Cut HtoD card-copy waits and double-buffer overlap copy with compute** *(implemented)*
   - In `shared/cuda/expert_cache.asm`, `expert_overlap_wave` previously called `prefill_yield_sync(g_exp_copy_stream)` on every miss wave, shared one task table across banks, and risked colliding inside the 16-slot staging ring when `STREAM_OVERLAP` called `stream_ring_slot` without setting `stream_active_bank`.
   - Split overlap staging into two 8-slot banks (`bank * 8 + idx`), alternate task tables (`DMA_OFF_PF_WAVE` / `DMA_OFF_PF_MISSES`) with per-bank `g_exp_tbl_event[2]`, start the first miss wave on bank 1 when a resident wave ran on bank 0, and remove the full copy-stream sync.

4. **CUDA event waits instead of full syncs & tighter multi-chunk scheduling** *(event path implemented; tuning unqualified)*
   - Overlap drains only armed per-bank copy and task-table events. Decode checks both `stream_copy_armed` and `stream_tbl_armed` before reusing pinned buffers, including table-only traffic.
   - `shared/cuda/prefill_pipeline.asm` uses `prefill_yield_sync` at handoff publish/dump so the peer can keep launching while `pf_mutex` is released.
   - The CPU overlap test exercised 42 waves, 21 on each bank, with zero full copy-stream syncs. This is a scheduling check, not a GPU speed measurement.
   - Next step inside Option 4 (requires GPU profiling): adaptive leading-query routing and wider multi-chunk tuning for 15k–60k rebuilds beyond the 4k/8k bench ceiling.

---

## Decode Improvements (Q4_0)

**Production worker comparison, 2026-12-28.** Built `bb039f3f` from the preserved `asm-prefill-dbuf` production source with `PREFILL=layered OVERLAP=1`, substituting only `memory_manager.asm` and `expert_ram.asm` in the worker. GPU 1 owns its temporary decode vectors; the residual, PLE, KV and recurrent state keep their existing addresses. Reuse the RAM budget for 32 prefetch decisions. No prediction, oracle replay or speculative decoding is linked into the worker.

| Worker, in test order | Uncached reasoning | Prefix reuse | Code | Combined greedy tok/s |
|---|---:|---:|---:|---:|
| Installed `2605ef72` | 20.32 | 38.36 | 30.08 | 27.37 |
| Candidate `bb039f3f` | 38.94 | 52.91 | 53.25 | 46.70 |
| Candidate `bb039f3f` | 43.57 | 52.00 | 54.87 | 49.08 |
| Installed `2605ef72` | 37.52 | 43.18 | 43.08 | 40.85 |

`07-inference-api/eval/worker_decode_compare.py` drives the real worker protocol on the production model. Each trial times 192 + 192 + 128 greedy tokens after prefill and separately checks 24 top-eight selections. All prompt and continuation IDs, token bytes, selected top-eight score tables and prefix lengths matched. The slower candidate run was 14.3% faster than the faster baseline. Cache warmth affected the first baseline; this is a decode comparison, not an end-to-end chat latency claim. Raw trials: `worker-20261228-070338.jsonl`.

**Deployed:** `q4-local-bb039f3f` on both 3090s, API `first-fork-anchors` unchanged. `gpu-check-bb039f3f-20261228-070546` passed 4/4 with token `248046`, serial 1,028.44 and split 1,124.82 prefill tok/s. The first edit runner lacked the Pi oracle. With that runtime mounted, `quick-q4-bb039f3f-a2b68fce` passed 23/23 exact in 228 s on the isolated candidate. A live completion returned `READY` and health, readiness and models returned HTTP 200. `run.previous` retains `prefill-dbuf-2605ef72`.

1. **Even/odd decode with an event-based join** *(2026-12-29, built; not deployed)*
   - The earlier `DECODE_PAIR=1` build already routed even IDs to GPU 0 and odd IDs to GPU 1. Its previous 64/256-token comparisons reached only 0.76×/1.19× serial. These are not timings for the new build.
   - Build in Docker with `make PREFILL=layered OVERLAP=1 SUPERCHUNK=1 STREAM_STAGING=1 DECODE_PAIR=1 worker all test-cpu`. Omit `DECODE_PAIR=1` for the matching control. Only dual, host-cached Q4 with separate device scratch uses the paired path.
   - The owner downloads routes once. Both cards use the same expert kernels, separate pinned weight headers and local Q8 scratch. The helper copies the current owner's inputs in either direction, then records completion on its own stream. The owner can queue the shared gate and SiLU before waiting on that event, but must join before the shared down projection overwrites the Q8 input.
   - The next router download fences the preceding join and pinned uploads. Context switches no longer collect unfinished CUDA timers or count overlapped work as serial peer idle time. Do not interpret a zero serial wait counter as proof that the GPU never stalled.
   - Native Docker CPU tests cover both directions, single-card routes, retained DMA sources, event ordering and slot reuse. GPU qualification still requires matched 64/256-token runs in both orders, exact serial output checks, ≥1.30× speed, token `248046`, and official scorecard/GPU gates. No live speedup is claimed.

2. **Overlap next-token expert uploads with the other card's work** *(perfect-route benchmark, 2026-12-28; not deployed)*
   - On the 4,096-token synthetic prompt, every route and output matched serial Q4. Cold and warm first tokens were `248046`. Rates below are arithmetic means of alternating serial / early / serial / early / serial passes after a separate recording pass.

   | Timed inputs | Serial tok/s | Advance tok/s | Ratio | Uploads per pass, both modes |
   |---:|---:|---:|---:|---:|
   | 64 | 32.80 | 48.20 | 1.47× | 1,970 |
   | 256 | 39.01 | 48.04 | 1.23× | 3,553 |

   - Build the separate CLI in Docker with `make PREFILL=layered OVERLAP=1 lookahead`. Use `--dual-gpu -c 8192 --bench-prefill 4096 --expert-lookahead -n 65` or `-n 257` with the Q4 model and PLE. The first output is produced during prefill. Mode 2 records routes, 0 is the serial control, and 1 queues uploads from the recorded routes.
   - The first input uses ordinary on-demand loads. After each card finishes its 24 layers, a background thread copies its next input's misses through its existing staging ring while the other card runs. The next use waits for completion and checks live router IDs and slot mappings. Timing includes scheduling and waits, not recording or prompt rebuilds.
   - All misses were scheduled early on both lengths. This shifts transfers, not their volume. The sustained result missed 1.3× even before prediction costs. This measures one scheduling strategy with perfect information, not a live predictor or a hardware limit.

3. **Tune bounded RAM heat-prefetch specifically for decode** *(pending)*
   - Decode reuses ~90% of experts; tuning the heat decay and capped readahead window (keeping >=8 GiB RAM free) targets the remaining 31–40% SSD drive wait.

4. **Speculative decoding / multi-token draft** *(larger project, pending)*
   - **Combined ceiling test (2026-12-28):** `flash-next-lookahead --grouped-lookahead` with the same model, context and 4,096-token prompt as above. The benchmark replays a recorded continuation in groups of nine (input plus eight guesses), records the grouped expert sets separately, and checks every prediction against both grouped and serial Q4. Neither future tokens nor future routes are available for free in live chat.

   | Inputs | Serial tok/s | Grouped tok/s | Grouped + advance tok/s | vs serial | Serial matches |
   |---:|---:|---:|---:|---:|---:|
   | 64 | 31.63 | 50.50 | 80.60 | 2.55× | 62/64 |
   | 256 | 38.33 | 76.85 | 101.34 | 2.64× | 248/256 |

   - Exclude the warmup and grouped recording pass. Average three serial controls (mode 3) and two runs each of grouped (5) and combined (6), reversing order for the second pair. Combined sustained rates were 106.59 and 96.09 tok/s.
   - Advance loading preserved all grouped predictions, but grouped verification first disagreed with serial at zero-based input 13 (`6379` instead of `264`). The CLI correctly returns nonzero for this mismatch. These are verification timings, not deployable generation speeds.

   **Grouped serial-math replay (2026-12-29, not deployed).** Isolation showed the 62/64 mismatch was the batched prefill checker, not Q8 query quantization: default grouped missed at input 13, `--reference-prefill` missed at input 32, and serial-kernel exact replay matched 64/64. `--grouped-lookahead` now stages up to nine chronological rows and runs the same serial decode kernels. At 4,096 context both cold and warm first tokens were `248046`. Grouped passes matched 64/64 and 256/256. Timed 256-token means were serial 41.76 tok/s, grouped 51.93 tok/s, grouped + advance 59.09 tok/s (1.41×). The decode gate still does not count that speed: context 4,096 is below the live 110,080-token shape, the lookahead CLI cannot restore a live prefix, and production stays on worker `8afe7d80`.

   **Exact replay (2026-12-28, not deployed).** `--exact-lookahead -n 257` stages up to nine chronological rows, then runs the original serial decode kernels for every row of each layer. This preserves the serial reduction order and attention implementation rather than using the prefill GEMMs and flash attention. Both cold and warm first tokens were `248046`. Every measured pass matched all 256 serial predictions, including the partial last group.

   | Path | Timed passes (tok/s) | Mean | vs serial |
   |---|---|---:|---:|
   | Serial (3) | 38.25, 39.80, 38.52 | 38.86 | 1.00× |
   | Exact (8) | 39.57, 39.89 | 39.73 | 1.02× |
   | Exact + advance (9) | 48.72, 48.75 | 48.74 | 1.25× |

   Excludes warmup and route recording (7). Even with known continuations and routes, this implementation missed the 1.30× sustained gate. This checks greedy predictions on one synthetic continuation, not sampled output, state rollback or streaming. Source: `exact-lookahead-256-20261228-065552.log` under `/home/bot/asm-3x-oracle-logs` on the GPU host.

   **Causal prompt lookup (2026-12-28).** The instrumented CLI scores text prompts (`-p`, up to 2,048 output tokens) after serial generation. The predictor sees only the last 4,096 committed tokens, matches the longest previously seen suffix of length 2–8, and proposes up to eight following tokens. Each round accepts consecutive matches up to the first rejection plus one target token. The first output from prefill is already known; misses count as rounds. `--drafts 257` in the maintenance launcher uses only the instructions and input files from the held-out tasks, never expected answers.

   | Prompt | Rounds | Proposed | Accepted | Rows to verify | Tokens/round | CPU replay µs |
   |---|---:|---:|---:|---:|---:|---:|
   | Payment retry reasoning | 242 | 177 | 14 | 419 | 1.058 | 20.48 |
   | `held-jsx-angles` | 30 | 83 | 33 | 113 | 2.100 | 5.67 |
   | `held-multi-edit` JSON tool call | 44 | 105 | 28 | 149 | 1.636 | 7.82 |

   These are three single-prompt simulations, not live speedups. Across 316 rounds, the verifier would process 681 rows for 391 output tokens after prefill. CPU replay includes scoring but no GPU verification, route prediction or rollback. Do not promote this path. A faster exact verifier must cover rejected rows and state recovery before worker qualification.

5. **Tighter thinking budgets for faster perceived latency** *(optional, pending)*
   - Turns like `#4629` and `#4632` spent 95–98.5% of generated tokens in thinking (~165 s before the visible answer at 29.5 tok/s). Trimming thought loops improves time-to-answer without changing raw tok/s.

---

## Guardrails & Rejected Approaches

- **Stay on Q4_0:** Do not switch production to `--q2-gguf`.
- **No whole-slab or whole-layer pinning:** Host has ~62 GiB RAM vs ~63 GiB expert slab; earlier pins pushed the other GPU half to disk and regressed throughput.
- **No rejected ESPA/LUMI shortcuts:** No Q2 SSD cache, no speculative Q2 expert prefetch, no whole-layer expert loads, no dropping the weakest expert, and no KV shifting after trims.
- **Deploy gates:** Do not install a worker onto port 8080 unless token `248046`, GPU check, and official scorecard gates all pass.
