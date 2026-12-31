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

5. **Move MobileCode's clock out of the system prompt** *(2026-12-30, on hold)*
   - MobileCode rewrites the `Local time` line in the system prompt on every user message. On `#5402`–`#5404` that was the only system-prompt change, and each turn re-prefilled about 15k tokens in 12–25 s.
   - In MobileCode, stamp the send time once on each user message, preferably as a field on the `MobileCode-Conversation` line, and keep earlier stamps unchanged. Keep the timezone and scheduling guidance in the system prompt.
   - Stamp every new turn, including scheduled wakes, and tell the model to use the newest stamp. Check that header parsers still work and that reminders use the current time.
   - Each existing chat pays one rebuild after the switch. Other system-prompt churn, such as the MindForge tool list toggling at token 36,638, still breaks reuse.
   - Fallback: rewrite the line in the inference API. That couples the API to MobileCode's wording. Do not reuse cached state after the changed clock.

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

## Next Up After the Prefill Speedup (2026-12-30)

Live results on `releases/prefill-speedup-1185da96` (API) and `releases/prefill-speedup-aac76fef` (worker), requests `#5445`–`#5477`: a cold 49,893-token prefill took 34.5 s, and short follow-ups averaged 2.8 s against 7.1 s earlier that day. Decode was about 95% of worker time, mostly reasoning. Items are in priority order.

1. **Fix the periodic checkpoint flush timer** *(deployed 2026-12-30)*
   - `settle_delta_plan` in `07-inference-api/src/prefix_checkpoint.rs` dropped the replaced in-memory terminal, and its successor started with a new `captured_at`. Steady follow-ups kept postponing the five-minute flush. Nothing was flushed from 11:33 to past 12:10 CST.
   - `07-inference-api/src/prefix_ram.rs` now tracks `dirty_since` separately from `captured_at`. A successor inherits the flush age of the unsaved entry it replaces, and `captured_at` remains the identity checked by `mark_clean`.

2. **Record where decode time goes** *(deployed 2026-12-30)*
   - `shared/cuda/decode_timing.c` charges all decode wall time to one of nine groups per GPU, counts actual disk reads, records expert capacity, and samples GPU work on 1 token in 32 (`ASM_DECODE_SAMPLE_EVERY`). The worker sends a `DEC1` report when started with `ASM_DECODE_TIMING_V1=1`.
   - Request history keeps that report and the older decode expert timings. `GET /decode-timing` summarizes them, and `/dashboard/model` shows them under "Where writing time goes".
   - `07-inference-api/eval/worker_decode_timing.py` generated 2,000 greedy tokens after a 79,093-token real chat (78,848 cached). Passes in off/on/on/off order took 48.11, 47.63, 47.37 and 46.76 s: 0.13% overhead, with identical output on every pass. Raw data: `/home/bot/asm-prefill-speedup/gates/timing.jsonl`.

   | Group | Warm ms/token | Warm share | Cold ms/token |
   |---|---:|---:|---:|
   | GPU doing math | 14.45 | 60.8% | 13.66 |
   | CPU loading experts | 3.71 | 15.6% | 5.79 |
   | CPU sending work to GPU | 2.50 | 10.5% | 2.62 |
   | CPU preparing disk reads | 1.95 | 8.2% | 41.52 |
   | Choosing the next token | 0.85 | 3.6% | 0.88 |
   | Handing tokens to the API | 0.27 | 1.1% | 0.24 |
   | Preparing the input | 0.02 | 0.1% | 0.81 |
   | Switching GPUs and other | <0.01 | <0.1% | <0.01 |
   | **Total** | **23.75** | | **65.5** |

   | Sampled GPU work (ms/token) | GPU 0 | GPU 1 |
   |---|---:|---:|
   | Running-summary attention (18 layers each) | 2.27 | 4.47 |
   | KV-cache attention (6 layers each) | 1.17 | 1.91 |
   | Choosing experts | 1.36 | 1.39 |
   | Routed experts | 1.15 | 1.14 |
   | Shared expert math | 0.58 | 0.63 |

   - Sampled spans include the hyper-connection mixing around each block and overlap CPU launch time.
   - The cold pass was the first reply after a restart and read 21.9 GB from disk. Warm passes read 11–56 MB.
   - GPU 0 held 5,482 experts (94.1% hits, 14.1 uploads/token) and GPU 1 held 6,899 (98.5% hits, 3.7 uploads/token).
   - Gates for API `e17a4777` and worker `df6ec203` passed: GPU check 4/4 (token `248046`, serial 1,857.75 and split 1,603.95 tok/s, without saved expert history), Quick cold 23/23, Quick warm 23/23, Greedy 23/23. Across those 124 replies `GET /decode-timing` attributed 25% of decode time to read-ahead bookkeeping and 1.7 ms/token to KV-cache attention, against 3.1 ms at 79K context.
   - Deployed as `releases/decode-timing-e17a4777` (API), `releases/decode-timing-df6ec203` (worker) and dashboard release `dashboard.pvakGUyQ` (relabeled in `dashboard.KSuj5iGn`). `run.previous` restores the `prefill-speedup` pair; the previous dashboard is `dashboard.DQldPn3h`.

   **Recommended next steps from this measurement:**
   - **Take decode read-ahead off the critical path.** Each layer ranks up to 64 guessed experts twice per token (`expert_ram_prefetch_ahead`, then `expert_ram_prefetch_layer`) and probes every page with `mincore` on the decode thread. Move that work to the background thread, drop the duplicate pass, and remember recently confirmed residents. This cannot change output. It is worth up to 8% warm and covers 63% of the cold pass, though some cold disk wait may move into expert loading.
   - **Keep GPU 1's layer state on GPU 1.** Its attention takes 2.9 ms longer per token (about 12%) while expert work matches GPU 0. The likely cause is that Q4 keeps all KV and recurrent state on GPU 0. The Q2 path in `memory_manager.asm` already splits it, but a comment there says splitting on Q4 changed the token, so find that cause first and require exact parity. Start with the recurrent state, which is small and holds 2.2 ms of the gap. Moving KV as well would also free expert capacity on GPU 0.

3. **Give GPU 0 more expert capacity** *(pending; lower priority after item 2)*
   - All expert management on GPU 0 is 2.8 ms/token (12%), so this has a low ceiling.
   - Q4 keeps all KV and recurrent state on GPU 0. On `#5477` that card made 58,004 of 70,544 decode uploads.
   - `worker_main.asm` reserves KV for 524,288 tokens, about 4 GB. The longest of the last 1,000 requests used about 124,000. Try 262,144 tokens, which frees room for roughly 700 experts, and update the matching limit in `07-inference-api/src/qwen.rs`.
   - Also try moving the fixed 24/24 layer split in `engine.asm` so GPU 1 owns more layers. Expect a modest gain, and require exact output parity.

4. **Resume speculative decoding** *(pending)*
   - Continue the batched-checker work in item 4 under Decode Improvements. The exact checker reached only about 1.15× on live-length context with perfect guesses, so a faster exact checker comes before any learned guesser.

Deferred: more host RAM and further prefill work. A 10-second decode sample read only 44 MB from disk, and prefill is about 5% of worker time.

---

## Faster GPU Math (2026-12-30) — deployed

Bit-exact decode speedups for dual-GPU, host-cached Q4_0. `shared/cuda/gpu_math.c` wires them into the serial decode path. `ASM_GPU_MATH=none` turns them off, `ASM_GPU_MATH=-mixer` turns one off, and `ASM_GPU_MATH=profile=16 ASM_KERNEL_PROFILE=file` records per-kernel timing. `ASM_GPU_MATH_FILE` is reread for every reply so one process can compare settings.

### Per-kernel profile before tuning

Milliseconds per token at 79,093 tokens of context. Per-launch events add overhead, so the 21.4 ms total is above the 16.3 ms measured by the coarser spans. 1,794 launches per token.

| Kernel | GPU 0 | GPU 1 | Total | Launches |
|---|---:|---:|---:|---:|
| `gemv_q4_0_dp4a` | 2.19 | 1.68 | 3.88 | 267 |
| `gemv_f32` | 1.69 | 1.58 | 3.27 | 264 |
| `deltanet_step` | 0.38 | 2.35 | 2.73 | 36 |
| `quantize_q8_0` | 1.07 | 1.09 | 2.16 | 436 |
| `gemv_q4_0_moe_gate_up_dp4a` | 0.65 | 0.63 | 1.27 | 48 |
| `rmsnorm_zero_centered` | 0.52 | 0.60 | 1.12 | 112 |
| `hc_down_silu_dp4a` | 0.46 | 0.44 | 0.91 | 97 |
| `hc_up_mix_dp4a` | 0.44 | 0.39 | 0.83 | 97 |
| `qsa_score_groups` | 0.13 | 0.67 | 0.81 | 12 |
| `gemv_q4_0_moe_down_dp4a` | 0.40 | 0.39 | 0.78 | 48 |
| `gqa_q4_sparse_splitk` | 0.28 | 0.41 | 0.69 | 12 |
| `hc_inject_streams` | 0.24 | 0.38 | 0.62 | 96 |
| `moe_router_topk` | 0.25 | 0.22 | 0.48 | 48 |
| `conv1d_silu_step` | 0.11 | 0.28 | 0.40 | 37 |
| `qsa_topk_groups` | 0.19 | 0.18 | 0.36 | 12 |
| `swiglu_vec` | 0.11 | 0.11 | 0.22 | 48 |

### Speedups

Each was tried in off/on/on/off order with `07-inference-api/eval/worker_gpu_math.py`. Every candidate produced identical output. Savings are sampled GPU time per token.

| Setting | Change | Saved ms/token |
|---|---|---:|
| `local_state` | GPU 1 keeps its DeltaNet and convolution state in idle prefill scratch for the length of a reply (`recurrent_mirror.c`) | 2.01 |
| `local_residual` | GPU 1 works on a local copy of the residual | 0.23 |
| `project` | Projections of one input share a launch; the shared gate is projected beside the router | 0.62 |
| `mixer` | Injection, norm and quantization fuse; the injection projection runs with the down projection | 1.61 |
| `linear` | DeltaNet split over four warps per head; gated norm fused with quantization | 0.41 |
| `attention` | One warp per head on GPU 0, shared reads per KV head on GPU 1 | 0.25 |
| `shared` | SwiGLU fused with quantization, gated add fused into the next mixer | 0.16 |
| `router` | Top-10 selection in one warp | 0.10 |
| `argmax` | 1,024 threads with the original tie order (148 µs to 19 µs) | 0.13 |
| *(dropped)* | Unrolled routed-expert kernels | −0.01 |

- A second round (hoisting the shared gate, staging the 10,240-wide injection rows, and quantizing the mixer output in the same launch) saved a further 0.6 ms.
- The first attention version read the cache separately per head and was 0.7 ms slower on GPU 1. The Dec 20 note about split state changing output did not reproduce.
- Launches per token fell from 1,794 to 1,040. Expert capacity stayed at 5,482 and 6,899.
- The largest remaining gap is `fast_qsa_score` on GPU 1 (0.73 ms against 0.08 ms on GPU 0), which reads indexer keys across cards. That belongs to the saved plan's chat-memory step. Texture reads were not tried because this cost comes from cross-card reads.
- Kernels are generated by `shared/cuda/kernels/gen/build.py`. `shared/cuda/kernels/test_decode_fast.py` compares each with the reference bit for bit on five input profiles.

### Results

Within one process, off/on/on/off over 1,500 tokens each: **42.9 → 59.4 tok/s** (1.38×), sampled GPU time 16.1 → 10.2 ms. Tokens, top-8 scores and argmax output matched. Raw data: `/home/bot/asm-prefill-speedup/gates/gm/` on the GPU host.

Against the previous worker `df6ec203`, in old/new/new/old order with separate processes, 800 warmup tokens and 1,000 measured tokens each:

| Worker | Decode tok/s | Sampled GPU ms/token | Cold prefill | Cached prefill |
|---|---:|---:|---:|---:|
| `df6ec203` | 41.4 | 16.14 | 50.9 s | 1.13 s |
| `9239b1fb` | 56.1 | 10.24 | 49.4 s | 1.12 s |

- All four runs produced identical tokens, top-8 scores and argmax output. All 23 standalone kernel cases matched.
- Gates for worker `9239b1fb` passed: GPU check 4/4 (token `248046`, serial 1,841.60 and split 1,612.06 tok/s), Quick cold 23/23 in 171.9 s, Quick warm 23/23 in 98.5 s, Greedy 23/23. The previous worker took 180.5 s and 110.1 s on the Quick runs. Over the 124 gate replies decode averaged 50.7 tok/s against 38.4, and GPU wait fell from 11.7 to 6.6 ms/token.
- Deployed as `releases/gpu-math-9239b1fb` with the unchanged API `decode-timing-e17a4777`. `run.previous` restores worker `df6ec203`.

---

## Faster Prefill GPU Math (2026-12-30) — deployed

Bit-exact prefill speedups for dual-GPU, host-cached Q4_0, plus prefill timing. `shared/cuda/prefill_math.c` and `prefill_router.c` swap reference launches for generated kernels in `shared/cuda/kernels/prefill_fast.ptx`. Shapes the new kernels do not cover keep the reference. `ASM_PREFILL_MATH=none` turns them off, `ASM_PREFILL_MATH=-conv` turns one off, and `ASM_PREFILL_MATH=profile=1 ASM_PREFILL_PROFILE=file` records per-kernel timing. `ASM_PREFILL_MATH_FILE` is reread for every prefill grant.

### Prefill timing

- `shared/cuda/prefill_timing.c` charges prefill wall time to six groups per GPU, counts expert bytes and cache hits, and samples GPU work on 1 layer in 3 (`ASM_PREFILL_SAMPLE_EVERY`). The worker sends a `PRE1` report when started with `ASM_PREFILL_TIMING_V1=1`.
- Request history keeps the report. `GET /prefill-timing` summarizes it, and `/dashboard/model` now has Overview, Prefill and Decode tabs.
- Overhead in off/on/on/off order on 16,384 tokens was 0.4%, with identical output.

| Before tuning | 79,000-token cold prompt | 1,000-token follow-up at 78,848 |
|---|---:|---:|
| GPU math | 73.4% | 32.5% |
| Moving experts | 18.4% | 58.0% |
| Input | 3.3% | 0.9% |
| Disk | 2.5% | 3.2% |
| Bookkeeping | 2.3% | 5.4% |
| Expert bytes copied | 117 GB | 23 GB |
| Cache hit rate | 90.1% | 91.0% |

GPU work on the 79,000-token prompt: experts 23.3%, projections 23.1%, full attention 15.6% (9.2% on GPU 0, 21.4% on GPU 1), routing 13.5%, mixing 13.4%, linear attention 7.2%, shared expert 3.9%.

### Per-kernel profile

Milliseconds over a 32,768-token prompt. The total fell from 14,556 to 8,843 ms.

| Reference kernel | GPU 0 | GPU 1 | Before | After |
|---|---:|---:|---:|---:|
| `gemm_q4_0_tc` | 2,075 | 1,947 | 4,022 | 2,301 |
| `gemm_f32_batched` | 1,226 | 1,176 | 2,401 | 816 |
| `moe_gate_up_grouped_tc` | 1,095 | 998 | 2,093 | 1,570 |
| `gqa_flash_q4_sparse_tc` | 412 | 783 | 1,195 | 592 |
| `moe_down_grouped_tc` | 608 | 558 | 1,167 | 725 |
| `rmsnorm_zero_centered_batched` | 262 | 264 | 525 | 525 |
| `conv1d_silu_batched` | 272 | 250 | 522 | 126 |
| `deltanet_wy_recur_tc` | 193 | 187 | 380 | 406 |
| `hc_inject_streams_batched` | 183 | 195 | 379 | 378 |
| `hc_mix_streams_batched` | 168 | 168 | 336 | 336 |
| `qsa_indexer_prep_k_only` | 136 | 151 | 288 | 2 |
| `qsa_score_blocks_tc` | 28 | 256 | 284 | 39 |
| `sum_experts` | 103 | 103 | 205 | 205 |
| `deltanet_wy_prep` | 100 | 95 | 195 | 207 |

### Speedups

Each was tried in off/on/on/off order on 16,384 tokens with `07-inference-api/eval/worker_prefill_timing.py`, on top of those already kept. Every candidate produced identical output. Savings are the share of sampled GPU time.

| Setting | Change | GPU time saved |
|---|---|---:|
| `project` | 64×64 tiles with a double-buffered `cp.async` pipeline | 14.0% |
| `scores` | FP32 projections share 16×16 staged tiles and reduce with a scattering butterfly | 11.7% |
| `experts` | Pipelined expert projections with 128 weight rows per block | 9.5% |
| `attention` | Prefetched, swizzled flash attention on GPU 0; on GPU 1 all 12 heads of a KV group share one read | 5.9% |
| `select` | One block per indexer key group; each warp reuses 32 keys over eight query blocks | 3.0% |
| `conv` | Convolution split into 64-token spans | 2.2% |

- The first flash kernel halved GPU 0's time and was 14% slower on GPU 1, which reads the cache across cards. The shared form cut GPU 1 from 783 to 409 ms. It parks packed queries in its own output rows until the results replace them.
- `attention` was measured last and saved 7.5% after 61,440 cached tokens.
- Not attempted: `moe_bucket_tokens` (0.5%) and fusing the norm, mixing and injection kernels, which already run near memory bandwidth.
- `shared/cuda/kernels/test_prefill_fast.py` compares each routed case with the reference bit for bit.
- Within one process, 16,384 tokens after 61,440 cached went from 1,720 to 2,510 tok/s before the shared flash kernel was added. A 1,024-token follow-up there went from 1.89 to 1.71 s.

### Results

Against the previous worker `9239b1fb`, in old/new/new/old order with separate processes. `worker_snapshot_compare.py` read 65,536 real tokens, three follow-ups of 1,279 tokens and three restores; `compare_snapshot_trials.py` scored it. Raw data: `/home/bot/asm-prefill-speedup/gates/pfcmp/` and `gates/gm/t1`, `t2` on the GPU host.

| Worker | Cold prefill | Follow-up | Restored follow-up | 79K cold prefill | Decode compute ms/token |
|---|---:|---:|---:|---:|---:|
| `9239b1fb` | 42.1 s (1,557 tok/s) | 3.51 s | 3.55 s | 50.5 s (1,566 tok/s) | 11.45 |
| `21ba50ad` | 31.0 s (2,114 tok/s) | 3.31 s | 3.18 s | 34.6 s (2,288 tok/s) | 11.48 |

- Generated tokens and checkpoint digests matched in every run. Expert capacity stayed at 5,482 and 6,899.
- Decode wall speed was 47.5 against 46.1 tok/s with unchanged compute time. The two runs of the old worker differed by 3% themselves, and the 600-token warmup left both below the 56 tok/s measured with 800.
- A first comparison (`pfcmp/first/`) showed the same cold gain (43.2 → 32.3 s) and faster follow-ups, but restores took 9.3 s against 10.7 s. Its 300-token reset prompt made the worker resize its chunk and rebuild the expert cache twice, and the old worker alone ranged from 9.0 to 10.3 s. The harness now keeps the prompt length when it drops a prefix.
- Gates passed: GPU check 4/4 (token `248046`; the standalone CLI it runs does not use these kernels), Quick cold 23/23 in 166.1 s, Quick warm 23/23 in 92.9 s, Greedy 23/23. The previous worker took 171.9 s and 98.5 s on the Quick runs.
- Deployed as `releases/prefill-math-befc3060` (API), `releases/prefill-math-21ba50ad` (worker) and dashboard release `dashboard.3VUpqx0o`. `run.previous` restores API `e17a4777` and worker `9239b1fb`; the previous dashboard is `dashboard.KSuj5iGn`.

### For the next phase

After tuning, a 32,768-token prompt spends 66% of its time in GPU math and 28% moving experts. Routed experts (30%), projections (22%) and mixing (19%) lead the GPU work. On the short prompts of the quality gates, moving experts is 59% of prefill time. The locked-RAM and overlapped-transfer stages of the saved plan below target that share.

---

## Saved Plan: Bring Strata-style Speedups to the Engine (2026-12-30)

*(Saved for later.)* This is the full five-stage plan, kept here before the active plan was narrowed to GPU math. Its to-dos and locked decisions come first, followed by the original plan text.

### To-dos

1. Set up an exact-match comparison from a saved chat state and record the baseline *(pending)*
2. Move disk-read preparation to a background thread and run it once per layer *(pending)*
3. Find why split working memory changed output and move it onto the second GPU *(pending)*
4. Keep experts that aren't on the GPUs in locked RAM without duplicates *(pending)*
5. Overlap missing-expert transfers with GPU work and free room for more experts *(pending)*
6. Let the GPU look up its own experts and call the CPU only on a miss *(pending)*
7. Run each GPU's work as one prepared batch *(pending)*
8. Profile individual GPU steps and speed up the slowest without changing results *(pending)*
9. Run the usual quality gates and record results in the roadmap *(pending)*

### Locked decisions

- **Scope:** Fewer stops, better handling of missing experts, and faster GPU math.
- **Quality:** Stay on Q4_0 and keep output exactly the same. No looser rules.
- **Release:** Pause the live engine and deploy only when asked, after the usual gates pass.

#### Goal

Adopt three of Strata's techniques while keeping the engine's output exactly the same. Today the engine writes about 40 tokens a second. Strata wrote about 80 on this same server.

My rough target is **55–65 tokens a second**. That's an estimate. Reaching 80 under the exact-output rule isn't something I can promise.

#### What to expect

| Stage | Change | Time it targets per token | Effort |
|---|---|---:|---:|
| 1 | Move disk-read preparation into the background | 2–3.5 ms | 2–3 hours |
| 2 | Keep each GPU's working memory on that GPU | up to 2.8 ms | 4–8 hours |
| 3 | Keep missing experts locked in RAM and overlap their transfer | up to 3.7 ms | 6–10 hours |
| 4 | Let the GPU run without stopping for the CPU | 2.5 ms plus stalls | 10–16 hours |
| 5 | Speed up the slowest GPU math | part of about 11 ms | 8–14 hours |

The total is roughly **30–50 hours** of my working time. Each stage stands alone, so a finished stage can ship before the rest. A change that doesn't measurably help gets dropped.

#### One part I recommend leaving out

**Computing missing experts on the CPU.** The GPU uses its own approximate rounding for one step of expert math, and the CPU can't cheaply reproduce it bit for bit. The CPU version we tested on Dec 29 also took about 0.5 ms per expert, against about 0.14 ms to send one to the GPU, and its output differed. I'll keep that math on the GPU and overlap the transfer instead.

#### How the work changes

```mermaid
flowchart TD
  subgraph Now["Today, 48 times per token"]
    A["GPU picks experts"] --> B["GPU stops"]
    B --> C["CPU checks and copies experts"]
    C --> D["GPU runs experts"]
  end
  subgraph Next["Planned"]
    E["GPU picks experts"] --> F["GPU runs the experts it holds"]
    E -. "only if one is missing" .-> G["CPU sends it from locked RAM"]
    G --> H["GPU runs that expert"]
    F --> I["GPU combines results in the same order"]
    H --> I
  end
```

#### Stages

##### 1. Background disk-read preparation

The engine ranks up to 64 guessed experts twice per layer and checks every memory page on the main thread. A background thread will do this once and remember what it recently confirmed.

##### 2. Local working memory

The second GPU reads its working memory from the first. The Q2 mode already keeps it local. A code note says doing the same on Q4 changed the output, so I'll trace that layer by layer and fix the cause. The running summary moves first, then the chat memory. Checkpoints keep their current format.

##### 3. Locked RAM and overlapped transfers

- Store only the experts the GPUs don't hold, about 31 GiB, in locked RAM. The GPU copies straight from there and skips the extra CPU copy.
- When the GPU takes an expert, the one it drops goes back to that RAM slot, so nothing is stored twice.
- Start sending missing experts while the GPU works on the ones it has.
- Free GPU memory for more experts by trimming unused scratch space and checking whether the 512,000-token reservation can shrink.

Earlier attempts failed for known reasons. One locked 42 GiB that duplicated experts already on the GPUs, and another copied each expert twice. This design avoids both and always leaves at least 8 GiB of RAM free.

##### 4. No stop at every layer

The GPU gets its own directory of the experts it holds. It signals the CPU only when one is missing, and the CPU updates its usage records afterward. Each GPU's work then runs as one prepared batch (a CUDA graph). A Dec 22 attempt was slower because it still stopped at every layer, so removing that stop is the requirement here.

##### 5. Faster GPU math

I'll time each GPU step individually, then tune the slowest ones. Likely targets are the mixing step around each layer, expert selection, and attention. Every change keeps the same arithmetic in the same order and is checked bit for bit.

#### Keeping output identical

One catch: when reading a prompt, today's engine hands some lightly used missing experts to the CPU. Changing which experts sit on the GPU can therefore change the result of reading, even when writing is exact.

- Writing is compared from the same saved chat state, and every token and score must match.
- For stages that change GPU cache contents, I'll first compare with that CPU prompt path switched off in both engines, to prove the new code is exact.
- If the normal setup then differs only because of that existing path, I'll stop and show you before going further.

#### Testing and release

Each stage needs the live engine paused for about 20–40 minutes. I'll ask before each pause. Tests use the same 79,000-token real chat, run in both orders, and also check that reading prompts doesn't get slower. Releases go through the usual GPU check and quality tests, and only when you ask.

---

## Guardrails & Rejected Approaches

- **Stay on Q4_0:** Do not switch production to `--q2-gguf`.
- **No whole-slab or whole-layer pinning:** Host has ~62 GiB RAM vs ~63 GiB expert slab; earlier pins pushed the other GPU half to disk and regressed throughput.
- **No rejected ESPA/LUMI shortcuts:** No Q2 SSD cache, no speculative Q2 expert prefetch, no whole-layer expert loads, no dropping the weakest expert, and no KV shifting after trims.
- **Deploy gates:** Do not install a worker onto port 8080 unless token `248046`, GPU check, and official scorecard gates all pass.
