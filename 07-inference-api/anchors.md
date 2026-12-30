# Adaptive prefix anchors (working title)

Learn where computation branches without interpreting the prompt. A depth
is not an identity: a checkpoint belongs to the entire ordered token prefix.
The goal is lower first-output latency, not simply more cache hits.

## Motivation

Discovery logs from 2026-12-14 01:29:36 through 04:54:54 UTC recorded 189
worker inputs of at least 10,000 tokens. Of 25 GPU misses, 24 overlapped
earlier inputs in the 16-input window. Eligible overlap was 993,280 of
1,995,691 cold tokens (49.8%). Eleven misses aligned to 37,632 tokens,
four to 28,928. These are positions, not proof of shared identities.
Tool turns and retries are not independent conversations. The figures
measure opportunity, not restored state or elapsed time saved.

## Shadow discovery and chronological simulation

Enable `PREFIX_DISCOVERY=1 PREFIX_ANCHORS=1` on a trusted, single-model
worker. Each `prefix_anchors` stderr line carries JSON counts in tokens:

- `input`, `cached`: current prompt and actual GPU reuse.
- `overlap`: deepest matching eligible prefix in prior history.
- `fork`: deepest prefix where the current and a prior full next block differ.
- `armed`: deepest prefix that either forks on this input or already has two
  distinct full next blocks in prior history. Repeating a path alone cannot
  qualify it.
- `extra`: positive difference between armed depth and GPU reuse. This
  assumes an anchor were available; it is not a simulated restore hit.
- `simulated`: deepest matching capture from an earlier completed prefill.
- `simulated_extra`: tokens beyond actual GPU reuse that capture could
  replace. Use this rather than `extra` to evaluate the placement policy.
- `capture`: deepest armed boundary strictly beyond both GPU reuse and the
  simulated restore, recorded only after reaching decode. A cancelled
  prefill can supply branch evidence but never a capture.

For example, the first request that diverges from a prior continuation
establishes a fork and can capture it on that same completed prefill. The
next matching request can simulate a hit. Reports are emitted after
generation. This models one additional checkpoint per input against
observed GPU reuse, not transfer latency or actual GPU state.

Hash cumulative little-endian token IDs with BLAKE3 every 256 tokens,
reserving eight current tokens when scoring. Partial next blocks provide
no branch evidence. Keep up to 128 inputs (8 MiB maximum digest payload),
dropping expired records on load or the next observation. `PREFIX_RETENTION_HOURS`
defaults to six hours and sets the same lifetime for history, simulated
captures and disk checkpoints. Simulated captures expire independently
of the observation window. The disk store's fallback checkpoint on long
cold inputs is not a learned fork and does not affect these simulations.
No digests or token IDs are logged.
Cross-client overlap is
sensitive; do not enable on an untrusted shared service.

### Comparing placement policies

Each report scores three independent caches against the same observed GPU
reuse before writing new checkpoints. Each gets 524,288 token slots, charged
the full depth per checkpoint (no shared storage). All evict least recently
used entries first. Only hits beating GPU reuse refresh recency, not TTL.

| Placement | Best prior depth | Incremental reuse | Tokens written |
| --- | --- | --- | --- |
| Learned fork | `simulated` | `simulated_extra` | `capture` |
| Every 2,048 tokens crossed | `fixed` | `fixed_extra` | `fixed_written` |
| Last eligible boundary | `terminal` | `terminal_extra` | `terminal_written` |

Filter to `completed=true` (prefill reached decode), sum each incremental
reuse column separately and divide by total `input - cached` for the same
records. Compare writes alongside recovery: fixed placement may write and
evict many snapshots in one pass. Do not add policies together. These are
token proxies, not byte budgets, measured latency or actual restores.

### Optional restart persistence

Set `PREFIX_ANCHOR_DIR` to an existing private directory dedicated to one
trust domain and configuration, with one writer. Otherwise restart clears
history. A versioned filename hashes canonical model and PLE paths, sizes
and modification times, plus the quantization flag. Replacing the worker
binary keeps the same history. This isolates typical weight changes but
is not content verification and must never authorize a real restore.
On upgrade, a missing current file is filled once from the previous
worker-inclusive snapshot for the same launch command. Snapshots contain
timestamps, prefix digests and simulated capture depths, not raw prompts
or tensors. Treat them as sensitive.

Startup rejects unreadable or malformed snapshots. After each request a
private temporary MessagePack snapshot replaces the prior file atomically.
This adds synchronous disk work between requests. Runtime write errors go
to stderr; in-memory scoring continues. Expiry is lazy, not a deletion timer:
remove obsolete release files manually when their workers are stopped.

## Next milestones

1. Add content-verified model and execution identities before real restores.
   Never restore from a hash alone.
2. Replace token proxies with measured costs and compare terminal LRU, periodic and
   adaptive placement under equal byte budgets against GPU-only and cold
   baselines. Keep an offline oracle separate. Show measured versus
   simulated reuse separately on the dashboard.
3. Measure bytes and transfer time for attention chunks, recurrent state,
   convolution buffers, index tails and prior tokens. Verify exact prefix
   IDs and compare restarted output with cold execution before enabling
   disk reuse. Retain the existing GPU fast path.
4. Select checkpoints by avoided prefill minus read, transfer, restore
   and replay costs. Promote valuable captures, expire idle branches and
   enforce a hard disk budget without deleting shared or in-use state.
   Measure first-output p50/p95/p99, discovery overhead, bytes read/written
   and net GPU seconds saved per GiB-hour. Tune TTL from observed reuse.
