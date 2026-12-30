# Local inference API

Flash Next chat (both context sizes) defaults to `medium`. It supports
`off`, `low`, `medium` and `xhigh`. `enable_thinking: true` selects
`medium` unless another enabled effort is supplied. Send `enable_thinking: false`
or `reasoning_effort: "off"` to disable thinking. Return assistant
`reasoning_content` separately from `content` on subsequent turns.
Flash Next omits that prior reasoning from the next prompt, including
during the current tool sequence. `preserve_thinking` is accepted for
compatibility and does not restore it.

Qwen4 chat accepts `"reasoning_effort": "off"` (default), `"low"`, `"high"`
or `"xhigh"`. The legacy `enable_thinking` boolean maps true to high and
false to off. If both fields are sent they must agree on whether thinking
is enabled. Use one field per request. Read `message.content` (SSE: `delta.content`)
for answers and keep `reasoning_content` separate from display.
If a client echoes `reasoning_content` on a prior message, Qwen4 accepts
and discards it without adding it to the prompt or tool arguments.
No `<final>` wrapper is required. Reasoning shares the generation budget and
is capped by effort (`low`: 2048, `medium`/`high`: 8192, `xhigh`: 24576 tokens,
reserving up to 2048 tokens or one quarter of smaller limits for the answer
when `max_tokens >= 3`), forcing Qwen's wrap-up sentence and then `</think>`
when the cap is reached so the model can emit its answer or tool call. If the
model opens `<think>` again after that forced close, the same budget re-arms
and can force another wrap-up. Each tool round gets that same per-call
thinking budget, so the next round can think about the latest tool result.
When a single request's own thinking budget is 0, that round starts with
thinking closed and does not inject the wrap-up sentence. Wrap-up still fires
if that round opens `<think>` again. When
function tools are enabled, a `<tool_call>` control token emitted before
`</think>` implicitly closes the thinking block and parses the tool call.
Qwen chat completions without a nonblank answer or tool call produce HTTP
502 or an SSE error, even with thinking disabled. When tools are offered, a
length-capped reply with visible text and no tool call is also HTTP 502.

The optional Rust server handles HTTP and scheduling. The separate Linux
assembly worker loads Qwen4 once and processes one conversation at a time.
The CLI does not depend on either server component.

Qwen4 prefill and decoding use precomputed FP64 rotary frequencies for
64 rotary dimensions and theta 10,000,000. Both reduce angles modulo
2*pi before FP32 sine and cosine to preserve precision at long positions.
Other configurations compute frequencies from the model parameters.
Rebuild the worker to pick up these embedded PTX changes; no weight
re-export or API configuration change is needed.

### Flash Next vision (262K and 512K)

From this directory, with `M` the absolute Flash Next `.asmbin` path and
`CHECKPOINT` the original Qwen3.8-Flash-Next safetensors directory:

```sh
engine=../06a-qwen3.8-flash-next-cuda
make -C "$engine" vision worker
python3 "$engine/export_flash_next.py" --vision-only --model-dir "$CHECKPOINT" --out "$M"
export FLASH_NEXT_VISION_BIN="$PWD/$engine/build/flash-next-vision"
export FLASH_NEXT_VISION_WEIGHTS="$M.vision.bin"
```

Start the API normally with `--q2-gguf` or `--q2-gguf-512k`. Leave both
variables unset for text-only mode. Flash Next needs its own encoder and
weights, not Qwen4's. Check `/v1/models` for `input_modalities: ["text","image"]`.
The deployment script packages the encoder; persist both exports in the launcher
to opt in. Use an unquoted path ending in `/flash-next-vision` for automatic
release path updates.

On shared GPUs, `VISION_CUDA_VISIBLE_DEVICES` overrides GPU visibility only
for the encoder. `VISION_MAX_PIXELS` limits each resized image (65536 to
16777216, default 16777216). For example, use 2097152 to bound encoder scratch
memory to about 207 MiB in addition to weights and driver overhead.

### Qwen4 vision

Build the optional NASM/PTX encoder and worker with
`make -C ../06-qwen4-cuda vision worker` on Linux with the NVIDIA driver.
No CUDA compiler or cuBLAS is required.
To prepare FP16 vision weights from the original sharded checkpoint,
run `python3 ../06-qwen4-cuda/export_qwen4.py --vision-only --model-dir "$CHECKPOINT" --out "$M"`
with NumPy installed. This writes `$M.vision.bin` in safetensors format without
changing the decoder or PLE files. To enable images on the real backend,
set both `QWEN4_VISION_BIN` (path to the vision encoder executable) and
`QWEN4_VISION_WEIGHTS="$M.vision.bin"` in the server environment. Leave
both unset for text-only operation. A partial configuration fails startup.

With an absolute model path in `M`, run the RGB recognition smoke test before
starting the server:
`(cd ../06-qwen4-cuda && python3 test_vision_worker.py "$M" "$M.vision.bin")`.

From this directory with a Rust 2024 toolchain:

```sh
cargo test --locked
BIND_ADDR=127.0.0.1 cargo run --locked -- --mock
```

Mock mode advertises `mock` and uses a separate plain-text adapter. It
returns canned text, not model predictions, and rejects function tools.
For inference, stop the mock and run on the Linux CUDA host with the
Qwen4 build prerequisites, weights and matching PLE file:

```sh
make -C ../06-qwen4-cuda worker
cargo build --release --locked
M="$HOME/models/qwen4-35b-a3b-q4_0.asmbin"
CUDA_VISIBLE_DEVICES=0 ./target/release/inference-api \
  ../06-qwen4-cuda/build/qwen4-worker "$M" "$M.ple.bin"
```

Defaults to `BIND_ADDR=0.0.0.0`, `PORT=8080` and no authentication.
Restrict access to a trusted network: anyone who can reach the server can
submit work and cancel requests. To require authentication on all routes,
set `API_KEY` before startup and send `Authorization: Bearer <key>`.
Unset it to disable authentication; an empty value is invalid.
The Python SDK needs a placeholder key even when authentication is off.

Chat and text completions include a top-level `timings` object, on the
`finish_reason` chunk for streams (independent of `include_usage`).
`prompt_n` excludes `cache_n` reused tokens; `prompt_ms` includes worker
setup through the first token. `predicted_n` and `predicted_ms` measure
decode after that token. `prompt_per_second` and `predicted_per_second`
are tokens/s (null for zero duration). These totals include tool retries.
`ttft_ms` measures queue entry to first output text or tool call, including
queue wait and buffering, or null if no output was emitted.

```sh
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"What is 6 times 7?"}],"stream":true}'
```

```python
import os
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key=os.getenv("API_KEY", "local"),
                timeout=None, max_retries=0)
reply = client.chat.completions.create(
    model="qwen4-35b-a3b", messages=[{"role":"user","content":"Hello"}])
print(reply.choices[0].message.content)
```

Use Chat Completions, not Responses. Send the complete history each turn.
`GET /v1/models` and `GET /v1/models/{name}` extend OpenAI model metadata
for Qwen and its aliases with `context_window` (524288 combined tokens),
`max_output_tokens` (524287 theoretical ceiling before prompt accounting)
and `recommended_output_tokens` (16384 for agent clients). These do not
override request defaults. Both backends also extend model metadata
with `input_modalities` and `output_modalities` (both `["text"]` by default)
and a `capabilities` object. Vision-enabled Qwen reports `vision: true`
and `input_modalities: ["text","image"]`. Both backends report
`streaming: true`, and `conversation_id: true`. `tool_calling` is true for
Qwen and false for the mock. `conversation_id` means this API accepts the
optional request field; it is not a conversation identifier.
Qwen4 advertises `reasoning: true`, `reasoning_efforts: ["off", "low", "high", "xhigh"]`
and `default_reasoning_effort: "off"` under `capabilities`. Populate the
reasoning menu from this list and send the selected `reasoning_effort`
on chat requests. Default omits the field. The mock reports `reasoning: false`.
For pickers that group model IDs by suffix, discovery also lists chat aliases
`qwen4-35b-a3b-{none,low,high,xhigh}` or
`qwen3.8-flash-next-{none,low,medium,xhigh}`. They share one worker. `none` means
off; the base ID remains the default. Send the selected alias as `model`
without a conflicting `reasoning_effort` or `enable_thinking`.

When vision is enabled, user and tool messages can interleave text and images
in `/v1/chat/completions`, including across turns. Example message:

```json
{"role":"user","content":[
  {"type":"image_url","image_url":{"url":"data:image/png;base64,REPLACE_WITH_BASE64"}},
  {"type":"text","text":"Describe this screenshot."}
]}
```

Only inline PNG, JPEG and WebP are accepted; the server never fetches URLs.
The 5 MiB body limit includes base64. Send at most eight images per request.
Each source is limited to 65,536 pixels per side, 67,108,864 pixels in total,
200:1 aspect ratio and decoder allocation limits. Images are resized to
multiples of 32 targeting 65,536–16,777,216 pixels. Combined resized images
must fit 16,384 visual tokens (one per 32×32 region). RGB buffers count
toward queue memory. Image requests bypass prefix reuse and discovery history.

Text and function tools (`tool_choice` auto or none) are supported. Validate
arguments and authorize calls in the client; the server never executes them.
Append the assistant message and a tool message with the matching
`tool_call_id` and result for each call. Tool formatting is experimental,
not schema-constrained. Streaming buffers tool calls until complete.
Both profiles sort tool declarations by name for stable prompt prefixes and
render parallel results in call order. Native XML parameters with explicit
`integer`, `number`, `boolean`, `object`, `array` or `null` property types
must contain matching JSON. Strings and unspecified types stay literal.
For both XML and JSON calls, a string containing a complete JSON array or
object is decoded once when the declared type requires that container.
Both paths check explicit primitive and container types, required fields,
closed objects (`additionalProperties: false`), array items, `minItems` and
`minLength`. This is not full JSON Schema validation. File `write` tools
declaring a path also reject blank paths and some visibly cut-off TypeScript
`implements` clauses. A well-formed string can still be incomplete source;
clients should validate proposed edits before replacing files.
Balanced parameter examples inside source text
are preserved. Whitespace around names and `<parameter name="key">` are
accepted in native function calls, but duplicate keys,
incomplete values and undeclared calls are rejected.

For a controlled reproduction only, set `ASM_TRACE_CONVERSATION` to the exact
request `conversation_id` and `ASM_TOOL_TRACE_DIR` to an existing private
directory. Both settings are required. Leave them unset for normal serving:
untraced requests do not ask the worker for token IDs, copy sampling scores,
or write dump files. When tracing is on, the worker sends one extra token-ID
frame per generated token, and the dump records sampling settings, the replay
seed, prompt length, and reused cache depth. Set `ASM_TRACE_SCORES=1` only
when those dumps also need top-K scores: that flag keeps the first 32 sampled
steps after wrap-up and the last 64 sampled steps. Score capture stays off
unless that flag is `1`. Each completed tool pass writes a private file with
the request ID, retry and length flags, generated token count, base64 worker
bytes starting at the tool marker, parser input (including any forced retry
prefix), and parsed calls before HTTP formatting or rejection reason.
The trace contains sensitive arguments; limit access and delete it after use.
Nothing is captured retroactively or on the client side.
Flash Next combines the initial system message with native reasoning and
tool instructions. Consecutive tool results form one user turn in call order.
To compare framed token IDs against the native template, install Python
`tokenizers` and `jinja2` and run from this directory:

```sh
FLASH_NEXT_TOKENIZER_DIR=/path/to/Qwen3.8-Flash-Next cargo test flash_next_tokenizer_parity -- --ignored
```

Qwen4 chat uses the [Qwen4 compatibility template](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/tokenizer-compat/chat_template.jinja)
as its framing reference: explicit off/high effort, assistant thinking tags
and dedicated tool turns in call order. Native parameter tags contain JSON
for non-string history values. Unsafe tag delimiters retain the JSON fallback.
The worker stops early when the first
native function name can no longer match any declared tool. This is an
incremental check, not a token mask or full JSON Schema enforcement.
Malformed tagged calls and bare JSON call objects can trigger one correction
with a forced opening prefix. The correction stays on the original ticket,
uses only the remaining generation budget and counts both passes in usage.
Truncation is not retried. A failed correction produces an error rather than
an executable call. Always check tool names, types and permissions client-side.

Raw text: POST `/v1/completions` with a string `prompt` instead of messages.
Both endpoints support streaming and `stream_options.include_usage`.
Qwen thinking requests default to `temperature: 1.0`, `top_k: 20`,
`top_p: 0.95` per the [model configuration](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/generation_config.json).
Non-thinking and raw requests remain greedy unless a positive temperature
is supplied (then defaults are `top_k: 20`, `top_p: 0.8`). Set
`temperature: 0` or `top_k: 1` for greedy generation regardless of effort.
Temperature accepts 0–2, top_k 1–256, top_p (0,1], and n must be 1.
Sampling applies temperature and nucleus truncation within the top K.
Optional unsigned 64-bit `seed` reproduces draws for identical logits;
otherwise each request draws fresh entropy. No repetition penalties.
Rebuild and deploy the worker and API together.
Default output limit 1024 with thinking off, 8192 with thinking enabled.
Explicit `max_tokens` or `max_completion_tokens` overrides either default.
Context: 524288 tokens including output budget. HTTP body: 5 MiB;
framed prompt: 4 MiB. Unsupported request fields may be rejected.

## Waiting and cancellation

Accepted requests wait in memory in arrival order without a queue or
generation deadline. Defaults: `QUEUE_CAPACITY=256` pending requests and
`QUEUE_BYTES=4294967296` bytes of pending framed inputs, not a process
memory limit. Full queues reject new submissions with 429. Streaming sends
idle comments every 15 seconds. Set client and proxy timeouts accordingly.
An output channel blocked for 30 seconds releases the worker.

GET `/queue` lists active and pending IDs, not prompt contents. GET
`/queue/{id}` shows status or position. DELETE the same URL to cancel.
Streaming headers include `x-request-id` immediately; non-streaming headers
arrive with the result. Disconnecting cancels work. Active cancellation
takes effect at a chunk or token boundary. A worker failure can fail the
active request; pending jobs wait for restart. SIGINT/SIGTERM drain requests.
Server crashes lose the queue. No disk persistence or resume.

GET `/health`, `/ready`, `/metrics`, `/v1/models`, `/v1/models/{name}` and
`/openapi.json` provide health, readiness, counters, discovery and a basic
route specification. `MOCK_DELAY_MS` controls mock delay per fragment.

## Prefix reuse and telemetry

Open the standalone dashboard on port 8081, for example
`http://ai.home.arpa:8081/dashboard`. Related pages live under that path:
`/dashboard/requests`, `/dashboard/model`, `/dashboard/metrics`, and
`/dashboard/scorecard`. The API publishes inference facts at `/telemetry`
and redirects the old page URLs to port 8081. Dashboard views, GPU
readings, and the scorecard live on the dashboard service.
The scorecard is the official test suite. Every test must be published
there as its own named row. See `eval/QUALITY.md`.
Expand a finished request to see when it entered the queue in your browser's
time zone. `history[].queued_at_s` is the same Unix timestamp in seconds as
the completion's `created` field. Older records show “Not recorded”.
Expand a Qwen chat row for thinking time (from the first reasoning frame),
budget use, non-thinking generation (including tool syntax and retries),
and time from enqueue to the first nonblank answer or complete tool call.
Token counts exclude thinking delimiters. A limit reached inside a thinking
block is flagged separately. History stores metrics, not reasoning text.
Both completion endpoints accept an optional top-level `conversation_id`
(nonblank string, at most 128 characters, no control characters). Send the
same ID on every turn, retry, tool continuation, and compaction request.
Clients send it only to servers that advertise `capabilities.conversation_id`.
The ID is saved with finished job metrics and shown as plain text with a Copy
button. Tap the ID to expand the row, then choose Open conversation to visit MobileCode.
Use an opaque ID, never a secret. Omit it or send `null` for numeric labels.
Numeric request IDs still identify individual jobs for cancellation.

Open `/dashboard/requests` for the last 1,000 finished jobs. Inference health links there
instead of listing them, and that page polls the dashboard `/dashboard/data` every two seconds,
loading 12 groups per page on demand. Requests that share a conversation ID are
one collapsed group; a request with no conversation ID is its own group, labeled
by the numeric request ID. Expand a group to see its average prefill, decode,
and first-token times, plus each request's reuse, prefill, decode, and output.
The latest All page also shows the active generation as a placeholder row until
its completed metrics are available; it is not included in the finished-job
counts. The dashboard serves `/dashboard/data?page=1&filter=all` from API
`/telemetry`.
Filters (`all`, `hits`, `cold`, `tools`, `issues`) apply before grouping.
`history` and `view.requests` contain the requests in that page's groups;
`view.group_count` is the number of groups after the filter. Charts and filter
counts use the full retained window. Both routes use the same
optional bearer authentication as the API. No external assets or analytics.
GPU data requires `nvidia-smi` on the dashboard host. `gpus` and `view.gpus` list
the configured devices, labeled by physical GPU index; `gpu` and
`view.gpu` retain the first reading for older clients. GPU active time is the
fraction of the sample interval with a kernel running on that device, **not**
percent of peak arithmetic throughput or per-process occupancy. VRAM used is
allocated capacity, not bandwidth. Unavailable values show a dash.

The dashboard identifies the **worker**, not the API checkout. `deploy.sh`
writes `<worker>.release.json` alongside each immutable worker before the
switch. The `engine` header tag shows its Git revision and UTC release date;
hover for the full worker SHA-256 and timestamp. For direct installs, a
manifest may omit `commit` and supply only `sha256` (lowercase hex) and
`deployed_at_s` (Unix seconds). Missing or mismatched metadata falls back
to the worker SHA-256 without guessing a date or commit. The API reads this
identity once at startup; deploy into a fresh directory and restart the API
when changing workers. Mock mode has no worker tag.

SQLite stores the last 1,000 finished jobs' metrics, cumulative counters and
anchor comparisons in `dashboard.sqlite` (`dashboard-mock.sqlite` for mock)
in the working directory. Set `DASHBOARD_DB` to a stable writable path per
server instance, or `:memory:` for temporary runs. No prompts, responses,
queued jobs or live GPU readings are saved. Startup fails if the database
cannot be opened or decoded; later write failures are logged.

Prefill speed counts uncached tokens through the worker's first generated
token, including setup. Generation speed measures subsequent tokens only.
Each chart headline shows its latest available sample, normalized as a
percentage or relative delta with exact raw counts on hover or row expansion.
Estimated savings
use the recent cold prefill rate for prompts of at least 1,024 tokens;
they are not measured time savings. Tool formatting counts validated
batches versus terminal parsing errors, not client-side execution results.

For text-only `qwen3.8-flash-next`, run `inference-api WORKER MODEL PLE --q2-gguf GGUF`
with the Flash-Next worker and first Q2 shard (262144 tokens). Substitute
`--q2-gguf-512k` for experimental 524288-token NTK scaling. Use
`inference-api WORKER MODEL PLE --dual-gpu` for host-cached Q4_0 experts at
524288 tokens; that mode passes `--dual-gpu` to the worker and does not take a
GGUF shard. Anchor histories and disk snapshots distinguish the shard, the
scaling mode, and the Q4 flag.

The Qwen worker retains one in-memory checkpoint, shared by all clients.
Send the full history each time. It compares token IDs exactly through the
checkpoint, not just text or a hash. The checkpoint is the last 256-token
boundary leaving at least eight prompt tokens for the mutable suffix.
Prompts under 264 tokens, earlier edits or another unrelated conversation
reset it. A longer matching turn can advance it. A restart discards it.
Tokenization still runs; only the matched GPU prefill work is skipped.
The worker reuses attention rows in place and saves the recurrent state,
convolution buffers, index tails and two previous token IDs.

Set `PREFIX_DISCOVERY=1` at API startup with a rebuilt worker to log overlap
to stderr without changing GPU checkpoint selection. Use only with trusted
clients: the API retains the last 16 accepted worker inputs across clients
in RAM (up to 32 MiB, cleared on worker restart). No tokens are logged.
This requires prefix caching and adds socket traffic and comparison time.

On zero worker reuse, `prefix_miss` compares with the immediately preceding
discovery input (not necessarily the same conversation), before any disk
restore. `common_tokens` is the zero-based first differing offset for
`divergence=token`, the shorter length for `length`, or the full length
for `identical`. No token values or prompt text are included.

`common` is the longest exact token prefix with any retained input.
`boundary` rounds that overlap down to 256 tokens after reserving eight
current input tokens; `extra` is potential reuse beyond actual `cached`
tokens, not a measured saving. `forks` lists first differing token offsets
in history order, excluding identical inputs and pure extensions. Repeated
offsets suggest snapshot locations; run separate fresh chats to avoid
counting retries or tool turns as independent sessions. Discovery alone does not persist KV.

Set `PREFIX_ANCHORS=1` alongside `PREFIX_DISCOVERY=1` for optional
[adaptive prefix anchor telemetry](./anchors.md). Set `PREFIX_ANCHOR_DIR`
to an existing private directory to persist the bounded fingerprint history
across restarts. History is keyed on the model weights and quantization, so
a same-model worker rebuild keeps learned forks. The first observed fork
arms a checkpoint that the same completed prefill can capture. Without the
directory, history stays in memory. Neither mode stores KV. After the first simulation
report, the Cache Intelligence tab compares adaptive, fixed and terminal LRU policies.
The recovery chart and fork depth bars cover up to 60 completed prefills.
The trend compares the last ten with the previous ten in percentage points.
Expand the inventory for remaining TTL and lifetime simulated recovery per
checkpoint. Inventory can survive restarts; session counters do not.
Recovery and simulated write volume both use total uncached input tokens
as the denominator. Hover or show raw values for exact counts. Totals cover
completed prefills since API startup, including separate correction passes.

The CUDA worker sums prefill expert contributions in router rank order,
independent of GPU scheduling. It reuses projection scratch space for
`batch * top_k * hidden` FP32 values. Rebuild the worker to pick up this
change; no API or model format changes are required.

### Experimental disk checkpoints (text only)

For an isolated CUDA test, rebuild both binaries, create a dedicated empty
directory with mode 0700 and set `PREFIX_KV_DIR` to its absolute path with
`PREFIX_DISCOVERY=1 PREFIX_ANCHORS=1`. Leave it unset in production until
output equivalence and latency have been verified. Use one writer and one
trusted client domain. Files contain **plaintext token IDs and model state**.
Use encrypted storage. Startup records the weights and PLE path, size, and
modification time, plus the quantization flag, instead of hashing the full
files. Keep those weight files immutable. Replacing the worker binary does
not start a new checkpoint namespace. Restore still accepts checkpoints
written under the previous worker-inclusive identity.

`Q4S3` extends discovery: after token IDs the API sends armed and restore
depths. On a GPU miss the longest eligible exact prefix with a verified
checksum is restored. A cold text prompt with no match or learned fork
also arms a 32,768-token checkpoint if its terminal boundary is deeper.
This gives a long prompt a restart point before a later suffix edit; a
learned fork takes precedence. During prefill, frame `0xfffffffe` plus depth announces
a capture at a crossed armed or terminal boundary. For both directions the
worker specifies each byte count (up to 4 MiB), terminated by zero.
Images never participate. `prefix_checkpoint.rs` owns the disk store and
`Q4S3` wire choreography. It skips rewriting a fresh checkpoint whose prefix
and checksum already match, refreshes that file's expiry, suppresses duplicate
armed anchors before the worker streams them, and logs `prefix_disk` captures,
skips, and restores. The comparison tab still models the original GPU-only
baseline. Overview includes restored tokens. No simulated cache is used as
inference state.

This prototype performs synchronous full snapshots on the request path.
Allow 16 GiB total for terminal `.q4kv` and intermediate `.q4anchor` files
plus staging space for one more. Under pressure, up to half the budget
protects recent intermediate checkpoints from terminal churn. Other files
are evicted oldest first. Older releases do not manage `.q4anchor` files;
include them in cleanup when rolling back.

`PREFIX_RETENTION_HOURS` sets the lifetime for both the disk store and
anchor history (1–168 whole hours, default 6). Use `24` for overnight
resumes only where keeping plaintext prompt tokens that long is acceptable.
Expiration is checked at startup, lookup and publication, not while idle.
Disk errors can interrupt a request.

`prefix_disk` logs lookup/verification, restore transfer and snapshot
durations in microseconds. On measured completions, dashboard `/dashboard/data`
history includes `prefill_experts` with both GPUs' read-only totals:
`stages` in nanoseconds (estimated drive stall, CPU staging, upload, routed
math, peer wait), route counts, uploads, bytes and faults. These overlap
and cannot be summed to infer wall time. Unmeasured rows may omit the
field or return null. Compare `prefill_us` against like-for-like prompts:
the synthetic Q4D3 benchmark omits Q4S3 transfers and repeats 1,000 IDs.

Before relying on it, compare deterministic outputs with disk disabled,
then enabled, after worker restart, and after a changed suffix. Check that
`prefix_disk restored=` appears only for matching eligible text prefixes.

Use `PREFIX_CACHE=0` at API startup to bypass reuse, for example when clients
should not be able to infer shared prefixes from timing or cached counts.
This does not release the worker's reserved checkpoint buffers. Rebuild
both the API and worker together. To test on an idle server:

```sh
python3 test_prefix.py http://127.0.0.1:8080/v1
```

`usage.prompt_tokens_details.cached_tokens` reports reuse, including in
the final streaming usage chunk when requested. GET `/metrics` exposes
process-local counters without request content. Compare two samples:

- Divide the increase in `inference_cached_tokens_total` by the increase
  in `inference_prompt_tokens_total` for the fraction of input reused.
- Divide the increase in `inference_first_output_ms_sum` by the increase
  in `inference_first_output_ms_count` for mean time from admission to
  first text or validated tool call, including queue wait, excluding network.
- Queue and worker times are cumulative milliseconds. Token counts cover
  completed generation passes, including corrections. `inference_finished`
  includes failed and cancelled active jobs, not just successful responses.
- `inference_http_4xx_total` counts client errors including rejected requests;
  stream errors after HTTP headers are not HTTP status errors.

Counters reset on restart. Nothing is exported to a monitoring service.

## Extension points

One model is selected per process. Pair a `model::Adapter` with a
`scheduler::Backend` at startup; no route or engine changes are required.
`prepare` returns the backend's opaque input bytes, output limit and enabled
function names. See `PlainText` and `Mock` for the minimal text-only pair.
For tool-capable models, `pending_call` identifies the byte offset and
whether the marker is complete. `parse_calls` validates buffered output.
Optionally implement `invalid_prefix` for early stopping and `correction`
to extend the input and return the forced output prefix for a second pass.
Backends emit text and a final token count or error via `Job::emit`, check
`cancelled` between steps, and can consult `invalid_prefix` after text.
The queue handles the retry and delivers validated calls to both HTTP modes.

The Qwen worker uses an inherited Unix socket on stdin/stdout. All words
are little-endian u32. Startup sends ASCII `Q4W4` and context capacity.
Send output limit (bit 31 disables reuse), then segments (byte count followed by text, or token ID
with bit 31 set), terminated by zero. For images set limit bits 30 and 31.
Use control IDs 248053 (vision start), 248056 (image pad, once per merged
row) and 248054 (vision end). After the terminator send the image count,
then for each image the merged height and width followed by their product
in rows of 2560 FP16 values for Flash Next or 2048 for Qwen4. The API starts
one encoder per image-bearing generation pass and waits for it to exit before
decoder prefill. Text-only requests do not load vision weights. The encoder receives the weights
path as its only argument, then resized width, height and packed RGB8 on
stdin for each image; stdout returns just those embedding rows.
Receive input token count (zero rejects).
For accepted inputs the next word is the number of reused tokens.
Discovery adds a `Q4D2` worker argument, replaces the startup magic with
`Q4D2`, and sends one u32 per input token after the reuse count.
Send 1 per greedy step, 1+K for sampling or 0 to cancel. For sampled
decode the worker sends `0xfffffffd` and K descending (f32 logit, u32 ID)
pairs. The API returns the zero-based selected rank before the normal reply.
Replies: `0xffffffff` for prefill progress,
`0xfffffffb` when the prompt is fully read and writing may begin,
`0xfffffffa` when the current grant is illegal for this phase,
zero for end, otherwise length plus one followed by token bytes. After the
last permitted token send cancel before the next request.
Forced tokens (`id | 0x80000000`) are legal only after ready-to-write.
A grant sent in the wrong phase ends that request. The worker stays up.
