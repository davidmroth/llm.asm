# Local inference API

The optional Rust server handles HTTP and scheduling. The separate Linux
assembly worker loads Qwen4 once and processes one conversation at a time.
The CLI does not depend on either server component.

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
Text and function tools (`tool_choice` auto or none) are supported. Validate
arguments and authorize calls in the client; the server never executes them.
Append the assistant message and a tool message with the matching
`tool_call_id` and result for each call. Tool formatting is experimental,
not schema-constrained. Streaming buffers tool calls until complete.
Native Qwen parameter tags produce string arguments; JSON calls preserve types.
Qwen uses native function tags for instructions and string-valued history.
Typed history falls back to JSON. The worker stops early when the first
native function name can no longer match any declared tool. This is an
incremental check, not a token mask or full JSON Schema enforcement.
Malformed tagged calls and bare JSON call objects can trigger one correction
with a forced opening prefix. The correction stays on the original ticket,
uses only the remaining generation budget and counts both passes in usage.
Truncation is not retried. A failed correction produces an error rather than
an executable call. Always check tool names, types and permissions client-side.

Raw text: POST `/v1/completions` with a string `prompt` instead of messages.
Both endpoints support streaming and `stream_options.include_usage`.
Greedy only: omit sampling options or use temperature 0, top_p 1 and n 1.
Default output limit 1024 (`max_tokens` or `max_completion_tokens`).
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
are little-endian u32. Startup sends ASCII `Q4W1` and context capacity.
Send output limit, then segments (byte count followed by text, or token ID
with bit 31 set), terminated by zero. Receive input token count (zero rejects).
Send 1 per step or 0 to cancel. Replies: `0xffffffff` for prefill progress,
zero for end, otherwise length plus one followed by token bytes. After the
last permitted token send cancel before the next request.
