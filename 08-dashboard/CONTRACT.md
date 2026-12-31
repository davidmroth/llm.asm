# API and dashboard contract

The inference API owns the model, queue, and request history. The dashboard
owns pages, GPU sampling, request views, and the scorecard.

## API facts

`GET /telemetry` returns the live inference snapshot:

- `model`, `ready`, `context_limit`, `engine`
- `stats`, `queue`, `history`, `anchors`, `moe`

The API also keeps `GET /health`, `GET /ready`, `GET /metrics`, `GET /expert-cache`, and `GET /queue`.

`GET /decode-timing` summarizes where writing time went across the last 1,000
requests. Optional filters are `conversation_id`, `request`, `since`, and
`until` (Unix seconds). The response holds `summary`, `groups`, `per_gpu`,
`gpu_work`, `experts`, `breakdowns`, and `trend`. The API computes every
figure. Each history entry also carries the raw `decode_experts` and
`decode_timing` measurements. Each slice has a stable `id`. The dashboard
picks its display wording by `id` and falls back to the API's `label`.

`GET /prefill-timing` does the same for reading time, with the same filters
and response shape. Its `breakdowns.new_tokens` groups requests by the number
of newly read tokens, and `gpu_work` scales sampled layer passes up to the
whole request. History entries carry the raw `prefill_timing` measurement.

`GET /dashboard` and the other page URLs on the API redirect to the dashboard
origin. Dashboard data routes are not served by the API.

## Dashboard

The dashboard reads `/telemetry`, `/expert-cache`, `/decode-timing`, `/prefill-timing`, and `/metrics` from the API. It publishes:

- `/dashboard/data`
- `/dashboard/model/data`
- `/dashboard/expert-cache/data`
- `/dashboard/decode-timing/data` (forwards the same filters)
- `/dashboard/prefill-timing/data` (forwards the same filters)
- `/dashboard/metrics`
- `/dashboard/scorecard/*`

Scorecard runners post events to the dashboard, not the API. Set
`ASM_SCORECARD_URL` to the dashboard origin.

The dashboard composes `/dashboard/data` from `/telemetry` plus local GPU
readings. Request history stays in the API snapshot. Scorecard history
stays in the dashboard database.

`/dashboard/data` returns the complete snapshot by default. The pages ask for
a compact slice with `scope`:

- `scope=chrome`: header status and request counts.
- `scope=health`: summary cards and the newest 60 points of each trend.
- `scope=requests`: one page of `view.groups`. A group of several requests
  carries its averages; add `expand=<conversation id>` (repeatable) to include
  its newest requests, and `members=<1-1000>` to change how many (default 25).

Scoped responses carry an `ETag` and answer `304` to a matching
`If-None-Match`. Responses are gzip-compressed when the client accepts it.
