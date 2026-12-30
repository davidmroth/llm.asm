# API and dashboard contract

The inference API owns the model, queue, and request history. The dashboard
owns pages, GPU sampling, request views, and the scorecard.

## API facts

`GET /telemetry` returns the live inference snapshot:

- `model`, `ready`, `context_limit`, `engine`
- `stats`, `queue`, `history`, `anchors`, `moe`

The API also keeps `GET /health`, `GET /ready`, `GET /metrics`, `GET /expert-cache`, and `GET /queue`.

`GET /dashboard` and the other page URLs on the API redirect to the dashboard
origin. Dashboard data routes are not served by the API.

## Dashboard

The dashboard reads `/telemetry`, `/expert-cache`, and `/metrics` from the API. It publishes:

- `/dashboard/data`
- `/dashboard/model/data`
- `/dashboard/expert-cache/data`
- `/dashboard/metrics`
- `/dashboard/scorecard/*`

Scorecard runners post events to the dashboard, not the API. Set
`ASM_SCORECARD_URL` to the dashboard origin.

The dashboard composes `/dashboard/data` from `/telemetry` plus local GPU
readings. Request history stays in the API snapshot. Scorecard history
stays in the dashboard database.
