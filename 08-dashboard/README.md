# Standalone dashboard

This folder serves the llm.asm dashboard without starting or restarting the
inference engine. The dashboard backend owns pages, GPU sampling, request
views, and the scorecard. Live inference facts come from the API contract in
[`CONTRACT.md`](CONTRACT.md).

```sh
cd 08-dashboard/backend
cargo build --release
ASSET_DIR=../public UPSTREAM=http://127.0.0.1:8080 PORT=8081 BIND_ADDR=0.0.0.0 \
  DASHBOARD_DB=/tmp/llm-dashboard.sqlite GPU_COUNT=0 \
  ./target/release/llm-dashboard
```

Production listens on port 8081 and reads the API on 8080:

`http://ai.home.arpa:8081/dashboard`

The API on port 8080 publishes `/telemetry`, `/health`, `/ready`, `/metrics`,
and `/queue`. Dashboard JSON routes live on the dashboard. Restarting this
dashboard does not unload the GPU worker.

If the API requires a key, set `API_KEY` or `API_KEY_FILE`. The dashboard adds
`Authorization: Bearer …` on upstream calls.

Run the tests from this folder:

```sh
cd 08-dashboard/backend
cargo test
```

Browser-side loading tests:

```sh
node --test tests/loading.test.js
node tests/browser_loading.js   # needs the playwright package
node tests/browser_decode_timing.js
node tests/browser_prefill_timing.js
```
