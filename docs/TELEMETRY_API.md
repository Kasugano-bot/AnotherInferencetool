# AnotherInferencetool HTTP / SSE Telemetry & Multimodal API Contract

This document defines the **canonical HTTP/JSON/SSE contract** shared by `@runtime-host` (`src/server/`) and `@webui` (`webui/`). Both sides MUST strictly adhere to these routes, field names, types, and SSE event names.

Default bind address: `http://0.0.0.0:8080`
CORS: Enabled for `GET, POST, OPTIONS` with `Access-Control-Allow-Origin: *` and `Access-Control-Allow-Headers: Content-Type, Authorization`.

---

## 1. Health Check

### `GET /health`

```json
{
  "status": "ok",
  "model": "Qwen/Qwen4-35B-A3B",
  "profile": "speed",
  "ready": true,
  "uptime_sec": 412.7
}
```

---

## 2. Real-Time Hardware & 3-Tier Memory Telemetry

### `GET /api/telemetry`

Returns a single `TelemetrySnapshot` JSON object matching `ait::telemetry_to_json()` in [`include/ait/telemetry.h`](../include/ait/telemetry.h):

```json
{
  "timestamp_ms": 1797943200123,
  "engine": {
    "model_id": "Qwen/Qwen4-35B-A3B",
    "profile": "speed",
    "kv_mode": "fp4-vram",
    "engram_mode": "ram-fp8",
    "mtp_steps": 3,
    "max_context": 262144,
    "max_batch_size": 4,
    "active_batch_size": 1,
    "p2p_enabled": false,
    "transport": "pinned_wc",
    "cuda_graph_active": true,
    "ready": true,
    "uptime_sec": 412.7,
    "active_requests": 1,
    "queued_requests": 0,
    "total_requests": 42
  },
  "gpus": [
    {
      "id": 0,
      "name": "NVIDIA GeForce RTX 3060",
      "pci_bus_id": "0000:08:00.0",
      "temp_c": 64.0,
      "fan_pct": 52.0,
      "power_w": 148.5,
      "power_limit_w": 170.0,
      "sm_clock_mhz": 1837,
      "mem_clock_mhz": 7501,
      "gpu_util_pct": 97.0,
      "mem_util_pct": 89.0,
      "vram_used_mb": 10240.0,
      "vram_usable_mb": 11930.0,
      "vram_total_mb": 12288.0,
      "pcie_tx_mbps": 1420.0,
      "pcie_rx_mbps": 1390.0,
      "pstate": "P0",
      "pcie_gen": 4,
      "pcie_width": 8,
      "throttle_reasons": [],
      "vram_breakdown": {
        "moe_mb": 7919.6,
        "dense_mb": 532.5,
        "lm_head_mb": 133.1,
        "mtp_mb": 225.3,
        "deltanet_state_mb": 30.0,
        "qsa_indexer_mb": 85.0,
        "hot_kv_mb": 716.8,
        "arena_mb": 600.0,
        "arena_peak_mb": 540.0
      }
    },
    {
      "id": 1,
      "name": "NVIDIA GeForce RTX 3060",
      "pci_bus_id": "0000:09:00.0",
      "temp_c": 62.0,
      "fan_pct": 48.0,
      "power_w": 144.2,
      "power_limit_w": 170.0,
      "sm_clock_mhz": 1822,
      "mem_clock_mhz": 7501,
      "gpu_util_pct": 96.0,
      "mem_util_pct": 88.0,
      "vram_used_mb": 10240.0,
      "vram_total_mb": 11930.0,
      "pcie_tx_mbps": 1390.0,
      "pcie_rx_mbps": 1420.0,
      "vram_breakdown": {
        "moe_mb": 7919.6,
        "dense_mb": 532.5,
        "lm_head_mb": 133.1,
        "mtp_mb": 225.3,
        "deltanet_state_mb": 30.0,
        "qsa_indexer_mb": 85.0,
        "hot_kv_mb": 716.8,
        "arena_mb": 600.0,
        "arena_peak_mb": 536.0
      }
    }
  ],
  "host": {
    "cpu_util_pct": 28.4,
    "cpu_threads_util_pct": [30.1, 25.4, 29.0, 27.8, 31.2, 26.5, 28.0, 29.4, 24.1, 27.9, 30.0, 28.6, 26.2, 29.1, 27.5, 28.8],
    "cpu_clock_mhz": 3600.0,
    "cpu_boost_enabled": false,
    "cpu_temp_c": 54.5,
    "load_avg": [1.82, 1.65, 1.41],
    "ram_used_mb": 29184.0,
    "ram_total_mb": 65536.0,
    "pinned_ram_mb": 25800.0,
    "swap_used_mb": 0.0,
    "swap_total_mb": 8192.0,
    "ram_breakdown": {
      "engram_mb": 20971.5,
      "embed_mb": 1044.5,
      "vit_mb": 921.6,
      "cold_kv_mb": 2744.3,
      "radix_l1_mb": 118.1
    },
    "nvme_temp_c": 41.0,
    "nvme_read_mbps": 42.5,
    "nvme_write_mbps": 8.2,
    "nvme_iops": 1850.0,
    "nvme_used_gb": 178.0,
    "nvme_total_gb": 1000.0,
    "io_uring_hit_rate": 0.96,
    "radix_l2_used_gb": 12.4,
    "radix_l2_max_gb": 256.0
  },
  "inference": {
    "decode_tps": 384.2,
    "raw_tps_no_mtp": 202.5,
    "aggregate_decode_tps": 384.2,
    "per_slot_decode_tps": 384.2,
    "prefill_tps": 9140.0,
    "last_ttft_ms": 224.0,
    "avg_ttft_ms": 310.5,
    "mtp_accept_rate": 0.74,
    "mtp_avg_accepted_tokens": 3.22,
    "mtp_speedup": 1.90,
    "allreduce_avg_us": 3.09,
    "active_context_len": 16384,
    "total_tokens_generated": 124850,
    "total_prompt_tokens": 412000
  },
  "tiers": {
    "qsa_hot_kv_hit_rate": 0.89,
    "qsa_miss_fetch_avg_us": 14.2,
    "engram_cache_hit_rate": 1.0,
    "engram_lookup_avg_us": 2.4,
    "radix_prefix_hit_rate": 0.65,
    "vit_last_encode_ms": 118.4,
    "vit_stream_h2d_ms": 37.6
  }
}
```

### `GET /api/telemetry/stream` (SSE)

- Content-Type: `text/event-stream; charset=utf-8`
- Cache-Control: `no-cache`
- Emits every `telemetry_interval_ms` (default `250ms`):

```text
event: telemetry
data: {"timestamp_ms":1797943200123,"engine":{...},"gpus":[...],"host":{...},"inference":{...},"tiers":{...}}

```

When a benchmark is active, also emits progress updates on the same stream:

```text
event: benchmark
data: {"run_id":"bench-1797943210","type":"decode","status":"running","progress_pct":45.0,...}

```

---

## 3. Built-In Benchmark Endpoints

### `POST /api/benchmark`

Request body:

```json
{
  "type": "decode",
  "prompt_len": 2048,
  "gen_len": 256,
  "profile": "speed",
  "mtp_steps": 3
}
```

Allowed `type` values:
- `"decode"` — Generation throughput for one request. Run separately with `mtp_steps: 0` to measure decoding without speculation.
- `"prefill"` — Cold prefill at the requested length. Skips prefix cache lookup and insertion even on repeated runs.
- `"needle_256k"` — 256K Needle-in-a-Haystack retrieval test with QSA Hot/Cold KV hit telemetry
- `"vision"` — Streaming BF16 Vision Tower encode latency (1080p image + 30s 2fps video)
- `"microbench"` — Dual-GPU PHB AllReduce RTT, GDDR6 bandwidth, Marlin W4A16/W8A16 kernel TFLOPS/BW, NVMe `io_uring` 4KB random read

The request defaults to the server's configured MTP depth. A smaller
`mtp_steps` applies to this run only. The reported value is the configured
depth after clamping to the loaded model. The adaptive scheduler can vary
the actual depth between rounds. Greedy single-request decoding normally
starts with up to two drafts. After six rounds with usable timings, the
scheduler scores candidate depths using the observed acceptance rate and
the time spent drafting and verifying. It can shorten the next round to one
draft or extend it to the configured limit. This cost rule does not change
stochastic sampling. In two-request greedy batches, mean acceptance below
85% caps the proposal count at two per request.

Response (`202 Accepted`):

```json
{
  "run_id": "bench-1797943210",
  "status": "running"
}
```

### `GET /api/benchmark/{run_id}`

Returns a `BenchmarkResult` JSON object matching `ait::benchmark_result_to_json()`:

```json
{
  "run_id": "bench-1797943210",
  "type": "decode",
  "status": "completed",
  "profile": "speed",
  "progress_pct": 100.0,
  "prompt_len": 2048,
  "gen_len": 256,
  "mtp_steps": 3,
  "prefix_cache_hit_tokens": 0,
  "ttft_ms": 218.4,
  "prefill_tps": 9377.29,
  "decode_tps": 391.5,
  "raw_tps_no_mtp": 206.1,
  "mtp_accept_rate": 0.76,
  "peak_vram_gpu0_mb": 10940.0,
  "peak_vram_gpu1_mb": 10940.0,
  "qsa_hot_hit_rate": 0.92,
  "needle_accuracy": 1.0,
  "error": ""
}
```

### `POST /api/config/profile`

Hot-swaps dense/KV runtime profile (`dense_w4_gpu{0,1}.bin` <-> `dense_w8_gpu{0,1}.bin`) while keeping `gpu0.bin`/`gpu1.bin` MoE experts resident in VRAM (drains active requests first):

Request:
```json
{
  "profile": "fidelity",
  "kv_mode": "fp8-tiered",
  "engram_mode": "ram-fp8",
  "mtp_steps": 3
}
```

Response (`200 OK`):
```json
{
  "status": "ok",
  "profile": "fidelity",
  "kv_mode": "fp8-tiered",
  "engram_mode": "ram-fp8",
  "mtp_steps": 3,
  "reload_ms": 142.8
}
```

---

## 4. OpenAI-Compatible Native Multimodal API

### `GET /v1/models`

```json
{
  "object": "list",
  "data": [
    {
      "id": "Qwen/Qwen4-35B-A3B",
      "object": "model",
      "owned_by": "another-inference-tool",
      "max_model_len": 262144,
      "capabilities": ["text", "vision", "video", "reasoning", "tools"]
    }
  ]
}
```

### `POST /v1/chat/completions`

Supports standard OpenAI multimodal content blocks plus native video frames, reasoning, and tool calling:

```json
{
  "model": "Qwen/Qwen4-35B-A3B",
  "stream": true,
  "max_tokens": 2048,
  "temperature": 0.6,
  "top_p": 0.95,
  "top_k": 20,
  "messages": [
    {
      "role": "user",
      "content": [
        { "type": "text", "text": "Describe what happens in this clip and image." },
        { "type": "image_url", "image_url": { "url": "data:image/jpeg;base64,..." } },
        { "type": "video_url", "video_url": { "url": "data:video/mp4;base64,...", "fps": 2.0 } }
      ]
    }
  ],
  "tools": [
    {
      "type": "function",
      "function": {
        "name": "get_weather",
        "description": "Get weather for a location",
        "parameters": { "type": "object", "properties": { "city": { "type": "string" } } }
      }
    }
  ]
}
```

#### Reusing a chat connection

For successive HTTP/1.1 requests, send `Connection: keep-alive` and a single
decimal `Content-Length` with each POST. Use one request at a time per socket.
The server can reuse the connection after a successful JSON or SSE response.
JSON uses `Content-Length`. A reusable SSE response uses
`Transfer-Encoding: chunked`, including any keepalive comments. Drain the
response through the final zero-length HTTP chunk after `data: [DONE]`
before sending the next request. Standard HTTP clients handle chunk framing.

The idle pool holds up to 128 connections for about 15 seconds each. Clients
should honor `Connection: close` and tolerate eviction. Requests without an
explicit opt-in, chunked request bodies and errors still close the socket.
Other endpoints keep their existing one-request connection lifetime.

#### Streaming SSE Chunks (`stream: true`)

- Reasoning tokens inside `<think>...</think>` are separated into `delta.reasoning_content`.
- Regular assistant text streams in `delta.content`.
- Tool calls stream in standard OpenAI `delta.tool_calls`.
- The final chunk (before `data: [DONE]`) includes `usage` AND an `ait_metrics` extension object for the WebUI chat metrics bar:

```json
{
  "id": "chatcmpl-019abc",
  "object": "chat.completion.chunk",
  "created": 1797943205,
  "model": "Qwen/Qwen4-35B-A3B",
  "choices": [
    {
      "index": 0,
      "delta": {},
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 1248,
    "completion_tokens": 312,
    "total_tokens": 1560
  },
  "ait_metrics": {
    "profile": "speed",
    "ttft_ms": 184.2,
    "prefill_tps": 3995.66,
    "decode_tps": 388.4,
    "raw_tps_no_mtp": 201.0,
    "mtp_accept_rate": 0.75,
    "prefix_cache_hit_tokens": 512,
    "qsa_hot_hit_rate": 0.94,
    "vit_encode_ms": 116.8
  }
}
```

For chat and generation benchmarks, `prefill_tps` counts only prompt tokens
that required computation. Divide the prompt length minus
`prefix_cache_hit_tokens` by time to first token in seconds. This time
includes queueing and cache restoration. Use `ttft_ms` to compare cache
hits. Each request reports its own `mtp_accept_rate`. The
`raw_tps_no_mtp` field reports verification rounds per second during
speculative decoding. Use a separate run with MTP disabled to measure the
actual non-speculative baseline.

---

## 5. Static WebUI Serving

When `--webui-dist <dir>` exists (default `web/dist`, with automatic fallback to `webui/dist`), the HTTP server serves static files from that directory on `/` (with SPA fallback to `index.html` for non-`/api/` and non-`/v1/` paths).
