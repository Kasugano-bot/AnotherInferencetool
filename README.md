# AnotherInferencetool (`ait`)

A custom, zero-PyTorch-runtime **C++20 / CUDA 13 (`sm_86`)** native multimodal inference engine purpose-built for **Qwen4-35B-A3B** (`56.8B` total parameters: 40 layers, 4-stream Hyper-Connections, 30L Gated DeltaNet + 10L QSA Sparse Attention, 256 routed MoE experts, Layer-1 20.48B PLE/Engram, MTP speculative draft, and 27L BF16 Vision Tower) on **Dual NVIDIA GeForce RTX 3060 12 GB** (`11.65 GiB` usable VRAM/GPU, `661.4 GB/s` measured dual-GPU bandwidth, PCIe 4.0 x8/x8 PHB) + **AMD Ryzen 7 5700X** + **64 GB DDR4-3200** + **1 TB Gen4 NVMe SSD**.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the architecture blueprint and [docs/TELEMETRY_API.md](docs/TELEMETRY_API.md) for the HTTP/SSE Telemetry, Benchmark & OpenAI Multimodal API contract.

---

## Verified Dual RTX 3060 (`sm_86`) Benchmarks (`192.168.121.3`)

The [browser measurements](docs/benchmarks/dual-3060/round4-web/README.md)
time a Playground submission until the first answer text reaches the DOM.
With MTP off, the median fell from 89.95 to 43.90 ms for a 52-token cache
miss and from 123.80 to 35.20 ms for a fully cached 262,080-token ledger.
Both builds used the same server through a local relay on the office LAN.
The first text appears sooner while short-answer completion time stays
about the same. The report separates the browser, upload and engine timings.

The [long-context follow-up](docs/benchmarks/dual-3060/round4-reuse/README.md)
measures the first visible text in a three-turn Fidelity chat. With MTP off,
the second request reused 131,072 of 131,179 input tokens. Its first text
arrived in 59.94 ms, compared with 27.24 s on a cache-disabled server.
The three complete replies took 28.73 s in total, including the initial
prefill, versus 83.01 s with caching disabled. These measurements use a
synthetic retrieval task and 64 generated tokens per turn. The report also
covers changes to the last question, intervening requests, eviction,
uncached throughput and [offline verification](docs/benchmarks/dual-3060/round4-reuse/verify.py).

The [fourth-round report](docs/benchmarks/dual-3060/round4/README.md)
compares single-stream decode with both MTP and prompt caching disabled,
time to first visible content, 2–16 simultaneous requests and full-model
prefill at 4K, 32K, 128K and 256K. It includes the original measurements and
a [standalone verifier](docs/benchmarks/dual-3060/round4/verify.py).

| Fourth-round measurement | Fidelity | Speed |
| --- | ---: | ---: |
| Python decode, MTP off, no prompt cache, 256 output tokens | 159.10 tok/s | 207.60 tok/s |
| Chinese decode, same conditions | 159.43 tok/s | 208.70 tok/s |
| First visible SSE content, 40-token uncached code prompt, loopback | 27.47 ms | 26.40 ms |
| 16 concurrent chats, MTP off, no prompt cache, 64 output tokens each | 427.04 tok/s total | 421.92 tok/s total |
| 16 concurrent chats, MTP disabled at startup, no prompt cache, 256 output tokens each | 493.85 tok/s total | 482.94 tok/s total |
| 262,080 input tokens plus 64 output tokens, uncached prefill | 4,614.3 tok/s | 4,816.0 tok/s |

Single-stream decode uses six runs per prompt. Concurrent rates are medians
of three batches including queueing and prefill. The 64-token test discards
a warm-up pair of batches. The 256-token test runs after 16 solo references.
All 16 slots share one 262,144-token pool.

The fourth-round suite matched 2,078 concurrent replies to their respective
solo references. Long inputs now use the same prefill tiles on a cache miss
as with caching disabled. This can change answers compared with the previous
cached service. The report includes before-and-after cases and the extra
delay between the first two content frames during short-request bursts.

The [third round](docs/benchmarks/dual-3060/round3/README.md) is the baseline.
The [second round](docs/benchmarks/dual-3060/round2/README.md) provides
the preceding baseline and its known concurrency differences.

The [initial 2026-12-27 A/B report](docs/benchmarks/dual-3060/README.md) compares
single-request decode, cold prefill and prefix-hit latency against `86810f6`
with `--max-batch-size 16 --mtp-steps 4`. It includes raw measurements and
instructions for checking message parity. The historical tables below use
different server settings.

All measurements below were captured live against the real **105.84 GiB `Qwen/Qwen4-35B-A3B`** BF16 checkpoint packed into `/data/models/Qwen4-35B-A3B-q4pack` with **0 expert offloading, 0 routing skips, full 40L Decode/MTP CUDA Graphs ON, and deterministic Split-K MoE reduction**.

### Decode Throughput & Numerical Parity (`B=1` Single-Chat, `--max-batch-size 4`)

| Profile & Mode | Decode TPS | TTFT (short) | Peak VRAM / GPU (of `11.65 GiB`) | Numerical Fidelity |
| --- | ---: | ---: | ---: | --- |
| `--profile speed --mtp-steps 0` (`fp4-vram`) | **87.5 tok/s** | 54.4 ms | `10,938 MiB` (`10.68 GiB`) | 100% bit-exact multi-run (`630/630`) |
| `--profile speed --mtp-steps 3` (`fp4-vram`) | **125.0 – 153.6 tok/s** | 55.3 – 69.7 ms | `11,058 MiB` (`10.80 GiB`) | 100% bit-exact multi-run (`611/611`) |
| `--profile fidelity --mtp-steps 0` (`fp8-tiered`) | **80.9 tok/s** | 120.9 ms | `11,166 MiB` (`10.90 GiB`) | **VERBATIM HF BF16 Golden match** |
| `--profile fidelity --mtp-steps 3` (`fp8-tiered`) | **110.0 – 119.6 tok/s** | 77.6 ms | `11,166 MiB` (`10.90 GiB`) | **VERBATIM HF BF16 Golden match** |

### 4-Way Continuous Batching (`--max-batch-size 4`, Shared 256K Paged KV Pool, CUDA Graphs ON)

All 4 concurrent slots share ONE `65,536`-block (`256K`-token) paged QSA KV + FP8 Indexer pool (**0 extra KV/Indexer VRAM**, only `+92 MiB/GPU` idle for 4-slot DeltaNet/PLE states). `B=1` keeps full `256K` + `MTP K=3` + CUDA Graph; `B=2..4` runs true simultaneous dual-GPU batched decode with per-`B` CUDA Graphs and interleaved chunked prefill:

| Concurrency (`--profile speed`) | Simultaneous Overlap | Per-Chat TTFT | Per-Chat Decode TPS | Aggregate Decode TPS (Wall / Steady) | Peak VRAM / GPU | Isolation & Stability |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **1-Way** (`B=1`, `MTP K=3`) | — | `65.6 – 69.7 ms` | **125.0 – 145.5 tok/s** | **125.0 – 145.5 tok/s** | `10.40 – 10.80 GiB` | Full 256K (`140.7 tok/s`), `✓ GRAPH ON` |
| **2-Way Concurrent** (`2 × 200` tok) | **`2,005.5 ms`** | `64.9 – 145.3 ms` | **95.6 – 99.1 tok/s** | **191.4 / 198.2 tok/s** | `10.81 GiB` | 0 cross-chat leakage, `✓ GRAPH ON` |
| **4-Way Concurrent** (`4 × 200` tok, EN/ZH/Rust/JA) | **`3,121.9 ms`** | `84.7 – 290.3 ms` | **59.8 – 62.4 tok/s** | **235.6 / 248.6 tok/s** (`250.2` peak) | **`10.83 GiB`** (`< 11.15`) | 0 cross-chat leakage, `GPU ≤66°C/57°C` |
| **6-Way Oversubscription** (`6 × 128` tok) | 4 active + 2 queued | clean FIFO | 4-slot parallel | `active_batch_size=4`, `queued_requests > 0` | `10.83 GiB` | **6/6 HTTP 200**, zero OOM/drops |
| **Interleaved 5.2K Prefill** (mid-decode) | active chat emits 9 tok during 3.67s prefill | `median_gap=475 ms` | continuous stream | zero multi-second stall | `10.83 GiB` | Exact recall (`INTERLEAVE-4K-7712`) |

### 256K Context Needle-in-a-Haystack & Persistent NVMe Radix Cache (`--profile speed --mtp-steps 3`)

| Context Length | Cold Prefill TTFT (Throughput) | Warm Radix Cache TTFT (Speedup) | Post-Prefill Decode TPS | VRAM / GPU | Passkey Recall (50% Depth) |
| --- | ---: | ---: | ---: | ---: | :---: |
| **4K** (`4,107` tok) | `2.76 s` (`1,487 tok/s`) | `0.82 s` (**3.4×**, 100% hit) | **132.9 tok/s** | `10,583 MiB` | **PASS** (`ORION-4096-TEST`) |
| **32K** (`32,771` tok) | `20.42 s` (`1,605 tok/s`) | `2.54 s` (**8.0×**, 100% hit) | **151.6 tok/s** | `10,583 MiB` | **PASS** (`NEBULA-32768-TEST`) |
| **256K** (`252,008` tok) | `168.82 s` (`1,493 tok/s`) | `18.09 s` (**9.3×**, 100% hit) | **127.3 tok/s** (`98%` MTP acc) | **`10,583 MiB`** (`1,348 MiB` free) | **PASS** (`ALPHA-7391-QWEN4-DUAL3060`) |

### Multimodal Streaming ViT & Stability Envelope

- **Image (`448×448` PNG, lossless BF16 ViT streamed from RAM)**: `241–246 ms` ViT encode, **`114–146 tok/s`** SSE decode, **`0.00 GiB` permanent VRAM**.
- **Video (`4-frame 448×448` MP4, `DP=2` across dual 3060s)**: `246–248 ms` ViT encode, **`110–138 tok/s`** SSE decode, **`0.00 GiB` permanent VRAM**.
- **Live Hot-Swap (`speed <-> fidelity`)**: `0.86–3.25 s` reload keeping `gpu{0,1}.bin` MoE resident, `0` VRAM leak.
- **Thermal & Soak Stability**: Multi-turn + 256K + multimodal + continuous `/api/telemetry/stream` SSE: **0 OOM, 0 NaN/Inf**, peak GPU `57°C / 50°C`, CPU `39.4°C`, NVMe `32.9°C`.

---

## Verified `.q4pack` 3-Tier Storage Layout (`80 GiB` total on disk)

One single `.q4pack` bundle serves both `--profile speed` and `--profile fidelity` without duplicating the 32.2B MoE experts:

| Shard | Tier | Size | Contents |
| --- | --- | ---: | --- |
| `gpu0.bin`, `gpu1.bin` | Tier 0 (VRAM, EP=2) | `7.979 GiB` each | 40L × 128 local routed MoE experts (Marlin W4A16-g128), routers, norms, MTP EP=2 |
| `dense_w4_gpu{0,1}.bin` | Tier 0 (VRAM, `--profile speed`) | `0.677 GiB` each | TP=2 DeltaNet/QSA/Shared/`lm_head` + HC-4/PLE/Indexer (Marlin W4A16-g64) |
| `dense_w8_gpu{0,1}.bin` | Tier 0 (VRAM, `--profile fidelity`) | `1.294 GiB` each | TP=2 DeltaNet/QSA/Shared/`lm_head` + HC-4/PLE/Indexer (W8A16-g128, `cos >= 0.9999`) |
| `host_embed_bf16.bin` | Tier 1 (Pinned RAM, `0 VRAM`) | `0.947 GiB` | 100% lossless BF16 Token Embedding (`248,320 × 2048`) |
| `host_vit_bf16.bin` | Tier 1 (Pinned RAM, `0 VRAM`) | `0.832 GiB` | 100% lossless BF16 27-layer Vision Tower (streamed into GPU Arena on demand) |
| `engram_fp8.bin` | Tier 1 (Pinned RAM, `0 VRAM`) | `19.372 GiB` | Layer-1 16-head PLE/Engram FP8-E4M3 + FP16 scales (`cos = 0.99966`) |
| `engram_bf16.bin` | Tier 2 (NVMe `io_uring`, `0 VRAM`) | `38.148 GiB` | Optional 100% lossless BF16 Layer-1 PLE/Engram (4096B aligned for `O_DIRECT`) |

---

## Repository Layout

```text
AnotherInferencetool/
├── CMakeLists.txt           # C++20 + CUDA 13 (-arch=sm_86), NVML, liburing, FFmpeg
├── docs/
│   ├── ARCHITECTURE.md      # Full v2 hardware/memory/kernel architecture blueprint
│   └── TELEMETRY_API.md     # Exact HTTP/SSE Telemetry, Benchmark & OpenAI Multimodal API contract
├── include/ait/             # Public C++20 interfaces (config, json, tensor, pack_format, comm, kernels, host, runtime, telemetry)
├── src/
│   ├── core/                # DeviceArena, PinnedHostPool, CUDA RAII, io_uring O_DIRECT, PackLoader, JSON, Config
│   ├── comm/                # Dual-GPU UVA Mapped Pinned-WC/WB Spin-Wait AllReduce + fused HC-4 inject
│   ├── kernels/             # sm_86 Marlin W4/W8 MoE, Gated DeltaNet, QSA+TC Indexer, Streaming ViT, HC-4/PLE
│   ├── host/                # EngramTable, KvTierManager, RadixPrefixCache, VisionPreprocessor, Qwen4 Tokenizer, NVML Telemetry
│   ├── runtime/             # Dual-GPU ModelRunner, CUDA Graph Capture, Zero-Replay MTP Scheduler, Streaming ViT
│   └── server/              # Zero-dependency HTTP/1.1 + SSE OpenAI Multimodal & Telemetry API server
├── tools/
│   ├── q4pack/              # Streaming BF16 HF Safetensors -> dual-profile .q4pack packer & self-test
│   └── parity/              # Real-weight pack-check & 256K Needle-in-a-Haystack harness
├── web/                     # TypeScript/Vite real-time hardware telemetry dashboard & multimodal playground (`web/dist/`)
└── tests/                   # C++20/CUDA unit tests & real-weight golden parity suite (`ctest` 4/4)
```

---

## Building

### Linux Target (`debian-qwn`, CUDA 13.5 + `sm_86`)

```bash
cmake -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DAIT_ENABLE_CUDA=ON \
  -DAIT_ENABLE_IO_URING=ON \
  -DAIT_ENABLE_NVML=ON \
  -DAIT_ENABLE_FFMPEG=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
```

### Host-Only Build (macOS / CPU core unit tests)

```bash
cmake -B build-host -DCMAKE_BUILD_TYPE=Debug \
  -DAIT_ENABLE_CUDA=OFF -DAIT_ENABLE_IO_URING=OFF \
  -DAIT_ENABLE_NVML=OFF -DAIT_ENABLE_FFMPEG=OFF
cmake --build build-host -j
ctest --test-dir build-host --output-on-failure
```

---

## Packing, Serving & WebUI

### 1. Pack Official BF16 Safetensors -> `.q4pack`

```bash
CUDA_VISIBLE_DEVICES=1 /opt/another-inference-tool/.venv/bin/python -m tools.q4pack.pack \
  --hf-dir /data/models/Qwen4-35B-A3B \
  --out-dir /data/models/Qwen4-35B-A3B-q4pack \
  --engram-bf16 \
  --torch-cuda

# Verify header CRCs, Marlin unpacking, and quantization cosine against BF16 source:
/opt/another-inference-tool/.venv/bin/python -m tools.parity.verify_parity pack-check \
  --hf-dir /data/models/Qwen4-35B-A3B \
  --pack-dir /data/models/Qwen4-35B-A3B-q4pack
```

### 2. Run `ait-server` & Live WebUI Dashboard

- **Live WebUI & Telemetry Dashboard**: `http://192.168.121.3:8080/`
- **OpenAI Multimodal Endpoint**: `http://192.168.121.3:8080/v1/chat/completions`
- **Live SSE Telemetry Stream**: `http://192.168.121.3:8080/api/telemetry/stream`

```bash
# Speed profile with the shared 256K FP4 KV pool in GPU memory
/opt/another-inference-tool/repo/build/ait-server \
  --pack-dir /data/models/Qwen4-35B-A3B-q4pack \
  --webui-dist /opt/another-inference-tool/repo/web/dist \
  --radix-cache-dir /data/cache/radix \
  --profile speed \
  --max-context 262144 \
  --engram-mode ram-fp8 \
  --kv-mode fp4-vram \
  --mtp-steps 4 \
  --max-batch-size 16 \
  --host 0.0.0.0 \
  --port 8080

# Fidelity profile with W8A16 dense weights and tiered FP8 KV
/opt/another-inference-tool/repo/build/ait-server \
  --pack-dir /data/models/Qwen4-35B-A3B-q4pack \
  --webui-dist /opt/another-inference-tool/repo/web/dist \
  --radix-cache-dir /data/cache/radix \
  --profile fidelity \
  --max-context 262144 \
  --engram-mode ram-fp8 \
  --kv-mode fp8-tiered \
  --mtp-steps 4 \
  --max-batch-size 16 \
  --host 0.0.0.0 \
  --port 8080
```

### 3. Production `systemd` Service (`another-inference-tool.service`)

On `192.168.121.3`, the engine runs as a managed `systemd` unit:

```bash
sudo systemctl status another-inference-tool.service
sudo systemctl restart another-inference-tool.service
journalctl -u another-inference-tool.service -f
curl -s http://192.168.121.3:8080/health | jq
```
