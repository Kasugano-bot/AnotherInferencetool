# AnotherInferencetool (`ait`)

A custom, zero-PyTorch-runtime **C++20 / CUDA 13 (`sm_86`)** native multimodal inference engine purpose-built for **Qwen4-35B-A3B** on **Dual NVIDIA GeForce RTX 3060 12 GB** (`24 GB` VRAM, `720 GB/s` aggregate GDDR6 bandwidth, PCIe 4.0 x8/x8 PHB) paired with **64 GB DDR4-3200 RAM** and a **1 TB Gen4 NVMe SSD**.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the complete v2 architecture blueprint and [docs/TELEMETRY_API.md](docs/TELEMETRY_API.md) for the HTTP/SSE Telemetry & Multimodal OpenAI API contract.

---

## Key Architectural Highlights

- **Zero Expert Offloading, Zero Routing Skips**: All 40 × 256 routed MoE experts (`32.2B` params) stay 100% resident across both RTX 3060 GPUs (`EP=2`, `8.31 GiB/GPU` via `sm_86` Marlin W4A16-g128), achieving full 8-of-256 + 1 shared expert fidelity at up to **720 GB/s** aggregate bandwidth.
- **3-Tier Memory Hierarchy (VRAM / 64 GB Pinned RAM / 1 TB Gen4 NVMe)**:
  - **Tier 0 (24 GB VRAM, ~10.7–10.8 GiB/GPU used)**: Routed MoE (`EP=2`), Attention + Shared Expert + `lm_head` (`TP=2`), MTP speculative heads, 30L DeltaNet FP32 states, 10L QSA 256K Indexer, QSA Hot KV pool, and a unified mutually-exclusive Prefill/ViT Arena.
  - **Tier 1 (64 GB Pinned RAM, `0.00 GiB` resident VRAM)**: Lossless BF16 Token Embedding (`1.02 GiB`), Lossless BF16 27-layer Vision Tower (`0.90 GiB`, streamed into GPU Arena only during multimodal requests in ~38 ms), Layer-2 Engram FP8 table (`20.48 GiB`) or BF16 hot cache (`14 GiB`), Full 256K QSA Cold KV Archive (`2.68–5.37 GiB`), and L1 Radix Prefix/State Cache.
  - **Tier 2 (1 TB Gen4 NVMe via `io_uring` + `O_DIRECT`)**: `.q4pack` model weights, optional 100% lossless `40.96 GiB` BF16 Engram backing store, and persistent L2 Radix 256K prefix/document state snapshots (sub-second repeat TTFT).
- **Single `.q4pack`, Dual Instant Runtime Profiles**:
  - `--profile speed`: Attention/Shared/`lm_head` at Marlin `W4A16-g64`, QAT `FP4-E2M1` 256K KV (`~1.39 GB/tok`, target `320–450+ tok/s` with MTP `K=3`).
  - `--profile fidelity`: Attention/Shared/`lm_head` at `W8A16`, Tiered `FP8/BF16` 256K KV, optional lossless NVMe BF16 Engram (`~2.05 GB/tok`, target `240–340 tok/s` with MTP `K=3`).
- **Custom `sm_86` Kernels & Dual-GPU PHB Comm**:
  - Hybrid `TP=2 + EP=2` with zero-dispatch MoE routing and lock-free Spin-Wait PHB AllReduce fused with RMSNorm (`< 12 µs` 4 KB RTT), CUDA Graph captured end-to-end.
  - Persistent fused Marlin W4A16 MoE Decode & FP16-accumulated (`102 TFLOPS`) Grouped Prefill GEMM.
  - 30L Gated DeltaNet (fused decode + Chunkwise-64 prefill) & 10L QSA Sparse Attention (warp-parallel FP8 Indexer Top-512 over 65,536 blocks + MTP index sharing).
  - Native Multimodal Streaming ViT (Images + 2fps Video, `DP=2` across frame pairs / `TP=2` on large frames).

---

## Repository Layout

```text
AnotherInferencetool/
├── CMakeLists.txt           # C++20 + CUDA 13 (-arch=sm_86), NVML, liburing, FFmpeg
├── docs/
│   ├── ARCHITECTURE.md      # Full v2 hardware/memory/kernel architecture blueprint
│   └── TELEMETRY_API.md     # Exact HTTP/SSE Telemetry, Benchmark & OpenAI Multimodal API contract
├── include/ait/             # Public C++20 interfaces (zero-conflict module boundaries)
│   ├── config.h             # ModelConfig, RuntimeConfig, CLI parser, VRAM budget estimator
│   ├── json.h               # Zero-dependency RFC 8259 JSON parser/serializer
│   ├── tensor.h             # TensorView, QuantLinearDesc, DeviceArena, PinnedHostPool, CUDA RAII
│   ├── pack_format.h        # .q4pack binary shard spec, Marlin sm_86 layout invariants, loaders
│   ├── comm.h               # Dual-GPU PHB Spin-Wait AllReduce + fused RMSNorm
│   ├── kernels.h            # Marlin MoE, Gated DeltaNet, QSA Sparse Attn, ViT, Common ops
│   ├── host.h               # IoUringReader, EngramTable, KvTierManager, RadixPrefixCache, VisionPreproc
│   └── telemetry.h          # TelemetrySnapshot structs & JSON serialization
├── src/
│   ├── core/                # Arena, PinnedHostPool, CUDA wrappers, io_uring, Pack/Safetensors loader
│   ├── comm/                # Dual-GPU PHB Spin-Wait AllReduce + fused RMSNorm (.cu)
│   ├── kernels/             # sm_86 CUDA kernels (marlin_w4a16_moe, gated_deltanet, qsa, vit, ops)
│   ├── host/                # Engram table, QSA KV tier mgr, Radix cache, Vision preproc, NVML telemetry
│   ├── runtime/             # ModelRunner, MTP speculative scheduler, Streaming Vision executor
│   └── server/              # OpenAI / Anthropic multimodal HTTP/SSE server + Telemetry endpoints
├── tools/
│   ├── q4pack/              # Streaming BF16 HF Safetensors -> .q4pack AWQ/Marlin packer
│   └── parity/              # Layer-by-layer BF16 reference numerical parity & Needle-256K validator
├── webui/                   # Real-time 3-tier hardware/inference dashboard & multimodal playground
└── tests/                   # Unit tests & hardware/kernel micro-benchmarks
```

---

## Building

### Linux Target (`debian-qwn`, CUDA 13 + `sm_86`)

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

### Host-Only Build (macOS / CPU syntax & core unit tests)

```bash
cmake -B build-host \
  -DCMAKE_BUILD_TYPE=Debug \
  -DAIT_ENABLE_CUDA=OFF \
  -DAIT_ENABLE_IO_URING=OFF \
  -DAIT_ENABLE_NVML=OFF \
  -DAIT_ENABLE_FFMPEG=OFF
cmake --build build-host -j
ctest --test-dir build-host --output-on-failure
```

## Packing & Running

```bash
# 1. Pack official Qwen/Qwen4-35B-A3B BF16 safetensors into dual-profile .q4pack
python3 -m tools.q4pack.pack \
  --hf-dir /data/models/Qwen4-35B-A3B \
  --out-dir /data/models/Qwen4-35B-A3B.q4pack \
  --engram-bf16

# 2. Launch in Speed profile (W4A16 dense, FP4-QAT 256K KV, RAM-FP8 Engram, MTP K=3)
./build/ait-server \
  --model /data/models/Qwen4-35B-A3B.q4pack \
  --profile speed \
  --max-context 262144 \
  --engram-mode ram-fp8 \
  --kv-mode fp4-vram \
  --mtp-steps 3 \
  --port 8080

# 3. Switch seamlessly to High-Fidelity profile (W8A16 dense, FP8 Tiered 256K KV, NVMe BF16 Engram)
./build/ait-server \
  --model /data/models/Qwen4-35B-A3B.q4pack \
  --profile fidelity \
  --max-context 262144 \
  --engram-mode nvme-bf16 \
  --kv-mode fp8-tiered \
  --mtp-steps 3 \
  --port 8080
```
