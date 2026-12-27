# Qwen4-35B-A3B 专属双卡 RTX 3060（`sm_86`）原生多模态推理引擎架构方案（v2 优化版）

本文保留早期设计和性能预估。部署参数与完整模型实测见[第四轮双卡报告](benchmarks/dual-3060/round4/README.md)。当前专机的两卡通过映射的主机内存交换数据。16 个会话共享 262,144 token 的上下文池。服务默认启用 MTP，单次请求可以使用 `mtp_steps=0` 单独关闭。对比单路速度时还需区分冷输入和提示缓存命中。

> **目标平台**：`192.168.121.3`（`debian-qwn`）— **2 × NVIDIA GeForce RTX 3060 12 GB**（Ampere `sm_86`，GA104 + GA106，总显存 24 GB，聚合带宽 720 GB/s，PCIe 4.0 x8/x8 `PHB` 直连，`iommu=pt`）+ **AMD Ryzen 7 5700X** + **64 GB DDR4-3200** + **1 TB Gen4 x4 NVMe SSD** + **NVIDIA 620.70.10（CUDA 13.5 UMD）**
> **上游权重源（已锁定）**：HuggingFace 官方 **`Qwen/Qwen4-35B-A3B` 原始 BF16 Safetensors**（直接从无损 BF16 做校准量化，避免二次量化误差，同时保留无损 BF16 Vision Tower 与 Token Embedding）。
> **核心目标**：最大化把非高频/稀疏组件下沉到 **64 GB 内存 + 1 TB Gen4 NVMe**，释放宝贵显存；首期完整支持原生多模态（图像/视频）、**256K 上下文**、极致 **Decode TPS** 与 **Prefill TTFT**，**0 专家卸载、0 路由跳过**。

---

## 1. RTX 3060（`sm_86`）对 BF16 / FP8 的支持与量化路线

| 精度 | RTX 3060 (`sm_86`) 硬件能力 | 本方案中的精准定位 |
| --- | --- | --- |
| **BF16** | **原生硬件支持**（第 3 代 Tensor Core：`mma.sync.m16n8k16` FP32 累加，消费级 `sm_86` 半速约 25.5 TFLOPS/卡，双卡 51 TFLOPS） | **上游无损源权重 + 数值敏感层主激活类型**（防止 DeltaNet/QSA/ViT 溢出）；Decode 受显存带宽限制，BF16 无任何速度损失 |
| **FP16 (FP16 累加)** | **原生满速支持**（~51 TFLOPS/卡，双卡 **102 TFLOPS**，是 BF16-FP32 累加的 2 倍） | **Prefill（TTFT）与 Vision Encoder 算力主力**：数值安全线性层/MoE/ViT MLP 启用 FP16 累加吃满 102 TFLOPS |
| **FP8 (E4M3)** | **无原生 FP8 Tensor Core**（`sm_89`/`sm_90` 才支持硬件 FP8 MMA） | 仅用作**高压缩存储格式 + 寄存器快速解包**（如 QSA Indexer、可选 Engram / W8A16 权重 / 256K KV） |
| **Marlin W4A16 (INT4)** | **软件寄存器位操作反量化 + 原生 Tensor Core**（反量化完全隐藏在 GDDR6 访存延迟中，带宽利用率 80%+） | **32.2B MoE 路由专家与 MTP 的显存核心格式**：从官方 **BF16 原始权重**直接做 AWQ/GPTQ 通道缩放校准，避免 FP8→INT4 二次量化损失 |

---

## 2. 核心优化：三级存储分层架构（VRAM / 64 GB RAM / 1 TB NVMe）

针对核心诉求——**“能放到 RAM 和 SSD 里的尽量不占显存”**——我们对 `Qwen4-35B-A3B` 全部 57.5B 参数与 256K 运行态数据按**访问频率与带宽敏感度**做严格分层，明确划出**“能挪尽挪（零/极低损耗）”**与**“绝对驻留显存红线”**：

### 2.1 哪些可以彻底移出显存（VRAM = `0.00 GiB` 常驻）？

| 组件 | 原始体积 | 放置层级 | 为什么移出显存几乎不掉速？ |
| --- | --- | --- | --- |
| **Layer-2 Engram / PLE 表** (`160M × 128`, `20.48B`) | `40.96 GiB` (BF16) / `20.48 GiB` (FP8) | **模式 A（推荐）**：`20.48 GiB` FP8/INT8 锁入 **64 GB Pinned RAM**<br>**模式 B（100% 无损 BF16）**：`40.96 GiB` 存 **1 TB Gen4 NVMe (`io_uring` + `O_DIRECT`)** + `14 GiB` **RAM 热点行缓存** | 仅在 Layer 2 做 O(1) 16 头哈希查表，每 token 只取 **2~4 KB**；CPU 线程在 GPU 计算 Layer 0–1 期间异步查表并预取（即使偶发 NVMe 4KB 随机读也仅 ~80 µs，完全被 L0–L1 GPU 耗时掩盖） |
| **Token Embedding 表** (`248,320 × 2048`, `0.51B`) | `1.02 GiB` (BF16) | **64 GB Pinned RAM**（100% 无损 BF16） | 纯 O(1) 行索引，每 token 仅传 4 KB（< 0.5 µs），**直接省下 1.02 GiB 显存且零精度/速度损失** |
| **Vision Tower** (27 层 ViT, `0.45B`) | `0.90 GiB` (BF16) | **64 GB Pinned RAM 常驻**（100% 无损 BF16），仅视觉请求瞬间借用共享显存工作区流式执行，编码完立即归零释放 | Vision Encoder 只在收到图/视频的请求入口运行一次，**Text Decode 全程永不调用**；经双卡 PCIe 4.0 x8/x8（~24 GB/s 聚合）流式拷贝仅需 **~38 ms**，换来 **0 常驻显存 + 无损 BF16 视觉精度** |
| **10 层 QSA 256K 冷 KV 页** (`2 KV头 × 256维`) | `5.37 GiB` (BF16) / `2.68 GiB` (FP8) | **热/冷二级分层**：显存只保留 **`0.50 GiB/卡` 热 KV 池**（存最新滑动窗 + 高频命中块），完整 256K **全精度 FP8/BF16 KV 放 64 GB Pinned RAM** | **QSA 架构天然福利**：256K 上下文中每次解码只通过 84 MB 显存 Indexer 选出最多 **512 块 = 2,048 tokens（仅占 0.78%！）**；热池命中率达 80–90%，偶发未命中仅异步拉取 ~100–300 KB/层（~15 µs），**彻底解放 256K 显存占用，甚至无缝扩展至 512K–1M** |
| **多会话 Radix 前缀 / 状态快照缓存** | 30L DeltaNet 状态 `63 MB`/会话 + 256K QSA KV | **L1 热缓存放 RAM（~20 GiB）+ L2 冷缓存持久化落盘 1 TB Gen4 NVMe（数百 GiB）** | 常用代码仓库、长文档、系统提示词的 256K Prefill 状态落盘保存（重启不失效）；再次命中时从 Gen4 NVMe/RAM 秒级回填，**256K 二次 TTFT 从 ~30s 降至 < 1s** |

### 2.2 哪些必须严守显存红线（不可卸载到 RAM/SSD）？

- **40 层 × 256 路由 MoE 专家（W4A16 约 `8.31 GiB/卡`）**：每 token 动态随机激活 8 个专家，一旦卸到 DDR4（~45 GB/s）或走 PCIe（~12 GB/s），TPS 会从 300+ 暴跌回 50–80（这正是 Strata 慢的根本原因）。
- **40 层 Attention / 共享专家 / Router / `lm_head`（`0.48–0.87 GiB/卡`）**：每 token 100% 必经，放内存立刻卡死吞吐。
- **30 层 Gated DeltaNet FP32 循环态（`0.03 GiB/卡`）+ 10 层 QSA 256K Indexer（`0.08 GiB/卡`）**：合计仅 **110 MB/卡**，且每 token 都要读写/扫描，常驻显存收益极高。
- **MTP 投机草稿头（`0.40 GiB/卡`）**：每步草稿要求亚毫秒延迟；仅当用户显式禁用 MTP 时释放。

---

## 3. 优化后的三层存储架构图与精确内存账本

```mermaid
flowchart TD
    subgraph Tier2["Tier 2: 1 TB Gen4 NVMe SSD (3.5-5 GB/s)"]
        NV_Pack["离线 .q4pack 权重文件 (冷启动顺序直读)"]
        NV_Engram["可选: 40.96 GB 无损 BF16 Engram 全表 (io_uring)"]
        NV_Radix["持久化 L2 Radix 256K 前缀/文档状态仓库"]
    end

    subgraph Tier1["Tier 1: 64 GB Pinned DDR4 RAM (45-51 GB/s, 0 常驻显存)"]
        RAM_Engram["Layer-2 Engram 查表区: 20.48 GB FP8 全表 或 14 GB BF16 热缓存"]
        RAM_Emb["Token Embedding 无损 BF16 (1.02 GB)"]
        RAM_ViT["Vision Tower 27L 无损 BF16 (0.90 GB, 按需流式送入显存)"]
        RAM_KV["10L QSA 256K 全精度冷 KV 归档 (2.68-5.37 GB) + L1 Radix 缓存"]
    end

    subgraph Tier0["Tier 0: Dual RTX 3060 24 GB VRAM (720 GB/s, 单卡仅占 ~10.4-10.9 GiB)"]
        GPU_MoE["40x256 路由专家 W4A16 (EP=2, 8.31 GiB/卡)"]
        GPU_Dense["Attention + Shared Expert + lm_head (TP=2, 0.48-0.87 GiB/卡)"]
        GPU_MTP["MTP 投机头 W4A16 (0.40 GiB/卡)"]
        GPU_State["30L DeltaNet FP32 (0.03 GiB/卡) + 10L QSA Indexer (0.08 GiB/卡)"]
        GPU_HotKV["10L QSA 热 KV 池 (0.50-0.76 GiB/卡)"]
        GPU_Arena["统一复用 Arena (0.65 GiB/卡): Chunked Prefill / ViT 流式执行 / CUDA Graph"]
    end

    NV_Engram -->|"未命中行异步读 (~80us)"| RAM_Engram
    NV_Radix -->|"冷文档快照恢复 (~1s)"| RAM_KV
    RAM_Engram -->|"2-4KB/tok 异步预取 (被 L0-L1 掩盖)"| GPU_Dense
    RAM_Emb -->|"4KB/tok 零开销拷贝"| GPU_Dense
    RAM_ViT -->|"多模态请求流式载入 (~38ms, 算完即释放)"| GPU_Arena
    RAM_KV -->|"仅拉取 QSA 选块未命中页 (~15us)"| GPU_HotKV
```

### 优化后的单卡 12.00 GiB 显存账本（对比 v1，显存余量直接翻倍！）

| 显存占用项 | 均衡极限档（单卡） | 高保真档（单卡） | 说明 |
| --- | --- | --- | --- |
| **40×256 路由 MoE 专家（EP=2, W4A16-g128）** | `8.31 GiB` | `8.31 GiB` | 100% 驻留，0 卸载，0 路由跳过 |
| **40L Attention + 共享专家 + Router/Norm（TP=2）** | `0.34 GiB`（W4A16-g64） | `0.61 GiB`（W8A16） | 核心差异点 1 |
| **`lm_head`（TP=2）** | `0.14 GiB`（W4A16-g64） | `0.26 GiB`（W8A16） | 核心差异点 2 |
| **MTP 投机模块（EP=2/TP=2, W4A16）** | `0.40 GiB` | `0.40 GiB` | 加速 Decode 2~2.5× |
| **Vision Tower / Token Embed / 20.48B Engram** | **`0.00 GiB`** | **`0.00 GiB`** | **全部下沉至 64 GB Pinned RAM / NVMe** |
| **30L DeltaNet FP32 状态 + 10L QSA Indexer (256K)** | `0.11 GiB` | `0.11 GiB` | 恒定 30 MB + 84 MB |
| **10L QSA 256K KV 显存区** | `0.76 GiB`（全 256K QAT-FP4 驻留） | `0.50 GiB`（热池驻留 + 完整 256K FP8/BF16 在 RAM）<br>*或 `1.34 GiB`（全 256K FP8 直驻显存）* | 核心差异点 3；采用热/冷分层后**高保真档显存甚至更宽松** |
| **CUDA 上下文 + Prefill/ViT 互斥复用 Arena** | `0.65 GiB` | `0.65 GiB` | Vision 编码与 Prefill 互斥复用，零额外常驻 |
| **单卡总显存占用（双卡上限 12.00 GiB/卡）** | **`~10.71 GiB`** | **`~10.84 GiB`**（热/冷分层）<br>*或 `~11.68 GiB`（全 256K FP8 驻留）* | **两档每卡均留出 `1.16 – 1.29 GiB` 充裕安全余量！** |

---

## 4. 详解：「均衡极限档」与「高保真档」究竟有什么区别？

两档共用**同一套官方 BF16 原始权重**与**完全相同的 32.2B MoE 专家权重（AWQ 校准 W4A16）**，也不删减任何专家路由（均为完整 Top-8 + 1 共享专家）。真正的区别集中在**最影响模型精细推理能力的 3 个敏感部位**：

| 对比维度 | 均衡极限档（Max-Speed） | 高保真档（High-Fidelity） |
| --- | --- | --- |
| **Attention 投影 & 共享专家** | `W4A16 (INT4, group-64)` | **`W8A16 (INT8/FP8)`**（几乎无损对齐 BF16） |
| **`lm_head` 词表输出层** | `W4A16 (INT4, group-64)` | **`W8A16 (INT8/FP8)`**（词表概率分布更准，减少长尾词/代码符号采样抖动） |
| **256K QSA KV 缓存** | **Qwen4 QAT 原生 FP4-E2M1**（全驻留显存） | **FP8-E4M3 或 BF16**（显存热池 + DDR4 全精度冷池，或全 FP8 驻留） |
| **Layer-2 Engram 精度** | FP8-E4M3（20.48 GB 锁 RAM） | 可选 **FP8（锁 RAM）** 或 **100% 无损 BF16（NVMe + 14 GB RAM 热缓存）** |
| **单 token 有效显存读取量** | **~1.39 GB / token** | **~2.05 GB / token**（多读 ~0.66 GB 敏感层权重） |
| **Decode TPS 预期（无 MTP / 含 MTP `K=3`）** | **~180–230** / **~320–450+ tok/s** | **~140–175** / **~240–340 tok/s**（快 ~25–35% 的取舍） |
| **256K Prefill TTFT（冷启动 / 命中缓存）** | **~24–38 s** / **< 0.5 s** | **~26–42 s** / **< 0.5 s**（几乎无差距，Prefill 为算力受限） |
| **实际使用体感差异** | 日常问答、常规代码编写、文本总结几乎无感，**追求最高吐字速度**时的首选 | 在 **256K 超长文精准检索（大海捞针）、复杂多步 Agent Tool-Call、高难度数学/算法排错与大工程代码重构** 时逻辑更稳、幻觉与符号漂移更少 |

> [!TIP]
> **工程设计上两档完全统一**：由于上游采用 **BF16 原始权重**，`q4pack` 只需将同一份路由 MoE 打包一次，同时为仅占 ~1.5B 的敏感层（Attention / 共享专家 / `lm_head`）提供 W4 与 W8 两个轻量权重文件（相差仅 ~0.8 GB 磁盘），启动引擎时一个命令行参数（`--profile speed` / `--profile fidelity`）即可无缝切换，不需要重新下载或重复转换 32B 专家！

---

## 5. 关键加速内核与双卡协同设计（面向 TPS + 256K TTFT + 原生多模态）

1. **Hybrid TP=2（Attention / Shared Expert / `lm_head`）+ EP=2（MoE Experts）**：
   - 相比传统双卡层切分（PP=2，解码时永远有一张卡干等），TP+EP 让两张 RTX 3060 始终满载，真正用满 **720 GB/s 显存带宽 + 102 TFLOPS 算力**；
   - EP=2 复用 Attention AllReduce 后的隐状态，**零 Dispatch 通信**，每层仅 2 次 4 KB AllReduce。
2. **双卡 `PHB` 自定义 Spin-Wait AllReduce + CUDA Graph**：
   - 自动探测 PCIe P2P，无论原生 P2P 是否开启均通过无锁 Pinned/P2P 轮询同步（~5–10 µs）并融合下一层 RMSNorm，整条 40 层 Decode + MTP 图捕获进 CUDA Graph，彻底消灭 NCCL 与 CPU Launch 开销。
3. **`sm_86` Marlin W4A16 融合 MoE 算子**：
   - Decode 走 Persistent Gate+Up+SiLU+Down 融合核（寄存器内 `lop3` 解包 INT4→BF16/FP16 送入 Tensor Core，省去中间激活 HBM 往返）；
   - Prefill 按专家 Counting Sort 聚簇为 Grouped GEMM（启用 FP16 累加吃满双卡 102 TFLOPS）。
4. **30 层 Gated DeltaNet + 10 层 QSA 稀疏注意力**：
   - DeltaNet Decode 用单核寄存器/SMEM 融合状态更新；Prefill 用 **Chunkwise-64 并行矩阵化算法**，把 256K 线性递推变成 Tensor Core GEMM 压低 TTFT；
   - QSA 用单核 Warp-Parallel FP8 Indexer 扫描 65,536 个微块选 Top-512（~35 µs/层），配合热/冷 KV 页表管理与 `index_share_for_mtp_iteration`（MTP 多步共享 Indexer）。
5. **原生多模态流式 ViT 流水线（图像 + 2fps 视频）**：
   - 视频帧对 / 多图采用 **双卡 DP=2 零通信并行**，单张大图采用 **TP=2**；权重从 Pinned RAM 流式载入共享 Arena（~38 ms），配合变长 `cu_seqlens` FlashAttention，1080p 图像编码 ~0.12 s，30s 视频（30 帧对）编码 ~1.3–1.8 s，完成后立刻释放显存给 LLM 解码。
6. **原生 MTP 投机解码（`K=3~4`）+ 二级 Radix 前缀缓存（RAM + NVMe）**：
   - MTP 单次前向并行验证 4 token，把 Dense 带宽和双卡 PHB 同步延迟均摊 3–4 倍；
   - Radix 前缀缓存将 63 MB DeltaNet 状态与 QSA KV 页缓存在 64 GB RAM 与 1 TB NVMe 中，多轮 Agent / 代码库问答的 256K TTFT 从数十秒压至亚秒级。

---

## 6. 工程目录与分阶段实施里程碑

### 目录结构
```text
AnotherInferencetool/
├── CMakeLists.txt                   # -arch=sm_86, C++20, CUDA 13, 零 PyTorch 运行时依赖
├── docs/                            # 架构方案与 Telemetry/OpenAI API 协议规范
├── include/ait/                     # 核心 C++20 公共接口契约
├── tools/
│   ├── q4pack/                      # BF16 HF Safetensors -> AWQ 校准 + Marlin 重排 + 双档敏感层打包
│   └── parity/                      # 逐层与 HF BF16 参考模型数值对拍（cosine / KL / Needle-256K）
├── src/
│   ├── core/                        # 显存 Arena（Prefill/ViT 复用）、Pinned 池、io_uring NVMe 异步 IO、Pack 加载器
│   ├── comm/                        # 双卡 PHB Spin-Wait AllReduce + 融合 RMSNorm
│   ├── kernels/                     # marlin_w4a16_moe.cu / gated_deltanet.cu / qsa_sparse_attn.cu / vit_kernels.cu
│   ├── host/                        # engram_table.cpp (RAM/NVMe) / kv_tier_mgr.cpp / vision_preproc.cpp / prefix_cache.cpp
│   ├── runtime/                     # model_runner.cpp / mtp_scheduler.cpp / vision_streamer.cpp
│   └── server/                      # OpenAI + Anthropic 多模态 HTTP/SSE API（含 Reasoning & Tool-Call 解析）
├── webui/                           # 实时硬件/三层内存/吞吐遥测看板与多模态对话调试台
└── tests/                           # 算子单测、带宽/TFLOPS 基准、256K 压测与热/冷 KV 命中率测试
```

### 实施阶段与门禁
1. **M0（实机准备与基准采集）**：安装 `cuda-toolkit`（`nvcc`）+ `cmake` + `ninja` + `liburing-dev` + `ffmpeg-dev`；下载官方 `Qwen/Qwen4-35B-A3B` BF16 权重并核验真实 `config.json` 与张量命名；实测双卡 P2P、Host-Pinned 往返延迟与 NVMe `io_uring` 4KB 随机读吞吐。
2. **M1（`q4pack` + 核心 `sm_86` 算子）**：实现 BF16→Marlin W4A16/W8A16 校准打包器及 MoE、Gated DeltaNet、QSA+Indexer、Spin-Wait AllReduce 核；逐算子相对 BF16 参考余弦相似度 > `0.999`，单卡带宽利用率 > `75%`，4 KB AllReduce < `12 µs`。
3. **M2（三层内存 + 256K 纯文本端到端）**：打通 40 层前向 + 异步 RAM/NVMe Engram + QSA 热/冷 256K KV 分层 + Chunked Prefill + CUDA Graph；验证 256K 大海捞针检索与零 OOM 稳定运行。
4. **M3（MTP 投机解码 + RAM/NVMe Radix 前缀缓存）**：打通 `K=3..4` MTP 数学等价校验与多会话持久化前缀快照，对标并压测超越 Strata/Basalt。
5. **M4（无损 BF16 流式 Vision Encoder + 多模态 API 服务）**：打通图像/视频双卡流式编码与 OpenAI/Anthropic 兼容多模态服务，完成 30 分钟综合稳定性与温控压测。
