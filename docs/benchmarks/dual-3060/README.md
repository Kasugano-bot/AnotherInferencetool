# Qwen4-35B-A3B 双 RTX 3060 实测

2026-12-27 在 Ryzen 7 5700X、两张 RTX 3060 12 GiB 上比较仓库基线 `86810f6` 与本次修改。使用同一份 Q4Pack、同一编译器和同一台机器。没有达到 100 倍。最明显的收益来自前缀缓存恢复，其次是贪心解码的草稿长度调度。

## 单请求端到端结果

表中为第二轮 A/B 各 3 次的中位数。除最后一行以外，单位均为 token/s。每个模式内左侧为基线，右侧为优化版。

| 场景 | fidelity | 变化 | speed | 变化 |
| --- | ---: | ---: | ---: | ---: |
| 中文问答，贪心 MTP | 115.65 → 131.52 | +13.7% | 122.64 → 147.95 | +20.6% |
| Python 归并排序，贪心 MTP | 142.76 → 161.73 | +13.3% | 147.56 → 172.93 | +17.2% |
| 归并排序，三种惩罚，贪心 MTP | 147.46 → 165.36 | +12.1% | 169.99 → 189.89 | +11.7% |
| 归并排序，随机采样 MTP | 153.70 → 156.17 | +1.6% | 139.56 → 142.24 | +1.9% |
| 归并排序，关闭 MTP | 117.98 → 118.75 | +0.7% | 140.95 → 141.75 | +0.6% |
| 连续数字，贪心 MTP | 214.09 → 214.09 | 约 0% | 244.61 → 246.11 | +0.6% |
| 4,214 token 冷 prefill | 3,969.97 → 4,210.36 | +6.1% | 4,234.73 → 4,521.08 | +6.8% |
| 命中 4,209 token 后的首 token 延迟，毫秒 | 194.49 → 32.92 | −83.1% | 43.36 → 27.13 | −37.4% |

首次输入的首 token 延迟分别从 1,061.47 降至 1,000.87 毫秒、从 995.10 降至 932.08 毫秒。重复输入时只需计算余下的 5 个 token。缓存命中的延迟单独报告，不能折算为冷 prefill 吞吐。

- 基线和优化版均以 Release 模式在 Debian 上构建，GCC 14.2、CUDA 13.5、SM 86。双卡使用 pinned_wc 传输，P2P 关闭。启动参数为最大上下文 262144、最大批量 16、MTP 深度 4、Engram ram-fp8。每次只有一个活跃请求。fidelity 使用 fp8-tiered KV，speed 使用 fp4-vram KV。
- 使用独立回环端口和空白 Radix 缓存目录，L1 上限 4 GiB，NVMe 缓存关闭。第一轮先测试基线，定位缓存碎片与调度问题。第二轮先测试优化版，随后基线，每版从 fidelity 切至 speed。机器保留原有频率控制。样本量小，低个位数差异可能受温度和频率影响。
- 每组 decode 输出 128 token，按首 token 之后的 127 个 token 计算速度。每种提示先预热一次。随机测试使用 seed 12345、temperature 0.7、top_k 20、top_p 0.8、presence_penalty 1.5。三种惩罚分别为 presence 1.5、frequency 0.1、repetition 1.05。
- 每轮更换库存查询的开头，确认首次缓存命中为零，立即重复后命中 4,209 个 token。两次都正确返回 ORCHID。冷 prefill 吞吐用实际新计算的 token 数除以服务端排队至首 token 的时间，包含缓存保存等开销。
- 两种模式各 31 对 API 消息，含 6 对预热，共 62 对。每对的消息 SHA-256、输入数、缓存命中数、生成数都相同。比较的是 API 返回的完整 message 对象，未逐个比对原始 logits。带惩罚及不带惩罚的代码贪心输出也分别与关闭 MTP 时一致。每种模式另有 4 次内置基准检查。
- 此次 A/B 覆盖单请求、短输入解码和约 4K 输入。未测端到端 256K 长文、并发吞吐和持续负载。

## 最后一次内核调整

上表测量完成后，进一步将 QSA 直方图改为直接计数，由一个 warp 并行定位目标桶，并将四行共享权重的 MoE 路由门槛从 128 调到 512。为避免再次中断服务，最终两项调整在原服务空闲时做了独立的 GPU 对照，未重新测量整模型。下表的时间不能叠加进上表。

同一测试调用分别链接原版与最终版内核库，顺序为原版、优化版、优化版、原版。每组 3 次，每版共 6 个测量值，取中位数。原始计时见 [kernels.csv](kernels.csv)。

| 测试 | 原版 | 最终版 |
| --- | ---: | ---: |
| QSA 256K 上下文，单次 FP8 打分和 Top-512 索引 | 105.23 µs | 75.14 µs |
| MoE 路由，每层 128 行 | 0.1100 ms | 0.1135 ms |
| MoE 路由，每层 512 行 | 0.2960 ms | 0.2805 ms |
| MoE 路由，每层 2,048 行 | 1.1115 ms | 0.8280 ms |

128 行走原单行内核，未观察到加速。QSA 合成输入选中 512/512 个指定块并识别 2/2 个冷块，跨分块同分选择和因果顺序通过。路由对 513 行、归一化开关及平分样例，与逐行参考逐位相同。

第二轮整模型测试前，CUDA 内核、prefill、真实权重 golden 和 3 组 CTest 均通过。真实权重中，L3 的 2,600 token 索引和 HF 参考重叠 511/512，满足仓库阈值。最后一次调整后，双卡机重新编译并通过主机测试、QSA 和路由专项测试。bruce-mini 使用 Apple Clang 21 编译不含 CUDA 的 Debug 版本，三组主机测试连续 3 轮通过。

另在 bruce-mini 上使用 AddressSanitizer 和 UndefinedBehaviorSanitizer 编译并运行主机测试。首轮检测发现合成 safetensors 样本中的浮点载荷未按四字节对齐，测试已改为逐字节校验全部载荷。修复后 3 组检查全部通过。

## 复核与重跑

在仓库根目录执行以下命令即可离线核对四个 JSONL 文件。对比脚本遇到配置差异、样本缺失、重复记录、消息或 token 数不一致时会报错。

```sh
d=docs/benchmarks/dual-3060
python3 tools/parity/bench_inference.py --compare "$d/base.fidelity.jsonl" "$d/opt.fidelity.jsonl"
python3 tools/parity/bench_inference.py --compare "$d/base.speed.jsonl" "$d/opt.speed.jsonl"
```

在拥有足够空闲显存的专用测试实例上，每个版本使用独立空缓存目录。以下命令中的 AIT_SERVER 指向相应版本的可执行文件，PACK_DIR 指向同一份 Q4Pack。

```sh
cache_dir=$(mktemp -d)
"$AIT_SERVER" --pack-dir "$PACK_DIR" --profile fidelity --max-batch-size 16 \
  --mtp-steps 4 --max-context 262144 --host 127.0.0.1 --port 18089 \
  --radix-cache-dir "$cache_dir" --radix-ram-gb 4 --radix-nvme-gb 0 --verbose
```

服务就绪后，在另一个终端运行。基线设为 `variant=base`，新版设为 `variant=opt`。切换配置只针对该测试实例。

```sh
variant=opt
check=
if [ "$variant" = opt ]; then check=--check-benchmark; fi
python3 tools/parity/bench_inference.py $check > "$variant.fidelity.jsonl"
curl -fsS -H 'Content-Type: application/json' -d '{"profile":"speed","mtp_steps":4}' \
  http://127.0.0.1:18089/api/config/profile
python3 tools/parity/bench_inference.py $check > "$variant.speed.jsonl"
```

最终 CUDA 构建也支持分别运行 `build/tests/test_kernels --qsa-only` 和 `build/tests/test_prefill_perf --router-only`。这两项使用合成输入，无需加载整个模型。
