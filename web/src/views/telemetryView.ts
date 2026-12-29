import { renderTpsSparkline } from '../charts';
import type {
  EngineOptimizations,
  KvMode,
  NormalizedGpu,
  NormalizedTelemetry,
  OptimizationToggleKey,
  ThermalTier,
  TpsHistoryPoint,
} from '../types';

export interface TelemetryViewControls {
  onKvModeChange: (kvMode: KvMode) => void;
  onMtpStepsChange: (mtpSteps: number) => void;
  onOptimizationToggle: (key: OptimizationToggleKey, enabled: boolean) => void;
}

interface OptSwitchDom {
  key: OptimizationToggleKey;
  tile: HTMLElement;
  input: HTMLInputElement;
  desc: HTMLElement;
  stateBadge: HTMLElement;
}

function fmt(val: number | null, digits = 1, suffix = ''): string {
  if (val === null || !Number.isFinite(val)) return '—';
  return `${val.toFixed(digits)}${suffix}`;
}

function fmtInt(val: number | null): string {
  if (val === null || !Number.isFinite(val)) return '—';
  return Math.round(val).toLocaleString('zh-CN');
}

function fmtLatencyMs(ms: number): string {
  if (!Number.isFinite(ms) || ms <= 0) return '0 ms';
  if (ms >= 10_000) return `${(ms / 1000).toFixed(2)} s`;
  if (ms >= 1_000) return `${(ms / 1000).toFixed(2)} s`;
  return `${ms.toFixed(0)} ms`;
}

function mbToGib(mb: number): number {
  return mb / 1024;
}

function fmtUptime(sec: number): string {
  const s = Math.max(0, Math.floor(sec));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const rem = s % 60;
  if (h > 0) return `运行 ${h}小时${String(m).padStart(2, '0')}分`;
  if (m > 0) return `运行 ${m}分${String(rem).padStart(2, '0')}秒`;
  return `运行 ${rem}秒`;
}

const THERMAL_META: Record<ThermalTier, { label: string; meterClass: string }> = {
  cool: { label: '低温', meterClass: 'meter meter-cyan' },
  normal: { label: '正常', meterClass: 'meter meter-emerald' },
  warm: { label: '偏高', meterClass: 'meter meter-orange' },
  hot: { label: '过热', meterClass: 'meter meter-rose' },
};

interface GpuDomRefs {
  root: HTMLElement;
  title: HTMLElement;
  codename: HTMLElement;
  pciBus: HTMLElement;
  utilVal: HTMLElement;
  utilBar: HTMLProgressElement;
  tempVal: HTMLElement;
  tempBadge: HTMLElement;
  tempBar: HTMLProgressElement;
  powerVal: HTMLElement;
  powerLimitEl: HTMLElement;
  powerBar: HTMLProgressElement;
  vramSummary: HTMLElement;
  vramPct: HTMLElement;
  segMoe: HTMLElement;
  segDense: HTMLElement;
  segMtp: HTMLElement;
  segKv: HTMLElement;
  segState: HTMLElement;
  segArena: HTMLElement;
  legMoe: HTMLElement;
  legDense: HTMLElement;
  legMtp: HTMLElement;
  legKv: HTMLElement;
  legState: HTMLElement;
  legArena: HTMLElement;
  fanVal: HTMLElement;
  clocksVal: HTMLElement;
  memUtilVal: HTMLElement;
  pcieLinkVal: HTMLElement;
  pcieBwVal: HTMLElement;
  throttleBadge: HTMLElement;
}

export class TelemetryView {
  private container: HTMLElement;
  private controls?: TelemetryViewControls;

  // Row 1 — Card 1: Decode TPS
  private decodeTpsEl!: HTMLElement;
  private heroSubLine1El!: HTMLElement;
  private heroSubLine2El!: HTMLElement;
  private allreduceEl!: HTMLElement;
  private slotsStripEl!: HTMLElement;
  private batchSummaryEl!: HTMLElement;
  private queuedSummaryEl!: HTMLElement;
  private batchPipsEl!: HTMLElement;
  private sparkSvg!: SVGSVGElement;
  private sparkStatsEl!: HTMLElement;

  // Row 1 — Card 2: Prefill / TTFT / MTP
  private prefillTpsEl!: HTMLElement;
  private mtpStepsEl!: HTMLElement;
  private lastTtftEl!: HTMLElement;
  private avgTtftEl!: HTMLElement;
  private mtpSpeedupEl!: HTMLElement;
  private mtpEffTokEl!: HTMLElement;
  private mtpAcceptEl!: HTMLElement;
  private mtpBar!: HTMLProgressElement;

  // Row 1 — Card 3: Context & 3-Tier Cache
  private ctxPctEl!: HTMLElement;
  private ctxUsageEl!: HTMLElement;
  private ctxBar!: HTMLProgressElement;
  private qsaHitEl!: HTMLElement;
  private qsaSubEl!: HTMLElement;
  private radixHitEl!: HTMLElement;
  private radixSubEl!: HTMLElement;
  private engramUsEl!: HTMLElement;
  private engramSubEl!: HTMLElement;
  private cudaGraphEl!: HTMLElement;
  private vitSubEl!: HTMLElement;

  // Row 1 meta
  private engineUptimeEl!: HTMLElement;

  // Row 1.5 — Acceleration & KV Cache Control Card
  private optSummaryPillEl!: HTMLElement;
  private kvExtraBadgeEl!: HTMLElement;
  private kvButtons = new Map<KvMode, HTMLButtonElement>();
  private mtpButtons = new Map<number, HTMLButtonElement>();
  private optSwitches = new Map<OptimizationToggleKey, OptSwitchDom>();
  private controlBusy = false;
  private controlBusyLabel = '';
  private pendingOptKeys = new Set<OptimizationToggleKey>();
  private currentKvMode: KvMode = 'fp4-vram';
  private currentMtpSteps = 3;
  private currentOpts: EngineOptimizations = {
    frspecAvailable: true,
    frspecEnabled: true,
    draftVocabSize: 131072,
    suffixSpec: true,
    suffixBurst: true,
    int8Prefill: true,
    deltanetFastScan: true,
  };

  // Row 2 — Dual GPUs
  private gpuRefs: GpuDomRefs[] = [];

  // Row 3 — CPU
  private cpuModelEl!: HTMLElement;
  private cpuBoostBadgeEl!: HTMLElement;
  private cpuTotalEl!: HTMLElement;
  private cpuClockEl!: HTMLElement;
  private cpuTempEl!: HTMLElement;
  private cpuLoadAvgEl!: HTMLElement;
  private cpuThreadBars: HTMLElement[] = [];
  private cpuThreadCols: HTMLElement[] = [];
  private cpuThreadsNoteEl!: HTMLElement;

  // Row 3 — RAM
  private ramSummaryEl!: HTMLElement;
  private ramPinnedEl!: HTMLElement;
  private ramSwapEl!: HTMLElement;
  private ramSegEngram!: HTMLElement;
  private ramSegEmbed!: HTMLElement;
  private ramSegCold!: HTMLElement;
  private ramSegOs!: HTMLElement;
  private ramLegEngram!: HTMLElement;
  private ramLegEmbed!: HTMLElement;
  private ramLegCold!: HTMLElement;
  private ramLegOs!: HTMLElement;
  private ramLegFree!: HTMLElement;

  // Row 3 — NVMe
  private nvmeTempEl!: HTMLElement;
  private nvmeTempBadgeEl!: HTMLElement;
  private nvmeReadEl!: HTMLElement;
  private nvmeWriteEl!: HTMLElement;
  private nvmeIopsEl!: HTMLElement;
  private nvmeCapEl!: HTMLElement;
  private nvmeCapBar!: HTMLProgressElement;
  private nvmeUringEl!: HTMLElement;
  private nvmeUringBar!: HTMLProgressElement;
  private nvmeRadixL2El!: HTMLElement;

  constructor(container: HTMLElement, controls?: TelemetryViewControls) {
    this.container = container;
    this.controls = controls;
    if (!('switch' in HTMLInputElement.prototype)) {
      document.documentElement.classList.add('no-native-switch');
    }
    this.buildDom();
  }

  private buildDom(): void {
    this.container.innerHTML = `
      <section class="telemetry-section" aria-label="核心推理性能">
        <div class="section-bar">
          <h2>核心推理性能</h2>
          <span class="section-meta mono" id="tel-engine-uptime">等待后端遥测数据…</span>
        </div>

        <div class="perf-grid">
          <!-- Card 1: Decode TPS -->
          <article class="panel panel-hero" id="card-decode-hero">
            <div class="panel-head">
              <div class="card-heading">
                <h3 class="card-kicker">实时生成速度</h3>
                <span class="card-sub-tag mono">Decode TPS</span>
              </div>
              <span class="pill pill-subtle mono" id="tel-allreduce">互联 —</span>
            </div>

            <div class="hero-primary-row">
              <div class="hero-value-wrap">
                <span class="hero-value mono" id="tel-decode-tps">—</span>
                <span class="hero-unit">tok/s</span>
              </div>
              <div class="hero-sub-stack">
                <span class="sub-kv" id="tel-hero-sub1">待机中 · 等待请求</span>
                <span class="sub-kv" id="tel-hero-sub2">无 MTP 基准 —</span>
              </div>
            </div>

            <div class="slots-strip" id="tel-slots-strip" aria-label="并发批处理槽位状态">
              <div class="slots-text">
                <span id="tel-batch-slots">并发槽位 0 / 4</span>
                <span class="slots-sep" aria-hidden="true">·</span>
                <span id="tel-queued-summary" class="slots-queue">排队 0</span>
              </div>
              <div class="batch-pips" id="tel-batch-pips">
                <span class="batch-pip mono" data-active="false">S0</span>
                <span class="batch-pip mono" data-active="false">S1</span>
                <span class="batch-pip mono" data-active="false">S2</span>
                <span class="batch-pip mono" data-active="false">S3</span>
              </div>
            </div>

            <figure class="sparkline-figure">
              <div class="sparkline-meta">
                <span class="k">60 秒吞吐趋势</span>
                <span class="mono k" id="tel-spark-stats">最小 — · 均值 — · 峰值 —</span>
              </div>
              <svg class="sparkline-svg" id="tel-spark-svg" role="img" aria-label="最近 60 秒实时生成速度折线图"></svg>
            </figure>
          </article>

          <!-- Card 2: Prefill / TTFT / MTP -->
          <article class="panel perf-card" id="card-prefill-mtp">
            <div class="panel-head">
              <div class="card-heading">
                <h3 class="card-kicker">预填充与首字响应</h3>
                <span class="card-sub-tag mono">Prefill / TTFT</span>
              </div>
              <span class="pill pill-cyan mono" id="tel-mtp-steps">MTP K=4</span>
            </div>

            <div class="metric-primary">
              <span class="metric-value mono" id="tel-prefill-tps">—</span>
              <span class="metric-unit">tok/s（预填充速度）</span>
            </div>

            <dl class="kv-grid kv-grid-2">
              <div class="kv-cell">
                <dt>最新首字延迟 (TTFT)</dt>
                <dd class="mono" id="tel-last-ttft">—</dd>
              </div>
              <div class="kv-cell">
                <dt>平均首字延迟 (TTFT)</dt>
                <dd class="mono" id="tel-avg-ttft">—</dd>
              </div>
            </dl>

            <div class="mtp-panel">
              <div class="mtp-top-row">
                <div>
                  <span class="k">MTP 投机加速倍率</span>
                  <div class="mtp-speedup-line">
                    <strong class="mono mtp-speedup-num accent-emerald" id="tel-mtp-speedup">—</strong>
                    <span class="mono k" id="tel-mtp-eff">每步 — tok</span>
                  </div>
                </div>
                <div class="mtp-accept-badge">
                  <span class="k">接受率</span>
                  <strong class="mono" id="tel-mtp-accept">—</strong>
                </div>
              </div>
              <progress id="tel-mtp-bar" class="meter meter-emerald" max="100" value="0" aria-label="MTP 投机接受率"></progress>
            </div>
          </article>

          <!-- Card 3: 256K Context & 3-Tier Cache -->
          <article class="panel perf-card" id="card-context-cache">
            <div class="panel-head">
              <div class="card-heading">
                <h3 class="card-kicker">上下文与三级缓存</h3>
                <span class="card-sub-tag mono">256K KV</span>
              </div>
              <span class="mono ctx-pct" id="tel-ctx-pct">0.0%</span>
            </div>

            <div class="meter-block ctx-meter-block">
              <div class="meter-label">
                <label for="tel-ctx-bar">当前上下文占用</label>
                <span class="mono" id="tel-ctx-usage">0 / 262,144</span>
              </div>
              <progress id="tel-ctx-bar" class="meter meter-cyan" max="262144" value="0"></progress>
            </div>

            <dl class="cache-grid-2x2">
              <div class="cache-cell">
                <dt>QSA 热 KV 命中率</dt>
                <dd class="mono cache-val" id="tel-qsa-hit">—</dd>
                <span class="cache-sub mono" id="tel-qsa-sub">未命中拉取 —</span>
              </div>
              <div class="cache-cell">
                <dt>Radix 前缀命中率</dt>
                <dd class="mono cache-val" id="tel-radix-hit">—</dd>
                <span class="cache-sub mono" id="tel-radix-sub">L2 快照 —</span>
              </div>
              <div class="cache-cell">
                <dt>Engram 查表延迟</dt>
                <dd class="mono cache-val" id="tel-engram-us">—</dd>
                <span class="cache-sub mono" id="tel-engram-sub">缓存命中 —</span>
              </div>
              <div class="cache-cell">
                <dt>CUDA Graph / 视觉编码</dt>
                <dd class="cache-val-badge">
                  <span class="pill pill-subtle" id="tel-cuda-graph">检测中</span>
                </dd>
                <span class="cache-sub mono" id="tel-vit-sub">最近视觉 —</span>
              </div>
            </dl>
          </article>
        </div>
      </section>

      <section class="telemetry-section" aria-label="加速引擎与 KV 缓存控制">
        <div class="section-bar">
          <h2>加速引擎与 KV 缓存控制</h2>
          <span class="section-meta">零重载实时热切换 · 跨标签页与 SSE 自动同步</span>
        </div>

        <article class="panel opt-control-panel" id="card-opt-controls">
          <div class="opt-bar-grid">
            <div class="opt-control-group">
              <div class="opt-group-head">
                <h3 class="opt-group-title" id="opt-kv-label">KV 缓存模式</h3>
                <span class="pill pill-amber mono" id="opt-kv-extra-badge" hidden></span>
              </div>
              <div class="opt-seg-group" role="group" aria-labelledby="opt-kv-label">
                <button
                  type="button"
                  id="btn-kv-fp8-tiered"
                  class="opt-seg-btn"
                  data-kv-mode="fp8-tiered"
                  aria-pressed="false"
                >
                  <span class="opt-seg-name">FP8 分层</span>
                  <span class="opt-seg-hint">高保真默认</span>
                </button>
                <button
                  type="button"
                  id="btn-kv-fwht4-vram"
                  class="opt-seg-btn"
                  data-kv-mode="fwht4-vram"
                  aria-pressed="false"
                >
                  <span class="opt-seg-name">FWHT-4 全显存</span>
                  <span class="opt-seg-hint">256K 提速</span>
                </button>
                <button
                  type="button"
                  id="btn-kv-fwht-k4v3-vram"
                  class="opt-seg-btn"
                  data-kv-mode="fwht-k4v3-vram"
                  aria-pressed="false"
                >
                  <span class="opt-seg-name">FWHT-K4V3</span>
                  <span class="opt-seg-hint">省显存常驻</span>
                </button>
                <button
                  type="button"
                  id="btn-kv-fp4-vram"
                  class="opt-seg-btn"
                  data-kv-mode="fp4-vram"
                  aria-pressed="true"
                >
                  <span class="opt-seg-name">FP4 全显存</span>
                  <span class="opt-seg-hint">极速默认</span>
                </button>
              </div>
            </div>

            <div class="opt-control-group opt-mtp-col">
              <div class="opt-group-head">
                <h3 class="opt-group-title" id="opt-mtp-label">MTP 投机深度</h3>
                <span class="pill pill-emerald mono" id="opt-summary-pill">5/5 优化运行中</span>
              </div>
              <div class="opt-mtp-group" role="group" aria-labelledby="opt-mtp-label">
                <button type="button" id="btn-mtp-0" class="opt-mtp-btn mono" data-mtp-steps="0" aria-pressed="false">0 (关)</button>
                <button type="button" id="btn-mtp-2" class="opt-mtp-btn mono" data-mtp-steps="2" aria-pressed="false">K=2</button>
                <button type="button" id="btn-mtp-3" class="opt-mtp-btn mono" data-mtp-steps="3" aria-pressed="true">K=3</button>
                <button type="button" id="btn-mtp-4" class="opt-mtp-btn mono" data-mtp-steps="4" aria-pressed="false">K=4</button>
              </div>
            </div>
          </div>

          <div class="opt-switches-wrap">
            <div class="opt-group-head">
              <h3 class="opt-group-title">实时加速特性开关</h3>
              <span class="k">无需重启服务，不丢弃 Radix KV 前缀缓存</span>
            </div>

            <div class="opt-switch-grid">
              <div class="opt-tile" id="opt-tile-frspec_enabled" data-opt-key="frspec_enabled">
                <div class="opt-tile-top">
                  <label for="opt-sw-frspec_enabled" class="opt-tile-title">FR-Spec 128K</label>
                  <input
                    id="opt-sw-frspec_enabled"
                    name="frspec_enabled"
                    type="checkbox"
                    switch
                    checked
                    class="opt-switch-input"
                    aria-describedby="opt-desc-frspec_enabled"
                  />
                </div>
                <p id="opt-desc-frspec_enabled" class="opt-tile-desc">草稿词表频次裁剪，零重载切换 128K / 248K</p>
                <span id="opt-state-frspec_enabled" class="opt-tile-state mono">已开启 · 128K</span>
              </div>

              <div class="opt-tile" id="opt-tile-suffix_spec" data-opt-key="suffix_spec">
                <div class="opt-tile-top">
                  <label for="opt-sw-suffix_spec" class="opt-tile-title">CPU SuffixDecoding</label>
                  <input
                    id="opt-sw-suffix_spec"
                    name="suffix_spec"
                    type="checkbox"
                    switch
                    checked
                    class="opt-switch-input"
                    aria-describedby="opt-desc-suffix_spec"
                  />
                </div>
                <p id="opt-desc-suffix_spec" class="opt-tile-desc">零显存 CPU 混合后缀投机，代码改写高倍加速</p>
                <span id="opt-state-suffix_spec" class="opt-tile-state mono">已开启</span>
              </div>

              <div class="opt-tile" id="opt-tile-suffix_burst" data-opt-key="suffix_burst">
                <div class="opt-tile-top">
                  <label for="opt-sw-suffix_burst" class="opt-tile-title">高阶突发验证</label>
                  <input
                    id="opt-sw-suffix_burst"
                    name="suffix_burst"
                    type="checkbox"
                    switch
                    checked
                    class="opt-switch-input"
                    aria-describedby="opt-desc-suffix_burst"
                  />
                </div>
                <p id="opt-desc-suffix_burst" class="opt-tile-desc">Tensor-Core 后缀突发 K=20..63（依赖 Suffix）</p>
                <span id="opt-state-suffix_burst" class="opt-tile-state mono">已开启 · K≤63</span>
              </div>

              <div class="opt-tile" id="opt-tile-int8_prefill" data-opt-key="int8_prefill">
                <div class="opt-tile-top">
                  <label for="opt-sw-int8_prefill" class="opt-tile-title">INT8-TC 预填充</label>
                  <input
                    id="opt-sw-int8_prefill"
                    name="int8_prefill"
                    type="checkbox"
                    switch
                    checked
                    class="opt-switch-input"
                    aria-describedby="opt-desc-int8_prefill"
                  />
                </div>
                <p id="opt-desc-int8_prefill" class="opt-tile-desc">sm_86 W8A8/W4A8 矩阵核 + 融合 AR+HC</p>
                <span id="opt-state-int8_prefill" class="opt-tile-state mono">已开启</span>
              </div>

              <div class="opt-tile" id="opt-tile-deltanet_fast_scan" data-opt-key="deltanet_fast_scan">
                <div class="opt-tile-top">
                  <label for="opt-sw-deltanet_fast_scan" class="opt-tile-title">DeltaNet 快速扫描</label>
                  <input
                    id="opt-sw-deltanet_fast_scan"
                    name="deltanet_fast_scan"
                    type="checkbox"
                    switch
                    checked
                    class="opt-switch-input"
                    aria-describedby="opt-desc-deltanet_fast_scan"
                  />
                </div>
                <p id="opt-desc-deltanet_fast_scan" class="opt-tile-desc">FP16-TC 分块-64 线性扫描，下个分块即生效</p>
                <span id="opt-state-deltanet_fast_scan" class="opt-tile-state mono">已开启 · FP16-TC</span>
              </div>
            </div>
          </div>
        </article>
      </section>

      <section class="telemetry-section" aria-label="双卡 RTX 3060 监控">
        <div class="section-bar">
          <h2>双卡 RTX 3060 监控</h2>
          <span class="section-meta mono">总显存 24 GB · 可用 23.30 GiB · 双卡 EP=2 / TP=2 并行</span>
        </div>
        <div class="gpu-grid" id="tel-gpu-grid"></div>
      </section>

      <section class="telemetry-section" aria-label="主机硬件健康">
        <div class="section-bar">
          <h2>主机硬件健康</h2>
          <span class="section-meta mono">处理器 · 64 GB DDR4 一级内存 · 1 TB Gen4 NVMe 二级缓存</span>
        </div>
        <div class="host-grid">
          <!-- CPU Card -->
          <article class="panel host-card" id="card-cpu">
            <div class="panel-head">
              <div>
                <span class="eyebrow">处理器</span>
                <h3 class="card-title" id="tel-cpu-model">AMD Ryzen 7 5700X</h3>
              </div>
              <span class="pill pill-subtle" id="tel-cpu-boost-badge">睿频检测中</span>
            </div>

            <div class="cpu-metrics-row">
              <div class="mini-stat">
                <span class="k">总占用率</span>
                <strong class="mono stat-lg" id="tel-cpu-total">—</strong>
              </div>
              <div class="mini-stat">
                <span class="k">实时主频</span>
                <strong class="mono stat-lg" id="tel-cpu-clock">—</strong>
              </div>
              <div class="mini-stat">
                <span class="k">核心温度</span>
                <strong class="mono stat-lg" id="tel-cpu-temp">—</strong>
              </div>
            </div>

            <div class="threads-header">
              <span class="k">16 线程实时负载 (T0–T15)</span>
              <span class="mono k" id="tel-cpu-loadavg">1/5/15m 负载 —</span>
            </div>
            <div class="threads-grid" id="tel-cpu-threads" role="img" aria-label="16 线程处理器占用率柱状图"></div>
            <p class="sensor-note" id="tel-cpu-threads-note" hidden></p>
          </article>

          <!-- RAM Card -->
          <article class="panel host-card" id="card-ram">
            <div class="panel-head">
              <div>
                <span class="eyebrow">系统内存 · 64 GB DDR4</span>
                <h3 class="card-title mono" id="tel-ram-summary">— / 64.0 GiB</h3>
              </div>
              <span class="pill pill-indigo mono" id="tel-ram-pinned">锁页 — GiB</span>
            </div>

            <div class="stacked-bar-wrap">
              <div class="stacked-bar ram-bar" role="img" aria-label="系统内存分层占用条">
                <span class="seg seg-engram" id="ram-seg-engram"></span>
                <span class="seg seg-embed" id="ram-seg-embed"></span>
                <span class="seg seg-cold" id="ram-seg-cold"></span>
                <span class="seg seg-os" id="ram-seg-os"></span>
              </div>
            </div>

            <ul class="legend-grid" role="list">
              <li><span class="swatch seg-engram"></span><span>Engram 查表</span><strong class="mono" id="ram-leg-engram">—</strong></li>
              <li><span class="swatch seg-embed"></span><span>词表与视觉塔</span><strong class="mono" id="ram-leg-embed">—</strong></li>
              <li><span class="swatch seg-cold"></span><span>冷 KV 与 Radix</span><strong class="mono" id="ram-leg-cold">—</strong></li>
              <li><span class="swatch seg-os"></span><span>系统占用</span><strong class="mono" id="ram-leg-os">—</strong></li>
              <li><span class="swatch seg-free"></span><span>空闲内存</span><strong class="mono" id="ram-leg-free">—</strong></li>
              <li><span class="swatch seg-swap"></span><span>Swap 交换区</span><strong class="mono" id="tel-ram-swap">—</strong></li>
            </ul>
          </article>

          <!-- NVMe Card -->
          <article class="panel host-card" id="card-nvme">
            <div class="panel-head">
              <div>
                <span class="eyebrow">NVMe 固态硬盘</span>
                <h3 class="card-title">PCIe 4.0 ×4 高速存储</h3>
              </div>
              <span class="pill pill-subtle mono" id="tel-nvme-temp-badge">
                <span id="tel-nvme-temp">—</span>
              </span>
            </div>

            <div class="nvme-io-row">
              <div class="io-box">
                <span class="k">实时读取</span>
                <strong class="mono" id="tel-nvme-read">—</strong>
              </div>
              <div class="io-box">
                <span class="k">实时写入</span>
                <strong class="mono" id="tel-nvme-write">—</strong>
              </div>
              <div class="io-box">
                <span class="k">实时 IOPS</span>
                <strong class="mono" id="tel-nvme-iops">—</strong>
              </div>
            </div>

            <div class="meter-block">
              <div class="meter-label">
                <label for="tel-nvme-cap-bar">磁盘容量占用</label>
                <span class="mono" id="tel-nvme-cap">—</span>
              </div>
              <progress id="tel-nvme-cap-bar" class="meter meter-cyan" max="100" value="0"></progress>
            </div>

            <div class="meter-block">
              <div class="meter-label">
                <label for="tel-nvme-uring-bar">io_uring 缓存命中率</label>
                <span class="mono" id="tel-nvme-uring">—</span>
              </div>
              <progress id="tel-nvme-uring-bar" class="meter meter-violet" max="100" value="0"></progress>
            </div>

            <div class="micro-footer">
              <span class="k">Radix L2 磁盘快照</span>
              <span class="mono v" id="tel-nvme-radix-l2">— / 256 GB</span>
            </div>
          </article>
        </div>
      </section>
    `;

    // Row 1 refs
    this.engineUptimeEl = this.q('#tel-engine-uptime');
    this.decodeTpsEl = this.q('#tel-decode-tps');
    this.heroSubLine1El = this.q('#tel-hero-sub1');
    this.heroSubLine2El = this.q('#tel-hero-sub2');
    this.allreduceEl = this.q('#tel-allreduce');
    this.slotsStripEl = this.q('#tel-slots-strip');
    this.batchSummaryEl = this.q('#tel-batch-slots');
    this.queuedSummaryEl = this.q('#tel-queued-summary');
    this.batchPipsEl = this.q('#tel-batch-pips');
    this.sparkSvg = this.q<SVGSVGElement>('#tel-spark-svg');
    this.sparkStatsEl = this.q('#tel-spark-stats');

    this.prefillTpsEl = this.q('#tel-prefill-tps');
    this.mtpStepsEl = this.q('#tel-mtp-steps');
    this.lastTtftEl = this.q('#tel-last-ttft');
    this.avgTtftEl = this.q('#tel-avg-ttft');
    this.mtpSpeedupEl = this.q('#tel-mtp-speedup');
    this.mtpEffTokEl = this.q('#tel-mtp-eff');
    this.mtpAcceptEl = this.q('#tel-mtp-accept');
    this.mtpBar = this.q<HTMLProgressElement>('#tel-mtp-bar');

    this.ctxPctEl = this.q('#tel-ctx-pct');
    this.ctxUsageEl = this.q('#tel-ctx-usage');
    this.ctxBar = this.q<HTMLProgressElement>('#tel-ctx-bar');
    this.qsaHitEl = this.q('#tel-qsa-hit');
    this.qsaSubEl = this.q('#tel-qsa-sub');
    this.radixHitEl = this.q('#tel-radix-hit');
    this.radixSubEl = this.q('#tel-radix-sub');
    this.engramUsEl = this.q('#tel-engram-us');
    this.engramSubEl = this.q('#tel-engram-sub');
    this.cudaGraphEl = this.q('#tel-cuda-graph');
    this.vitSubEl = this.q('#tel-vit-sub');

    // Row 1.5 Optimization & KV Control refs
    this.optSummaryPillEl = this.q('#opt-summary-pill');
    this.kvExtraBadgeEl = this.q('#opt-kv-extra-badge');

    const kvList: KvMode[] = ['fp8-tiered', 'fwht4-vram', 'fwht-k4v3-vram', 'fp4-vram'];
    for (const mode of kvList) {
      const btn = this.q<HTMLButtonElement>(`[data-kv-mode="${mode}"]`);
      this.kvButtons.set(mode, btn);
      btn.addEventListener('click', () => {
        if (!this.controlBusy && mode !== this.currentKvMode) {
          this.controls?.onKvModeChange(mode);
        }
      });
    }

    for (const steps of [0, 2, 3, 4]) {
      const btn = this.q<HTMLButtonElement>(`[data-mtp-steps="${steps}"]`);
      this.mtpButtons.set(steps, btn);
      btn.addEventListener('click', () => {
        if (!this.controlBusy && steps !== this.currentMtpSteps) {
          this.controls?.onMtpStepsChange(steps);
        }
      });
    }

    const hasNativeSwitch = 'switch' in HTMLInputElement.prototype;
    const optKeys: OptimizationToggleKey[] = [
      'frspec_enabled',
      'suffix_spec',
      'suffix_burst',
      'int8_prefill',
      'deltanet_fast_scan',
    ];
    for (const key of optKeys) {
      const tile = this.q(`#opt-tile-${key}`);
      const input = this.q<HTMLInputElement>(`#opt-sw-${key}`);
      const desc = this.q(`#opt-desc-${key}`);
      const stateBadge = this.q(`#opt-state-${key}`);
      if (!hasNativeSwitch) {
        input.setAttribute('role', 'switch');
      }
      this.optSwitches.set(key, { key, tile, input, desc, stateBadge });
      input.addEventListener('change', () => {
        this.controls?.onOptimizationToggle(key, input.checked);
      });
    }
    this.renderControlPanel();

    // Row 2 GPU cards
    const gpuGrid = this.q('#tel-gpu-grid');
    this.gpuRefs = [0, 1].map((idx) => this.createGpuCard(gpuGrid, idx));

    // Row 3 CPU refs
    this.cpuModelEl = this.q('#tel-cpu-model');
    this.cpuBoostBadgeEl = this.q('#tel-cpu-boost-badge');
    this.cpuTotalEl = this.q('#tel-cpu-total');
    this.cpuClockEl = this.q('#tel-cpu-clock');
    this.cpuTempEl = this.q('#tel-cpu-temp');
    this.cpuLoadAvgEl = this.q('#tel-cpu-loadavg');
    this.cpuThreadsNoteEl = this.q('#tel-cpu-threads-note');

    const threadsGrid = this.q('#tel-cpu-threads');
    for (let i = 0; i < 16; i += 1) {
      const col = document.createElement('div');
      col.className = 'thread-col';
      col.innerHTML = `
        <div class="thread-track"><span class="thread-fill"></span></div>
        <span class="thread-idx mono">${i}</span>
      `;
      threadsGrid.appendChild(col);
      this.cpuThreadBars.push(col.querySelector('.thread-fill') as HTMLElement);
      this.cpuThreadCols.push(col);
    }

    // Row 3 RAM refs
    this.ramSummaryEl = this.q('#tel-ram-summary');
    this.ramPinnedEl = this.q('#tel-ram-pinned');
    this.ramSwapEl = this.q('#tel-ram-swap');
    this.ramSegEngram = this.q('#ram-seg-engram');
    this.ramSegEmbed = this.q('#ram-seg-embed');
    this.ramSegCold = this.q('#ram-seg-cold');
    this.ramSegOs = this.q('#ram-seg-os');
    this.ramLegEngram = this.q('#ram-leg-engram');
    this.ramLegEmbed = this.q('#ram-leg-embed');
    this.ramLegCold = this.q('#ram-leg-cold');
    this.ramLegOs = this.q('#ram-leg-os');
    this.ramLegFree = this.q('#ram-leg-free');

    // Row 3 NVMe refs
    this.nvmeTempEl = this.q('#tel-nvme-temp');
    this.nvmeTempBadgeEl = this.q('#tel-nvme-temp-badge');
    this.nvmeReadEl = this.q('#tel-nvme-read');
    this.nvmeWriteEl = this.q('#tel-nvme-write');
    this.nvmeIopsEl = this.q('#tel-nvme-iops');
    this.nvmeCapEl = this.q('#tel-nvme-cap');
    this.nvmeCapBar = this.q<HTMLProgressElement>('#tel-nvme-cap-bar');
    this.nvmeUringEl = this.q('#tel-nvme-uring');
    this.nvmeUringBar = this.q<HTMLProgressElement>('#tel-nvme-uring-bar');
    this.nvmeRadixL2El = this.q('#tel-nvme-radix-l2');

    renderTpsSparkline(this.sparkSvg, []);
  }

  private createGpuCard(parent: HTMLElement, idx: number): GpuDomRefs {
    const card = document.createElement('article');
    card.className = 'panel gpu-card';
    const uid = `gpu-${idx}`;
    card.innerHTML = `
      <div class="gpu-head">
        <div class="gpu-title-row">
          <h3 class="gpu-title" data-ref="title">GPU ${idx} · RTX 3060</h3>
          <span class="chip-tag mono" data-ref="codename">${idx === 0 ? 'GA104' : 'GA106'}</span>
        </div>
        <span class="mono bus-id" data-ref="pciBus">0000:0${idx === 0 ? '8' : '9'}:00.0</span>
      </div>

      <!-- Primary Layer: Util / Temp (4-tier) / Power + VRAM Bar -->
      <div class="gpu-primary-meters">
        <div class="gpu-kpi">
          <div class="gpu-kpi-top">
            <label for="${uid}-util" class="k">GPU 利用率</label>
            <strong class="mono gpu-kpi-val" data-ref="utilVal">—</strong>
          </div>
          <progress id="${uid}-util" class="meter meter-cyan" max="100" value="0" data-ref="utilBar"></progress>
        </div>

        <div class="gpu-kpi">
          <div class="gpu-kpi-top">
            <label for="${uid}-temp" class="k">核心温度</label>
            <span class="temp-readout">
              <strong class="mono gpu-kpi-val" data-ref="tempVal">—</strong>
              <span class="temp-tag" data-state="cool" data-ref="tempBadge">低温</span>
            </span>
          </div>
          <progress id="${uid}-temp" class="meter meter-cyan" max="95" value="0" data-ref="tempBar"></progress>
        </div>

        <div class="gpu-kpi">
          <div class="gpu-kpi-top">
            <label for="${uid}-pwr" class="k">实时功耗</label>
            <span class="power-readout mono">
              <strong class="gpu-kpi-val" data-ref="powerVal">—</strong>
              <span class="k" data-ref="powerLimit">/ 170W</span>
            </span>
          </div>
          <progress id="${uid}-pwr" class="meter meter-amber" max="170" value="0" data-ref="powerBar"></progress>
        </div>
      </div>

      <div class="vram-section">
        <div class="meter-label">
          <span>显存占用 <span class="k">（11.65 GiB 可用上限）</span></span>
          <span class="mono">
            <strong data-ref="vramSummary">— / 11.65 GiB</strong>
            <span class="k" data-ref="vramPct">(0%)</span>
          </span>
        </div>
        <div class="stacked-bar-wrap">
          <div class="stacked-bar vram-bar" role="img" aria-label="GPU ${idx} 显存占用明细">
            <span class="seg seg-moe" data-ref="segMoe"></span>
            <span class="seg seg-dense" data-ref="segDense"></span>
            <span class="seg seg-mtp" data-ref="segMtp"></span>
            <span class="seg seg-kv" data-ref="segKv"></span>
            <span class="seg seg-state" data-ref="segState"></span>
            <span class="seg seg-arena" data-ref="segArena"></span>
          </div>
          <span class="vram-safe-marker" title="11.10 GiB 安全水位线" aria-hidden="true"></span>
        </div>
        <ul class="vram-legend" role="list">
          <li><span class="swatch seg-moe"></span><span>MoE 专家</span><span class="mono" data-ref="legMoe">—</span></li>
          <li><span class="swatch seg-dense"></span><span>稠密层</span><span class="mono" data-ref="legDense">—</span></li>
          <li><span class="swatch seg-mtp"></span><span>MTP/词头</span><span class="mono" data-ref="legMtp">—</span></li>
          <li><span class="swatch seg-kv"></span><span>热 KV</span><span class="mono" data-ref="legKv">—</span></li>
          <li><span class="swatch seg-state"></span><span>状态/索引</span><span class="mono" data-ref="legState">—</span></li>
          <li><span class="swatch seg-arena"></span><span>工作区</span><span class="mono" data-ref="legArena">—</span></li>
        </ul>
      </div>

      <!-- Secondary Layer: Clean 4-Cell Grid -->
      <dl class="gpu-secondary-grid">
        <div class="gpu-sec-cell">
          <dt>风扇转速</dt>
          <dd class="mono" data-ref="fanVal">—</dd>
        </div>
        <div class="gpu-sec-cell">
          <dt>核心 / 显存频率</dt>
          <dd class="mono" data-ref="clocksVal">—</dd>
          <span class="gpu-sec-sub mono" data-ref="memUtilVal">显存控制器 —</span>
        </div>
        <div class="gpu-sec-cell">
          <dt>PCIe 链路 &amp; 状态</dt>
          <dd class="mono" data-ref="pcieLinkVal">—</dd>
          <span class="gpu-sec-sub mono" data-ref="pcieBwVal">TX/RX —</span>
        </div>
        <div class="gpu-sec-cell">
          <dt>降频告警</dt>
          <dd>
            <span class="pill pill-emerald throttle-pill" data-ref="throttle">✓ 无降频</span>
          </dd>
        </div>
      </dl>
    `;
    parent.appendChild(card);

    const ref = <T extends HTMLElement = HTMLElement>(name: string) =>
      card.querySelector(`[data-ref="${name}"]`) as T;

    return {
      root: card,
      title: ref('title'),
      codename: ref('codename'),
      pciBus: ref('pciBus'),
      utilVal: ref('utilVal'),
      utilBar: ref<HTMLProgressElement>('utilBar'),
      tempVal: ref('tempVal'),
      tempBadge: ref('tempBadge'),
      tempBar: ref<HTMLProgressElement>('tempBar'),
      powerVal: ref('powerVal'),
      powerLimitEl: ref('powerLimit'),
      powerBar: ref<HTMLProgressElement>('powerBar'),
      vramSummary: ref('vramSummary'),
      vramPct: ref('vramPct'),
      segMoe: ref('segMoe'),
      segDense: ref('segDense'),
      segMtp: ref('segMtp'),
      segKv: ref('segKv'),
      segState: ref('segState'),
      segArena: ref('segArena'),
      legMoe: ref('legMoe'),
      legDense: ref('legDense'),
      legMtp: ref('legMtp'),
      legKv: ref('legKv'),
      legState: ref('legState'),
      legArena: ref('legArena'),
      fanVal: ref('fanVal'),
      clocksVal: ref('clocksVal'),
      memUtilVal: ref('memUtilVal'),
      pcieLinkVal: ref('pcieLinkVal'),
      pcieBwVal: ref('pcieBwVal'),
      throttleBadge: ref('throttle'),
    };
  }

  private q<T extends Element = HTMLElement>(selector: string): T {
    const el = this.container.querySelector(selector);
    if (!el) throw new Error(`缺少监控视图 DOM 元素: ${selector}`);
    return el as T;
  }

  setControlBusy(busy: boolean, label = ''): void {
    this.controlBusy = busy;
    this.controlBusyLabel = label;
    this.renderControlPanel();
  }

  setOptimizationPending(key: OptimizationToggleKey, pending: boolean): void {
    if (pending) this.pendingOptKeys.add(key);
    else this.pendingOptKeys.delete(key);
    this.renderControlPanel();
  }

  syncControlState(state: {
    kvMode?: KvMode;
    mtpSteps?: number;
    optimizations?: EngineOptimizations;
  }): void {
    if (state.kvMode !== undefined) this.currentKvMode = state.kvMode;
    if (state.mtpSteps !== undefined) this.currentMtpSteps = state.mtpSteps;
    if (state.optimizations !== undefined) this.currentOpts = state.optimizations;
    this.renderControlPanel();
  }

  private renderControlPanel(): void {
    // 1. KV mode segmented buttons
    let matchedKvButton = false;
    for (const [mode, btn] of this.kvButtons.entries()) {
      const active = mode === this.currentKvMode;
      if (active) matchedKvButton = true;
      btn.setAttribute('aria-pressed', String(active));
      btn.disabled = this.controlBusy;
    }
    if (!matchedKvButton) {
      this.kvExtraBadgeEl.hidden = false;
      this.kvExtraBadgeEl.textContent = `当前 ${this.currentKvMode}`;
    } else {
      this.kvExtraBadgeEl.hidden = true;
    }

    // 2. MTP step buttons
    for (const [steps, btn] of this.mtpButtons.entries()) {
      btn.setAttribute('aria-pressed', String(steps === this.currentMtpSteps));
      btn.disabled = this.controlBusy;
    }

    // 3. 5 real-time runtime optimization switches
    const o = this.currentOpts;
    let enabledCount = 0;
    if (o.frspecAvailable && o.frspecEnabled) enabledCount += 1;
    if (o.suffixSpec) enabledCount += 1;
    if (o.suffixSpec && o.suffixBurst) enabledCount += 1;
    if (o.int8Prefill) enabledCount += 1;
    if (o.deltanetFastScan) enabledCount += 1;

    if (this.controlBusy) {
      this.optSummaryPillEl.textContent = this.controlBusyLabel || '热切换中…';
      this.optSummaryPillEl.className = 'pill pill-cyan mono';
    } else if (this.pendingOptKeys.size > 0) {
      this.optSummaryPillEl.textContent = '正在应用开关…';
      this.optSummaryPillEl.className = 'pill pill-cyan mono';
    } else {
      this.optSummaryPillEl.textContent = `${enabledCount}/5 优化运行中`;
      this.optSummaryPillEl.className =
        enabledCount >= 4 ? 'pill pill-emerald mono' : 'pill pill-subtle mono';
    }

    const updateTile = (
      key: OptimizationToggleKey,
      checked: boolean,
      disabled: boolean,
      stateText: string,
      activeTone: 'on' | 'off' | 'muted',
      opts?: { unavailable?: boolean; dependentOff?: boolean; title?: string; descText?: string }
    ) => {
      const ref = this.optSwitches.get(key);
      if (!ref) return;
      const isPending = this.pendingOptKeys.has(key);
      if (!isPending) {
        ref.input.checked = checked;
      }
      ref.input.disabled = disabled || isPending;
      ref.tile.dataset.state = activeTone;
      ref.tile.dataset.pending = isPending ? 'true' : 'false';
      ref.tile.dataset.unavailable = opts?.unavailable ? 'true' : 'false';
      ref.tile.dataset.dependentOff = opts?.dependentOff ? 'true' : 'false';
      ref.tile.title = opts?.title ?? '';
      if (opts?.descText !== undefined) {
        ref.desc.textContent = opts.descText;
      }
      ref.stateBadge.textContent = isPending ? '切换中…' : stateText;
    };

    const vocabK = o.draftVocabSize > 0 ? `${Math.round(o.draftVocabSize / 1024)}K` : '128K';
    updateTile(
      'frspec_enabled',
      o.frspecAvailable && o.frspecEnabled,
      !o.frspecAvailable,
      !o.frspecAvailable
        ? '启动参数已禁用'
        : o.frspecEnabled
          ? `已开启 · ${vocabK}`
          : '已关闭 · 248K 全词表',
      !o.frspecAvailable ? 'muted' : o.frspecEnabled ? 'on' : 'off',
      {
        unavailable: !o.frspecAvailable,
        title: !o.frspecAvailable ? '启动参数已禁用 FR-Spec（需重启启用）' : '',
        descText: !o.frspecAvailable
          ? '启动参数已禁用 FR-Spec（需重启启用）'
          : '草稿词表频次裁剪，零重载切换 128K / 248K',
      }
    );

    updateTile(
      'suffix_spec',
      o.suffixSpec,
      false,
      o.suffixSpec ? '已开启' : '已关闭',
      o.suffixSpec ? 'on' : 'off'
    );

    updateTile(
      'suffix_burst',
      o.suffixBurst,
      !o.suffixSpec,
      !o.suffixSpec
        ? '需先启 Suffix'
        : o.suffixBurst
          ? '已开启 · K≤63'
          : '已关闭 · K≤15',
      !o.suffixSpec ? 'muted' : o.suffixBurst ? 'on' : 'off',
      {
        dependentOff: !o.suffixSpec,
        title: !o.suffixSpec ? '需先开启 CPU SuffixDecoding 才会生效' : '',
      }
    );

    updateTile(
      'int8_prefill',
      o.int8Prefill,
      false,
      o.int8Prefill ? '已开启 · INT8-TC' : '已关闭 · FP16/BF16',
      o.int8Prefill ? 'on' : 'off'
    );

    updateTile(
      'deltanet_fast_scan',
      o.deltanetFastScan,
      false,
      o.deltanetFastScan ? '已开启 · FP16-TC' : '已关闭 · BF16 基准',
      o.deltanetFastScan ? 'on' : 'off'
    );
  }

  update(snap: NormalizedTelemetry, history: TpsHistoryPoint[]): void {
    const { engine, inference, tiers, host } = snap;

    const profileZh = engine.profile === 'fidelity' ? '高保真 W8' : '极速 W4';
    this.engineUptimeEl.textContent = `${profileZh} · KV ${engine.kvMode} · ${fmtUptime(engine.uptimeSec)}`;

    if (!this.controlBusy) {
      this.currentKvMode = engine.kvMode;
      this.currentMtpSteps = engine.mtpSteps;
    }
    if (this.pendingOptKeys.size === 0) {
      this.currentOpts = engine.optimizations;
    }
    this.renderControlPanel();

    // Row 1 Card 1: Decode TPS + Slots + Sparkline
    const isIdle = engine.activeRequests === 0 && engine.activeBatchSize === 0;
    const lastAggTps = inference.aggregateDecodeTps || inference.decodeTps;
    const slotTps =
      inference.perSlotDecodeTps > 0
        ? inference.perSlotDecodeTps
        : engine.activeBatchSize > 0
          ? lastAggTps / engine.activeBatchSize
          : lastAggTps;

    const isMultiSlotBatch = !isIdle && engine.activeBatchSize > 1;
    const batchedMtpK =
      engine.activeBatchSize === 2
        ? Math.min(engine.mtpSteps, 3)
        : engine.activeBatchSize >= 3 && engine.activeBatchSize <= 4
          ? Math.min(engine.mtpSteps, 2)
          : 0;
    const isBatchedMtpActive =
      isMultiSlotBatch &&
      engine.mtpSteps > 0 &&
      (inference.mtpSpeedup > 1.05 ||
        (inference.rawTpsNoMtp > 0.5 && inference.decodeTps > inference.rawTpsNoMtp * 1.05));
    if (isIdle) {
      this.decodeTpsEl.textContent = '0.0';
      this.decodeTpsEl.dataset.idle = 'true';
      if (lastAggTps > 0.05) {
        const wasMultiSlot = slotTps > 0.05 && lastAggTps > slotTps * 1.15;
        if (wasMultiSlot) {
          this.heroSubLine1El.innerHTML = `<span class="idle-last-pill">待机 · 上次总吞吐 <strong class="mono">${lastAggTps.toFixed(1)} tok/s</strong></span>`;
          if (inference.rawTpsNoMtp > 0.05 && lastAggTps > inference.rawTpsNoMtp * 1.05) {
            const lastBatchSpeedup = lastAggTps / inference.rawTpsNoMtp;
            this.heroSubLine2El.innerHTML = `上次单槽 <strong class="mono">${slotTps.toFixed(1)} tok/s</strong> · 批处理投机 <strong class="mono">${lastBatchSpeedup.toFixed(2)}×</strong>`;
          } else {
            this.heroSubLine2El.innerHTML = `上次单槽 <strong class="mono">${slotTps.toFixed(1)} tok/s</strong> · 批处理并行`;
          }
        } else {
          this.heroSubLine1El.innerHTML = `<span class="idle-last-pill">待机 · 上次 <strong class="mono">${lastAggTps.toFixed(1)} tok/s</strong></span>`;
          this.heroSubLine2El.innerHTML =
            inference.rawTpsNoMtp > 0.05 && inference.rawTpsNoMtp < lastAggTps * 0.98
              ? `上次无 MTP <strong class="mono">${inference.rawTpsNoMtp.toFixed(1)} tok/s</strong>`
              : '当前无活跃推理请求';
        }
      } else {
        this.heroSubLine1El.innerHTML = `<span class="idle-last-pill">待机中 · 等待请求</span>`;
        this.heroSubLine2El.textContent = '单槽 0.0 tok/s · 无 MTP 0.0 tok/s';
      }
    } else if (isMultiSlotBatch) {
      this.decodeTpsEl.textContent = lastAggTps.toFixed(1);
      delete this.decodeTpsEl.dataset.idle;
      this.heroSubLine1El.innerHTML = `单槽 <strong class="mono accent-emerald">${slotTps.toFixed(1)} tok/s</strong> · ${engine.activeBatchSize} 路并发`;
      if (isBatchedMtpActive) {
        const perSlotRawNoMtp =
          inference.rawTpsNoMtp > 0.5 && engine.activeBatchSize > 0
            ? inference.rawTpsNoMtp / engine.activeBatchSize
            : slotTps / Math.max(1.0, inference.mtpSpeedup);
        this.heroSubLine2El.innerHTML = `无 MTP 基准 <strong class="mono">${perSlotRawNoMtp.toFixed(1)} tok/s</strong> · 批处理投机 ${inference.mtpSpeedup.toFixed(2)}×`;
      } else {
        this.heroSubLine2El.textContent = '并发批处理 · 未启 MTP';
      }
    } else {
      this.decodeTpsEl.textContent = lastAggTps.toFixed(1);
      delete this.decodeTpsEl.dataset.idle;
      this.heroSubLine1El.innerHTML = `单槽 <strong class="mono accent-emerald">${slotTps.toFixed(1)} tok/s</strong>`;
      if (
        engine.mtpSteps > 0 &&
        inference.rawTpsNoMtp > 0.05 &&
        inference.rawTpsNoMtp < slotTps * 0.99
      ) {
        this.heroSubLine2El.innerHTML = `无 MTP 基准 <strong class="mono">${inference.rawTpsNoMtp.toFixed(1)} tok/s</strong>`;
      } else if (engine.mtpSteps <= 0) {
        this.heroSubLine2El.textContent = 'MTP 已关闭 · 单槽直出';
      } else if (inference.rawTpsNoMtp > slotTps * 1.02) {
        this.heroSubLine2El.textContent = '单槽切换中 · 基准采样中';
      } else {
        this.heroSubLine2El.textContent = '单槽直出 · 未触发 MTP';
      }
    }

    const transportLabel = engine.p2pEnabled ? 'P2P' : 'Pinned-WC';
    this.allreduceEl.textContent = `双卡通信 ${inference.allreduceAvgUs.toFixed(2)} µs (${transportLabel})`;

    this.batchSummaryEl.textContent = `并发槽位 ${engine.activeBatchSize} / ${engine.maxBatchSize}`;
    this.queuedSummaryEl.textContent = `排队 ${engine.queuedRequests}`;
    this.queuedSummaryEl.className =
      engine.queuedRequests > 0 ? 'slots-queue slots-queue-warn' : 'slots-queue';

    const denseSlots = engine.maxBatchSize > 4;
    this.slotsStripEl.dataset.dense = denseSlots ? 'true' : 'false';
    this.batchPipsEl.dataset.dense = denseSlots ? 'true' : 'false';

    if (this.batchPipsEl.childElementCount !== engine.maxBatchSize) {
      this.batchPipsEl.innerHTML = '';
      for (let i = 0; i < engine.maxBatchSize; i += 1) {
        const pip = document.createElement('span');
        pip.className = 'batch-pip mono';
        pip.textContent = `S${i}`;
        this.batchPipsEl.appendChild(pip);
      }
    }
    for (let i = 0; i < this.batchPipsEl.childElementCount; i += 1) {
      const pip = this.batchPipsEl.children[i] as HTMLElement;
      pip.dataset.active = i < engine.activeBatchSize ? 'true' : 'false';
    }

    const stats = renderTpsSparkline(this.sparkSvg, history, denseSlots);
    this.sparkStatsEl.textContent = `最小 ${stats.min.toFixed(0)} · 均值 ${stats.avg.toFixed(0)} · 峰值 ${stats.peak.toFixed(0)}`;

    // Row 1 Card 2: Prefill / TTFT / MTP
    this.prefillTpsEl.textContent = fmtInt(inference.prefillTps);
    const activeBatchKLabel = batchedMtpK > 0 ? batchedMtpK : engine.mtpSteps;
    this.mtpStepsEl.textContent =
      engine.mtpSteps <= 0
        ? 'MTP 已关闭'
        : isBatchedMtpActive
          ? `MTP K=${activeBatchKLabel} · B=${engine.activeBatchSize} 批处理投机`
          : isMultiSlotBatch
            ? '并发批处理 · 未启 MTP'
            : `MTP K=${engine.mtpSteps}`;
    this.mtpStepsEl.className =
      engine.mtpSteps > 0 && (!isMultiSlotBatch || isBatchedMtpActive)
        ? 'pill pill-cyan mono'
        : 'pill pill-subtle mono';

    this.lastTtftEl.textContent = fmtLatencyMs(inference.lastTtftMs);
    this.avgTtftEl.textContent = fmtLatencyMs(inference.avgTtftMs);

    const acceptPct = engine.mtpSteps > 0 ? inference.mtpAcceptRate * 100 : 0;
    const effTokensPerStep =
      engine.mtpSteps > 0 ? inference.mtpAvgAcceptedTokens : 1.0;
    const displaySpeedup =
      engine.mtpSteps <= 0 || (isMultiSlotBatch && !isBatchedMtpActive)
        ? 1.0
        : isIdle && inference.mtpSpeedup <= 1.01 && effTokensPerStep > 1.01
          ? effTokensPerStep
          : inference.mtpSpeedup;
    this.mtpSpeedupEl.textContent = `${displaySpeedup.toFixed(2)}×`;
    this.mtpEffTokEl.textContent = isBatchedMtpActive
      ? `B=${engine.activeBatchSize} 批处理投机 · 每槽 ${effTokensPerStep.toFixed(2)} / ${activeBatchKLabel + 1} tok`
      : isMultiSlotBatch
        ? `并发批处理 B=${engine.activeBatchSize} · 单槽历史 ${effTokensPerStep.toFixed(2)} / ${engine.mtpSteps + 1} tok`
        : `每步 ${effTokensPerStep.toFixed(2)} / ${engine.mtpSteps + 1} tok`;
    this.mtpAcceptEl.textContent = `${acceptPct.toFixed(1)}%`;
    this.mtpBar.value = acceptPct;

    // Row 1 Card 3: 256K Context & 3-Tier Cache (2x2 Grid)
    const ctxPct = (inference.activeContextLen / engine.maxContext) * 100;
    this.ctxPctEl.textContent = `${ctxPct.toFixed(1)}%`;
    this.ctxUsageEl.textContent = `${fmtInt(inference.activeContextLen)} / ${fmtInt(engine.maxContext)}`;
    this.ctxBar.max = engine.maxContext;
    this.ctxBar.value = Math.min(engine.maxContext, inference.activeContextLen);

    this.qsaHitEl.textContent = `${(tiers.qsaHotKvHitRate * 100).toFixed(1)}%`;
    this.qsaSubEl.textContent = `未命中拉取 ${tiers.qsaMissFetchAvgUs.toFixed(1)} µs`;

    this.radixHitEl.textContent = `${(tiers.radixPrefixHitRate * 100).toFixed(1)}%`;
    this.radixSubEl.textContent = `L2 快照 ${host.radixL2UsedGb.toFixed(1)} GB`;

    this.engramUsEl.textContent = `${tiers.engramLookupAvgUs.toFixed(1)} µs`;
    this.engramSubEl.textContent = `缓存命中 ${(tiers.engramCacheHitRate * 100).toFixed(1)}%`;

    this.cudaGraphEl.textContent = engine.cudaGraphActive ? '● CUDA Graph 已启用' : '○ CUDA Graph 未启用';
    this.cudaGraphEl.className = engine.cudaGraphActive ? 'pill pill-emerald' : 'pill pill-subtle';
    this.vitSubEl.textContent =
      tiers.vitLastEncodeMs > 0
        ? `最近视觉 ${tiers.vitLastEncodeMs.toFixed(0)} ms`
        : '最近视觉 0 ms（待机）';

    // Row 2: Dual GPUs
    snap.gpus.forEach((gpu, idx) => {
      if (this.gpuRefs[idx]) {
        this.updateGpuCard(this.gpuRefs[idx], gpu);
      }
    });

    // Row 3 Card 1: CPU
    this.cpuModelEl.textContent = host.cpuModel;
    this.cpuTotalEl.textContent = `${host.cpuUtilPct.toFixed(1)}%`;
    this.cpuClockEl.textContent = host.cpuClockGhz !== null ? `${host.cpuClockGhz.toFixed(2)} GHz` : '—';
    this.cpuTempEl.textContent = host.cpuTempC !== null ? `${host.cpuTempC.toFixed(1)} °C` : '—';

    if (host.cpbDisabledWarning || host.cpbEnabled === false) {
      this.cpuBoostBadgeEl.textContent = '⚠ 睿频已关闭';
      this.cpuBoostBadgeEl.className = 'pill pill-amber';
    } else if (host.cpbEnabled === true) {
      this.cpuBoostBadgeEl.textContent = '● 睿频已开启';
      this.cpuBoostBadgeEl.className = 'pill pill-emerald';
    } else if (host.cpuClockGhz !== null) {
      this.cpuBoostBadgeEl.textContent = `${host.cpuClockGhz.toFixed(2)} GHz`;
      this.cpuBoostBadgeEl.className = 'pill pill-subtle mono';
    } else {
      this.cpuBoostBadgeEl.textContent = '睿频状态未知';
      this.cpuBoostBadgeEl.className = 'pill pill-subtle';
    }

    if (host.loadAvg) {
      this.cpuLoadAvgEl.textContent = `1/5/15m ${host.loadAvg[0].toFixed(2)} / ${host.loadAvg[1].toFixed(2)} / ${host.loadAvg[2].toFixed(2)}`;
    } else {
      this.cpuLoadAvgEl.textContent = '1/5/15m 负载 —';
    }

    if (host.cpuThreadsPct && host.cpuThreadsPct.length > 0) {
      this.cpuThreadsNoteEl.hidden = true;
      for (let i = 0; i < 16; i += 1) {
        const val = host.cpuThreadsPct[i] ?? 0;
        const bar = this.cpuThreadBars[i];
        bar.style.height = `${Math.max(4, Math.min(100, val))}%`;
        bar.dataset.level = val >= 85 ? 'hot' : val >= 60 ? 'warm' : 'ok';
        this.cpuThreadCols[i].title = `线程 T${i}: ${val.toFixed(1)}%`;
      }
    } else {
      this.cpuThreadsNoteEl.hidden = false;
      this.cpuThreadsNoteEl.textContent = '后端暂未上报逐线程占用，当前按总占用展示。';
      for (let i = 0; i < 16; i += 1) {
        const bar = this.cpuThreadBars[i];
        bar.style.height = `${Math.max(4, Math.min(100, host.cpuUtilPct))}%`;
        bar.dataset.level = 'muted';
        this.cpuThreadCols[i].title = `总体占用: ${host.cpuUtilPct.toFixed(1)}%`;
      }
    }

    // Row 3 Card 2: RAM
    const ramTotalGib = mbToGib(host.ramTotalMb);
    const ramUsedGib = mbToGib(host.ramUsedMb);
    this.ramSummaryEl.textContent = `${ramUsedGib.toFixed(1)} / ${ramTotalGib.toFixed(1)} GiB`;
    this.ramPinnedEl.textContent = `锁页 ${mbToGib(host.pinnedRamMb).toFixed(1)} GiB`;

    const rb = host.ramBreakdown;
    const pctOfRam = (mb: number) => `${Math.max(0, Math.min(100, (mb / host.ramTotalMb) * 100)).toFixed(2)}%`;
    this.ramSegEngram.style.width = pctOfRam(rb.engramMb);
    this.ramSegEmbed.style.width = pctOfRam(rb.embedVitMb);
    this.ramSegCold.style.width = pctOfRam(rb.coldKvRadixMb);
    this.ramSegOs.style.width = pctOfRam(rb.osMb);

    this.ramLegEngram.textContent = `${mbToGib(rb.engramMb).toFixed(2)} GiB`;
    this.ramLegEmbed.textContent = `${mbToGib(rb.embedVitMb).toFixed(2)} GiB`;
    this.ramLegCold.textContent = `${mbToGib(rb.coldKvRadixMb).toFixed(2)} GiB`;
    this.ramLegOs.textContent = `${mbToGib(rb.osMb).toFixed(2)} GiB`;
    this.ramLegFree.textContent = `${mbToGib(rb.freeMb).toFixed(2)} GiB`;
    this.ramSwapEl.textContent =
      host.swapUsedMb !== null && host.swapTotalMb !== null
        ? host.swapTotalMb <= 0
          ? '0.0 GiB (未启用)'
          : `${mbToGib(host.swapUsedMb).toFixed(1)} / ${mbToGib(host.swapTotalMb).toFixed(0)} GiB`
        : '—';

    // Row 3 Card 3: NVMe
    if (host.nvmeTempC !== null) {
      this.nvmeTempEl.textContent = `${host.nvmeTempC.toFixed(1)} °C`;
      const hot = host.nvmeTempC >= 70;
      const warm = host.nvmeTempC >= 55;
      this.nvmeTempBadgeEl.className = hot
        ? 'pill pill-rose mono'
        : warm
          ? 'pill pill-amber mono'
          : 'pill pill-emerald mono';
    } else {
      this.nvmeTempEl.textContent = '温度 —';
      this.nvmeTempBadgeEl.className = 'pill pill-subtle mono';
    }

    this.nvmeReadEl.textContent = `${host.nvmeReadMbps.toFixed(1)} MB/s`;
    this.nvmeWriteEl.textContent = `${host.nvmeWriteMbps.toFixed(1)} MB/s`;
    this.nvmeIopsEl.textContent = fmtInt(host.nvmeIops);

    if (host.nvmeUsedGb !== null && host.nvmeTotalGb !== null) {
      const freeGb = host.nvmeFreeGb ?? Math.max(0, host.nvmeTotalGb - host.nvmeUsedGb);
      this.nvmeCapEl.textContent = `${host.nvmeUsedGb.toFixed(0)} / ${host.nvmeTotalGb.toFixed(0)} GB（剩余 ${freeGb.toFixed(0)} GB）`;
      this.nvmeCapBar.max = host.nvmeTotalGb;
      this.nvmeCapBar.value = host.nvmeUsedGb;
    } else {
      this.nvmeCapEl.textContent = `Radix ${host.radixL2UsedGb.toFixed(1)} / ${host.radixL2MaxGb.toFixed(0)} GB`;
      this.nvmeCapBar.max = host.radixL2MaxGb;
      this.nvmeCapBar.value = host.radixL2UsedGb;
    }

    if (host.ioUringHitRate !== null) {
      const pct = host.ioUringHitRate * 100;
      this.nvmeUringEl.textContent = `${pct.toFixed(1)}%`;
      this.nvmeUringBar.value = pct;
    } else {
      const fallbackPct = tiers.engramCacheHitRate * 100;
      this.nvmeUringEl.textContent = `${fallbackPct.toFixed(1)}%`;
      this.nvmeUringBar.value = fallbackPct;
    }

    this.nvmeRadixL2El.textContent = `${fmt(host.radixL2UsedGb, 1)} / ${fmt(host.radixL2MaxGb, 0)} GB`;
  }

  private updateGpuCard(ref: GpuDomRefs, gpu: NormalizedGpu): void {
    const shortName = gpu.name.replace(/^NVIDIA\s+GeForce\s+/i, '');
    ref.title.textContent = `GPU ${gpu.id} · ${shortName}`;
    ref.codename.textContent = gpu.codename;
    ref.pciBus.textContent = gpu.pciBusId;

    // Primary Layer
    ref.utilVal.textContent = `${gpu.gpuUtilPct.toFixed(0)}%`;
    ref.utilBar.value = gpu.gpuUtilPct;

    const thermal = THERMAL_META[gpu.thermalState];
    ref.tempVal.textContent = `${gpu.tempC.toFixed(1)}°C`;
    ref.tempVal.dataset.thermal = gpu.thermalState;
    ref.tempBadge.dataset.state = gpu.thermalState;
    ref.tempBadge.textContent = thermal.label;
    ref.tempBar.value = Math.min(95, Math.max(0, gpu.tempC));
    ref.tempBar.className = thermal.meterClass;

    ref.powerVal.textContent = `${gpu.powerW.toFixed(1)}W`;
    ref.powerLimitEl.textContent = `/ ${gpu.powerLimitW.toFixed(0)}W`;
    ref.powerBar.max = gpu.powerLimitW;
    ref.powerBar.value = Math.min(gpu.powerLimitW, gpu.powerW);

    const usableGib = mbToGib(gpu.vramUsableMb);
    const usedGib = mbToGib(gpu.vramUsedMb);
    const vramPct = Math.min(100, (gpu.vramUsedMb / Math.max(1, gpu.vramUsableMb)) * 100);
    ref.vramSummary.textContent = `${usedGib.toFixed(2)} / ${usableGib.toFixed(2)} GiB`;
    ref.vramPct.textContent = `(${vramPct.toFixed(1)}%)`;

    const b = gpu.breakdown;
    const totalCap = Math.max(1, gpu.vramUsableMb);
    const mtpHeadMb = b.mtp_mb + b.lm_head_mb;
    const stateIdxMb = b.deltanet_state_mb + b.qsa_indexer_mb;
    const breakdownSum = b.moe_mb + b.dense_mb + mtpHeadMb + b.hot_kv_mb + stateIdxMb + b.arena_mb;

    if (breakdownSum > 1) {
      ref.segMoe.style.width = `${(b.moe_mb / totalCap) * 100}%`;
      ref.segDense.style.width = `${(b.dense_mb / totalCap) * 100}%`;
      ref.segMtp.style.width = `${(mtpHeadMb / totalCap) * 100}%`;
      ref.segKv.style.width = `${(b.hot_kv_mb / totalCap) * 100}%`;
      ref.segState.style.width = `${(stateIdxMb / totalCap) * 100}%`;
      ref.segArena.style.width = `${(b.arena_mb / totalCap) * 100}%`;

      ref.legMoe.textContent = `${mbToGib(b.moe_mb).toFixed(2)}G`;
      ref.legDense.textContent = `${Math.round(b.dense_mb)}M`;
      ref.legMtp.textContent = `${Math.round(mtpHeadMb)}M`;
      ref.legKv.textContent = `${Math.round(b.hot_kv_mb)}M`;
      ref.legState.textContent = `${Math.round(stateIdxMb)}M`;
      ref.legArena.textContent = `${Math.round(b.arena_mb)}M`;
    } else {
      ref.segMoe.style.width = `${vramPct}%`;
      ref.segDense.style.width = '0%';
      ref.segMtp.style.width = '0%';
      ref.segKv.style.width = '0%';
      ref.segState.style.width = '0%';
      ref.segArena.style.width = '0%';
      ref.legMoe.textContent = `${usedGib.toFixed(2)}G`;
      ref.legDense.textContent = '—';
      ref.legMtp.textContent = '—';
      ref.legKv.textContent = '—';
      ref.legState.textContent = '—';
      ref.legArena.textContent = '—';
    }

    // Secondary Layer (4 cells)
    ref.fanVal.textContent = `${gpu.fanPct.toFixed(0)}%`;
    ref.clocksVal.textContent = `${gpu.smClockMhz} / ${gpu.memClockMhz} MHz`;
    ref.memUtilVal.textContent = `显存带宽占用 ${gpu.memUtilPct.toFixed(0)}%`;
    const isIdlePcieDownclock =
      gpu.pcieGen < gpu.pcieMaxGen && (gpu.pstate === 'P8' || gpu.gpuUtilPct < 5);
    if (isIdlePcieDownclock) {
      ref.pcieLinkVal.textContent = `PCIe ${gpu.pcieGen}.0→${gpu.pcieMaxGen}.0 ×${gpu.pcieWidth} · 节能`;
      ref.pcieLinkVal.title = `待机节能状态（${gpu.pstate}，当前 Gen${gpu.pcieGen}，满载自动升至 PCIe ${gpu.pcieMaxGen}.0 ×${gpu.pcieWidth}）`;
    } else {
      ref.pcieLinkVal.textContent = `PCIe ${gpu.pcieGen}.0 ×${gpu.pcieWidth} · ${gpu.pstate}`;
      ref.pcieLinkVal.title = `当前链路 PCIe ${gpu.pcieGen}.0 ×${gpu.pcieWidth}（最大支持 Gen${gpu.pcieMaxGen}），功耗状态 ${gpu.pstate}`;
    }

    const txStr =
      gpu.pcieTxMbps >= 1000
        ? `${(gpu.pcieTxMbps / 1000).toFixed(2)}G`
        : `${Math.round(gpu.pcieTxMbps)}M`;
    const rxStr =
      gpu.pcieRxMbps >= 1000
        ? `${(gpu.pcieRxMbps / 1000).toFixed(2)}G`
        : `${Math.round(gpu.pcieRxMbps)}M`;
    ref.pcieBwVal.textContent = `↑${txStr} / ↓${rxStr} B/s`;

    if (gpu.throttleSeverity === 'info') {
      ref.throttleBadge.textContent = '● 满载 TDP 墙';
      ref.throttleBadge.className = 'pill pill-cyan throttle-pill';
      ref.throttleBadge.title = `显卡已达 ${gpu.powerLimitW.toFixed(0)}W 满载功耗上限（GPU Boost 正常工作状态，非故障）`;
    } else if (gpu.throttleSeverity === 'critical') {
      const label =
        gpu.throttleLabels.filter((l) => l !== '满载 TDP 墙').slice(0, 2).join(' · ') || '温控/硬件降频';
      ref.throttleBadge.textContent = `⚠ ${label}`;
      ref.throttleBadge.className = 'pill pill-rose throttle-pill';
      ref.throttleBadge.title = `检测到温控或硬件降频告警：${gpu.throttleLabels.join(' / ')}`;
    } else if (gpu.throttleSeverity === 'warn') {
      const label = gpu.throttleLabels.slice(0, 2).join(' · ') || '频率受限';
      ref.throttleBadge.textContent = `⚠ ${label}`;
      ref.throttleBadge.className = 'pill pill-amber throttle-pill';
      ref.throttleBadge.title = `检测到频率或功耗限制：${gpu.throttleLabels.join(' / ')}`;
    } else {
      ref.throttleBadge.textContent = '✓ 无降频';
      ref.throttleBadge.className = 'pill pill-emerald throttle-pill';
      ref.throttleBadge.title = '当前显卡无温控或硬件降频';
    }
  }
}
