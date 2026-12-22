import { renderTpsSparkline } from '../charts';
import type { NormalizedGpu, NormalizedTelemetry, TpsHistoryPoint } from '../types';

function fmt(val: number | null, digits = 1, suffix = ''): string {
  if (val === null || !Number.isFinite(val)) return '—';
  return `${val.toFixed(digits)}${suffix}`;
}

function fmtInt(val: number | null): string {
  if (val === null || !Number.isFinite(val)) return '—';
  return Math.round(val).toLocaleString('en-US');
}

function mbToGib(mb: number): number {
  return mb / 1024;
}

function fmtUptime(sec: number): string {
  const s = Math.max(0, Math.floor(sec));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const rem = s % 60;
  if (h > 0) return `${h}h ${String(m).padStart(2, '0')}m`;
  return `${m}m ${String(rem).padStart(2, '0')}s`;
}

interface GpuDomRefs {
  root: HTMLElement;
  title: HTMLElement;
  codename: HTMLElement;
  pciBus: HTMLElement;
  pcieLink: HTMLElement;
  pstate: HTMLElement;
  throttleBadge: HTMLElement;
  utilVal: HTMLElement;
  utilBar: HTMLProgressElement;
  tempVal: HTMLElement;
  tempBadge: HTMLElement;
  tempBar: HTMLProgressElement;
  powerVal: HTMLElement;
  powerBar: HTMLProgressElement;
  fanVal: HTMLElement;
  fanBar: HTMLProgressElement;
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
  smClock: HTMLElement;
  memClock: HTMLElement;
  memUtil: HTMLElement;
  pcieBw: HTMLElement;
}

export class TelemetryView {
  private container: HTMLElement;

  // Banner refs
  private decodeTpsEl!: HTMLElement;
  private perSlotTpsEl!: HTMLElement;
  private rawTpsEl!: HTMLElement;
  private batchSlotsPillEl!: HTMLElement;
  private queuedPillEl!: HTMLElement;
  private allreduceEl!: HTMLElement;
  private cudaGraphEl!: HTMLElement;
  private sparkSvg!: SVGSVGElement;
  private sparkStatsEl!: HTMLElement;

  private prefillTpsEl!: HTMLElement;
  private lastTtftEl!: HTMLElement;
  private avgTtftEl!: HTMLElement;
  private vitEncodeEl!: HTMLElement;
  private activeReqsEl!: HTMLElement;
  private batchPipsEl!: HTMLElement;
  private batchQueueValEl!: HTMLElement;

  private mtpAcceptEl!: HTMLElement;
  private mtpBar!: HTMLProgressElement;
  private mtpEffTokEl!: HTMLElement;
  private mtpSpeedupEl!: HTMLElement;
  private mtpStepsEl!: HTMLElement;

  private ctxUsageEl!: HTMLElement;
  private ctxPctEl!: HTMLElement;
  private ctxBar!: HTMLProgressElement;
  private qsaHitEl!: HTMLElement;
  private radixHitEl!: HTMLElement;
  private engramLatencyEl!: HTMLElement;

  // GPUs
  private gpuRefs: GpuDomRefs[] = [];

  // CPU
  private cpuModelEl!: HTMLElement;
  private cpuTotalEl!: HTMLElement;
  private cpuClockEl!: HTMLElement;
  private cpuBoostBadgeEl!: HTMLElement;
  private cpuTempEl!: HTMLElement;
  private cpuLoadAvgEl!: HTMLElement;
  private cpuThreadBars: HTMLElement[] = [];
  private cpuThreadVals: HTMLElement[] = [];
  private cpuThreadsNoteEl!: HTMLElement;

  // RAM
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

  // NVMe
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

  constructor(container: HTMLElement) {
    this.container = container;
    this.buildDom();
  }

  private buildDom(): void {
    this.container.innerHTML = `
      <section class="telemetry-banner" aria-label="Real-time inference telemetry">
        <article class="panel panel-hero" id="card-decode-hero">
          <div class="panel-head">
            <div class="panel-title-group">
              <span class="eyebrow">DECODE THROUGHPUT</span>
              <span class="pill pill-cyan mono" id="tel-batch-slots">0 / 4 SLOTS</span>
              <span class="pill pill-amber mono" id="tel-queued-pill" hidden>+0 QUEUED</span>
              <span class="pill pill-subtle" id="tel-allreduce">3.09 µs PHB</span>
            </div>
            <span class="pill pill-emerald" id="tel-cuda-graph">GRAPH ON</span>
          </div>
          <div class="hero-metric-row">
            <div class="hero-value-wrap">
              <span class="hero-value mono" id="tel-decode-tps">0.0</span>
              <span class="hero-unit">agg tok/s</span>
            </div>
            <div class="hero-submetrics">
              <span class="sub-kv"><span class="k">Per-Slot</span> <strong class="mono accent-emerald" id="tel-per-slot-tps">0.0 tok/s</strong> · <span class="k">Raw</span> <strong class="mono" id="tel-raw-tps">0.0</strong></span>
              <span class="sub-kv"><span class="k">60s window</span> <strong class="mono" id="tel-spark-stats">min — · avg — · pk —</strong></span>
            </div>
          </div>
          <figure class="sparkline-figure">
            <svg class="sparkline-svg" id="tel-spark-svg" role="img" aria-label="Rolling 60-second Decode TPS sparkline"></svg>
            <figcaption class="visually-hidden">Live aggregate Decode tokens per second over the last 60 seconds compared with per-slot or non-speculative raw baseline.</figcaption>
          </figure>
        </article>

        <article class="panel">
          <div class="panel-head">
            <span class="eyebrow">PREFILL &amp; BATCHING</span>
            <span class="pill pill-subtle mono" id="tel-active-reqs">0/4 slots</span>
          </div>
          <div class="metric-primary">
            <span class="metric-value mono" id="tel-prefill-tps">0</span>
            <span class="metric-unit">tok/s</span>
          </div>
          <dl class="kv-grid kv-grid-2">
            <div class="kv-cell">
              <dt>Last TTFT</dt>
              <dd class="mono" id="tel-last-ttft">0 ms</dd>
            </div>
            <div class="kv-cell">
              <dt>Avg TTFT</dt>
              <dd class="mono" id="tel-avg-ttft">0 ms</dd>
            </div>
          </dl>
          <div class="batch-slots-row" aria-label="Parallel continuous-batching slots">
            <div class="batch-pips" id="tel-batch-pips"></div>
            <span class="mono k" id="tel-batch-queue">Queued: 0</span>
          </div>
          <div class="micro-footer">
            <span class="k">BF16 ViT Stream</span>
            <span class="mono v" id="tel-vit-encode">0 ms · 0 ms H2D</span>
          </div>
        </article>

        <article class="panel">
          <div class="panel-head">
            <span class="eyebrow">MTP SPECULATIVE</span>
            <span class="pill pill-cyan mono" id="tel-mtp-steps">K=3</span>
          </div>
          <div class="metric-split">
            <div class="metric-primary">
              <span class="metric-value mono accent-emerald" id="tel-mtp-speedup">1.00×</span>
              <span class="metric-unit">speedup</span>
            </div>
            <div class="metric-badge-right">
              <span class="k">Eff. Tok/Step</span>
              <strong class="mono" id="tel-mtp-eff">1.00</strong>
            </div>
          </div>
          <div class="meter-block">
            <div class="meter-label">
              <label for="tel-mtp-bar">Acceptance Rate</label>
              <span class="mono" id="tel-mtp-accept">0.0%</span>
            </div>
            <progress id="tel-mtp-bar" class="meter meter-emerald" max="100" value="0"></progress>
          </div>
        </article>

        <article class="panel">
          <div class="panel-head">
            <span class="eyebrow">256K CONTEXT &amp; 3-TIER CACHE</span>
            <span class="mono ctx-pct" id="tel-ctx-pct">0.0%</span>
          </div>
          <div class="meter-block">
            <div class="meter-label">
              <label for="tel-ctx-bar">Active Context</label>
              <span class="mono" id="tel-ctx-usage">0 / 262,144</span>
            </div>
            <progress id="tel-ctx-bar" class="meter meter-cyan" max="262144" value="0"></progress>
          </div>
          <ul class="tier-list" role="list">
            <li>
              <span class="tier-name">QSA Hot KV</span>
              <span class="mono tier-val" id="tel-qsa-hit">—</span>
            </li>
            <li>
              <span class="tier-name">Radix Prefix</span>
              <span class="mono tier-val" id="tel-radix-hit">—</span>
            </li>
            <li>
              <span class="tier-name">L2 Engram</span>
              <span class="mono tier-val" id="tel-engram-us">—</span>
            </li>
          </ul>
        </article>
      </section>

      <section class="gpu-section" aria-label="Dual RTX 3060 GPU telemetry">
        <div class="section-bar">
          <h2>Dual RTX 3060 12 GB — sm_86 Tensor Core Array</h2>
          <span class="section-meta mono">24 GB Total · 23.30 GiB Usable · 720 GB/s Aggregate GDDR6 · EP=2 / TP=2</span>
        </div>
        <div class="gpu-grid" id="tel-gpu-grid"></div>
      </section>

      <section class="host-section" aria-label="Host CPU, memory, and NVMe storage health">
        <div class="section-bar">
          <h2>Host Workstation Health — Tier 1 DDR4 &amp; Tier 2 Gen4 NVMe</h2>
          <span class="section-meta mono">Zero-Offload MoE · Pinned RAM Engram/Embed/ViT · io_uring Radix L2</span>
        </div>
        <div class="host-grid">
          <article class="panel host-card" id="card-cpu">
            <div class="panel-head">
              <div>
                <span class="eyebrow">PROCESSOR</span>
                <h3 class="card-title" id="tel-cpu-model">AMD Ryzen 7 5700X</h3>
              </div>
              <span class="pill pill-subtle mono" id="tel-cpu-boost-badge">CLOCK —</span>
            </div>
            <div class="cpu-metrics-row">
              <div class="mini-stat">
                <span class="k">Total Load</span>
                <strong class="mono stat-lg" id="tel-cpu-total">0.0%</strong>
              </div>
              <div class="mini-stat">
                <span class="k">Clock</span>
                <strong class="mono stat-lg" id="tel-cpu-clock">—</strong>
              </div>
              <div class="mini-stat">
                <span class="k">k10temp</span>
                <strong class="mono stat-lg" id="tel-cpu-temp">—</strong>
              </div>
            </div>
            <div class="threads-header">
              <span class="k">16-Thread Utilization (T00–T15)</span>
              <span class="mono k" id="tel-cpu-loadavg">Load: —</span>
            </div>
            <div class="threads-grid" id="tel-cpu-threads" role="img" aria-label="16 CPU thread utilization bars"></div>
            <p class="sensor-note" id="tel-cpu-threads-note" hidden></p>
          </article>

          <article class="panel host-card" id="card-ram">
            <div class="panel-head">
              <div>
                <span class="eyebrow">SYSTEM MEMORY · 64 GB DDR4-3200</span>
                <h3 class="card-title mono" id="tel-ram-summary">0.0 / 64.0 GiB</h3>
              </div>
              <span class="pill pill-indigo mono" id="tel-ram-pinned">Pinned 0 GiB</span>
            </div>
            <div class="stacked-bar-wrap">
              <div class="stacked-bar ram-bar" role="img" aria-label="RAM allocation breakdown">
                <span class="seg seg-engram" id="ram-seg-engram"></span>
                <span class="seg seg-embed" id="ram-seg-embed"></span>
                <span class="seg seg-cold" id="ram-seg-cold"></span>
                <span class="seg seg-os" id="ram-seg-os"></span>
              </div>
            </div>
            <ul class="legend-grid" role="list">
              <li><span class="swatch seg-engram"></span><span>Engram Table</span><strong class="mono" id="ram-leg-engram">0 GiB</strong></li>
              <li><span class="swatch seg-embed"></span><span>Embed + ViT</span><strong class="mono" id="ram-leg-embed">0 GiB</strong></li>
              <li><span class="swatch seg-cold"></span><span>Cold KV + Radix</span><strong class="mono" id="ram-leg-cold">0 GiB</strong></li>
              <li><span class="swatch seg-os"></span><span>OS &amp; Buffers</span><strong class="mono" id="ram-leg-os">0 GiB</strong></li>
              <li><span class="swatch seg-free"></span><span>Free RAM</span><strong class="mono" id="ram-leg-free">0 GiB</strong></li>
              <li><span class="swatch seg-swap"></span><span>Swap Used</span><strong class="mono" id="tel-ram-swap">—</strong></li>
            </ul>
            <div class="micro-footer ram-footer">
              <span class="k">Tier 1 Pinned DDR4-3200</span>
              <span class="mono v">0.00 GiB VRAM Embed · ViT · Engram</span>
            </div>
          </article>

          <article class="panel host-card" id="card-nvme">
            <div class="panel-head">
              <div>
                <span class="eyebrow">STORAGE · 1 TB GEN4 NVME</span>
                <h3 class="card-title">PCIe 4.0 ×4 Direct</h3>
              </div>
              <span class="pill pill-subtle mono" id="tel-nvme-temp-badge">
                <span id="tel-nvme-temp">—</span>
              </span>
            </div>
            <div class="nvme-io-row">
              <div class="io-box">
                <span class="k">Read</span>
                <strong class="mono" id="tel-nvme-read">0.0 MB/s</strong>
              </div>
              <div class="io-box">
                <span class="k">Write</span>
                <strong class="mono" id="tel-nvme-write">0.0 MB/s</strong>
              </div>
              <div class="io-box">
                <span class="k">IOPS</span>
                <strong class="mono" id="tel-nvme-iops">0</strong>
              </div>
            </div>
            <div class="meter-block">
              <div class="meter-label">
                <label for="tel-nvme-cap-bar">Capacity (Used / Free)</label>
                <span class="mono" id="tel-nvme-cap">—</span>
              </div>
              <progress id="tel-nvme-cap-bar" class="meter meter-cyan" max="100" value="0"></progress>
            </div>
            <div class="meter-block">
              <div class="meter-label">
                <label for="tel-nvme-uring-bar">io_uring Cache Hit Rate</label>
                <span class="mono" id="tel-nvme-uring">—</span>
              </div>
              <progress id="tel-nvme-uring-bar" class="meter meter-violet" max="100" value="0"></progress>
            </div>
            <div class="micro-footer">
              <span class="k">Radix L2 Snapshot Store</span>
              <span class="mono v" id="tel-nvme-radix-l2">0.0 / 256 GB</span>
            </div>
          </article>
        </div>
      </section>
    `;

    // Query banner refs
    this.decodeTpsEl = this.q('#tel-decode-tps');
    this.perSlotTpsEl = this.q('#tel-per-slot-tps');
    this.rawTpsEl = this.q('#tel-raw-tps');
    this.batchSlotsPillEl = this.q('#tel-batch-slots');
    this.queuedPillEl = this.q('#tel-queued-pill');
    this.allreduceEl = this.q('#tel-allreduce');
    this.cudaGraphEl = this.q('#tel-cuda-graph');
    this.sparkSvg = this.q<SVGSVGElement>('#tel-spark-svg');
    this.sparkStatsEl = this.q('#tel-spark-stats');

    this.prefillTpsEl = this.q('#tel-prefill-tps');
    this.lastTtftEl = this.q('#tel-last-ttft');
    this.avgTtftEl = this.q('#tel-avg-ttft');
    this.vitEncodeEl = this.q('#tel-vit-encode');
    this.activeReqsEl = this.q('#tel-active-reqs');
    this.batchPipsEl = this.q('#tel-batch-pips');
    this.batchQueueValEl = this.q('#tel-batch-queue');

    this.mtpAcceptEl = this.q('#tel-mtp-accept');
    this.mtpBar = this.q<HTMLProgressElement>('#tel-mtp-bar');
    this.mtpEffTokEl = this.q('#tel-mtp-eff');
    this.mtpSpeedupEl = this.q('#tel-mtp-speedup');
    this.mtpStepsEl = this.q('#tel-mtp-steps');

    this.ctxUsageEl = this.q('#tel-ctx-usage');
    this.ctxPctEl = this.q('#tel-ctx-pct');
    this.ctxBar = this.q<HTMLProgressElement>('#tel-ctx-bar');
    this.qsaHitEl = this.q('#tel-qsa-hit');
    this.radixHitEl = this.q('#tel-radix-hit');
    this.engramLatencyEl = this.q('#tel-engram-us');

    // Build 2 GPU cards
    const gpuGrid = this.q('#tel-gpu-grid');
    this.gpuRefs = [0, 1].map((idx) => this.createGpuCard(gpuGrid, idx));

    // CPU refs
    this.cpuModelEl = this.q('#tel-cpu-model');
    this.cpuTotalEl = this.q('#tel-cpu-total');
    this.cpuClockEl = this.q('#tel-cpu-clock');
    this.cpuBoostBadgeEl = this.q('#tel-cpu-boost-badge');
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
      this.cpuThreadVals.push(col);
    }

    // RAM refs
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

    // NVMe refs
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
          <span class="mono bus-id" data-ref="pciBus">0000:0${idx === 0 ? '8' : '9'}:00.0</span>
        </div>
        <div class="gpu-badges">
          <span class="pill pill-subtle mono" data-ref="pcieLink">PCIe 4.0 ×8</span>
          <span class="pill pill-subtle mono" data-ref="pstate">P0</span>
          <span class="pill pill-emerald mono throttle-pill" data-ref="throttle">✓ NO THROTTLE</span>
        </div>
      </div>

      <div class="gpu-gauges">
        <div class="gauge-item">
          <div class="gauge-top">
            <label for="${uid}-util" class="k">GPU Util</label>
            <strong class="mono gauge-num" data-ref="utilVal">0%</strong>
          </div>
          <progress id="${uid}-util" class="meter meter-cyan" max="100" value="0" data-ref="utilBar"></progress>
        </div>

        <div class="gauge-item">
          <div class="gauge-top">
            <label for="${uid}-temp" class="k">Temp</label>
            <span class="temp-readout">
              <strong class="mono gauge-num" data-ref="tempVal">0°C</strong>
              <span class="temp-tag" data-ref="tempBadge">COOL</span>
            </span>
          </div>
          <progress id="${uid}-temp" class="meter meter-emerald" max="95" value="0" data-ref="tempBar"></progress>
        </div>

        <div class="gauge-item">
          <div class="gauge-top">
            <label for="${uid}-pwr" class="k">Power</label>
            <strong class="mono gauge-num" data-ref="powerVal">0/170W</strong>
          </div>
          <progress id="${uid}-pwr" class="meter meter-amber" max="170" value="0" data-ref="powerBar"></progress>
        </div>

        <div class="gauge-item">
          <div class="gauge-top">
            <label for="${uid}-fan" class="k">Fan</label>
            <strong class="mono gauge-num" data-ref="fanVal">0%</strong>
          </div>
          <progress id="${uid}-fan" class="meter meter-slate" max="100" value="0" data-ref="fanBar"></progress>
        </div>
      </div>

      <div class="vram-section">
        <div class="meter-label">
          <span>VRAM Allocation <span class="k">(11.65 GiB usable cap)</span></span>
          <span class="mono">
            <strong data-ref="vramSummary">0.00 / 11.65 GiB</strong>
            <span class="k" data-ref="vramPct">(0%)</span>
          </span>
        </div>
        <div class="stacked-bar-wrap">
          <div class="stacked-bar vram-bar" role="img" aria-label="GPU ${idx} VRAM breakdown">
            <span class="seg seg-moe" data-ref="segMoe"></span>
            <span class="seg seg-dense" data-ref="segDense"></span>
            <span class="seg seg-mtp" data-ref="segMtp"></span>
            <span class="seg seg-kv" data-ref="segKv"></span>
            <span class="seg seg-state" data-ref="segState"></span>
            <span class="seg seg-arena" data-ref="segArena"></span>
          </div>
          <span class="vram-safe-marker" title="11.10 GiB Safe Ceiling (95.3%)" aria-hidden="true"></span>
        </div>
        <ul class="vram-legend" role="list">
          <li><span class="swatch seg-moe"></span><span>MoE</span><span class="mono" data-ref="legMoe">0G</span></li>
          <li><span class="swatch seg-dense"></span><span>Dense</span><span class="mono" data-ref="legDense">0M</span></li>
          <li><span class="swatch seg-mtp"></span><span>MTP+Head</span><span class="mono" data-ref="legMtp">0M</span></li>
          <li><span class="swatch seg-kv"></span><span>Hot KV</span><span class="mono" data-ref="legKv">0M</span></li>
          <li><span class="swatch seg-state"></span><span>State+Idx</span><span class="mono" data-ref="legState">0M</span></li>
          <li><span class="swatch seg-arena"></span><span>Arena</span><span class="mono" data-ref="legArena">0M</span></li>
        </ul>
      </div>

      <dl class="gpu-clocks">
        <div><dt>SM Clock</dt><dd class="mono" data-ref="smClock">0 MHz</dd></div>
        <div><dt>Mem Clock</dt><dd class="mono" data-ref="memClock">0 MHz</dd></div>
        <div><dt>Mem Util</dt><dd class="mono" data-ref="memUtil">0%</dd></div>
        <div><dt>PCIe TX / RX</dt><dd class="mono" data-ref="pcieBw">0 / 0 MB/s</dd></div>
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
      pcieLink: ref('pcieLink'),
      pstate: ref('pstate'),
      throttleBadge: ref('throttle'),
      utilVal: ref('utilVal'),
      utilBar: ref<HTMLProgressElement>('utilBar'),
      tempVal: ref('tempVal'),
      tempBadge: ref('tempBadge'),
      tempBar: ref<HTMLProgressElement>('tempBar'),
      powerVal: ref('powerVal'),
      powerBar: ref<HTMLProgressElement>('powerBar'),
      fanVal: ref('fanVal'),
      fanBar: ref<HTMLProgressElement>('fanBar'),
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
      smClock: ref('smClock'),
      memClock: ref('memClock'),
      memUtil: ref('memUtil'),
      pcieBw: ref('pcieBw'),
    };
  }

  private q<T extends Element = HTMLElement>(selector: string): T {
    const el = this.container.querySelector(selector);
    if (!el) throw new Error(`Missing telemetry DOM element: ${selector}`);
    return el as T;
  }

  update(snap: NormalizedTelemetry, history: TpsHistoryPoint[]): void {
    const { engine, inference, tiers, host } = snap;

    // Banner: Decode Hero (Aggregate vs Per-Slot TPS + Live Continuous Batching Slots)
    const aggTps = inference.aggregateDecodeTps || inference.decodeTps;
    const slotTps =
      inference.perSlotDecodeTps > 0
        ? inference.perSlotDecodeTps
        : engine.activeBatchSize > 0
          ? aggTps / engine.activeBatchSize
          : aggTps;
    this.decodeTpsEl.textContent = aggTps.toFixed(1);
    this.perSlotTpsEl.textContent = `${slotTps.toFixed(1)} tok/s`;
    this.rawTpsEl.textContent = `${inference.rawTpsNoMtp.toFixed(1)}`;

    this.batchSlotsPillEl.textContent = `${engine.activeBatchSize} / ${engine.maxBatchSize} SLOTS`;
    this.batchSlotsPillEl.className =
      engine.activeBatchSize >= 2
        ? 'pill pill-emerald mono'
        : engine.activeBatchSize === 1
          ? 'pill pill-cyan mono'
          : 'pill pill-subtle mono';

    if (engine.queuedRequests > 0) {
      this.queuedPillEl.hidden = false;
      this.queuedPillEl.textContent = `+${engine.queuedRequests} QUEUED`;
    } else {
      this.queuedPillEl.hidden = true;
    }

    const transportLabel = engine.p2pEnabled ? 'P2P' : 'Pinned-WC';
    this.allreduceEl.textContent = `${inference.allreduceAvgUs.toFixed(2)} µs ${transportLabel}`;
    this.cudaGraphEl.textContent = engine.cudaGraphActive ? '✓ GRAPH ON' : '○ GRAPH OFF';
    this.cudaGraphEl.className = engine.cudaGraphActive
      ? 'pill pill-emerald mono'
      : 'pill pill-subtle mono';

    const stats = renderTpsSparkline(this.sparkSvg, history);
    this.sparkStatsEl.textContent = `min ${stats.min.toFixed(0)} · avg ${stats.avg.toFixed(0)} · pk ${stats.peak.toFixed(0)}`;

    // Prefill & Continuous Batching Slots
    this.prefillTpsEl.textContent = fmtInt(inference.prefillTps);
    this.lastTtftEl.textContent = `${inference.lastTtftMs.toFixed(0)} ms`;
    this.avgTtftEl.textContent = `${inference.avgTtftMs.toFixed(0)} ms`;
    this.vitEncodeEl.textContent = `${tiers.vitLastEncodeMs.toFixed(0)} ms · ${tiers.vitStreamH2dMs.toFixed(1)} ms H2D`;
    this.activeReqsEl.textContent =
      engine.queuedRequests > 0
        ? `${engine.activeBatchSize}/${engine.maxBatchSize} · +${engine.queuedRequests} q`
        : `${engine.activeBatchSize}/${engine.maxBatchSize} · ${fmtUptime(engine.uptimeSec)}`;
    this.activeReqsEl.className =
      engine.activeBatchSize >= 2
        ? 'pill pill-emerald mono'
        : engine.queuedRequests > 0
          ? 'pill pill-amber mono'
          : 'pill pill-subtle mono';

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
    this.batchQueueValEl.textContent = `Queued: ${engine.queuedRequests}`;
    this.batchQueueValEl.className =
      engine.queuedRequests > 0 ? 'mono batch-queue-warn' : 'mono k';

    // MTP
    const acceptPct = inference.mtpAcceptRate * 100;
    this.mtpAcceptEl.textContent = `${acceptPct.toFixed(1)}%`;
    this.mtpBar.value = acceptPct;
    this.mtpEffTokEl.textContent = `${inference.mtpAvgAcceptedTokens.toFixed(2)} / ${engine.mtpSteps + 1}`;
    this.mtpSpeedupEl.textContent = `${inference.mtpSpeedup.toFixed(2)}×`;
    this.mtpStepsEl.textContent = engine.mtpSteps > 0 ? `K=${engine.mtpSteps}` : 'MTP OFF';
    this.mtpStepsEl.className = engine.mtpSteps > 0 ? 'pill pill-cyan mono' : 'pill pill-subtle mono';

    // 256K Context & 3-Tier Memory
    const ctxPct = (inference.activeContextLen / engine.maxContext) * 100;
    this.ctxUsageEl.textContent = `${fmtInt(inference.activeContextLen)} / ${fmtInt(engine.maxContext)}`;
    this.ctxPctEl.textContent = `${ctxPct.toFixed(1)}%`;
    this.ctxBar.max = engine.maxContext;
    this.ctxBar.value = Math.min(engine.maxContext, inference.activeContextLen);
    this.qsaHitEl.textContent = `${(tiers.qsaHotKvHitRate * 100).toFixed(1)}% · ${tiers.qsaMissFetchAvgUs.toFixed(1)} µs`;
    this.radixHitEl.textContent = `${(tiers.radixPrefixHitRate * 100).toFixed(1)}% · ${host.radixL2UsedGb.toFixed(1)} GB L2`;
    this.engramLatencyEl.textContent = `${tiers.engramLookupAvgUs.toFixed(1)} µs · ${(tiers.engramCacheHitRate * 100).toFixed(1)}%`;

    // Dual GPUs
    snap.gpus.forEach((gpu, idx) => {
      if (this.gpuRefs[idx]) {
        this.updateGpuCard(this.gpuRefs[idx], gpu);
      }
    });

    // CPU
    this.cpuModelEl.textContent = host.cpuModel;
    this.cpuTotalEl.textContent = `${host.cpuUtilPct.toFixed(1)}%`;
    this.cpuClockEl.textContent = host.cpuClockGhz !== null ? `${host.cpuClockGhz.toFixed(2)} GHz` : '—';
    this.cpuTempEl.textContent = host.cpuTempC !== null ? `${host.cpuTempC.toFixed(1)} °C` : '—';

    if (host.cpbDisabledWarning) {
      this.cpuBoostBadgeEl.textContent = '⚠ CPB OFF · 3.6 GHz BASE';
      this.cpuBoostBadgeEl.className = 'pill pill-amber mono';
    } else if (host.cpbEnabled === true) {
      this.cpuBoostBadgeEl.textContent = '✓ CPB BOOST ON';
      this.cpuBoostBadgeEl.className = 'pill pill-emerald mono';
    } else if (host.cpuClockGhz !== null) {
      this.cpuBoostBadgeEl.textContent = `${host.cpuClockGhz.toFixed(2)} GHz`;
      this.cpuBoostBadgeEl.className = 'pill pill-subtle mono';
    } else {
      this.cpuBoostBadgeEl.textContent = 'CPUFREQ N/A';
      this.cpuBoostBadgeEl.className = 'pill pill-subtle mono';
    }

    if (host.loadAvg) {
      this.cpuLoadAvgEl.textContent = `Load ${host.loadAvg[0].toFixed(2)} / ${host.loadAvg[1].toFixed(2)} / ${host.loadAvg[2].toFixed(2)}`;
    } else {
      this.cpuLoadAvgEl.textContent = 'Load avg —';
    }

    if (host.cpuThreadsPct && host.cpuThreadsPct.length > 0) {
      this.cpuThreadsNoteEl.hidden = true;
      for (let i = 0; i < 16; i += 1) {
        const val = host.cpuThreadsPct[i] ?? 0;
        const bar = this.cpuThreadBars[i];
        bar.style.height = `${Math.max(4, Math.min(100, val))}%`;
        bar.dataset.level = val >= 85 ? 'hot' : val >= 60 ? 'warm' : 'ok';
        this.cpuThreadVals[i].title = `Thread ${i}: ${val.toFixed(1)}%`;
      }
    } else {
      this.cpuThreadsNoteEl.hidden = false;
      this.cpuThreadsNoteEl.textContent = 'Per-thread /proc/stat array not reported by backend; showing aggregate CPU load.';
      for (let i = 0; i < 16; i += 1) {
        const bar = this.cpuThreadBars[i];
        bar.style.height = `${Math.max(4, Math.min(100, host.cpuUtilPct))}%`;
        bar.dataset.level = 'muted';
        this.cpuThreadVals[i].title = `Aggregate CPU: ${host.cpuUtilPct.toFixed(1)}%`;
      }
    }

    // RAM
    const ramTotalGib = mbToGib(host.ramTotalMb);
    const ramUsedGib = mbToGib(host.ramUsedMb);
    this.ramSummaryEl.textContent = `${ramUsedGib.toFixed(1)} / ${ramTotalGib.toFixed(1)} GiB`;
    this.ramPinnedEl.textContent = `Pinned ${mbToGib(host.pinnedRamMb).toFixed(1)} GiB`;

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
          ? '0.0 GiB (off)'
          : `${mbToGib(host.swapUsedMb).toFixed(2)} / ${mbToGib(host.swapTotalMb).toFixed(1)} GiB`
        : '—';

    // NVMe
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
      this.nvmeTempEl.textContent = 'TEMP —';
      this.nvmeTempBadgeEl.className = 'pill pill-subtle mono';
    }

    this.nvmeReadEl.textContent = `${host.nvmeReadMbps.toFixed(1)} MB/s`;
    this.nvmeWriteEl.textContent = `${host.nvmeWriteMbps.toFixed(1)} MB/s`;
    this.nvmeIopsEl.textContent = fmtInt(host.nvmeIops);

    if (host.nvmeUsedGb !== null && host.nvmeTotalGb !== null) {
      const freeGb = host.nvmeFreeGb ?? Math.max(0, host.nvmeTotalGb - host.nvmeUsedGb);
      this.nvmeCapEl.textContent = `${host.nvmeUsedGb.toFixed(0)} / ${host.nvmeTotalGb.toFixed(0)} GB (${freeGb.toFixed(0)} free)`;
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
      this.nvmeUringEl.textContent = `${fallbackPct.toFixed(1)}% (Engram)`;
      this.nvmeUringBar.value = fallbackPct;
    }

    this.nvmeRadixL2El.textContent = `${fmt(host.radixL2UsedGb, 1)} / ${fmt(host.radixL2MaxGb, 0)} GB`;
  }

  private updateGpuCard(ref: GpuDomRefs, gpu: NormalizedGpu): void {
    const shortName = gpu.name.replace(/^NVIDIA\s+GeForce\s+/i, '');
    ref.title.textContent = `GPU ${gpu.id} · ${shortName}`;
    ref.codename.textContent = gpu.codename;
    ref.pciBus.textContent = gpu.pciBusId;
    ref.pcieLink.textContent = `PCIe ${gpu.pcieGen}.0 ×${gpu.pcieWidth}`;
    ref.pstate.textContent = gpu.pstate;

    if (gpu.thermalThrottle || gpu.powerThrottle || gpu.throttleLabels.length > 0) {
      const label = gpu.throttleLabels.slice(0, 2).join(' · ') || 'THROTTLE';
      ref.throttleBadge.textContent = `⚠ ${label}`;
      ref.throttleBadge.className = gpu.thermalThrottle
        ? 'pill pill-rose mono throttle-pill'
        : 'pill pill-amber mono throttle-pill';
    } else {
      ref.throttleBadge.textContent = '✓ NO THROTTLE';
      ref.throttleBadge.className = 'pill pill-emerald mono throttle-pill';
    }

    ref.utilVal.textContent = `${gpu.gpuUtilPct.toFixed(0)}%`;
    ref.utilBar.value = gpu.gpuUtilPct;

    ref.tempVal.textContent = `${gpu.tempC.toFixed(1)}°C`;
    ref.tempBadge.dataset.state = gpu.thermalState;
    ref.tempBadge.textContent =
      gpu.thermalState === 'hot' ? '▲ HOT' : gpu.thermalState === 'warm' ? '● WARM' : 'OK';
    ref.tempBar.value = Math.min(95, Math.max(0, gpu.tempC));
    ref.tempBar.className =
      gpu.thermalState === 'hot'
        ? 'meter meter-rose'
        : gpu.thermalState === 'warm'
          ? 'meter meter-amber'
          : 'meter meter-emerald';

    ref.powerVal.textContent = `${gpu.powerW.toFixed(0)}/${gpu.powerLimitW.toFixed(0)}W`;
    ref.powerBar.max = gpu.powerLimitW;
    ref.powerBar.value = Math.min(gpu.powerLimitW, gpu.powerW);

    ref.fanVal.textContent = `${gpu.fanPct.toFixed(0)}%`;
    ref.fanBar.value = gpu.fanPct;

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

    ref.smClock.textContent = `${gpu.smClockMhz} MHz`;
    ref.memClock.textContent = `${gpu.memClockMhz} MHz`;
    ref.memUtil.textContent = `${gpu.memUtilPct.toFixed(0)}%`;
    ref.pcieBw.textContent = `${(gpu.pcieTxMbps / 1000).toFixed(2)} / ${(gpu.pcieRxMbps / 1000).toFixed(2)} GB/s`;
  }
}
