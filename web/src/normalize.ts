import type {
  EngineOptimizations,
  EngramMode,
  GpuVramBreakdown,
  KvMode,
  NormalizedGpu,
  NormalizedTelemetry,
  PrecisionProfile,
  RawEngineOptimizations,
  RawGpuTelemetry,
  RawTelemetrySnapshot,
  ThermalTier,
} from './types';

const VALID_KV_MODES: ReadonlySet<string> = new Set([
  'fp4-vram',
  'fp8-tiered',
  'fp8-vram',
  'bf16-tiered',
  'fwht4-vram',
  'fwht-k4v3-vram',
]);

export function normalizeOptimizations(raw?: RawEngineOptimizations | null): EngineOptimizations {
  const o = raw ?? {};
  const draftVocabRaw =
    typeof o.draft_vocab_size === 'number' && Number.isFinite(o.draft_vocab_size)
      ? Math.max(0, Math.round(o.draft_vocab_size))
      : null;
  const frspecAvailable =
    typeof o.frspec_available === 'boolean'
      ? o.frspec_available
      : draftVocabRaw !== null
        ? draftVocabRaw > 0
        : true;
  const frspecEnabled =
    frspecAvailable && (typeof o.frspec_enabled === 'boolean' ? o.frspec_enabled : true);
  const draftVocabSize =
    draftVocabRaw !== null ? draftVocabRaw : frspecAvailable ? 131072 : 0;
  return {
    frspecAvailable,
    frspecEnabled,
    draftVocabSize,
    suffixSpec: typeof o.suffix_spec === 'boolean' ? o.suffix_spec : true,
    suffixBurst: typeof o.suffix_burst === 'boolean' ? o.suffix_burst : true,
    int8Prefill: typeof o.int8_prefill === 'boolean' ? o.int8_prefill : true,
    deltanetFastScan: typeof o.deltanet_fast_scan === 'boolean' ? o.deltanet_fast_scan : true,
  };
}

function num(v: unknown, fallback = 0): number {
  return typeof v === 'number' && Number.isFinite(v) ? v : fallback;
}

function optPos(v: unknown): number | null {
  return typeof v === 'number' && Number.isFinite(v) && v > 0 ? v : null;
}

function clamp(v: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, v));
}

function translateThrottleReason(upper: string): string {
  if (upper.includes('HW_THERM')) return '硬件温控降频';
  if (upper.includes('SW_THERM')) return '软件温控降频';
  if (upper.includes('THERM')) return '温控降频';
  if (upper.includes('HW_POWER')) return '硬件功耗保护';
  if (upper.includes('HW_SLOWDOWN')) return '硬件降频';
  if (upper.includes('SW_POWER')) return '满载 TDP 墙';
  if (upper.includes('POWER')) return '功耗受限';
  if (upper.includes('SYNC_BOOST')) return '同步睿频受限';
  if (upper.includes('APP_CLOCK')) return '应用频率限制';
  return upper.replace(/_/g, ' ');
}

function parseThrottleFlags(raw: RawGpuTelemetry): {
  thermal: boolean;
  power: boolean;
  severity: 'none' | 'info' | 'warn' | 'critical';
  labels: string[];
} {
  let thermal = Boolean(raw.thermal_throttle);
  let power = Boolean(raw.power_throttle);
  let hwFault = false;
  let swPowerCap = false;
  let otherReason = false;
  const labels: string[] = [];
  const pushUnique = (label: string) => {
    if (!labels.includes(label)) labels.push(label);
  };

  if (Array.isArray(raw.throttle_reasons)) {
    for (const reason of raw.throttle_reasons) {
      const upper = String(reason).toUpperCase();
      if (!upper || upper === 'NONE' || upper === 'OK' || upper === 'GPU_IDLE') continue;
      if (upper.includes('THERM')) {
        thermal = true;
      } else if (upper.includes('HW_POWER') || upper.includes('HW_SLOWDOWN')) {
        hwFault = true;
        if (upper.includes('POWER')) power = true;
      } else if (upper.includes('SW_POWER')) {
        swPowerCap = true;
        power = true;
      } else {
        otherReason = true;
        if (upper.includes('POWER')) power = true;
      }
      pushUnique(translateThrottleReason(upper));
    }
  } else if (typeof raw.throttle_reasons === 'number' && raw.throttle_reasons > 0) {
    const mask = raw.throttle_reasons;
    if (mask & 0x04) {
      swPowerCap = true;
      power = true;
      pushUnique('满载 TDP 墙');
    }
    if (mask & 0x08) {
      hwFault = true;
      pushUnique('硬件降频');
    }
    if (mask & 0x20) {
      thermal = true;
      pushUnique('软件温控降频');
    }
    if (mask & 0x40) {
      thermal = true;
      pushUnique('硬件温控降频');
    }
    if (mask & 0x80) {
      hwFault = true;
      power = true;
      pushUnique('硬件功耗保护');
    }
  }

  if (thermal && !labels.some((l) => l.includes('温控'))) pushUnique('温控降频');
  if (power && !swPowerCap && !labels.some((l) => l.includes('功耗') || l.includes('TDP'))) {
    pushUnique('功耗受限');
  }

  let severity: 'none' | 'info' | 'warn' | 'critical' = 'none';
  if (thermal || hwFault) {
    severity = 'critical';
  } else if (otherReason || (power && !swPowerCap)) {
    severity = 'warn';
  } else if (swPowerCap) {
    severity = 'info';
  }

  return { thermal, power, severity, labels };
}

function classifyThermalTier(tempC: number): ThermalTier {
  if (tempC >= 82) return 'hot';
  if (tempC >= 70) return 'warm';
  if (tempC >= 45) return 'normal';
  return 'cool';
}

function normalizeGpu(raw: RawGpuTelemetry, idx: number): NormalizedGpu {
  const id = typeof raw.id === 'number' ? raw.id : idx;
  const pciBusId = raw.pci_bus_id || (id === 0 ? '0000:08:00.0' : '0000:09:00.0');
  const codename =
    raw.chip_codename ||
    (pciBusId.includes(':08:') || id === 0 ? 'GA104' : 'GA106');
  const tempC = num(raw.temp_c, 0);
  const thermalState = classifyThermalTier(tempC);

  const vb = raw.vram_breakdown ?? {};
  const breakdown: GpuVramBreakdown = {
    moe_mb: num(vb.moe_mb),
    dense_mb: num(vb.dense_mb),
    lm_head_mb: num(vb.lm_head_mb),
    mtp_mb: num(vb.mtp_mb),
    deltanet_state_mb: num(vb.deltanet_state_mb),
    qsa_indexer_mb: num(vb.qsa_indexer_mb),
    hot_kv_mb: num(vb.hot_kv_mb),
    arena_mb: num(vb.arena_mb),
    arena_peak_mb: num(vb.arena_peak_mb),
  };

  const pstateRaw = raw.pstate;
  const pstate =
    typeof pstateRaw === 'string' && pstateRaw.trim()
      ? pstateRaw.trim().toUpperCase()
      : typeof pstateRaw === 'number'
        ? `P${pstateRaw}`
        : num(raw.gpu_util_pct) > 15
          ? 'P0'
          : 'P8';

  const throttle = parseThrottleFlags(raw);
  const vramUsableMb =
    optPos(raw.vram_usable_mb) ?? optPos(raw.vram_total_mb) ?? 11930.0;

  return {
    id,
    name: raw.name || 'NVIDIA GeForce RTX 3060',
    codename,
    pciBusId,
    tempC,
    thermalState,
    fanPct: clamp(num(raw.fan_pct), 0, 100),
    powerW: num(raw.power_w),
    powerLimitW: optPos(raw.power_limit_w) ?? 170.0,
    smClockMhz: Math.round(num(raw.sm_clock_mhz)),
    memClockMhz: Math.round(num(raw.mem_clock_mhz)),
    gpuUtilPct: clamp(num(raw.gpu_util_pct), 0, 100),
    memUtilPct: clamp(num(raw.mem_util_pct), 0, 100),
    vramUsedMb: num(raw.vram_used_mb),
    vramUsableMb,
    pcieTxMbps: num(raw.pcie_tx_mbps),
    pcieRxMbps: num(raw.pcie_rx_mbps),
    pstate,
    pcieGen: Math.round(optPos(raw.pcie_gen) ?? 4),
    pcieMaxGen: Math.round(optPos(raw.pcie_max_gen) ?? Math.max(4, optPos(raw.pcie_gen) ?? 4)),
    pcieWidth: Math.round(optPos(raw.pcie_width) ?? 8),
    thermalThrottle: throttle.thermal,
    powerThrottle: throttle.power,
    throttleSeverity: throttle.severity,
    throttleLabels: throttle.labels,
    breakdown,
  };
}

export function normalizeTelemetry(raw: RawTelemetrySnapshot): NormalizedTelemetry {
  const eng = raw.engine ?? {};
  const host = raw.host ?? {};
  const inf = raw.inference ?? {};
  const tiers = raw.tiers ?? {};

  const profile: PrecisionProfile = eng.profile === 'fidelity' ? 'fidelity' : 'speed';
  const kvMode: KvMode =
    typeof eng.kv_mode === 'string' && VALID_KV_MODES.has(eng.kv_mode)
      ? (eng.kv_mode as KvMode)
      : profile === 'fidelity'
        ? 'fp8-tiered'
        : 'fp4-vram';
  const engramMode = (eng.engram_mode as EngramMode) || 'ram-fp8';

  const rawGpus = Array.isArray(raw.gpus) && raw.gpus.length > 0 ? raw.gpus : [{ id: 0 }, { id: 1 }];
  const gpus = rawGpus.slice(0, 2).map((g, i) => normalizeGpu(g, i));

  const cpuThreadsRaw =
    host.cpu_threads_util_pct ?? host.cpu_threads_pct ?? host.cpu_per_core_pct;
  const cpuThreadsPct =
    Array.isArray(cpuThreadsRaw) && cpuThreadsRaw.length > 0
      ? cpuThreadsRaw.map((v) => clamp(num(v), 0, 100))
      : null;

  const cpuClockGhz =
    optPos(host.cpu_clock_ghz) ??
    (optPos(host.cpu_clock_mhz) !== null ? (optPos(host.cpu_clock_mhz) as number) / 1000 : null);

  const cpbEnabled =
    typeof host.cpu_boost_enabled === 'boolean'
      ? host.cpu_boost_enabled
      : typeof host.cpb_enabled === 'boolean'
        ? host.cpb_enabled
        : null;

  const cpuUtilPct = clamp(num(host.cpu_util_pct), 0, 100);
  const cpbDisabledWarning =
    (cpbEnabled === false && (cpuClockGhz === null || cpuClockGhz <= 3.7)) ||
    (cpbEnabled === null && cpuClockGhz !== null && cpuClockGhz <= 3.63 && cpuClockGhz >= 3.45 && cpuUtilPct >= 15);

  const cpuTempC = optPos(host.cpu_temp_c) ?? optPos(host.k10temp_c);

  let loadAvg: [number, number, number] | null = null;
  if (Array.isArray(host.load_avg) && host.load_avg.length >= 3) {
    loadAvg = [num(host.load_avg[0]), num(host.load_avg[1]), num(host.load_avg[2])];
  } else if (host.load_avg && !Array.isArray(host.load_avg)) {
    loadAvg = [num(host.load_avg.m1), num(host.load_avg.m5), num(host.load_avg.m15)];
  } else if (
    typeof host.load_avg_1m === 'number' ||
    typeof host.load_avg_5m === 'number' ||
    typeof host.load_avg_15m === 'number'
  ) {
    loadAvg = [num(host.load_avg_1m), num(host.load_avg_5m), num(host.load_avg_15m)];
  }

  const ramTotalMb = Math.max(1024, optPos(host.ram_total_mb) ?? 65536);
  const ramUsedMb = clamp(num(host.ram_used_mb), 0, ramTotalMb);
  const rb = host.ram_breakdown ?? {};
  const engramMb = num(rb.engram_mb);
  const embedVitMb = num(rb.embed_mb) + num(rb.vit_mb);
  const coldKvRadixMb = num(rb.cold_kv_mb) + num(rb.radix_l1_mb);
  const engineRamSum = engramMb + embedVitMb + coldKvRadixMb;
  const osMb =
    typeof rb.os_mb === 'number' && Number.isFinite(rb.os_mb)
      ? Math.max(0, rb.os_mb)
      : Math.max(0, ramUsedMb - engineRamSum);
  const freeMb =
    typeof rb.free_mb === 'number' && Number.isFinite(rb.free_mb)
      ? Math.max(0, rb.free_mb)
      : Math.max(0, ramTotalMb - Math.max(ramUsedMb, engineRamSum + osMb));

  const nvmeTotalGb = optPos(host.nvme_total_gb);
  const nvmeUsedGb =
    nvmeTotalGb !== null && typeof host.nvme_used_gb === 'number' && Number.isFinite(host.nvme_used_gb)
      ? host.nvme_used_gb
      : null;
  const nvmeFreeGb =
    optPos(host.nvme_free_gb) ??
    (nvmeTotalGb !== null && nvmeUsedGb !== null ? Math.max(0, nvmeTotalGb - nvmeUsedGb) : null);

  const maxBatchSize = Math.max(1, Math.min(32, Math.round(num(eng.max_batch_size, 4))));
  const activeBatchSize = Math.max(
    0,
    Math.min(maxBatchSize, Math.round(num(eng.active_batch_size, num(eng.active_requests, 0))))
  );

  const mtpSteps = Math.max(0, Math.round(num(eng.mtp_steps, 3)));
  const decodeTps = num(inf.decode_tps);
  const rawTpsNoMtp = num(inf.raw_tps_no_mtp);
  const aggregateDecodeTps =
    typeof inf.aggregate_decode_tps === 'number' && Number.isFinite(inf.aggregate_decode_tps)
      ? Math.max(0, inf.aggregate_decode_tps)
      : decodeTps;
  const perSlotDecodeTps =
    typeof inf.per_slot_decode_tps === 'number' && Number.isFinite(inf.per_slot_decode_tps)
      ? Math.max(0, inf.per_slot_decode_tps)
      : activeBatchSize > 0
        ? aggregateDecodeTps / activeBatchSize
        : decodeTps;
  const mtpAcceptRate = mtpSteps > 0 ? clamp(num(inf.mtp_accept_rate), 0, 1) : 0;
  const mtpAvgAccepted =
    mtpSteps > 0 ? Math.max(1.0, num(inf.mtp_avg_accepted_tokens, 1.0)) : 1.0;
  const explicitSpeedup = optPos(inf.mtp_speedup);
  const ratioSpeedup =
    rawTpsNoMtp > 0.5 && decodeTps > 0.5 && decodeTps > rawTpsNoMtp * 1.01
      ? decodeTps / rawTpsNoMtp
      : null;
  const isMultiSlotBatch = activeBatchSize > 1;
  const isActiveNoMtp =
    activeBatchSize > 0 &&
    rawTpsNoMtp > 0.5 &&
    decodeTps > 0.5 &&
    decodeTps <= rawTpsNoMtp * 1.01;
  const isBatchedMtpActive =
    mtpSteps > 0 &&
    isMultiSlotBatch &&
    !isActiveNoMtp &&
    ((ratioSpeedup !== null && ratioSpeedup > 1.05) ||
      (explicitSpeedup !== null && explicitSpeedup > 1.05 && activeBatchSize <= 4));
  const mtpSpeedup =
    mtpSteps <= 0 || isActiveNoMtp || (isMultiSlotBatch && !isBatchedMtpActive)
      ? 1.0
      : ratioSpeedup !== null
        ? ratioSpeedup
        : explicitSpeedup !== null && explicitSpeedup > 1.01
          ? explicitSpeedup
          : mtpAvgAccepted;

  const swapTotalMb =
    typeof host.swap_total_mb === 'number' && Number.isFinite(host.swap_total_mb)
      ? host.swap_total_mb
      : null;
  const swapUsedMb =
    typeof host.swap_used_mb === 'number' && Number.isFinite(host.swap_used_mb)
      ? host.swap_used_mb
      : null;
  const ioUringHitRate =
    typeof host.io_uring_hit_rate === 'number' && Number.isFinite(host.io_uring_hit_rate)
      ? clamp(host.io_uring_hit_rate, 0, 1)
      : typeof tiers.io_uring_hit_rate === 'number' && Number.isFinite(tiers.io_uring_hit_rate)
        ? clamp(tiers.io_uring_hit_rate, 0, 1)
        : null;

  return {
    timestampMs: num(raw.timestamp_ms, Date.now()),
    engine: {
      modelId: eng.model_id || 'Qwen/Qwen4-35B-A3B',
      profile,
      kvMode,
      engramMode,
      mtpSteps,
      maxContext: Math.max(1, Math.round(num(eng.max_context, 262144))),
      maxBatchSize,
      activeBatchSize,
      p2pEnabled: Boolean(eng.p2p_enabled),
      transport: eng.transport || 'pinned_wc',
      cudaGraphActive: Boolean(eng.cuda_graph_active),
      ready: eng.ready !== false,
      uptimeSec: num(eng.uptime_sec),
      activeRequests: Math.max(0, Math.round(num(eng.active_requests))),
      queuedRequests: Math.max(0, Math.round(num(eng.queued_requests))),
      optimizations: normalizeOptimizations(eng.optimizations),
    },
    gpus,
    host: {
      cpuModel: host.cpu_model || 'AMD Ryzen 7 5700X (8核 / 16线程)',
      cpuUtilPct,
      cpuThreadsPct,
      cpuClockGhz,
      cpbEnabled,
      cpbDisabledWarning,
      cpuTempC,
      loadAvg,
      ramUsedMb,
      ramTotalMb,
      pinnedRamMb: num(host.pinned_ram_mb),
      swapUsedMb,
      swapTotalMb,
      ramBreakdown: {
        engramMb,
        embedVitMb,
        coldKvRadixMb,
        osMb,
        freeMb,
      },
      nvmeTempC: optPos(host.nvme_temp_c),
      nvmeReadMbps: num(host.nvme_read_mbps),
      nvmeWriteMbps: num(host.nvme_write_mbps),
      nvmeIops: num(host.nvme_iops),
      nvmeUsedGb,
      nvmeTotalGb,
      nvmeFreeGb,
      ioUringHitRate,
      radixL2UsedGb: num(host.radix_l2_used_gb),
      radixL2MaxGb: Math.max(1, num(host.radix_l2_max_gb, 256)),
    },
    inference: {
      decodeTps,
      rawTpsNoMtp,
      aggregateDecodeTps,
      perSlotDecodeTps,
      prefillTps: num(inf.prefill_tps),
      lastTtftMs: num(inf.last_ttft_ms),
      avgTtftMs: num(inf.avg_ttft_ms),
      mtpAcceptRate,
      mtpAvgAcceptedTokens: mtpAvgAccepted,
      mtpSpeedup: Math.max(1.0, mtpSpeedup),
      allreduceAvgUs: num(inf.allreduce_avg_us),
      activeContextLen: Math.max(0, Math.round(num(inf.active_context_len))),
      totalTokensGenerated: Math.max(0, Math.round(num(inf.total_tokens_generated))),
      totalPromptTokens: Math.max(0, Math.round(num(inf.total_prompt_tokens))),
    },
    tiers: {
      qsaHotKvHitRate: clamp(num(tiers.qsa_hot_kv_hit_rate, 1), 0, 1),
      qsaMissFetchAvgUs: num(tiers.qsa_miss_fetch_avg_us),
      engramCacheHitRate: clamp(num(tiers.engram_cache_hit_rate, 1), 0, 1),
      engramLookupAvgUs: num(tiers.engram_lookup_avg_us),
      radixPrefixHitRate: clamp(num(tiers.radix_prefix_hit_rate), 0, 1),
      vitLastEncodeMs: num(tiers.vit_last_encode_ms),
      vitStreamH2dMs: num(tiers.vit_stream_h2d_ms),
    },
  };
}
