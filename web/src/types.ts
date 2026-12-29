export type PrecisionProfile = 'speed' | 'fidelity';
export type KvMode =
  | 'fp4-vram'
  | 'fp8-tiered'
  | 'fp8-vram'
  | 'bf16-tiered'
  | 'fwht4-vram'
  | 'fwht-k4v3-vram';
export type EngramMode = 'ram-fp8' | 'nvme-bf16' | 'disabled';
export type ConnectionMode = 'live-sse' | 'polling' | 'reconnecting';
export type ReasoningEffort = 'off' | 'low' | 'high' | 'xhigh';
export type ThermalTier = 'cool' | 'normal' | 'warm' | 'hot';

export interface RawEngineOptimizations {
  frspec_available?: boolean;
  frspec_enabled?: boolean;
  draft_vocab_size?: number;
  suffix_spec?: boolean;
  suffix_burst?: boolean;
  int8_prefill?: boolean;
  deltanet_fast_scan?: boolean;
}

export interface EngineOptimizations {
  frspecAvailable: boolean;
  frspecEnabled: boolean;
  draftVocabSize: number;
  suffixSpec: boolean;
  suffixBurst: boolean;
  int8Prefill: boolean;
  deltanetFastScan: boolean;
}

export type OptimizationToggleKey =
  | 'frspec_enabled'
  | 'suffix_spec'
  | 'suffix_burst'
  | 'int8_prefill'
  | 'deltanet_fast_scan';

export type OptimizationUpdateRequest = Partial<Record<OptimizationToggleKey, boolean>>;

export interface OptimizationUpdateResponse {
  ok: boolean;
  status?: string;
  optimizations: RawEngineOptimizations;
}

export interface GpuVramBreakdown {
  moe_mb: number;
  dense_mb: number;
  lm_head_mb: number;
  mtp_mb: number;
  deltanet_state_mb: number;
  qsa_indexer_mb: number;
  hot_kv_mb: number;
  arena_mb: number;
  arena_peak_mb: number;
}

export interface RawGpuTelemetry {
  id: number;
  name?: string;
  chip_codename?: string;
  pci_bus_id?: string;
  temp_c?: number;
  fan_pct?: number;
  power_w?: number;
  power_limit_w?: number;
  sm_clock_mhz?: number;
  mem_clock_mhz?: number;
  gpu_util_pct?: number;
  mem_util_pct?: number;
  vram_used_mb?: number;
  vram_total_mb?: number;
  vram_usable_mb?: number;
  pcie_tx_mbps?: number;
  pcie_rx_mbps?: number;
  pstate?: string | number;
  pcie_gen?: number;
  pcie_max_gen?: number;
  pcie_width?: number;
  thermal_throttle?: boolean;
  power_throttle?: boolean;
  throttle_reasons?: string[] | number;
  vram_breakdown?: Partial<GpuVramBreakdown>;
}

export interface RawHostTelemetry {
  cpu_model?: string;
  cpu_util_pct?: number;
  cpu_threads_util_pct?: number[];
  cpu_threads_pct?: number[];
  cpu_per_core_pct?: number[];
  cpu_clock_ghz?: number;
  cpu_clock_mhz?: number;
  cpu_boost_enabled?: boolean;
  cpb_enabled?: boolean;
  cpu_temp_c?: number;
  k10temp_c?: number;
  load_avg?: [number, number, number] | { m1?: number; m5?: number; m15?: number };
  load_avg_1m?: number;
  load_avg_5m?: number;
  load_avg_15m?: number;
  ram_used_mb?: number;
  ram_total_mb?: number;
  pinned_ram_mb?: number;
  swap_used_mb?: number;
  swap_total_mb?: number;
  ram_breakdown?: {
    engram_mb?: number;
    embed_mb?: number;
    vit_mb?: number;
    cold_kv_mb?: number;
    radix_l1_mb?: number;
    os_mb?: number;
    free_mb?: number;
  };
  nvme_temp_c?: number;
  nvme_read_mbps?: number;
  nvme_write_mbps?: number;
  nvme_iops?: number;
  nvme_used_gb?: number;
  nvme_total_gb?: number;
  nvme_free_gb?: number;
  io_uring_hit_rate?: number;
  radix_l2_used_gb?: number;
  radix_l2_max_gb?: number;
}

export interface RawTelemetrySnapshot {
  timestamp_ms?: number;
  engine?: {
    model_id?: string;
    profile?: string;
    kv_mode?: string;
    engram_mode?: string;
    mtp_steps?: number;
    max_context?: number;
    max_batch_size?: number;
    active_batch_size?: number;
    p2p_enabled?: boolean;
    transport?: string;
    cuda_graph_active?: boolean;
    ready?: boolean;
    uptime_sec?: number;
    active_requests?: number;
    queued_requests?: number;
    total_requests?: number;
    optimizations?: RawEngineOptimizations;
  };
  gpus?: RawGpuTelemetry[];
  host?: RawHostTelemetry;
  inference?: {
    decode_tps?: number;
    raw_tps_no_mtp?: number;
    aggregate_decode_tps?: number;
    per_slot_decode_tps?: number;
    prefill_tps?: number;
    last_ttft_ms?: number;
    avg_ttft_ms?: number;
    mtp_accept_rate?: number;
    mtp_avg_accepted_tokens?: number;
    mtp_speedup?: number;
    allreduce_avg_us?: number;
    active_context_len?: number;
    total_tokens_generated?: number;
    total_prompt_tokens?: number;
  };
  tiers?: {
    qsa_hot_kv_hit_rate?: number;
    qsa_miss_fetch_avg_us?: number;
    engram_cache_hit_rate?: number;
    engram_lookup_avg_us?: number;
    radix_prefix_hit_rate?: number;
    vit_last_encode_ms?: number;
    vit_stream_h2d_ms?: number;
    io_uring_hit_rate?: number;
  };
}

export interface NormalizedGpu {
  id: number;
  name: string;
  codename: string;
  pciBusId: string;
  tempC: number;
  thermalState: ThermalTier;
  fanPct: number;
  powerW: number;
  powerLimitW: number;
  smClockMhz: number;
  memClockMhz: number;
  gpuUtilPct: number;
  memUtilPct: number;
  vramUsedMb: number;
  vramUsableMb: number;
  pcieTxMbps: number;
  pcieRxMbps: number;
  pstate: string;
  pcieGen: number;
  pcieMaxGen: number;
  pcieWidth: number;
  thermalThrottle: boolean;
  powerThrottle: boolean;
  throttleSeverity: 'none' | 'info' | 'warn' | 'critical';
  throttleLabels: string[];
  breakdown: GpuVramBreakdown;
}

export interface NormalizedTelemetry {
  timestampMs: number;
  engine: {
    modelId: string;
    profile: PrecisionProfile;
    kvMode: KvMode;
    engramMode: EngramMode;
    mtpSteps: number;
    maxContext: number;
    maxBatchSize: number;
    activeBatchSize: number;
    p2pEnabled: boolean;
    transport: string;
    cudaGraphActive: boolean;
    ready: boolean;
    uptimeSec: number;
    activeRequests: number;
    queuedRequests: number;
    optimizations: EngineOptimizations;
  };
  gpus: NormalizedGpu[];
  host: {
    cpuModel: string;
    cpuUtilPct: number;
    cpuThreadsPct: number[] | null;
    cpuClockGhz: number | null;
    cpbEnabled: boolean | null;
    cpbDisabledWarning: boolean;
    cpuTempC: number | null;
    loadAvg: [number, number, number] | null;
    ramUsedMb: number;
    ramTotalMb: number;
    pinnedRamMb: number;
    swapUsedMb: number | null;
    swapTotalMb: number | null;
    ramBreakdown: {
      engramMb: number;
      embedVitMb: number;
      coldKvRadixMb: number;
      osMb: number;
      freeMb: number;
    };
    nvmeTempC: number | null;
    nvmeReadMbps: number;
    nvmeWriteMbps: number;
    nvmeIops: number;
    nvmeUsedGb: number | null;
    nvmeTotalGb: number | null;
    nvmeFreeGb: number | null;
    ioUringHitRate: number | null;
    radixL2UsedGb: number;
    radixL2MaxGb: number;
  };
  inference: {
    decodeTps: number;
    rawTpsNoMtp: number;
    aggregateDecodeTps: number;
    perSlotDecodeTps: number;
    prefillTps: number;
    lastTtftMs: number;
    avgTtftMs: number;
    mtpAcceptRate: number;
    mtpAvgAcceptedTokens: number;
    mtpSpeedup: number;
    allreduceAvgUs: number;
    activeContextLen: number;
    totalTokensGenerated: number;
    totalPromptTokens: number;
  };
  tiers: {
    qsaHotKvHitRate: number;
    qsaMissFetchAvgUs: number;
    engramCacheHitRate: number;
    engramLookupAvgUs: number;
    radixPrefixHitRate: number;
    vitLastEncodeMs: number;
    vitStreamH2dMs: number;
  };
}

export interface ProfileSwitchRequest {
  profile: PrecisionProfile;
  kv_mode: KvMode;
  engram_mode: EngramMode;
  mtp_steps: number;
}

export interface ProfileSwitchResponse {
  status: string;
  profile: PrecisionProfile;
  kv_mode: KvMode;
  engram_mode: EngramMode;
  mtp_steps: number;
  reload_ms?: number;
}

export interface CancelAllResponse {
  status?: string;
  cancelled?: number;
  cancelled_total?: number;
  cancelled_active?: number;
  cancelled_queued?: number;
  cancelled_requests?: number;
  message?: string;
}

export type BenchmarkType = 'decode' | 'prefill' | 'needle_256k' | 'vision' | 'microbench';

export interface BenchmarkRequest {
  type: BenchmarkType;
  prompt_len: number;
  gen_len: number;
  profile: PrecisionProfile;
  mtp_steps: number;
}

export interface BenchmarkResult {
  run_id: string;
  type: BenchmarkType | string;
  status: 'pending' | 'running' | 'completed' | 'cancelled' | 'failed';
  profile: PrecisionProfile | string;
  progress_pct: number;
  prompt_len: number;
  gen_len: number;
  ttft_ms: number;
  prefill_tps: number;
  decode_tps: number;
  raw_tps_no_mtp: number;
  mtp_accept_rate: number;
  peak_vram_gpu0_mb: number;
  peak_vram_gpu1_mb: number;
  qsa_hot_hit_rate: number;
  needle_accuracy: number;
  error?: string;
}

export interface MediaAttachment {
  id: string;
  kind: 'image' | 'video';
  name: string;
  mimeType: string;
  sizeBytes: number;
  dataUrl: string;
  fps?: number;
}

export interface ToolCallItem {
  id: string;
  name: string;
  arguments: string;
}

export interface WebSearchStatus {
  status: string;
  query?: string;
  count?: number;
  provider?: string;
  error?: string;
}

export interface WebCitation {
  url: string;
  title: string;
  snippet?: string;
}

export interface ChatResponseMetrics {
  profile?: string;
  ttftMs: number;
  firstContentMs?: number;
  prefillTps: number | null;
  decodeTps: number;
  rawTpsNoMtp: number | null;
  mtpAcceptRate: number | null;
  prefixCacheHitTokens: number | null;
  qsaHotHitRate: number | null;
  vitEncodeMs: number | null;
  promptTokens: number | null;
  completionTokens: number | null;
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  text: string;
  reasoning: string;
  attachments: MediaAttachment[];
  toolCalls: ToolCallItem[];
  webSearchStatus: WebSearchStatus | null;
  citations: WebCitation[];
  metrics: ChatResponseMetrics | null;
  streaming: boolean;
  stopped?: boolean;
  error?: string;
  createdAt: number;
}

export interface GenerationSettings {
  temperature: number;
  topP: number;
  topK: number;
  maxTokens: number;
  reasoningEffort: ReasoningEffort;
  systemPrompt: string;
  mtpEnabled: boolean;
  enableSearch: boolean;
  videoFps: number;
}

export interface TpsHistoryPoint {
  ts: number;
  decodeTps: number;
  rawTps: number;
}
