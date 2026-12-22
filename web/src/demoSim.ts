import type {
  BenchmarkRequest,
  BenchmarkResult,
  PrecisionProfile,
  RawTelemetrySnapshot,
} from './types';

export class DemoSimulator {
  private tick = 0;
  private startMs = Date.now() - 412_700;
  private profile: PrecisionProfile = 'speed';
  private mtpSteps = 3;
  private totalGen = 124_850;
  private activeCtx = 24_576;

  setProfile(profile: PrecisionProfile, mtpSteps = 3): void {
    this.profile = profile;
    this.mtpSteps = mtpSteps;
  }

  getProfile(): PrecisionProfile {
    return this.profile;
  }

  nextSnapshot(): RawTelemetrySnapshot {
    this.tick += 1;
    const t = this.tick * 0.25;
    const isSpeed = this.profile === 'speed';
    const mtpActive = this.mtpSteps > 0;

    const wave1 = Math.sin(t * 0.45) * 9.5 + Math.cos(t * 1.1) * 4.2;
    const wave2 = Math.sin(t * 0.32 + 1.1) * 5.0;

    const rawBase = isSpeed ? 204.5 : 158.0;
    const rawTps = Math.max(90, rawBase + wave1 * 0.45);
    const acceptRate = mtpActive ? Math.min(0.86, Math.max(0.64, (isSpeed ? 0.75 : 0.78) + Math.sin(t * 0.25) * 0.04)) : 0;
    const effTokens = mtpActive ? 1 + this.mtpSteps * acceptRate : 1.0;
    const decodeTps = mtpActive ? rawTps * (1 + (effTokens - 1) * 0.43) : rawTps;

    this.totalGen += Math.round(decodeTps * 0.25);
    this.activeCtx = Math.min(262_144, Math.max(4096, Math.round(24_576 + Math.sin(t * 0.09) * 16_384 + 12_288)));

    const denseMb = isSpeed ? 532.5 : 819.2;
    const lmHeadMb = isSpeed ? 133.1 : 266.2;
    const hotKvMb = isSpeed ? 716.8 : 471.0;
    const vramUsed = 7919.6 + denseMb + lmHeadMb + (mtpActive ? 225.3 : 0) + 30.0 + 85.0 + hotKvMb + 600.0;

    const threads: number[] = [];
    for (let i = 0; i < 16; i += 1) {
      const base = i < 4 ? 46 : i < 8 ? 31 : 18;
      const v = base + Math.sin(t * 0.9 + i * 0.7) * 14 + Math.cos(t * 1.7 + i * 1.3) * 6;
      threads.push(Math.max(4, Math.min(96, Number(v.toFixed(1)))));
    }
    const avgCpu = threads.reduce((a, b) => a + b, 0) / threads.length;

    return {
      timestamp_ms: Date.now(),
      engine: {
        model_id: 'Qwen/Qwen4-35B-A3B',
        profile: this.profile,
        kv_mode: isSpeed ? 'fp4-vram' : 'fp8-tiered',
        engram_mode: 'ram-fp8',
        mtp_steps: this.mtpSteps,
        max_context: 262_144,
        max_batch_size: 4,
        active_batch_size: 1,
        p2p_enabled: false,
        transport: 'pinned_wc',
        cuda_graph_active: true,
        ready: true,
        uptime_sec: (Date.now() - this.startMs) / 1000,
        active_requests: 1,
        queued_requests: 0,
      },
      gpus: [
        {
          id: 0,
          name: 'NVIDIA GeForce RTX 3060',
          chip_codename: 'GA104',
          pci_bus_id: '0000:08:00.0',
          temp_c: Number((64.5 + Math.sin(t * 0.18) * 2.4).toFixed(1)),
          fan_pct: Math.round(52 + Math.sin(t * 0.18) * 4),
          power_w: Number((149.2 + wave2 * 1.1).toFixed(1)),
          power_limit_w: 170.0,
          sm_clock_mhz: Math.round(1837 + Math.sin(t * 0.4) * 15),
          mem_clock_mhz: 7501,
          gpu_util_pct: Math.round(Math.min(99, 95 + Math.sin(t * 0.5) * 3)),
          mem_util_pct: Math.round(88 + Math.cos(t * 0.4) * 3),
          vram_used_mb: Number(vramUsed.toFixed(1)),
          vram_total_mb: 11930.0,
          pcie_tx_mbps: Number((1420 + wave1 * 18).toFixed(1)),
          pcie_rx_mbps: Number((1390 + wave1 * 16).toFixed(1)),
          pstate: 'P0',
          pcie_gen: 4,
          pcie_width: 8,
          thermal_throttle: false,
          power_throttle: false,
          throttle_reasons: ['NONE'],
          vram_breakdown: {
            moe_mb: 7919.6,
            dense_mb: denseMb,
            lm_head_mb: lmHeadMb,
            mtp_mb: mtpActive ? 225.3 : 0,
            deltanet_state_mb: 30.0,
            qsa_indexer_mb: 85.0,
            hot_kv_mb: hotKvMb,
            arena_mb: 600.0,
            arena_peak_mb: 542.0,
          },
        },
        {
          id: 1,
          name: 'NVIDIA GeForce RTX 3060',
          chip_codename: 'GA106',
          pci_bus_id: '0000:09:00.0',
          temp_c: Number((62.0 + Math.cos(t * 0.17) * 2.1).toFixed(1)),
          fan_pct: Math.round(48 + Math.cos(t * 0.17) * 4),
          power_w: Number((144.8 + wave2 * 0.9).toFixed(1)),
          power_limit_w: 170.0,
          sm_clock_mhz: Math.round(1822 + Math.cos(t * 0.4) * 15),
          mem_clock_mhz: 7501,
          gpu_util_pct: Math.round(Math.min(99, 94 + Math.cos(t * 0.5) * 3)),
          mem_util_pct: Math.round(87 + Math.sin(t * 0.4) * 3),
          vram_used_mb: Number(vramUsed.toFixed(1)),
          vram_total_mb: 11930.0,
          pcie_tx_mbps: Number((1395 + wave1 * 17).toFixed(1)),
          pcie_rx_mbps: Number((1418 + wave1 * 15).toFixed(1)),
          pstate: 'P0',
          pcie_gen: 4,
          pcie_width: 8,
          thermal_throttle: false,
          power_throttle: false,
          throttle_reasons: ['NONE'],
          vram_breakdown: {
            moe_mb: 7919.6,
            dense_mb: denseMb,
            lm_head_mb: lmHeadMb,
            mtp_mb: mtpActive ? 225.3 : 0,
            deltanet_state_mb: 30.0,
            qsa_indexer_mb: 85.0,
            hot_kv_mb: hotKvMb,
            arena_mb: 600.0,
            arena_peak_mb: 536.0,
          },
        },
      ],
      host: {
        cpu_model: 'AMD Ryzen 7 5700X (8C / 16T)',
        cpu_util_pct: Number(avgCpu.toFixed(1)),
        cpu_threads_pct: threads,
        cpu_clock_ghz: 3.6,
        cpu_boost_enabled: false,
        cpu_temp_c: Number((57.6 + Math.sin(t * 0.2) * 1.8).toFixed(1)),
        load_avg: [2.42, 2.18, 1.94],
        ram_used_mb: 29_312,
        ram_total_mb: 65_536,
        pinned_ram_mb: 25_800,
        swap_used_mb: 128,
        swap_total_mb: 8192,
        ram_breakdown: {
          engram_mb: 20_971.5,
          embed_mb: 1044.5,
          vit_mb: 921.6,
          cold_kv_mb: isSpeed ? 1420.0 : 2744.3,
          radix_l1_mb: 1640.0,
        },
        nvme_temp_c: Number((43.5 + Math.sin(t * 0.12) * 1.0).toFixed(1)),
        nvme_read_mbps: Number(Math.max(4, 48.2 + Math.sin(t * 0.8) * 26).toFixed(1)),
        nvme_write_mbps: Number(Math.max(0.5, 9.4 + Math.cos(t * 0.6) * 5.2).toFixed(1)),
        nvme_iops: Math.round(1850 + Math.sin(t * 0.7) * 420),
        nvme_used_gb: 218.4,
        nvme_total_gb: 953.9,
        nvme_free_gb: 735.5,
        io_uring_hit_rate: 0.964,
        radix_l2_used_gb: 14.8,
        radix_l2_max_gb: 256.0,
      },
      inference: {
        decode_tps: Number(decodeTps.toFixed(1)),
        raw_tps_no_mtp: Number(rawTps.toFixed(1)),
        aggregate_decode_tps: Number(decodeTps.toFixed(1)),
        per_slot_decode_tps: Number(decodeTps.toFixed(1)),
        prefill_tps: Number(((isSpeed ? 9140 : 8320) + Math.sin(t * 0.3) * 210).toFixed(0)),
        last_ttft_ms: Number((224 + Math.sin(t * 0.25) * 18).toFixed(1)),
        avg_ttft_ms: 298.4,
        mtp_accept_rate: Number(acceptRate.toFixed(3)),
        mtp_avg_accepted_tokens: Number(effTokens.toFixed(2)),
        allreduce_avg_us: Number((3.09 + Math.sin(t * 0.7) * 0.14).toFixed(2)),
        active_context_len: this.activeCtx,
        total_tokens_generated: this.totalGen,
        total_prompt_tokens: 412_000,
      },
      tiers: {
        qsa_hot_kv_hit_rate: Number((0.892 + Math.sin(t * 0.22) * 0.025).toFixed(3)),
        qsa_miss_fetch_avg_us: Number((14.2 + Math.cos(t * 0.3) * 1.1).toFixed(1)),
        engram_cache_hit_rate: 0.998,
        engram_lookup_avg_us: Number((2.4 + Math.sin(t * 0.5) * 0.25).toFixed(2)),
        radix_prefix_hit_rate: 0.684,
        vit_last_encode_ms: 118.4,
        vit_stream_h2d_ms: 33.2,
      },
    };
  }

  simulateBenchmarkResult(req: BenchmarkRequest, runId: string, progressPct: number): BenchmarkResult {
    const isSpeed = req.profile === 'speed';
    const ctxScale = req.prompt_len >= 200_000 ? 0.91 : req.prompt_len >= 30_000 ? 0.96 : 1.0;
    const prefillBase = (isSpeed ? 9280 : 8420) * (req.prompt_len >= 200_000 ? 0.87 : 1.0);
    const ttft = (req.prompt_len / prefillBase) * 1000 + (req.prompt_len >= 200_000 ? 420 : 28);
    const rawTps = (isSpeed ? 205.2 : 161.4) * ctxScale;
    const acceptRate = req.mtp_steps > 0 ? (isSpeed ? 0.76 : 0.79) : 0;
    const decodeTps = req.mtp_steps > 0 ? rawTps * (1 + req.mtp_steps * acceptRate * 0.42) : rawTps;
    const peakVram = isSpeed ? 10_420 + (req.prompt_len / 262_144) * 520 : 10_760 + (req.prompt_len / 262_144) * 320;

    return {
      run_id: runId,
      type: req.type,
      status: progressPct >= 100 ? 'completed' : 'running',
      profile: req.profile,
      progress_pct: progressPct,
      prompt_len: req.prompt_len,
      gen_len: req.gen_len,
      ttft_ms: Number(ttft.toFixed(1)),
      prefill_tps: Number(prefillBase.toFixed(1)),
      decode_tps: Number(decodeTps.toFixed(1)),
      raw_tps_no_mtp: Number(rawTps.toFixed(1)),
      mtp_accept_rate: Number(acceptRate.toFixed(3)),
      peak_vram_gpu0_mb: Number(peakVram.toFixed(1)),
      peak_vram_gpu1_mb: Number((peakVram - 12).toFixed(1)),
      qsa_hot_hit_rate: req.prompt_len >= 200_000 ? 0.89 : 0.96,
      needle_accuracy: req.type === 'needle_256k' ? 1.0 : 0.0,
      error: '',
    };
  }
}
