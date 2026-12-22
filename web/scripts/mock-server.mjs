import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DIST_DIR = path.resolve(__dirname, '../dist');
const PORT = Number(process.env.PORT || 8787);

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.json': 'application/json; charset=utf-8',
  '.ico': 'image/x-icon',
};

let state = {
  profile: 'speed',
  kv_mode: 'fp4-vram',
  engram_mode: 'ram-fp8',
  mtp_steps: 3,
  tick: 0,
  startMs: Date.now() - 524_000,
  totalGenerated: 148_920,
};

const sseClients = new Set();
const benchmarks = new Map();

function buildTelemetry() {
  state.tick += 1;
  const t = state.tick * 0.25;
  const isSpeed = state.profile === 'speed';
  const mtpActive = state.mtp_steps > 0;
  const wave = Math.sin(t * 0.55) * 9.5 + Math.cos(t * 1.2) * 3.8;
  const rawTps = (isSpeed ? 204.8 : 158.6) + wave * 0.42;
  const accept = mtpActive ? (isSpeed ? 0.754 : 0.782) + Math.sin(t * 0.3) * 0.025 : 0;
  const effTok = mtpActive ? 1 + state.mtp_steps * accept : 1.0;
  const decodeTps = mtpActive ? rawTps * (1 + (effTok - 1) * 0.43) : rawTps;
  state.totalGenerated += Math.round(decodeTps * 0.25);

  const denseMb = isSpeed ? 532.5 : 819.2;
  const lmHeadMb = isSpeed ? 133.1 : 266.2;
  const hotKvMb = isSpeed ? 716.8 : 471.0;
  const vramUsed = 7919.6 + denseMb + lmHeadMb + (mtpActive ? 225.3 : 0) + 30.0 + 85.0 + hotKvMb + 600.0;

  const threads = Array.from({ length: 16 }, (_, i) => {
    const base = i < 4 ? 48 : i < 8 ? 30 : 17;
    return Number(Math.max(4, Math.min(95, base + Math.sin(t * 0.9 + i * 0.65) * 15)).toFixed(1));
  });
  const avgCpu = Number((threads.reduce((a, b) => a + b, 0) / threads.length).toFixed(1));

  return {
    timestamp_ms: Date.now(),
    engine: {
      model_id: 'Qwen/Qwen4-35B-A3B',
      profile: state.profile,
      kv_mode: state.kv_mode,
      engram_mode: state.engram_mode,
      mtp_steps: state.mtp_steps,
      max_context: 262144,
      p2p_enabled: false,
      transport: 'pinned_wc',
      cuda_graph_active: true,
      ready: true,
      uptime_sec: Number(((Date.now() - state.startMs) / 1000).toFixed(1)),
      active_requests: 1,
      queued_requests: 0,
      total_requests: 42,
    },
    gpus: [
      {
        id: 0,
        name: 'NVIDIA GeForce RTX 3060',
        chip_codename: 'GA104',
        pci_bus_id: '0000:08:00.0',
        temp_c: Number((64.4 + Math.sin(t * 0.2) * 1.8).toFixed(1)),
        fan_pct: 52,
        power_w: Number((149.6 + Math.sin(t * 0.4) * 4.2).toFixed(1)),
        power_limit_w: 170.0,
        sm_clock_mhz: 1837,
        mem_clock_mhz: 7501,
        gpu_util_pct: 97,
        mem_util_pct: 89,
        vram_used_mb: Number(vramUsed.toFixed(1)),
        vram_total_mb: 11930.0,
        vram_usable_mb: 11930.0,
        pcie_tx_mbps: 1420.5,
        pcie_rx_mbps: 1392.0,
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
          arena_peak_mb: 540.0,
        },
      },
      {
        id: 1,
        name: 'NVIDIA GeForce RTX 3060',
        chip_codename: 'GA106',
        pci_bus_id: '0000:09:00.0',
        temp_c: Number((62.1 + Math.cos(t * 0.2) * 1.6).toFixed(1)),
        fan_pct: 48,
        power_w: Number((144.8 + Math.cos(t * 0.4) * 3.8).toFixed(1)),
        power_limit_w: 170.0,
        sm_clock_mhz: 1822,
        mem_clock_mhz: 7501,
        gpu_util_pct: 96,
        mem_util_pct: 88,
        vram_used_mb: Number(vramUsed.toFixed(1)),
        vram_total_mb: 11930.0,
        vram_usable_mb: 11930.0,
        pcie_tx_mbps: 1396.0,
        pcie_rx_mbps: 1418.2,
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
      cpu_util_pct: avgCpu,
      cpu_threads_util_pct: threads,
      cpu_clock_mhz: 3600,
      cpu_boost_enabled: false,
      cpu_temp_c: Number((58.2 + Math.sin(t * 0.25) * 1.4).toFixed(1)),
      load_avg: [2.44, 2.18, 1.92],
      ram_used_mb: 29480.0,
      ram_total_mb: 65536.0,
      pinned_ram_mb: 25800.0,
      swap_used_mb: 128.0,
      swap_total_mb: 8192.0,
      ram_breakdown: {
        engram_mb: 20971.5,
        embed_mb: 1044.5,
        vit_mb: 921.6,
        cold_kv_mb: isSpeed ? 1420.0 : 2744.3,
        radix_l1_mb: 1640.0,
      },
      nvme_temp_c: 44.0,
      nvme_read_mbps: Number((46.8 + Math.sin(t * 0.8) * 18.0).toFixed(1)),
      nvme_write_mbps: Number((8.9 + Math.cos(t * 0.6) * 3.2).toFixed(1)),
      nvme_iops: 1920,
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
      prefill_tps: isSpeed ? 9180 : 8360,
      last_ttft_ms: 218.4,
      avg_ttft_ms: 296.2,
      mtp_accept_rate: Number(accept.toFixed(3)),
      mtp_avg_accepted_tokens: Number(effTok.toFixed(2)),
      mtp_speedup: Number((decodeTps / Math.max(1, rawTps)).toFixed(2)),
      allreduce_avg_us: 3.09,
      active_context_len: 32768,
      total_tokens_generated: state.totalGenerated,
      total_prompt_tokens: 412000,
    },
    tiers: {
      qsa_hot_kv_hit_rate: 0.896,
      qsa_miss_fetch_avg_us: 14.2,
      engram_cache_hit_rate: 0.998,
      engram_lookup_avg_us: 2.4,
      radix_prefix_hit_rate: 0.684,
      vit_last_encode_ms: 116.8,
      vit_stream_h2d_ms: 33.2,
    },
  };
}

function broadcastSse(eventName, payload) {
  const frame = `event: ${eventName}\ndata: ${JSON.stringify(payload)}\n\n`;
  for (const res of sseClients) {
    try {
      res.write(frame);
    } catch {
      sseClients.delete(res);
    }
  }
}

setInterval(() => {
  if (sseClients.size > 0) {
    broadcastSse('telemetry', buildTelemetry());
  }
}, 250);

function readBody(req) {
  return new Promise((resolve) => {
    let data = '';
    req.on('data', (chunk) => {
      data += chunk;
    });
    req.on('end', () => resolve(data));
  });
}

function sendJson(res, status, obj) {
  res.writeHead(status, {
    'Content-Type': 'application/json; charset=utf-8',
    'Access-Control-Allow-Origin': '*',
    'Cache-Control': 'no-store',
  });
  res.end(JSON.stringify(obj));
}

function handleBenchmarkStart(body, res) {
  const runId = `bench-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
  const profile = body.profile || state.profile;
  const promptLen = Number(body.prompt_len || 4096);
  const genLen = Number(body.gen_len || 256);
  const type = body.type || 'decode';
  const mtpSteps = typeof body.mtp_steps === 'number' ? body.mtp_steps : state.mtp_steps;

  const isSpeed = profile === 'speed';
  const ctxFactor = promptLen >= 200000 ? 0.92 : promptLen >= 30000 ? 0.96 : 1.0;
  const prefill = (isSpeed ? 9280 : 8420) * (promptLen >= 200000 ? 0.88 : 1.0);
  const ttft = (promptLen / prefill) * 1000 + (promptLen >= 200000 ? 380 : 28);
  const raw = (isSpeed ? 205.2 : 161.4) * ctxFactor;
  const accept = mtpSteps > 0 ? (isSpeed ? 0.76 : 0.79) : 0;
  const decode = mtpSteps > 0 ? raw * (1 + mtpSteps * accept * 0.42) : raw;
  const peakVram = isSpeed ? 10440 + (promptLen / 262144) * 480 : 10740 + (promptLen / 262144) * 320;

  const record = {
    run_id: runId,
    type,
    status: 'running',
    profile,
    progress_pct: 15,
    prompt_len: promptLen,
    gen_len: genLen,
    ttft_ms: 0,
    prefill_tps: 0,
    decode_tps: 0,
    raw_tps_no_mtp: 0,
    mtp_accept_rate: accept,
    peak_vram_gpu0_mb: peakVram,
    peak_vram_gpu1_mb: peakVram - 14,
    qsa_hot_hit_rate: promptLen >= 200000 ? 0.89 : 0.96,
    needle_accuracy: type === 'needle_256k' ? 1.0 : 0.0,
    error: '',
  };
  benchmarks.set(runId, record);
  broadcastSse('benchmark', record);

  setTimeout(() => {
    record.progress_pct = 62;
    broadcastSse('benchmark', record);
  }, 160);

  setTimeout(() => {
    record.status = 'completed';
    record.progress_pct = 100;
    record.ttft_ms = Number(ttft.toFixed(1));
    record.prefill_tps = Number(prefill.toFixed(1));
    record.decode_tps = Number(decode.toFixed(1));
    record.raw_tps_no_mtp = Number(raw.toFixed(1));
    broadcastSse('benchmark', record);
  }, 340);

  sendJson(res, 202, { run_id: runId, status: 'running' });
}

async function handleChatStream(body, res) {
  res.writeHead(200, {
    'Content-Type': 'text/event-stream; charset=utf-8',
    'Cache-Control': 'no-cache',
    Connection: 'keep-alive',
    'Access-Control-Allow-Origin': '*',
  });

  const messages = Array.isArray(body.messages) ? body.messages : [];
  const lastUser = [...messages].reverse().find((m) => m.role === 'user');
  const hasMedia =
    Array.isArray(lastUser?.content) &&
    lastUser.content.some((b) => b.type === 'image_url' || b.type === 'video_url');
  const enableTools = Array.isArray(body.tools) && body.tools.length > 0;
  const mtpOn = (body.mtp_steps ?? state.mtp_steps) > 0;
  const isSpeed = state.profile === 'speed';

  const id = `chatcmpl-${Date.now().toString(36)}`;
  const sendChunk = (delta, finishReason = null, extra = {}) => {
    const chunk = {
      id,
      object: 'chat.completion.chunk',
      created: Math.floor(Date.now() / 1000),
      model: 'Qwen/Qwen4-35B-A3B',
      choices: [{ index: 0, delta, finish_reason: finishReason }],
      ...extra,
    };
    res.write(`data: ${JSON.stringify(chunk)}\n\n`);
  };

  const thinkParts = [
    hasMedia
      ? 'Encoding visual patch tokens with 27-layer BF16 Vision Tower streamed from Pinned DDR4 RAM (33.2 ms H2D, 0 GiB resident VRAM).\n'
      : 'Prefix lookup matched 512 cached tokens in L1 RAM Radix tree.\n',
    `Dual RTX 3060 sm_86 decode running profile=${state.profile} (661.4 GB/s GDDR6, 3.09 µs PHB Spin-Wait AllReduce, MTP K=${mtpOn ? 3 : 0}).\n`,
    'Synthesizing hardware roofline analysis and verifying VRAM headroom under 11.65 GiB usable limit.',
  ];

  const answerParts = [
    `### Dual RTX 3060 Roofline & Headroom Summary (\`${state.profile}\`)\n\n`,
    `- **Decode Speed**: Sustaining **${isSpeed ? '388.4' : '294.6'} tok/s** with MTP (${isSpeed ? '204.8' : '158.6'} raw tok/s without speculative draft).\n`,
    `- **VRAM Safety Cap**: **GPU 0 (GA104)** & **GPU 1 (GA106)** sit at **${isSpeed ? '10.00' : '10.34'} / 11.65 GiB** usable VRAM (**0 expert offload**).\n`,
    `- **3-Tier Offload**: Engram lookup completes in **2.4 µs** during Layer 0; BF16 ViT releases Arena immediately after encoding.\n\n`,
    '```cuda\n// sm_86 Marlin W4A16 nibble unpack [0,2,4,6,1,3,5,7]\n',
    'uint32_t lo = lop3_b32<0xEA>(q & 0x0F0F0F0Fu, 0x64006400u, 0u);\n',
    'half2 w = __hsub2(*reinterpret_cast<half2*>(&lo), __float2half2_rn(1032.0f));\n```\n',
  ];

  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  await sleep(60);

  for (const part of thinkParts) {
    sendChunk({ reasoning_content: part });
    await sleep(45);
  }
  for (const part of answerParts) {
    sendChunk({ content: part });
    await sleep(35);
  }
  if (enableTools) {
    sendChunk({
      tool_calls: [
        {
          index: 0,
          id: 'call_gpu_telem_01',
          type: 'function',
          function: { name: 'query_gpu_telemetry', arguments: '{"gpu_ids":[0,1],' },
        },
      ],
    });
    await sleep(30);
    sendChunk({
      tool_calls: [
        {
          index: 0,
          function: { arguments: '"include_vram_breakdown":true}' },
        },
      ],
    });
  }

  sendChunk({}, 'stop', {
    usage: { prompt_tokens: hasMedia ? 1248 : 342, completion_tokens: 168, total_tokens: hasMedia ? 1416 : 510 },
    ait_metrics: {
      profile: state.profile,
      ttft_ms: hasMedia ? 184.2 : 142.6,
      prefill_tps: isSpeed ? 9240 : 8380,
      decode_tps: isSpeed ? (mtpOn ? 388.4 : 204.8) : mtpOn ? 294.6 : 158.6,
      raw_tps_no_mtp: isSpeed ? 204.8 : 158.6,
      mtp_accept_rate: mtpOn ? 0.75 : 0.0,
      prefix_cache_hit_tokens: 512,
      qsa_hot_hit_rate: 0.94,
      vit_encode_ms: hasMedia ? 116.8 : 0.0,
    },
  });
  res.write('data: [DONE]\n\n');
  res.end();
}

const server = http.createServer(async (req, res) => {
  const url = new URL(req.url || '/', `http://${req.headers.host || '127.0.0.1'}`);
  const pathname = url.pathname;

  if (req.method === 'OPTIONS') {
    res.writeHead(204, {
      'Access-Control-Allow-Origin': '*',
      'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
      'Access-Control-Allow-Headers': 'Content-Type, Authorization',
    });
    res.end();
    return;
  }

  if (pathname === '/health') {
    return sendJson(res, 200, {
      status: 'ok',
      model: 'Qwen/Qwen4-35B-A3B',
      profile: state.profile,
      ready: true,
      uptime_sec: Number(((Date.now() - state.startMs) / 1000).toFixed(1)),
    });
  }

  if (pathname === '/api/telemetry' && req.method === 'GET') {
    return sendJson(res, 200, buildTelemetry());
  }

  if (pathname === '/api/telemetry/stream' && req.method === 'GET') {
    res.writeHead(200, {
      'Content-Type': 'text/event-stream; charset=utf-8',
      'Cache-Control': 'no-cache',
      Connection: 'keep-alive',
      'Access-Control-Allow-Origin': '*',
    });
    sseClients.add(res);
    res.write(`event: telemetry\ndata: ${JSON.stringify(buildTelemetry())}\n\n`);
    req.on('close', () => sseClients.delete(res));
    return;
  }

  if (pathname === '/api/config/profile' && req.method === 'POST') {
    const raw = await readBody(req);
    const body = JSON.parse(raw || '{}');
    state.profile = body.profile === 'fidelity' ? 'fidelity' : 'speed';
    state.kv_mode = body.kv_mode || (state.profile === 'fidelity' ? 'fp8-tiered' : 'fp4-vram');
    state.engram_mode = body.engram_mode || 'ram-fp8';
    state.mtp_steps = typeof body.mtp_steps === 'number' ? body.mtp_steps : 3;
    broadcastSse('telemetry', buildTelemetry());
    return sendJson(res, 200, {
      status: 'ok',
      profile: state.profile,
      kv_mode: state.kv_mode,
      engram_mode: state.engram_mode,
      mtp_steps: state.mtp_steps,
      reload_ms: 142.8,
    });
  }

  if (pathname === '/api/benchmark' && req.method === 'POST') {
    const raw = await readBody(req);
    return handleBenchmarkStart(JSON.parse(raw || '{}'), res);
  }

  if (pathname.startsWith('/api/benchmark/') && req.method === 'GET') {
    const id = pathname.slice('/api/benchmark/'.length);
    const rec = benchmarks.get(id);
    if (!rec) return sendJson(res, 404, { error: 'Not found' });
    return sendJson(res, 200, rec);
  }

  if (pathname === '/v1/models' && req.method === 'GET') {
    return sendJson(res, 200, {
      object: 'list',
      data: [
        {
          id: 'Qwen/Qwen4-35B-A3B',
          object: 'model',
          owned_by: 'another-inference-tool',
          max_model_len: 262144,
          capabilities: ['text', 'vision', 'video', 'reasoning', 'tools'],
        },
      ],
    });
  }

  if (pathname === '/v1/chat/completions' && req.method === 'POST') {
    const raw = await readBody(req);
    return handleChatStream(JSON.parse(raw || '{}'), res);
  }

  // Static web/dist serving with SPA fallback
  const safePath = path.normalize(pathname === '/' ? '/index.html' : pathname).replace(/^(\.\.[/\\])+/, '');
  let filePath = path.join(DIST_DIR, safePath);
  if (!fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
    filePath = path.join(DIST_DIR, 'index.html');
  }
  if (!fs.existsSync(filePath)) {
    res.writeHead(404, { 'Content-Type': 'text/plain' });
    res.end('dist not built');
    return;
  }
  const ext = path.extname(filePath);
  res.writeHead(200, { 'Content-Type': MIME[ext] || 'application/octet-stream' });
  fs.createReadStream(filePath).pipe(res);
});

server.listen(PORT, '127.0.0.1', () => {
  console.log(`[mock-server] Serving ${DIST_DIR} at http://127.0.0.1:${PORT}`);
});
