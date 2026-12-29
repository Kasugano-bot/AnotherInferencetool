import { normalizeTelemetry } from './normalize';
import { postChat } from './chatTransport';
import type {
  BenchmarkRequest,
  BenchmarkResult,
  CancelAllResponse,
  ChatResponseMetrics,
  ConnectionMode,
  GenerationSettings,
  MediaAttachment,
  NormalizedTelemetry,
  OptimizationUpdateRequest,
  OptimizationUpdateResponse,
  ProfileSwitchRequest,
  ProfileSwitchResponse,
  RawTelemetrySnapshot,
  ToolCallItem,
  WebCitation,
  WebSearchStatus,
} from './types';

export interface TelemetryClientCallbacks {
  onSnapshot: (snap: NormalizedTelemetry) => void;
  onBenchmarkEvent: (bench: BenchmarkResult) => void;
  onConnectionChange: (mode: ConnectionMode, detail?: string) => void;
}

export class TelemetryStreamClient {
  private es: EventSource | null = null;
  private pollTimer: number | null = null;
  private retryTimer: number | null = null;
  private watchdogTimer: number | null = null;
  private retryAttempt = 0;
  private pollInFlight = false;
  private lastEventMs = 0;
  private stopped = false;
  private mode: ConnectionMode = 'reconnecting';
  private callbacks: TelemetryClientCallbacks;

  constructor(callbacks: TelemetryClientCallbacks) {
    this.callbacks = callbacks;
  }

  start(): void {
    this.stopped = false;
    this.retryAttempt = 0;
    this.connectSSE();
  }

  reconnectNow(): void {
    this.stopped = false;
    this.retryAttempt = 0;
    this.closeSSE();
    this.stopPolling();
    this.clearTimers();
    this.connectSSE();
    void this.pollOnce();
  }

  async refreshOnce(): Promise<void> {
    await this.pollOnce();
  }

  stop(): void {
    this.stopped = true;
    this.closeSSE();
    this.stopPolling();
    this.clearTimers();
  }

  private setMode(next: ConnectionMode, detail?: string): void {
    if (this.mode !== next || detail) {
      this.mode = next;
      this.callbacks.onConnectionChange(next, detail);
    }
  }

  private clearTimers(): void {
    if (this.retryTimer !== null) {
      window.clearTimeout(this.retryTimer);
      this.retryTimer = null;
    }
    if (this.watchdogTimer !== null) {
      window.clearInterval(this.watchdogTimer);
      this.watchdogTimer = null;
    }
  }

  private closeSSE(): void {
    if (this.es) {
      this.es.close();
      this.es = null;
    }
  }

  private connectSSE(): void {
    if (this.stopped) return;
    this.closeSSE();
    this.clearTimers();
    if (this.mode !== 'polling') {
      this.setMode('reconnecting', '正在连接 /api/telemetry/stream');
    }

    try {
      const es = new EventSource('/api/telemetry/stream');
      this.es = es;

      const handleTelemetryData = (rawData: string) => {
        try {
          const parsed = JSON.parse(rawData) as RawTelemetrySnapshot;
          this.lastEventMs = Date.now();
          this.retryAttempt = 0;
          this.stopPolling();
          this.setMode('live-sse', '已建立 SSE 实时遥测流');
          this.callbacks.onSnapshot(normalizeTelemetry(parsed));
        } catch {
          // 忽略异常分片
        }
      };

      es.addEventListener('telemetry', (evt) => {
        handleTelemetryData((evt as MessageEvent<string>).data);
      });

      es.addEventListener('benchmark', (evt) => {
        try {
          const parsed = JSON.parse((evt as MessageEvent<string>).data) as BenchmarkResult;
          this.lastEventMs = Date.now();
          this.callbacks.onBenchmarkEvent(parsed);
        } catch {
          // 忽略异常分片
        }
      });

      es.onmessage = (evt) => {
        if (typeof evt.data === 'string' && evt.data.trim().startsWith('{')) {
          handleTelemetryData(evt.data);
        }
      };

      es.onopen = () => {
        this.lastEventMs = Date.now();
      };

      es.onerror = () => {
        if (this.stopped) return;
        this.closeSSE();
        if (this.mode !== 'polling') {
          this.setMode('reconnecting', 'SSE 通道中断，正在自动重连并尝试轮询');
        }
        this.startPolling();
        this.scheduleReconnect();
      };

      this.watchdogTimer = window.setInterval(() => {
        if (this.stopped) return;
        if (this.mode === 'live-sse' && Date.now() - this.lastEventMs > 5500) {
          this.closeSSE();
          this.setMode('reconnecting', 'SSE 长时间无新数据，切换轮询并重连');
          this.startPolling();
          this.scheduleReconnect();
        }
      }, 2000);
    } catch {
      this.setMode('reconnecting', '无法创建 SSE 连接，正在轮询重试');
      this.startPolling();
      this.scheduleReconnect();
    }
  }

  private async pollOnce(): Promise<void> {
    if (this.stopped || this.pollInFlight) return;
    this.pollInFlight = true;
    try {
      const res = await fetch('/api/telemetry', {
        headers: { Accept: 'application/json' },
        cache: 'no-store',
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const json = (await res.json()) as RawTelemetrySnapshot;
      if (this.stopped) return;
      if (this.mode !== 'live-sse') {
        this.setMode('polling', 'HTTP 轮询模式（后台持续重连 SSE）');
      }
      this.callbacks.onSnapshot(normalizeTelemetry(json));
    } catch {
      if (this.stopped) return;
      // 永不降级为假数据，也永不停止重连，确保切档位等短暂抖动后自动恢复
      if (this.mode !== 'live-sse') {
        this.setMode('reconnecting', '后端暂时无响应，持续自动重试连接中');
      }
    } finally {
      this.pollInFlight = false;
    }
  }

  private startPolling(): void {
    if (this.pollTimer !== null || this.stopped) return;
    void this.pollOnce();
    this.pollTimer = window.setInterval(() => {
      void this.pollOnce();
    }, 1200);
  }

  private stopPolling(): void {
    if (this.pollTimer !== null) {
      window.clearInterval(this.pollTimer);
      this.pollTimer = null;
    }
  }

  private scheduleReconnect(): void {
    if (this.stopped || this.retryTimer !== null) return;
    const delayMs = Math.min(8000, Math.round(1500 * Math.pow(1.5, Math.min(this.retryAttempt, 5))));
    this.retryAttempt += 1;
    this.retryTimer = window.setTimeout(() => {
      this.retryTimer = null;
      this.connectSSE();
    }, delayMs);
  }
}

export async function switchProfile(req: ProfileSwitchRequest): Promise<ProfileSwitchResponse> {
  const res = await fetch('/api/config/profile', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(req),
  });
  if (!res.ok) {
    const text = await res.text().catch(() => '');
    throw new Error(text || `档位切换失败（HTTP ${res.status}）`);
  }
  return (await res.json()) as ProfileSwitchResponse;
}

export async function updateOptimizations(
  req: OptimizationUpdateRequest
): Promise<OptimizationUpdateResponse> {
  const res = await fetch('/v1/control/optimizations', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(req),
  });
  if (!res.ok) {
    const text = await res.text().catch(() => '');
    let msg = text;
    try {
      const parsed = JSON.parse(text) as { error?: { message?: string } };
      if (parsed?.error?.message) msg = parsed.error.message;
    } catch {
      // keep raw text
    }
    throw new Error(msg || `优化开关切换失败（HTTP ${res.status}）`);
  }
  return (await res.json()) as OptimizationUpdateResponse;
}

export async function cancelAllRequests(): Promise<CancelAllResponse> {
  const res = await fetch('/api/requests/cancel-all', {
    method: 'POST',
    headers: { Accept: 'application/json' },
  });
  if (!res.ok) {
    const text = await res.text().catch(() => '');
    throw new Error(text || `中止全部请求失败（HTTP ${res.status}）`);
  }
  const text = await res.text().catch(() => '');
  if (!text.trim()) return { status: 'ok' };
  try {
    return JSON.parse(text) as CancelAllResponse;
  } catch {
    return { status: 'ok', message: text };
  }
}

export async function startBenchmark(
  req: BenchmarkRequest
): Promise<{ run_id: string; status: string }> {
  const res = await fetch('/api/benchmark', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(req),
  });
  if (!res.ok) {
    const text = await res.text().catch(() => '');
    throw new Error(text || `压测启动失败（HTTP ${res.status}）`);
  }
  return (await res.json()) as { run_id: string; status: string };
}

export async function fetchBenchmarkResult(
  runId: string,
  signal?: AbortSignal
): Promise<BenchmarkResult> {
  const res = await fetch(`/api/benchmark/${encodeURIComponent(runId)}`, {
    headers: { Accept: 'application/json' },
    cache: 'no-store',
    signal,
  });
  if (!res.ok) {
    throw new Error(`获取压测状态失败（HTTP ${res.status}）`);
  }
  return (await res.json()) as BenchmarkResult;
}

export interface ChatTurnInput {
  role: 'user' | 'assistant';
  text: string;
  attachments?: MediaAttachment[];
}

export interface StreamChatCallbacks {
  onDelta: (state: {
    text: string;
    reasoning: string;
    toolCalls: ToolCallItem[];
    webSearchStatus: WebSearchStatus | null;
    citations: WebCitation[];
  }) => void;
  onComplete: (finalState: {
    text: string;
    reasoning: string;
    toolCalls: ToolCallItem[];
    webSearchStatus: WebSearchStatus | null;
    citations: WebCitation[];
    metrics: ChatResponseMetrics;
  }) => void;
}

function isSafeHttpUrl(url: string): boolean {
  try {
    const parsed = new URL(url);
    return parsed.protocol === 'http:' || parsed.protocol === 'https:';
  } catch {
    return false;
  }
}

function collectCitations(source: unknown, map: Map<string, WebCitation>): boolean {
  if (!Array.isArray(source)) return false;
  let added = false;
  for (const item of source) {
    if (typeof item === 'string') {
      const url = item.trim();
      if (isSafeHttpUrl(url) && !map.has(url)) {
        map.set(url, { url, title: new URL(url).hostname });
        added = true;
      }
      continue;
    }
    if (!item || typeof item !== 'object') continue;
    const obj = item as Record<string, unknown>;
    const inner =
      obj.url_citation && typeof obj.url_citation === 'object'
        ? (obj.url_citation as Record<string, unknown>)
        : obj;
    const url = typeof inner.url === 'string' ? inner.url.trim() : '';
    if (!isSafeHttpUrl(url)) continue;
    const title =
      typeof inner.title === 'string' && inner.title.trim()
        ? inner.title.trim()
        : new URL(url).hostname;
    const snippet =
      typeof inner.snippet === 'string' && inner.snippet.trim()
        ? inner.snippet.trim()
        : typeof inner.content === 'string' && inner.content.trim()
          ? inner.content.trim()
          : undefined;
    const existing = map.get(url);
    if (!existing || (!existing.snippet && snippet)) {
      map.set(url, { url, title, snippet });
      added = true;
    }
  }
  return added;
}

function parseSearchStatus(raw: unknown): WebSearchStatus | null {
  if (!raw || typeof raw !== 'object') return null;
  const obj = raw as Record<string, unknown>;
  const status = typeof obj.status === 'string' ? obj.status : '';
  if (!status) return null;
  return {
    status,
    query: typeof obj.query === 'string' ? obj.query : undefined,
    count: typeof obj.count === 'number' && Number.isFinite(obj.count) ? obj.count : undefined,
    provider: typeof obj.provider === 'string' ? obj.provider : undefined,
    error: typeof obj.error === 'string' ? obj.error : undefined,
  };
}

function buildApiMessages(history: ChatTurnInput[], systemPrompt: string) {
  const messages: Array<Record<string, unknown>> = [];
  if (systemPrompt.trim()) {
    messages.push({ role: 'system', content: systemPrompt.trim() });
  }
  for (const turn of history) {
    if (turn.role === 'user' && turn.attachments && turn.attachments.length > 0) {
      const blocks: Array<Record<string, unknown>> = [];
      if (turn.text.trim()) {
        blocks.push({ type: 'text', text: turn.text });
      }
      for (const att of turn.attachments) {
        if (att.kind === 'image') {
          blocks.push({
            type: 'image_url',
            image_url: { url: att.dataUrl },
          });
        } else {
          blocks.push({
            type: 'video_url',
            video_url: { url: att.dataUrl, fps: att.fps ?? 2.0 },
          });
        }
      }
      messages.push({ role: 'user', content: blocks });
    } else {
      messages.push({ role: turn.role, content: turn.text });
    }
  }
  return messages;
}

class InlineThinkSplitter {
  private inThink = false;
  private carry = '';

  push(chunk: string): { reasoning: string; content: string } {
    let data = this.carry + chunk;
    this.carry = '';
    let reasoning = '';
    let content = '';

    while (data.length > 0) {
      if (this.inThink) {
        const closeIdx = data.indexOf('</think>');
        if (closeIdx !== -1) {
          reasoning += data.slice(0, closeIdx);
          data = data.slice(closeIdx + 8);
          this.inThink = false;
        } else {
          const partial = this.trailingTagPrefix(data, '</think>');
          if (partial > 0) {
            reasoning += data.slice(0, data.length - partial);
            this.carry = data.slice(data.length - partial);
          } else {
            reasoning += data;
          }
          break;
        }
      } else {
        const openIdx = data.indexOf('<think>');
        if (openIdx !== -1) {
          content += data.slice(0, openIdx);
          data = data.slice(openIdx + 7);
          this.inThink = true;
        } else {
          const partial = this.trailingTagPrefix(data, '<think>');
          if (partial > 0) {
            content += data.slice(0, data.length - partial);
            this.carry = data.slice(data.length - partial);
          } else {
            content += data;
          }
          break;
        }
      }
    }
    return { reasoning, content };
  }

  flush(): { reasoning: string; content: string } {
    const rest = this.carry;
    this.carry = '';
    return this.inThink ? { reasoning: rest, content: '' } : { reasoning: '', content: rest };
  }

  private trailingTagPrefix(str: string, tag: string): number {
    const maxLen = Math.min(str.length, tag.length - 1);
    for (let len = maxLen; len >= 1; len -= 1) {
      if (str.endsWith(tag.slice(0, len))) return len;
    }
    return 0;
  }
}

export async function streamChatCompletion(
  modelId: string,
  history: ChatTurnInput[],
  settings: GenerationSettings,
  callbacks: StreamChatCallbacks,
  signal: AbortSignal,
  serverMtpSteps = 4
): Promise<void> {
  const startedAt = performance.now();
  let firstTokenAt: number | null = null;
  let tokenChunks = 0;

  const effectiveMtpSteps =
    settings.mtpEnabled && Number.isFinite(serverMtpSteps)
      ? Math.max(0, Math.round(serverMtpSteps))
      : 0;

  const body: Record<string, unknown> = {
    model: modelId || 'Qwen/Qwen4-35B-A3B',
    stream: true,
    max_tokens: settings.maxTokens,
    temperature: settings.temperature,
    top_p: settings.topP,
    top_k: settings.topK,
    mtp_steps: effectiveMtpSteps,
    reasoning_effort: settings.reasoningEffort,
    enable_thinking: settings.reasoningEffort !== 'off',
    messages: buildApiMessages(history, settings.systemPrompt),
  };

  if (settings.enableSearch) {
    body.enable_search = true;
  }

  const res = await postChat(
    JSON.stringify(body),
    history.some((turn) => !!turn.attachments?.length),
    signal
  );

  if (!res.ok) {
    const errText = await res.text().catch(() => '');
    throw new Error(errText || `推理请求失败（HTTP ${res.status}）`);
  }

  if (!res.body) {
    throw new Error('后端未返回流式响应体');
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let text = '';
  let reasoning = '';
  const splitter = new InlineThinkSplitter();
  const toolMap = new Map<number, ToolCallItem>();
  const citationMap = new Map<string, WebCitation>();
  let webSearchStatus: WebSearchStatus | null = null;

  let serverUsage: { prompt_tokens?: number; completion_tokens?: number } | null = null;
  let serverMetrics: Record<string, unknown> | null = null;
  let streamError: string | null = null;

  const getToolList = () =>
    Array.from(toolMap.entries())
      .sort((a, b) => a[0] - b[0])
      .map(([, item]) => ({ ...item }));

  const getCitationList = () => Array.from(citationMap.values());

  const processEventData = (dataStr: string) => {
    const trimmed = dataStr.trim();
    if (!trimmed || trimmed === '[DONE]') return;
    let payload: Record<string, unknown>;
    try {
      payload = JSON.parse(trimmed) as Record<string, unknown>;
    } catch {
      return;
    }

    if (payload.error && typeof payload.error === 'object') {
      const errObj = payload.error as { message?: unknown };
      streamError = typeof errObj.message === 'string' ? errObj.message : '流式生成返回异常';
      return;
    }

    if (payload.usage && typeof payload.usage === 'object') {
      serverUsage = payload.usage as { prompt_tokens?: number; completion_tokens?: number };
    }
    if (payload.ait_metrics && typeof payload.ait_metrics === 'object') {
      serverMetrics = payload.ait_metrics as Record<string, unknown>;
    } else if (payload.timings && typeof payload.timings === 'object') {
      serverMetrics = payload.timings as Record<string, unknown>;
    }

    let changed = false;

    if (collectCitations(payload.annotations, citationMap)) changed = true;
    if (collectCitations(payload.citations, citationMap)) changed = true;

    const topSearch = parseSearchStatus(payload.web_search_status);
    if (topSearch) {
      webSearchStatus = topSearch;
      changed = true;
    }

    const choices = payload.choices as Array<Record<string, unknown>> | undefined;
    const choice0 = choices?.[0];
    if (choice0) {
      if (collectCitations(choice0.annotations, citationMap)) changed = true;
      const msgObj = choice0.message as Record<string, unknown> | undefined;
      if (msgObj && collectCitations(msgObj.annotations, citationMap)) changed = true;
    }

    const delta = choice0?.delta as Record<string, unknown> | undefined;
    if (delta) {
      const deltaSearch = parseSearchStatus(delta.web_search_status);
      if (deltaSearch) {
        webSearchStatus = deltaSearch;
        changed = true;
      }
      if (collectCitations(delta.annotations, citationMap)) changed = true;
      if (collectCitations(delta.citations, citationMap)) changed = true;

      if (typeof delta.reasoning_content === 'string' && delta.reasoning_content.length > 0) {
        if (firstTokenAt === null) firstTokenAt = performance.now();
        reasoning += delta.reasoning_content;
        tokenChunks += 1;
        changed = true;
      }

      if (typeof delta.content === 'string' && delta.content.length > 0) {
        if (firstTokenAt === null) firstTokenAt = performance.now();
        const split = splitter.push(delta.content);
        if (split.reasoning) reasoning += split.reasoning;
        if (split.content) text += split.content;
        tokenChunks += 1;
        changed = true;
      }

      if (Array.isArray(delta.tool_calls)) {
        if (firstTokenAt === null) firstTokenAt = performance.now();
        for (const rawTc of delta.tool_calls as Array<Record<string, unknown>>) {
          const index = typeof rawTc.index === 'number' ? rawTc.index : 0;
          const existing = toolMap.get(index) ?? {
            id: typeof rawTc.id === 'string' ? rawTc.id : `call_${index}`,
            name: '',
            arguments: '',
          };
          if (typeof rawTc.id === 'string' && rawTc.id) existing.id = rawTc.id;
          const fn = rawTc.function as Record<string, unknown> | undefined;
          if (fn) {
            if (typeof fn.name === 'string') existing.name += fn.name;
            if (typeof fn.arguments === 'string') existing.arguments += fn.arguments;
          }
          toolMap.set(index, existing);
          changed = true;
        }
      }
    }

    if (changed) {
      callbacks.onDelta({
        text,
        reasoning,
        toolCalls: getToolList(),
        webSearchStatus,
        citations: getCitationList(),
      });
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    let newlineIdx = buffer.indexOf('\n');
    while (newlineIdx !== -1) {
      const line = buffer.slice(0, newlineIdx).replace(/\r$/, '');
      buffer = buffer.slice(newlineIdx + 1);
      if (line.startsWith('data:')) {
        processEventData(line.slice(5));
      }
      newlineIdx = buffer.indexOf('\n');
    }
  }

  if (streamError) {
    throw new Error(streamError);
  }

  const tail = splitter.flush();
  if (tail.reasoning) reasoning += tail.reasoning;
  if (tail.content) text += tail.content;

  const finishedAt = performance.now();
  const measuredTtft = firstTokenAt !== null ? firstTokenAt - startedAt : finishedAt - startedAt;
  const decodeSec = Math.max(0.001, (finishedAt - (firstTokenAt ?? startedAt)) / 1000);

  const m: Record<string, unknown> = (serverMetrics as Record<string, unknown> | null) ?? {};
  const u = serverUsage as { prompt_tokens?: number; completion_tokens?: number } | null;
  const completionTokens = typeof u?.completion_tokens === 'number' ? u.completion_tokens : tokenChunks;
  const promptTokens = typeof u?.prompt_tokens === 'number' ? u.prompt_tokens : null;

  const ttftMs =
    typeof m.ttft_ms === 'number'
      ? m.ttft_ms
      : typeof m.prompt_ms === 'number'
        ? m.prompt_ms
        : Number(measuredTtft.toFixed(1));

  const decodeTps =
    typeof m.decode_tps === 'number'
      ? m.decode_tps
      : typeof m.predicted_per_second === 'number'
        ? m.predicted_per_second
        : Number((completionTokens / decodeSec).toFixed(1));

  const prefillTps =
    typeof m.prefill_tps === 'number'
      ? m.prefill_tps
      : typeof m.prompt_per_second === 'number'
        ? m.prompt_per_second
        : promptTokens && ttftMs > 0
          ? Number(((promptTokens / ttftMs) * 1000).toFixed(0))
          : null;

  callbacks.onComplete({
    text,
    reasoning,
    toolCalls: getToolList(),
    webSearchStatus,
    citations: getCitationList(),
    metrics: {
      profile: typeof m.profile === 'string' ? m.profile : undefined,
      ttftMs,
      prefillTps,
      decodeTps,
      rawTpsNoMtp: typeof m.raw_tps_no_mtp === 'number' ? m.raw_tps_no_mtp : null,
      mtpAcceptRate: typeof m.mtp_accept_rate === 'number' ? m.mtp_accept_rate : null,
      prefixCacheHitTokens:
        typeof m.prefix_cache_hit_tokens === 'number' ? m.prefix_cache_hit_tokens : null,
      qsaHotHitRate: typeof m.qsa_hot_hit_rate === 'number' ? m.qsa_hot_hit_rate : null,
      vitEncodeMs: typeof m.vit_encode_ms === 'number' ? m.vit_encode_ms : null,
      promptTokens,
      completionTokens,
    },
  });
}
