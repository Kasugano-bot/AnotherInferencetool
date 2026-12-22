import { streamChatCompletion, type ChatTurnInput } from '../api';
import { safeRenderMarkdown } from '../markdown';
import type {
  ChatMessage,
  ConnectionMode,
  GenerationSettings,
  MediaAttachment,
  PrecisionProfile,
  ToolCallItem,
} from '../types';

export interface PlaygroundHostContext {
  getModelId: () => string;
  getConnectionMode: () => ConnectionMode;
  getProfile: () => PrecisionProfile;
  announce: (msg: string) => void;
}

function formatBytes(bytes: number): string {
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${bytes} B`;
}

function createSampleHeatmapPng(): string {
  const canvas = document.createElement('canvas');
  canvas.width = 320;
  canvas.height = 180;
  const ctx = canvas.getContext('2d');
  if (!ctx) return '';
  ctx.fillStyle = '#0d131a';
  ctx.fillRect(0, 0, 320, 180);

  // Draw crisp synthetic dual-GPU roofline / thermal visual
  ctx.strokeStyle = '#223042';
  ctx.lineWidth = 1;
  for (let x = 24; x < 300; x += 34) {
    ctx.beginPath();
    ctx.moveTo(x, 20);
    ctx.lineTo(x, 152);
    ctx.stroke();
  }
  for (let y = 26; y <= 152; y += 31) {
    ctx.beginPath();
    ctx.moveTo(24, y);
    ctx.lineTo(300, y);
    ctx.stroke();
  }

  // Cyan decode curve
  ctx.strokeStyle = '#38bdf8';
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  ctx.moveTo(24, 138);
  ctx.lineTo(92, 92);
  ctx.lineTo(170, 52);
  ctx.lineTo(296, 38);
  ctx.stroke();

  // Emerald MTP curve
  ctx.strokeStyle = '#34d399';
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  ctx.moveTo(24, 128);
  ctx.lineTo(92, 66);
  ctx.lineTo(170, 34);
  ctx.lineTo(296, 26);
  ctx.stroke();

  ctx.fillStyle = '#e2e8f0';
  ctx.font = 'bold 11px monospace';
  ctx.fillText('RTX 3060 Dual sm_86 Roofline (720 GB/s)', 24, 16);
  ctx.fillStyle = '#34d399';
  ctx.fillText('MTP K=3: 388 tok/s', 194, 62);
  ctx.fillStyle = '#38bdf8';
  ctx.fillText('Raw W4A16: 204 tok/s', 180, 108);
  return canvas.toDataURL('image/png');
}

function prettyJson(raw: string): string {
  try {
    const parsed = JSON.parse(raw);
    const compact = JSON.stringify(parsed);
    if (compact.length <= 76) return compact;
    return JSON.stringify(parsed, null, 2);
  } catch {
    return raw;
  }
}

export class PlaygroundView {
  private chatContainer: HTMLElement;
  private controlsContainer: HTMLElement;
  private host: PlaygroundHostContext;

  private messages: ChatMessage[] = [];
  private attachments: MediaAttachment[] = [];
  private abortController: AbortController | null = null;
  private isStreaming = false;
  private renderQueue = new WeakMap<HTMLElement, number>();

  private settings: GenerationSettings = {
    temperature: 0.6,
    topP: 0.95,
    topK: 20,
    maxTokens: 2048,
    systemPrompt:
      'You are Qwen4-35B-A3B running natively on dual RTX 3060 12 GB GPUs (sm_86). Be concise, precise, and show technical reasoning clearly.',
    mtpEnabled: true,
    enableTools: true,
    videoFps: 2.0,
  };

  private streamEl!: HTMLElement;
  private attachmentsTrayEl!: HTMLElement;
  private composerForm!: HTMLFormElement;
  private textareaEl!: HTMLTextAreaElement;
  private sendBtn!: HTMLButtonElement;
  private stopBtn!: HTMLButtonElement;
  private dropOverlayEl!: HTMLElement;
  private imageInputEl!: HTMLInputElement;
  private videoInputEl!: HTMLInputElement;

  constructor(
    chatContainer: HTMLElement,
    controlsContainer: HTMLElement,
    host: PlaygroundHostContext
  ) {
    this.chatContainer = chatContainer;
    this.controlsContainer = controlsContainer;
    this.host = host;

    this.buildChatDom();
    this.buildControlsDom();
    this.bindEvents();
    this.renderEmptyState();
  }

  private buildChatDom(): void {
    this.chatContainer.innerHTML = `
      <div class="panel-head playground-head">
        <div class="panel-title-group">
          <span class="eyebrow">MULTIMODAL PLAYGROUND</span>
          <span class="pill pill-subtle mono">POST /v1/chat/completions · SSE</span>
        </div>
        <div class="playground-actions">
          <button type="button" class="btn btn-ghost btn-sm" id="pg-sample-btn">Load Sample</button>
          <button type="button" class="btn btn-ghost btn-sm" id="pg-clear-btn">Clear</button>
        </div>
      </div>

      <div class="chat-stream" id="pg-stream" aria-live="off" tabindex="0"></div>

      <div class="composer-shell" id="pg-composer-shell">
        <div class="drop-overlay" id="pg-drop-overlay" hidden>
          <span>Drop Image or Video to attach for BF16 ViT encoding</span>
        </div>

        <div class="attachments-tray" id="pg-attachments" hidden></div>

        <form id="pg-form" class="composer-form">
          <label for="pg-input" class="visually-hidden">Prompt message</label>
          <textarea
            id="pg-input"
            class="composer-input"
            rows="2"
            placeholder="Ask Qwen4-35B-A3B or drop images / video clips… (Enter to send, Shift+Enter for newline)"
          ></textarea>
          <div class="composer-toolbar">
            <div class="attach-buttons">
              <input type="file" id="pg-image-file" accept="image/*" multiple hidden>
              <input type="file" id="pg-video-file" accept="video/*" multiple hidden>
              <button type="button" class="btn btn-secondary btn-sm" id="pg-add-image">+ Image</button>
              <button type="button" class="btn btn-secondary btn-sm" id="pg-add-video">+ Video</button>
              <span class="composer-hint mono" id="pg-media-hint">ViT BF16 · 2.0 fps video</span>
            </div>
            <div class="submit-buttons">
              <button type="button" class="btn btn-danger btn-sm" id="pg-stop-btn" hidden>Stop</button>
              <button type="submit" class="btn btn-primary btn-sm" id="pg-send-btn">Send Prompt</button>
            </div>
          </div>
        </form>
      </div>
    `;

    this.streamEl = this.chatContainer.querySelector('#pg-stream') as HTMLElement;
    this.attachmentsTrayEl = this.chatContainer.querySelector('#pg-attachments') as HTMLElement;
    this.composerForm = this.chatContainer.querySelector('#pg-form') as HTMLFormElement;
    this.textareaEl = this.chatContainer.querySelector('#pg-input') as HTMLTextAreaElement;
    this.sendBtn = this.chatContainer.querySelector('#pg-send-btn') as HTMLButtonElement;
    this.stopBtn = this.chatContainer.querySelector('#pg-stop-btn') as HTMLButtonElement;
    this.dropOverlayEl = this.chatContainer.querySelector('#pg-drop-overlay') as HTMLElement;
    this.imageInputEl = this.chatContainer.querySelector('#pg-image-file') as HTMLInputElement;
    this.videoInputEl = this.chatContainer.querySelector('#pg-video-file') as HTMLInputElement;
  }

  private buildControlsDom(): void {
    this.controlsContainer.innerHTML = `
      <div class="panel-head">
        <span class="eyebrow">GENERATION CONTROLS</span>
        <span class="pill pill-cyan mono" id="ctrl-mtp-status">MTP K=3 ON</span>
      </div>

      <div class="sliders-grid">
        <div class="slider-field">
          <div class="slider-label-row">
            <label for="ctrl-temp">Temperature</label>
            <output for="ctrl-temp" class="mono" id="ctrl-temp-val">0.60</output>
          </div>
          <input type="range" id="ctrl-temp" min="0" max="2" step="0.05" value="0.6" aria-valuetext="0.60">
        </div>

        <div class="slider-field">
          <div class="slider-label-row">
            <label for="ctrl-topp">Top-P</label>
            <output for="ctrl-topp" class="mono" id="ctrl-topp-val">0.95</output>
          </div>
          <input type="range" id="ctrl-topp" min="0.1" max="1" step="0.01" value="0.95" aria-valuetext="0.95">
        </div>

        <div class="slider-field">
          <div class="slider-label-row">
            <label for="ctrl-topk">Top-K</label>
            <output for="ctrl-topk" class="mono" id="ctrl-topk-val">20</output>
          </div>
          <input type="range" id="ctrl-topk" min="1" max="100" step="1" value="20" aria-valuetext="20 tokens">
        </div>

        <div class="slider-field">
          <div class="slider-label-row">
            <label for="ctrl-maxtok">Max Tokens</label>
            <output for="ctrl-maxtok" class="mono" id="ctrl-maxtok-val">2048</output>
          </div>
          <input type="range" id="ctrl-maxtok" min="64" max="8192" step="64" value="2048" aria-valuetext="2048 tokens">
        </div>
      </div>

      <div class="toggles-row">
        <label class="toggle-check" for="ctrl-mtp-toggle">
          <input type="checkbox" id="ctrl-mtp-toggle" checked>
          <span>MTP Speculative Draft</span>
        </label>
        <label class="toggle-check" for="ctrl-tools-toggle">
          <input type="checkbox" id="ctrl-tools-toggle" checked>
          <span>Tool Calling Schema</span>
        </label>
      </div>

      <details class="sys-prompt-details">
        <summary>System Prompt</summary>
        <div class="sys-prompt-body">
          <label for="ctrl-sys-prompt" class="visually-hidden">System prompt</label>
          <textarea id="ctrl-sys-prompt" rows="2" class="sys-prompt-input"></textarea>
        </div>
      </details>
    `;

    const sysInput = this.controlsContainer.querySelector('#ctrl-sys-prompt') as HTMLTextAreaElement;
    sysInput.value = this.settings.systemPrompt;
  }

  private bindEvents(): void {
    // IME-safe Enter-to-submit (modern-web-guidance: isComposing + Safari keyCode === 229)
    this.textareaEl.addEventListener('keydown', (event) => {
      if (event.key === 'Enter' && !event.shiftKey) {
        event.preventDefault();
        if (event.isComposing || event.keyCode === 229) {
          return;
        }
        this.composerForm.requestSubmit();
      }
    });

    this.composerForm.addEventListener('submit', (event) => {
      event.preventDefault();
      void this.handleSend();
    });

    this.stopBtn.addEventListener('click', () => {
      if (this.abortController) {
        this.abortController.abort();
      }
    });

    this.chatContainer.querySelector('#pg-clear-btn')?.addEventListener('click', () => {
      if (this.abortController) this.abortController.abort();
      this.messages = [];
      this.attachments = [];
      this.renderAttachments();
      this.renderEmptyState();
      this.host.announce('Conversation cleared');
    });

    this.chatContainer.querySelector('#pg-sample-btn')?.addEventListener('click', () => {
      void this.loadMultimodalSample();
    });

    this.chatContainer.querySelector('#pg-add-image')?.addEventListener('click', () => {
      this.imageInputEl.click();
    });
    this.chatContainer.querySelector('#pg-add-video')?.addEventListener('click', () => {
      this.videoInputEl.click();
    });

    this.imageInputEl.addEventListener('change', () => {
      if (this.imageInputEl.files) void this.ingestFiles(this.imageInputEl.files);
      this.imageInputEl.value = '';
    });
    this.videoInputEl.addEventListener('change', () => {
      if (this.videoInputEl.files) void this.ingestFiles(this.videoInputEl.files);
      this.videoInputEl.value = '';
    });

    // Drag-and-drop on chat container
    let dragDepth = 0;
    const onDragEnter = (e: DragEvent) => {
      e.preventDefault();
      dragDepth += 1;
      this.dropOverlayEl.hidden = false;
    };
    const onDragOver = (e: DragEvent) => {
      e.preventDefault();
    };
    const onDragLeave = (e: DragEvent) => {
      e.preventDefault();
      dragDepth = Math.max(0, dragDepth - 1);
      if (dragDepth === 0) this.dropOverlayEl.hidden = true;
    };
    const onDrop = (e: DragEvent) => {
      e.preventDefault();
      dragDepth = 0;
      this.dropOverlayEl.hidden = true;
      if (e.dataTransfer?.files && e.dataTransfer.files.length > 0) {
        void this.ingestFiles(e.dataTransfer.files);
      }
    };
    this.chatContainer.addEventListener('dragenter', onDragEnter);
    this.chatContainer.addEventListener('dragover', onDragOver);
    this.chatContainer.addEventListener('dragleave', onDragLeave);
    this.chatContainer.addEventListener('drop', onDrop);

    // Sync sliders with --control-value / --attr-min / --attr-max (modern-web-guidance slider fallback)
    const bindSlider = (
      id: string,
      outId: string,
      format: (v: number) => string,
      onChange: (v: number) => void
    ) => {
      const input = this.controlsContainer.querySelector(`#${id}`) as HTMLInputElement;
      const out = this.controlsContainer.querySelector(`#${outId}`) as HTMLOutputElement;
      const sync = () => {
        const val = Number(input.value);
        input.style.setProperty('--attr-min', input.min || '0');
        input.style.setProperty('--attr-max', input.max || '100');
        input.style.setProperty('--control-value', String(val));
        const label = format(val);
        out.textContent = label;
        input.setAttribute('aria-valuetext', label);
        onChange(val);
      };
      sync();
      input.addEventListener('input', sync);
    };

    bindSlider('ctrl-temp', 'ctrl-temp-val', (v) => v.toFixed(2), (v) => {
      this.settings.temperature = v;
    });
    bindSlider('ctrl-topp', 'ctrl-topp-val', (v) => v.toFixed(2), (v) => {
      this.settings.topP = v;
    });
    bindSlider('ctrl-topk', 'ctrl-topk-val', (v) => String(Math.round(v)), (v) => {
      this.settings.topK = Math.round(v);
    });
    bindSlider('ctrl-maxtok', 'ctrl-maxtok-val', (v) => String(Math.round(v)), (v) => {
      this.settings.maxTokens = Math.round(v);
    });

    const mtpToggle = this.controlsContainer.querySelector('#ctrl-mtp-toggle') as HTMLInputElement;
    const mtpStatus = this.controlsContainer.querySelector('#ctrl-mtp-status') as HTMLElement;
    mtpToggle.addEventListener('change', () => {
      this.settings.mtpEnabled = mtpToggle.checked;
      mtpStatus.textContent = mtpToggle.checked ? 'MTP K=3 ON' : 'MTP OFF';
      mtpStatus.className = mtpToggle.checked ? 'pill pill-cyan mono' : 'pill pill-subtle mono';
    });

    const toolsToggle = this.controlsContainer.querySelector('#ctrl-tools-toggle') as HTMLInputElement;
    toolsToggle.addEventListener('change', () => {
      this.settings.enableTools = toolsToggle.checked;
    });

    const sysInput = this.controlsContainer.querySelector('#ctrl-sys-prompt') as HTMLTextAreaElement;
    sysInput.addEventListener('input', () => {
      this.settings.systemPrompt = sysInput.value;
    });
  }

  private async ingestFiles(fileList: FileList): Promise<void> {
    const files = Array.from(fileList).filter(
      (f) => f.type.startsWith('image/') || f.type.startsWith('video/')
    );
    if (files.length === 0) return;

    for (const file of files) {
      const dataUrl = await new Promise<string>((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(String(reader.result || ''));
        reader.onerror = () => reject(new Error('Failed to read attachment'));
        reader.readAsDataURL(file);
      });

      const kind: 'image' | 'video' = file.type.startsWith('video/') ? 'video' : 'image';
      this.attachments.push({
        id: `att-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
        kind,
        name: file.name,
        mimeType: file.type,
        sizeBytes: file.size,
        dataUrl,
        fps: kind === 'video' ? this.settings.videoFps : undefined,
      });
    }
    this.renderAttachments();
    this.host.announce(`Attached ${files.length} media file${files.length > 1 ? 's' : ''}`);
  }

  private renderAttachments(): void {
    this.attachmentsTrayEl.innerHTML = '';
    if (this.attachments.length === 0) {
      this.attachmentsTrayEl.hidden = true;
      return;
    }
    this.attachmentsTrayEl.hidden = false;

    for (const att of this.attachments) {
      const chip = document.createElement('div');
      chip.className = 'attachment-chip';

      if (att.kind === 'image') {
        const img = document.createElement('img');
        img.src = att.dataUrl;
        img.alt = `Attached image ${att.name}`;
        img.className = 'att-thumb';
        chip.appendChild(img);
      } else {
        const vid = document.createElement('video');
        vid.src = att.dataUrl;
        vid.muted = true;
        vid.playsInline = true;
        vid.className = 'att-thumb';
        chip.appendChild(vid);
      }

      const meta = document.createElement('div');
      meta.className = 'att-meta';
      const nameEl = document.createElement('span');
      nameEl.className = 'att-name';
      nameEl.textContent = att.name;
      const subEl = document.createElement('span');
      subEl.className = 'att-size mono';
      subEl.textContent =
        att.kind === 'video'
          ? `VIDEO · ${att.fps ?? 2.0} fps · ${formatBytes(att.sizeBytes)}`
          : `IMAGE · ${formatBytes(att.sizeBytes)}`;
      meta.append(nameEl, subEl);

      const removeBtn = document.createElement('button');
      removeBtn.type = 'button';
      removeBtn.className = 'att-remove';
      removeBtn.setAttribute('aria-label', `Remove ${att.name}`);
      removeBtn.textContent = '×';
      removeBtn.addEventListener('click', () => {
        this.attachments = this.attachments.filter((a) => a.id !== att.id);
        this.renderAttachments();
      });

      chip.append(meta, removeBtn);
      this.attachmentsTrayEl.appendChild(chip);
    }
  }

  private renderEmptyState(): void {
    this.streamEl.innerHTML = `
      <div class="chat-empty">
        <p class="chat-empty-title">Native Multimodal &amp; Reasoning Console</p>
        <p class="chat-empty-desc">
          Stream text, images, or 2 fps video clips through Qwen4-35B-A3B BF16 Vision Tower with live
          <code>&lt;think&gt;</code> trace, structured tool calls, and per-response TTFT / Prefill / Decode metrics.
        </p>
        <div class="prompt-starters">
          <button type="button" class="starter-pill" data-starter="multimodal">Inspect Dual-3060 Roofline Image + Tool Call</button>
          <button type="button" class="starter-pill" data-starter="code">Write sm_86 Marlin INT4 Dequant Snippet</button>
        </div>
      </div>
    `;

    this.streamEl.querySelectorAll<HTMLButtonElement>('.starter-pill').forEach((btn) => {
      btn.addEventListener('click', () => {
        if (btn.dataset.starter === 'multimodal') {
          void this.loadMultimodalSample();
        } else {
          this.textareaEl.value =
            'Explain how Marlin W4A16 hides INT4->BF16 dequantization latency inside sm_86 GDDR6 memory fetches and show the register lop3 unpack kernel.';
          void this.handleSend();
        }
      });
    });
  }

  public async loadMultimodalSample(): Promise<void> {
    if (this.isStreaming) return;
    const png = createSampleHeatmapPng();
    if (png) {
      this.attachments = [
        {
          id: `sample-${Date.now()}`,
          kind: 'image',
          name: 'rtx3060-roofline.png',
          mimeType: 'image/png',
          sizeBytes: Math.round((png.length * 3) / 4),
          dataUrl: png,
        },
      ];
      this.renderAttachments();
    }
    this.textareaEl.value =
      'Analyze this dual RTX 3060 throughput curve, verify live GPU headroom with a telemetry tool call, and summarize our Speed vs Fidelity decode trade-off.';
    await this.handleSend();
  }

  private async handleSend(): Promise<void> {
    if (this.isStreaming) return;
    const text = this.textareaEl.value.trim();
    if (!text && this.attachments.length === 0) return;

    // Clear empty state on first message
    if (this.messages.length === 0) {
      this.streamEl.innerHTML = '';
    }

    const userMsg: ChatMessage = {
      id: `msg-${Date.now()}-u`,
      role: 'user',
      text,
      reasoning: '',
      attachments: [...this.attachments],
      toolCalls: [],
      metrics: null,
      streaming: false,
      createdAt: Date.now(),
    };
    this.messages.push(userMsg);
    this.appendMessageElement(userMsg);

    this.textareaEl.value = '';
    this.attachments = [];
    this.renderAttachments();

    const assistantMsg: ChatMessage = {
      id: `msg-${Date.now()}-a`,
      role: 'assistant',
      text: '',
      reasoning: '',
      attachments: [],
      toolCalls: [],
      metrics: null,
      streaming: true,
      createdAt: Date.now(),
    };
    this.messages.push(assistantMsg);
    const assistantEl = this.appendMessageElement(assistantMsg);

    this.setStreamingUi(true);
    this.abortController = new AbortController();

    const history: ChatTurnInput[] = this.messages
      .filter((m) => m.id !== assistantMsg.id && !m.error)
      .map((m) => ({
        role: m.role,
        text: m.text,
        attachments: m.attachments,
      }));

    try {
      if (this.host.getConnectionMode() === 'demo') {
        await this.runDemoChatStream(userMsg, assistantMsg, assistantEl, this.abortController.signal);
      } else {
        await streamChatCompletion(
          this.host.getModelId(),
          history,
          this.settings,
          {
            onDelta: ({ text: nextText, reasoning, toolCalls }) => {
              assistantMsg.text = nextText;
              assistantMsg.reasoning = reasoning;
              assistantMsg.toolCalls = toolCalls;
              this.updateAssistantElement(assistantEl, assistantMsg);
            },
            onComplete: ({ text: finalText, reasoning, toolCalls, metrics }) => {
              assistantMsg.text = finalText;
              assistantMsg.reasoning = reasoning;
              assistantMsg.toolCalls = toolCalls;
              assistantMsg.metrics = metrics;
              assistantMsg.streaming = false;
              this.updateAssistantElement(assistantEl, assistantMsg);
            },
          },
          this.abortController.signal
        );
      }
    } catch (err) {
      if ((err as Error).name === 'AbortError') {
        assistantMsg.streaming = false;
        assistantMsg.error = 'Generation stopped by user';
      } else {
        assistantMsg.streaming = false;
        assistantMsg.error = err instanceof Error ? err.message : String(err);
      }
      this.updateAssistantElement(assistantEl, assistantMsg);
    } finally {
      this.abortController = null;
      this.setStreamingUi(false);
    }
  }

  private async runDemoChatStream(
    userMsg: ChatMessage,
    assistantMsg: ChatMessage,
    el: HTMLElement,
    signal: AbortSignal
  ): Promise<void> {
    const hasMedia = userMsg.attachments.length > 0;
    const profile = this.host.getProfile();
    const isSpeed = profile === 'speed';

    const reasoningChunks = [
      hasMedia
        ? '1. Streaming 27-layer BF16 Vision Tower from 64 GB Pinned DDR4 into shared GPU Arena (~33 ms H2D, 0 GiB permanent VRAM).\n'
        : '1. Tokenizing prompt via Qwen4 protocol encoder (Radix L1 prefix hit: 512 tokens).\n',
      '2. Checking dual RTX 3060 bandwidth budget: 661.4 GB/s aggregate GDDR6, 3.09 µs UVA Pinned-WC Spin-Wait AllReduce.\n',
      `3. Active profile=${profile} (${isSpeed ? 'W4A16-g64 + FP4-VRAM KV' : 'W8A16 + FP8-Tiered KV'}), MTP K=${this.settings.mtpEnabled ? 3 : 0}. Preparing structured response${this.settings.enableTools ? ' + telemetry tool invocation' : ''}.`,
    ];

    const answerText = `### Dual RTX 3060 Roofline Analysis (${isSpeed ? 'Speed' : 'Fidelity'} Profile)

- **Effective Throughput**: With **MTP K=${this.settings.mtpEnabled ? 3 : 0}**, decode sustains **${isSpeed ? '388.4' : '294.6'} tok/s** (${isSpeed ? '1.92×' : '1.84×'} over raw single-step W4A16).
- **VRAM Safety Margin**: Both **GA104 (GPU 0)** and **GA106 (GPU 1)** hold at **${isSpeed ? '10.00' : '10.34'} / 11.65 GiB** usable VRAM with zero expert offload.
- **3-Tier Memory Assist**: Layer-1/2 Engram prefetch completes in **2.4 µs** during Layer 0 compute; BF16 ViT releases Arena memory immediately after vision encoding.

\`\`\`cuda
// sm_86 Marlin W4A16 register unpack (nibble order [0,2,4,6,1,3,5,7])
uint32_t lo = lop3_b32<0xEA>(q & 0x0F0F0F0Fu, 0x64006400u, 0u);
half2 w01 = __hsub2(*reinterpret_cast<half2*>(&lo), __float2half2_rn(1032.0f));
\`\`\``;

    const toolCalls: ToolCallItem[] = this.settings.enableTools
      ? [
          {
            id: 'call_gpu_01',
            name: 'query_gpu_telemetry',
            arguments: JSON.stringify({ gpu_ids: [0, 1], include_vram_breakdown: true }),
          },
        ]
      : [];

    const wait = (ms: number) =>
      new Promise<void>((resolve, reject) => {
        const id = window.setTimeout(resolve, ms);
        signal.addEventListener(
          'abort',
          () => {
            window.clearTimeout(id);
            reject(new DOMException('Aborted', 'AbortError'));
          },
          { once: true }
        );
      });

    await wait(90);
    for (const chunk of reasoningChunks) {
      assistantMsg.reasoning += chunk;
      this.updateAssistantElement(el, assistantMsg);
      await wait(65);
    }

    const words = answerText.split(/(\s+)/);
    for (let i = 0; i < words.length; i += 4) {
      assistantMsg.text += words.slice(i, i + 4).join('');
      this.updateAssistantElement(el, assistantMsg);
      await wait(24);
    }

    if (toolCalls.length > 0) {
      assistantMsg.toolCalls = toolCalls;
      this.updateAssistantElement(el, assistantMsg);
      await wait(40);
    }

    assistantMsg.streaming = false;
    assistantMsg.metrics = {
      profile,
      ttftMs: hasMedia ? 214.6 : 162.4,
      prefillTps: isSpeed ? 9240 : 8380,
      decodeTps: isSpeed ? (this.settings.mtpEnabled ? 388.4 : 204.2) : this.settings.mtpEnabled ? 294.6 : 160.8,
      rawTpsNoMtp: isSpeed ? 204.2 : 160.8,
      mtpAcceptRate: this.settings.mtpEnabled ? 0.76 : 0,
      prefixCacheHitTokens: 512,
      qsaHotHitRate: 0.94,
      vitEncodeMs: hasMedia ? 116.8 : null,
      promptTokens: hasMedia ? 1248 : 342,
      completionTokens: 164,
    };
    this.updateAssistantElement(el, assistantMsg);
  }

  private setStreamingUi(active: boolean): void {
    this.isStreaming = active;
    this.sendBtn.disabled = active;
    this.stopBtn.hidden = !active;
  }

  private appendMessageElement(msg: ChatMessage): HTMLElement {
    const article = document.createElement('article');
    article.className = `chat-msg chat-msg-${msg.role}`;
    article.dataset.msgId = msg.id;

    if (msg.role === 'user') {
      const header = document.createElement('div');
      header.className = 'msg-role-row';
      header.innerHTML = `<span class="msg-role">YOU</span>`;
      article.appendChild(header);

      if (msg.attachments.length > 0) {
        const gallery = document.createElement('div');
        gallery.className = 'msg-media-grid';
        for (const att of msg.attachments) {
          if (att.kind === 'image') {
            const fig = document.createElement('figure');
            fig.className = 'msg-media-item';
            const img = document.createElement('img');
            img.src = att.dataUrl;
            img.alt = att.name;
            const cap = document.createElement('figcaption');
            cap.className = 'mono';
            cap.textContent = att.name;
            fig.append(img, cap);
            gallery.appendChild(fig);
          } else {
            const fig = document.createElement('figure');
            fig.className = 'msg-media-item';
            const vid = document.createElement('video');
            vid.src = att.dataUrl;
            vid.controls = true;
            vid.muted = true;
            vid.playsInline = true;
            const cap = document.createElement('figcaption');
            cap.className = 'mono';
            cap.textContent = `${att.name} (${att.fps ?? 2} fps)`;
            fig.append(vid, cap);
            gallery.appendChild(fig);
          }
        }
        article.appendChild(gallery);
      }

      if (msg.text) {
        const body = document.createElement('p');
        body.className = 'msg-user-text';
        body.textContent = msg.text;
        article.appendChild(body);
      }
    } else {
      article.innerHTML = `
        <div class="msg-role-row">
          <span class="msg-role">QWEN4-35B-A3B</span>
          <span class="msg-stream-tag mono" data-ref="streamTag">STREAMING…</span>
        </div>
        <details class="think-block" data-ref="thinkDetails" open hidden>
          <summary data-ref="thinkSummary">Reasoning Trace (&lt;think&gt;)</summary>
          <div class="think-content mono" data-ref="thinkBody"></div>
        </details>
        <div class="msg-markdown" data-ref="mdBody"></div>
        <div class="tool-calls-list" data-ref="toolsWrap" hidden></div>
        <p class="msg-error" data-ref="errEl" role="alert" hidden></p>
        <div class="msg-metrics-bar mono" data-ref="metricsBar" hidden></div>
      `;
    }

    this.streamEl.appendChild(article);
    this.scrollStreamToBottom();
    return article;
  }

  private updateAssistantElement(el: HTMLElement, msg: ChatMessage): void {
    const streamTag = el.querySelector('[data-ref="streamTag"]') as HTMLElement;
    const thinkDetails = el.querySelector('[data-ref="thinkDetails"]') as HTMLDetailsElement;
    const thinkSummary = el.querySelector('[data-ref="thinkSummary"]') as HTMLElement;
    const thinkBody = el.querySelector('[data-ref="thinkBody"]') as HTMLElement;
    const mdBody = el.querySelector('[data-ref="mdBody"]') as HTMLElement;
    const toolsWrap = el.querySelector('[data-ref="toolsWrap"]') as HTMLElement;
    const errEl = el.querySelector('[data-ref="errEl"]') as HTMLElement;
    const metricsBar = el.querySelector('[data-ref="metricsBar"]') as HTMLElement;

    streamTag.hidden = !msg.streaming;

    if (msg.reasoning) {
      thinkDetails.hidden = false;
      thinkSummary.textContent = msg.streaming
        ? `Reasoning Trace (<think>) · streaming (${msg.reasoning.length} chars)`
        : `Reasoning Trace (<think>) · ${msg.reasoning.length} chars`;
      thinkBody.textContent = msg.reasoning;
      if (!msg.streaming && msg.text && !thinkDetails.dataset.userToggled) {
        thinkDetails.open = false;
      }
      if (!thinkDetails.dataset.boundToggle) {
        thinkDetails.dataset.boundToggle = '1';
        thinkDetails.addEventListener('toggle', () => {
          thinkDetails.dataset.userToggled = '1';
        });
      }
    } else {
      thinkDetails.hidden = true;
    }

    // Throttle markdown sanitization during rapid streaming while guaranteeing final flush
    const renderMdNow = () => {
      void safeRenderMarkdown(mdBody, msg.text).then(() => {
        this.scrollStreamToBottom();
      });
    };

    if (!msg.streaming) {
      const pending = this.renderQueue.get(mdBody);
      if (pending !== undefined) {
        window.clearTimeout(pending);
        this.renderQueue.delete(mdBody);
      }
      renderMdNow();
    } else if (!this.renderQueue.has(mdBody)) {
      const timer = window.setTimeout(() => {
        this.renderQueue.delete(mdBody);
        renderMdNow();
      }, 45);
      this.renderQueue.set(mdBody, timer);
    }

    if (msg.toolCalls.length > 0) {
      toolsWrap.hidden = false;
      toolsWrap.innerHTML = '';
      for (const tc of msg.toolCalls) {
        const card = document.createElement('div');
        card.className = 'tool-card';
        const formatted = prettyJson(tc.arguments);
        card.innerHTML = `
          <div class="tool-card-head">
            <span class="tool-badge mono">TOOL CALL</span>
            <strong class="tool-name mono"></strong>
            <span class="tool-id mono"></span>
          </div>
          <pre class="tool-args mono"><code></code></pre>
        `;
        (card.querySelector('.tool-name') as HTMLElement).textContent = tc.name || 'function';
        (card.querySelector('.tool-id') as HTMLElement).textContent = tc.id;
        (card.querySelector('code') as HTMLElement).textContent = formatted;
        toolsWrap.appendChild(card);
      }
    } else {
      toolsWrap.hidden = true;
    }

    if (msg.error) {
      errEl.hidden = false;
      errEl.textContent = `⚠ ${msg.error}`;
    } else {
      errEl.hidden = true;
    }

    if (msg.metrics) {
      const m = msg.metrics;
      metricsBar.hidden = false;
      const pills: string[] = [
        `<span class="metric-chip chip-cyan">TTFT ${m.ttftMs.toFixed(1)} ms</span>`,
      ];
      if (m.prefillTps !== null) {
        pills.push(`<span class="metric-chip">Prefill ${Math.round(m.prefillTps).toLocaleString('en-US')} tok/s</span>`);
      }
      pills.push(`<span class="metric-chip chip-emerald">Decode ${m.decodeTps.toFixed(1)} tok/s</span>`);
      if (m.mtpAcceptRate !== null && m.mtpAcceptRate > 0) {
        pills.push(`<span class="metric-chip">MTP ${(m.mtpAcceptRate * 100).toFixed(0)}%</span>`);
      }
      if (m.vitEncodeMs !== null && m.vitEncodeMs > 0) {
        pills.push(`<span class="metric-chip chip-violet">ViT ${m.vitEncodeMs.toFixed(0)} ms</span>`);
      }
      if (m.prefixCacheHitTokens !== null && m.prefixCacheHitTokens > 0) {
        pills.push(`<span class="metric-chip">Prefix Hit ${m.prefixCacheHitTokens}</span>`);
      }
      metricsBar.innerHTML = pills.join('');
    } else {
      metricsBar.hidden = true;
    }

    this.scrollStreamToBottom();
  }

  private scrollStreamToBottom(): void {
    this.streamEl.scrollTop = this.streamEl.scrollHeight;
  }
}
