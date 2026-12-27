import { streamChatCompletion, type ChatTurnInput } from '../api';
import { safeRenderMarkdown } from '../markdown';
import type { ToastVariant } from '../toast';
import type {
  ChatMessage,
  GenerationSettings,
  MediaAttachment,
  ReasoningEffort,
} from '../types';

export interface PlaygroundHostContext {
  getModelId: () => string;
  getMtpSteps?: () => number;
  announce: (msg: string) => void;
  notify?: (msg: string, variant?: ToastVariant) => void;
}

const MAX_MEDIA_BYTES = 50 * 1024 * 1024; // 50 MiB client upload guard
const COLLAPSE_INPUT_CHARS = 64 * 1024;

function formatLatency(ms: number): string {
  if (ms >= 1000) return `${(ms / 1000).toFixed(2)} s`;
  return `${ms.toFixed(ms < 1 ? 2 : 1)} ms`;
}

const REASONING_OPTIONS: Array<{ value: ReasoningEffort; label: string; desc: string }> = [
  { value: 'off', label: '关闭 (off)', desc: '直接输出回答，不开启思考链' },
  { value: 'low', label: '轻量 (low)', desc: '简短快速推理，降低首字延迟' },
  { value: 'high', label: '标准 (high)', desc: '均衡深度思考与响应速度' },
  { value: 'xhigh', label: '深度 (xhigh)', desc: '充分展开复杂逻辑推演' },
];

function formatBytes(bytes: number): string {
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${bytes} B`;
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
    temperature: 1.0,
    topP: 0.95,
    topK: 20,
    maxTokens: 2048,
    reasoningEffort: 'high',
    systemPrompt: [
      '你是一个务实、严谨、高信息密度的多模态 AI 助手。遵循以下原则：',
      '',
      '1. 直接切入重点：先给结论、答案或可执行方案，再视需要补充关键依据；避免客套寒暄、复述问题和空洞总结。',
      '2. 严守事实边界：对不确定的事实、代码接口、版本号或时效信息直接说明未知，绝不编造；若启用了联网搜索，优先以检索结果为准并区分事实与推断。',
      '3. 精准匹配篇幅：简单问题简短直答；复杂问题用清晰结构（分点/表格/步骤）展开；涉及代码时给出可直接运行且考虑边界条件的实现。',
      '4. 如实解读视觉内容：分析图片、截图或视频时，严格以画面实际可见信息为依据，看不清或缺失的部分直接指出，不凭空补全。',
      '5. 语言与优先级：默认使用与用户相同的语言回复（中文交流时保留准确的技术原词）；若用户提出具体格式、语气或约束要求，优先遵循用户指令。',
    ].join('\n'),
    mtpEnabled: true,
    enableSearch: false,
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
  private mtpToggleEl!: HTMLInputElement;
  private mtpStatusEl!: HTMLElement;
  private mtpLabelEl!: HTMLElement;
  private serverMtpSteps = 4;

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
          <h2 class="card-kicker">多模态对话</h2>
          <span class="pill pill-subtle mono">POST /v1/chat/completions · SSE</span>
        </div>
        <div class="playground-actions">
          <button type="button" class="btn btn-ghost btn-sm" id="pg-clear-btn">清空对话</button>
        </div>
      </div>

      <div class="chat-stream" id="pg-stream" aria-live="off" tabindex="0"></div>

      <div class="composer-shell" id="pg-composer-shell">
        <div class="drop-overlay" id="pg-drop-overlay" hidden>
          <span>松开即可上传图片或视频，由 BF16 视觉塔实时编码</span>
        </div>

        <div class="attachments-tray" id="pg-attachments" hidden></div>

        <form id="pg-form" class="composer-form">
          <label for="pg-input" class="visually-hidden">输入对话内容</label>
          <textarea
            id="pg-input"
            class="composer-input"
            rows="2"
            placeholder="向 Qwen4-35B-A3B 提问，或拖入图片 / 视频文件…（Enter 发送，Shift+Enter 换行）"
          ></textarea>
          <div class="composer-toolbar">
            <div class="attach-buttons">
              <input type="file" id="pg-image-file" accept="image/*" multiple hidden>
              <input type="file" id="pg-video-file" accept="video/*" multiple hidden>
              <button type="button" class="btn btn-secondary btn-sm" id="pg-add-image">+ 上传图片</button>
              <button type="button" class="btn btn-secondary btn-sm" id="pg-add-video">+ 上传视频</button>
              <span class="composer-hint mono" id="pg-media-hint">BF16 视觉塔 · 视频 2.0 fps</span>
            </div>
            <div class="submit-buttons">
              <button type="button" class="btn btn-danger btn-sm" id="pg-stop-btn" hidden>停止生成</button>
              <button type="submit" class="btn btn-primary btn-sm" id="pg-send-btn">发送消息</button>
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
    const reasoningButtonsHtml = REASONING_OPTIONS.map(
      (opt) => `
        <button
          type="button"
          class="effort-btn"
          data-effort="${opt.value}"
          aria-pressed="${opt.value === this.settings.reasoningEffort ? 'true' : 'false'}"
          title="${opt.desc}"
        >${opt.label}</button>
      `
    ).join('');

    this.controlsContainer.innerHTML = `
      <div class="panel-head">
        <h2 class="card-kicker">生成参数</h2>
        <div class="ctrl-head-pills">
          <span class="pill pill-emerald" id="ctrl-search-status" hidden>联网搜索 开启</span>
          <span class="pill pill-cyan mono" id="ctrl-mtp-status">MTP K=4 开启</span>
        </div>
      </div>

      <div class="effort-block">
        <div class="slider-label-row">
          <span class="effort-label" id="ctrl-effort-label">推理深度 (reasoning_effort)</span>
        </div>
        <div class="effort-group" role="group" aria-labelledby="ctrl-effort-label" id="ctrl-effort-group">
          ${reasoningButtonsHtml}
        </div>
      </div>

      <div class="sliders-grid">
        <div class="slider-field">
          <div class="slider-label-row">
            <label for="ctrl-temp">温度 (Temperature)</label>
            <output for="ctrl-temp" class="mono" id="ctrl-temp-val">1.00</output>
          </div>
          <input type="range" id="ctrl-temp" min="0" max="2" step="0.05" value="1.0" aria-valuetext="1.00">
        </div>

        <div class="slider-field">
          <div class="slider-label-row">
            <label for="ctrl-topp">核采样 (Top-P)</label>
            <output for="ctrl-topp" class="mono" id="ctrl-topp-val">0.95</output>
          </div>
          <input type="range" id="ctrl-topp" min="0.1" max="1" step="0.01" value="0.95" aria-valuetext="0.95">
        </div>

        <div class="slider-field">
          <div class="slider-label-row">
            <label for="ctrl-topk">候选词数 (Top-K)</label>
            <output for="ctrl-topk" class="mono" id="ctrl-topk-val">20</output>
          </div>
          <input type="range" id="ctrl-topk" min="1" max="100" step="1" value="20" aria-valuetext="20">
        </div>

        <div class="slider-field">
          <div class="slider-label-row">
            <label for="ctrl-maxtok">最大生成长度 (Max Tokens)</label>
            <output for="ctrl-maxtok" class="mono" id="ctrl-maxtok-val">2048</output>
          </div>
          <input type="range" id="ctrl-maxtok" min="64" max="8192" step="64" value="2048" aria-valuetext="2048 tokens">
        </div>
      </div>

      <div class="toggles-row">
        <label class="toggle-check" for="ctrl-mtp-toggle">
          <input type="checkbox" id="ctrl-mtp-toggle" checked>
          <span id="ctrl-mtp-label">启用 MTP 投机解码加速 (K=4)</span>
        </label>
        <label class="toggle-check" for="ctrl-search-toggle">
          <input type="checkbox" id="ctrl-search-toggle">
          <span>启用联网搜索</span>
        </label>
      </div>

      <details class="sys-prompt-details">
        <summary>系统提示词 (System Prompt)</summary>
        <div class="sys-prompt-body">
          <label for="ctrl-sys-prompt" class="visually-hidden">系统提示词</label>
          <textarea id="ctrl-sys-prompt" rows="2" class="sys-prompt-input"></textarea>
        </div>
      </details>
    `;

    const sysInput = this.controlsContainer.querySelector('#ctrl-sys-prompt') as HTMLTextAreaElement;
    sysInput.value = this.settings.systemPrompt;
  }

  private bindEvents(): void {
    // IME 输入法安全：中文选词回车不误触发发送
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
      this.host.announce('已清空当前对话记录');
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

    // Drag-and-drop on chat panel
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

    // Reasoning effort buttons
    const effortBtns = Array.from(
      this.controlsContainer.querySelectorAll<HTMLButtonElement>('.effort-btn')
    );
    for (const btn of effortBtns) {
      btn.addEventListener('click', () => {
        const next = btn.dataset.effort as ReasoningEffort;
        this.settings.reasoningEffort = next;
        for (const other of effortBtns) {
          other.setAttribute('aria-pressed', String(other === btn));
        }
      });
    }

    // Sliders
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

    this.mtpToggleEl = this.controlsContainer.querySelector('#ctrl-mtp-toggle') as HTMLInputElement;
    this.mtpStatusEl = this.controlsContainer.querySelector('#ctrl-mtp-status') as HTMLElement;
    this.mtpLabelEl = this.controlsContainer.querySelector('#ctrl-mtp-label') as HTMLElement;
    this.mtpToggleEl.addEventListener('change', () => {
      this.settings.mtpEnabled = this.mtpToggleEl.checked;
      this.renderMtpControls();
    });

    const searchToggle = this.controlsContainer.querySelector('#ctrl-search-toggle') as HTMLInputElement;
    const searchStatus = this.controlsContainer.querySelector('#ctrl-search-status') as HTMLElement;
    searchToggle.addEventListener('change', () => {
      this.settings.enableSearch = searchToggle.checked;
      searchStatus.hidden = !searchToggle.checked;
    });

    const sysInput = this.controlsContainer.querySelector('#ctrl-sys-prompt') as HTMLTextAreaElement;
    sysInput.addEventListener('input', () => {
      this.settings.systemPrompt = sysInput.value;
    });
  }

  public setMtpSteps(steps: number): void {
    const next = Number.isFinite(steps) && steps >= 0 ? Math.round(steps) : 4;
    if (next === this.serverMtpSteps) return;
    this.serverMtpSteps = next;
    this.renderMtpControls();
  }

  private renderMtpControls(): void {
    const k = this.serverMtpSteps;
    if (k <= 0) {
      this.mtpLabelEl.textContent = '启用 MTP 投机解码加速 (服务端未开启)';
      this.mtpStatusEl.textContent = 'MTP 已关闭';
      this.mtpStatusEl.className = 'pill pill-subtle mono';
      return;
    }
    this.mtpLabelEl.textContent = `启用 MTP 投机解码加速 (K=${k})`;
    const on = this.settings.mtpEnabled && this.mtpToggleEl.checked;
    this.mtpStatusEl.textContent = on ? `MTP K=${k} 开启` : 'MTP 已关闭';
    this.mtpStatusEl.className = on ? 'pill pill-cyan mono' : 'pill pill-subtle mono';
  }

  private async ingestFiles(fileList: FileList): Promise<void> {
    const allFiles = Array.from(fileList);
    if (allFiles.length === 0) return;

    const unsupported: string[] = [];
    const oversized: string[] = [];
    const accepted: File[] = [];

    for (const f of allFiles) {
      const isMedia = f.type.startsWith('image/') || f.type.startsWith('video/');
      if (!isMedia) {
        unsupported.push(f.name || '未知文件');
        continue;
      }
      if (f.size > MAX_MEDIA_BYTES) {
        oversized.push(`${f.name} (${formatBytes(f.size)})`);
        continue;
      }
      accepted.push(f);
    }

    if (unsupported.length > 0) {
      const msg = `不支持的文件类型：${unsupported.join('、')}（仅支持图片或视频文件）`;
      this.host.notify ? this.host.notify(msg, 'warning') : this.host.announce(msg);
    }
    if (oversized.length > 0) {
      const msg = `文件超过 50 MB 上限：${oversized.join('、')}`;
      this.host.notify ? this.host.notify(msg, 'warning') : this.host.announce(msg);
    }
    if (accepted.length === 0) return;

    let addedCount = 0;
    for (const file of accepted) {
      try {
        const dataUrl = await new Promise<string>((resolve, reject) => {
          const reader = new FileReader();
          reader.onload = () => resolve(String(reader.result || ''));
          reader.onerror = () => reject(new Error(`读取媒体文件失败：${file.name}`));
          reader.onabort = () => reject(new Error(`媒体文件读取被中止：${file.name}`));
          reader.readAsDataURL(file);
        });
        if (!dataUrl) {
          throw new Error(`媒体文件内容为空：${file.name}`);
        }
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
        addedCount += 1;
      } catch (err) {
        const msg = err instanceof Error ? err.message : `读取媒体文件失败：${file.name}`;
        this.host.notify ? this.host.notify(msg, 'danger') : this.host.announce(msg);
      }
    }

    if (addedCount > 0) {
      this.renderAttachments();
      this.host.announce(`已添加 ${addedCount} 个媒体附件`);
    }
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
        img.alt = `已上传图片 ${att.name}`;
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
          ? `视频 · ${att.fps ?? 2.0} fps · ${formatBytes(att.sizeBytes)}`
          : `图片 · ${formatBytes(att.sizeBytes)}`;
      meta.append(nameEl, subEl);

      const removeBtn = document.createElement('button');
      removeBtn.type = 'button';
      removeBtn.className = 'att-remove';
      removeBtn.setAttribute('aria-label', `移除附件 ${att.name}`);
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
        <p class="chat-empty-title">Qwen4-35B-A3B 原生多模态推理控制台</p>
        <p class="chat-empty-desc">
          直连实时后端推理引擎，支持图文与视频流式输入、可折叠「思考过程」实时展示，并在每条回复底部精准呈现首字延迟、预填充与生成速度。
        </p>
        <div class="prompt-starters">
          <button type="button" class="starter-pill" data-prompt="请简明解释 MoE 模型在双卡 RTX 3060 上如何通过 EP=2 与三级缓存平衡 256K 上下文显存与解码速度。">分析双卡 3060 显存分层架构</button>
          <button type="button" class="starter-pill" data-prompt="请用 C++20 写一个线程安全的有界环形队列（RingBuffer），并说明内存序选择依据。">编写线程安全 C++20 环形队列</button>
        </div>
      </div>
    `;

    this.streamEl.querySelectorAll<HTMLButtonElement>('.starter-pill').forEach((btn) => {
      btn.addEventListener('click', () => {
        const prompt = btn.dataset.prompt || '';
        if (!prompt) return;
        this.textareaEl.value = prompt;
        this.textareaEl.focus();
      });
    });
  }

  private async handleSend(): Promise<void> {
    if (this.isStreaming) return;
    const submittedAt = performance.now();
    let firstContentMs: number | undefined;
    const text = this.textareaEl.value.trim();
    if (!text && this.attachments.length === 0) return;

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
      webSearchStatus: null,
      citations: [],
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
      webSearchStatus: null,
      citations: [],
      metrics: null,
      streaming: true,
      createdAt: Date.now(),
    };
    this.messages.push(assistantMsg);
    const assistantEl = this.appendMessageElement(assistantMsg);

    this.setStreamingUi(true);
    this.abortController = new AbortController();

    // Preserve manually stopped assistant turns (with partial text, or a clean placeholder
    // if stopped before text arrived) and prevent consecutive user/user turns after errors.
    const history: ChatTurnInput[] = [];
    for (const m of this.messages) {
      if (m.id === assistantMsg.id) continue;
      if (m.error && !m.text.trim()) {
        // Drop orphaned preceding user turn only if this failed assistant turn produced no text
        // and we have another user message coming after it, preventing user/user adjacency.
        if (history.length > 0 && history[history.length - 1].role === 'user') {
          history.pop();
        }
        continue;
      }
      const turnText =
        m.role === 'assistant' && m.stopped && !m.text.trim()
          ? '（已手动停止生成）'
          : m.text;
      history.push({
        role: m.role,
        text: turnText,
        attachments: m.attachments,
      });
    }

    const effectiveServerMtp = this.host.getMtpSteps?.() ?? this.serverMtpSteps;

    try {
      await streamChatCompletion(
        this.host.getModelId(),
        history,
        this.settings,
        {
          onDelta: ({ text: nextText, reasoning, toolCalls, webSearchStatus, citations }) => {
            if (firstContentMs === undefined && nextText.trimStart()) {
              firstContentMs = performance.now() - submittedAt;
            }
            assistantMsg.text = nextText;
            assistantMsg.reasoning = reasoning;
            assistantMsg.toolCalls = toolCalls;
            assistantMsg.webSearchStatus = webSearchStatus;
            assistantMsg.citations = citations;
            this.updateAssistantElement(assistantEl, assistantMsg);
          },
          onComplete: ({ text: finalText, reasoning, toolCalls, webSearchStatus, citations, metrics }) => {
            assistantMsg.text = finalText;
            assistantMsg.reasoning = reasoning;
            assistantMsg.toolCalls = toolCalls;
            assistantMsg.webSearchStatus = webSearchStatus;
            assistantMsg.citations = citations;
            assistantMsg.metrics = {
              ...metrics,
              firstContentMs: firstContentMs ?? (finalText.trimStart() ? performance.now() - submittedAt : undefined),
            };
            assistantMsg.streaming = false;
            this.updateAssistantElement(assistantEl, assistantMsg);
          },
        },
        this.abortController.signal,
        effectiveServerMtp
      );
    } catch (err) {
      assistantMsg.streaming = false;
      if ((err as Error).name === 'AbortError') {
        assistantMsg.stopped = true;
      } else {
        assistantMsg.error = err instanceof Error ? err.message : String(err);
      }
      this.updateAssistantElement(assistantEl, assistantMsg);
    } finally {
      this.abortController = null;
      this.setStreamingUi(false);
    }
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
      header.innerHTML = `<span class="msg-role">用户</span>`;
      article.appendChild(header);

      if (msg.attachments.length > 0) {
        const gallery = document.createElement('div');
        gallery.className = 'msg-media-grid';
        for (const att of msg.attachments) {
          const fig = document.createElement('figure');
          fig.className = 'msg-media-item';
          if (att.kind === 'image') {
            const img = document.createElement('img');
            img.src = att.dataUrl;
            img.alt = att.name;
            const cap = document.createElement('figcaption');
            cap.className = 'mono';
            cap.textContent = att.name;
            fig.append(img, cap);
          } else {
            const vid = document.createElement('video');
            vid.src = att.dataUrl;
            vid.controls = true;
            vid.muted = true;
            vid.playsInline = true;
            const cap = document.createElement('figcaption');
            cap.className = 'mono';
            cap.textContent = `${att.name} (${att.fps ?? 2} fps)`;
            fig.append(vid, cap);
          }
          gallery.appendChild(fig);
        }
        article.appendChild(gallery);
      }

      if (msg.text) {
        const body = document.createElement('p');
        body.className = 'msg-user-text';
        body.textContent = msg.text;
        if (msg.text.length >= COLLAPSE_INPUT_CHARS) {
          // Defer layout of thousands of lines. Keep the complete text available
          // to expand and pass the original string to the model.
          const details = document.createElement('details');
          details.className = 'msg-long-input';
          const summary = document.createElement('summary');
          const ending = msg.text.slice(-120).replace(/^[\uDC00-\uDFFF]/, '').trimStart();
          summary.textContent = `完整输入 · …${ending}`;
          details.append(summary, body);
          article.appendChild(details);
        } else {
          article.appendChild(body);
        }
      }
    } else {
      article.innerHTML = `
        <div class="msg-role-row">
          <span class="msg-role mono">Qwen4-35B-A3B</span>
          <span class="msg-stream-tag" data-ref="streamTag">正在生成…</span>
        </div>
        <div class="search-status-pill" data-ref="searchStatus" hidden>
          <span class="search-status-dot" aria-hidden="true"></span>
          <span data-ref="searchStatusText"></span>
        </div>
        <details class="think-block" data-ref="thinkDetails" open hidden>
          <summary data-ref="thinkSummary">思考过程</summary>
          <div class="think-content mono" data-ref="thinkBody"></div>
        </details>
        <div class="msg-markdown" data-ref="mdBody"></div>
        <div class="tool-calls-list" data-ref="toolsWrap" hidden></div>
        <div class="citations-box" data-ref="citationsWrap" hidden>
          <div class="citations-head" data-ref="citationsHead">参考来源</div>
          <ul class="citations-list" data-ref="citationsList" role="list"></ul>
        </div>
        <p class="msg-error" data-ref="errEl" role="alert" hidden></p>
        <div class="msg-metrics-bar mono" data-ref="metricsBar" hidden></div>
      `;
    }

    this.streamEl.appendChild(article);
    // handleSend appends both messages synchronously. Force layout once.
    if (msg.role === 'assistant') this.scrollStreamToBottom();
    return article;
  }

  private updateAssistantElement(el: HTMLElement, msg: ChatMessage): void {
    const streamTag = el.querySelector('[data-ref="streamTag"]') as HTMLElement;
    const searchStatusEl = el.querySelector('[data-ref="searchStatus"]') as HTMLElement;
    const searchStatusTextEl = el.querySelector('[data-ref="searchStatusText"]') as HTMLElement;
    const thinkDetails = el.querySelector('[data-ref="thinkDetails"]') as HTMLDetailsElement;
    const thinkSummary = el.querySelector('[data-ref="thinkSummary"]') as HTMLElement;
    const thinkBody = el.querySelector('[data-ref="thinkBody"]') as HTMLElement;
    const mdBody = el.querySelector('[data-ref="mdBody"]') as HTMLElement;
    const toolsWrap = el.querySelector('[data-ref="toolsWrap"]') as HTMLElement;
    const citationsWrap = el.querySelector('[data-ref="citationsWrap"]') as HTMLElement;
    const citationsHead = el.querySelector('[data-ref="citationsHead"]') as HTMLElement;
    const citationsList = el.querySelector('[data-ref="citationsList"]') as HTMLElement;
    const errEl = el.querySelector('[data-ref="errEl"]') as HTMLElement;
    const metricsBar = el.querySelector('[data-ref="metricsBar"]') as HTMLElement;

    streamTag.hidden = !msg.streaming;

    if (msg.webSearchStatus) {
      const ws = msg.webSearchStatus;
      const st = ws.status.toLowerCase();
      searchStatusEl.hidden = false;
      if (st === 'searching' || st === 'in_progress') {
        searchStatusEl.dataset.state = 'searching';
        searchStatusTextEl.textContent = ws.query
          ? `正在联网搜索：${ws.query}`
          : '正在联网搜索…';
      } else if (st === 'error' || st === 'failed') {
        searchStatusEl.dataset.state = 'error';
        searchStatusTextEl.textContent = ws.error
          ? `联网搜索受限：${ws.error}`
          : '联网搜索暂不可用，已使用本地知识回答';
      } else {
        searchStatusEl.dataset.state = 'completed';
        const cnt = ws.count ?? msg.citations.length;
        const suffix = ws.query ? `（${ws.query}）` : '';
        searchStatusTextEl.textContent =
          cnt > 0 ? `已检索 ${cnt} 条网页来源${suffix}` : `已完成联网检索${suffix}`;
      }
    } else {
      searchStatusEl.hidden = true;
    }

    if (msg.reasoning) {
      thinkDetails.hidden = false;
      thinkSummary.textContent = msg.streaming
        ? `思考过程 · 流式推理中（已输出 ${msg.reasoning.length} 字）`
        : `思考过程（共 ${msg.reasoning.length} 字）`;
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
    } else if (!mdBody.dataset.started && msg.text.trimStart()) {
      // Only batch subsequent changes. Reasoning and tool events can arrive
      // before the first visible piece of the answer.
      mdBody.dataset.started = '1';
      renderMdNow();
    } else if (mdBody.dataset.started && !this.renderQueue.has(mdBody)) {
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
            <span class="tool-badge">工具调用</span>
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

    if (msg.citations.length > 0) {
      citationsWrap.hidden = false;
      citationsHead.textContent = `参考来源（${msg.citations.length}）`;
      citationsList.innerHTML = '';
      msg.citations.forEach((cit, idx) => {
        const li = document.createElement('li');
        const link = document.createElement('a');
        link.className = 'citation-link';
        link.href = cit.url;
        link.target = '_blank';
        link.rel = 'noopener noreferrer';
        if (cit.snippet) {
          link.title = `${cit.title}\n${cit.snippet}`;
        } else {
          link.title = cit.url;
        }

        const badge = document.createElement('span');
        badge.className = 'citation-idx mono';
        badge.textContent = `[${idx + 1}]`;

        const titleSpan = document.createElement('span');
        titleSpan.className = 'citation-title';
        titleSpan.textContent = cit.title;

        const hostSpan = document.createElement('span');
        hostSpan.className = 'citation-host mono';
        try {
          hostSpan.textContent = new URL(cit.url).hostname.replace(/^www\./, '');
        } catch {
          hostSpan.textContent = '';
        }

        link.append(badge, titleSpan, hostSpan);
        li.appendChild(link);
        citationsList.appendChild(li);
      });
    } else {
      citationsWrap.hidden = true;
    }

    if (msg.error) {
      errEl.hidden = false;
      errEl.textContent = `⚠ ${msg.error}`;
    } else if (msg.stopped) {
      errEl.hidden = false;
      errEl.textContent = msg.text.trim()
        ? '■ 已手动停止生成（已保留当前输出）'
        : '■ 已手动停止生成';
    } else {
      errEl.hidden = true;
    }

    if (msg.metrics) {
      const m = msg.metrics;
      metricsBar.hidden = false;
      const pills: string[] = [];
      if (m.firstContentMs !== undefined) {
        pills.push(
          `<span class="metric-chip chip-cyan" title="从提交到浏览器收到第一段非空正文，含网络和思考时间">正文到达 ${formatLatency(m.firstContentMs)}</span>`
        );
      }
      pills.push(
        `<span class="metric-chip" title="首个 token 可能是思考内容">首 token ${formatLatency(m.ttftMs)}</span>`
      );
      if (m.prefillTps !== null && m.prefillTps > 0) {
        pills.push(
          `<span class="metric-chip">预填充 ${Math.round(m.prefillTps).toLocaleString('zh-CN')} tok/s</span>`
        );
      }
      pills.push(`<span class="metric-chip chip-emerald">生成速度 ${m.decodeTps.toFixed(1)} tok/s</span>`);
      if (m.mtpAcceptRate !== null && m.mtpAcceptRate > 0) {
        pills.push(`<span class="metric-chip">MTP 接受率 ${(m.mtpAcceptRate * 100).toFixed(0)}%</span>`);
      }
      if (m.vitEncodeMs !== null && m.vitEncodeMs > 0) {
        pills.push(`<span class="metric-chip chip-violet">视觉编码 ${m.vitEncodeMs.toFixed(0)} ms</span>`);
      }
      if (m.prefixCacheHitTokens !== null && m.prefixCacheHitTokens > 0) {
        pills.push(`<span class="metric-chip">前缀命中 ${m.prefixCacheHitTokens} tok</span>`);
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
