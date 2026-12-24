import { cancelAllRequests, fetchBenchmarkResult, startBenchmark } from '../api';
import { renderBenchmarkChart } from '../charts';
import type {
  BenchmarkRequest,
  BenchmarkResult,
  BenchmarkType,
  PrecisionProfile,
} from '../types';

export interface BenchmarkHostContext {
  getProfile: () => PrecisionProfile;
  getMtpSteps: () => number;
  notify: (msg: string, variant?: 'info' | 'success' | 'warning' | 'danger') => void;
}

const SUITE_LABELS: Record<string, string> = {
  decode: '解码吞吐',
  prefill: '预填充延迟',
  needle_256k: '256K 大海捞针',
  vision: '视觉编码 (ViT)',
  microbench: '底层微基准',
};

function fmtCtx(len: number): string {
  if (len >= 1024) return `${Math.round(len / 1024)}K`;
  return String(len);
}

function fmtProfile(p: string): string {
  if (p === 'fidelity') return '高保真 W8';
  if (p === 'speed') return '极速 W4';
  return p;
}

function fmtElapsed(sec: number): string {
  const s = Math.max(0, Math.floor(sec));
  const m = Math.floor(s / 60);
  const rem = s % 60;
  if (m > 0) return `${m}分${String(rem).padStart(2, '0')}秒`;
  return `${rem}秒`;
}

function suiteName(type: string): string {
  return SUITE_LABELS[type] ?? type;
}

function sleepAbortable(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal.aborted) {
      reject(new DOMException('已取消压测', 'AbortError'));
      return;
    }
    const id = window.setTimeout(() => {
      signal.removeEventListener('abort', onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      window.clearTimeout(id);
      reject(new DOMException('已取消压测', 'AbortError'));
    };
    signal.addEventListener('abort', onAbort, { once: true });
  });
}

export class BenchmarkView {
  private container: HTMLElement;
  private host: BenchmarkHostContext;

  private results: BenchmarkResult[] = [];
  private activeRunId: string | null = null;
  private runningSweep = false;
  private abortController: AbortController | null = null;
  private activeStartedAt = 0;

  private sweepBtn!: HTMLButtonElement;
  private cancelBtn!: HTMLButtonElement;
  private ctxSelect!: HTMLSelectElement;
  private statusEl!: HTMLElement;
  private progressBar!: HTMLProgressElement;
  private chartSvg!: SVGSVGElement;
  private tbodyEl!: HTMLElement;
  private suiteButtons: HTMLButtonElement[] = [];

  constructor(container: HTMLElement, host: BenchmarkHostContext) {
    this.container = container;
    this.host = host;
    this.buildDom();
    this.bindEvents();
    renderBenchmarkChart(this.chartSvg, this.results);
  }

  private buildDom(): void {
    this.container.innerHTML = `
      <div class="panel-head">
        <div>
          <h2 class="card-kicker">内置性能压测</h2>
          <span class="k mono bench-endpoint">POST /api/benchmark</span>
        </div>
        <div class="bench-head-actions">
          <button type="button" class="btn btn-danger btn-sm" id="bench-cancel-btn" hidden>
            ■ 取消压测
          </button>
          <button type="button" class="btn btn-primary btn-sm" id="bench-sweep-btn">
            ▶ 4K / 32K / 256K 全量压测
          </button>
        </div>
      </div>

      <div class="bench-controls-row">
        <div class="bench-suite-pills">
          <button type="button" class="btn btn-secondary btn-xs" data-suite="decode">解码吞吐</button>
          <button type="button" class="btn btn-secondary btn-xs" data-suite="prefill">预填充延迟</button>
          <button type="button" class="btn btn-secondary btn-xs" data-suite="needle_256k">256K 捞针</button>
          <button type="button" class="btn btn-secondary btn-xs" data-suite="vision">视觉编码</button>
          <button type="button" class="btn btn-secondary btn-xs" data-suite="microbench">底层微基准</button>
        </div>
        <div class="bench-ctx-wrap">
          <label for="bench-ctx-select" class="k">上下文</label>
          <select id="bench-ctx-select" class="select-compact mono">
            <option value="4096">4K</option>
            <option value="32768">32K</option>
            <option value="131072">128K</option>
            <option value="262144">256K</option>
          </select>
        </div>
      </div>

      <div class="bench-progress-wrap">
        <div class="meter-label">
          <span class="mono" id="bench-status">空闲 — 可启动单项或 256K 长上下文压测</span>
          <span class="bench-legend">
            <span class="swatch-inline swatch-cyan"></span>开启 MTP
            <span class="swatch-inline swatch-slate"></span>原始基线
          </span>
        </div>
        <progress id="bench-progress" class="meter meter-cyan" max="100" value="0" aria-label="压测执行进度"></progress>
      </div>

      <figure class="bench-chart-fig">
        <svg class="bench-chart-svg" id="bench-chart-svg" role="img" aria-label="性能压测解码吞吐柱状图"></svg>
      </figure>

      <div tabindex="0" role="region" aria-labelledby="bench-table-caption" class="table-wrapper">
        <table class="bench-table">
          <caption id="bench-table-caption" class="visually-hidden">实时性能压测历史结果</caption>
          <thead>
            <tr>
              <th scope="col">压测项目</th>
              <th scope="col">档位</th>
              <th scope="col">首字延迟</th>
              <th scope="col">预填充</th>
              <th scope="col">生成速度</th>
              <th scope="col">MTP</th>
              <th scope="col">峰值显存</th>
            </tr>
          </thead>
          <tbody id="bench-tbody">
            <tr class="bench-empty-row">
              <td colspan="7">暂无压测记录 — 可点击上方按钮运行单项压测或 4K / 32K / 256K 全量压测。</td>
            </tr>
          </tbody>
        </table>
      </div>
    `;

    this.sweepBtn = this.container.querySelector('#bench-sweep-btn') as HTMLButtonElement;
    this.cancelBtn = this.container.querySelector('#bench-cancel-btn') as HTMLButtonElement;
    this.ctxSelect = this.container.querySelector('#bench-ctx-select') as HTMLSelectElement;
    this.statusEl = this.container.querySelector('#bench-status') as HTMLElement;
    this.progressBar = this.container.querySelector('#bench-progress') as HTMLProgressElement;
    this.chartSvg = this.container.querySelector('#bench-chart-svg') as SVGSVGElement;
    this.tbodyEl = this.container.querySelector('#bench-tbody') as HTMLElement;
    this.suiteButtons = Array.from(
      this.container.querySelectorAll<HTMLButtonElement>('[data-suite]')
    );
  }

  private bindEvents(): void {
    this.sweepBtn.addEventListener('click', () => {
      void this.runQuickSweep();
    });

    this.cancelBtn.addEventListener('click', () => {
      void this.cancelActiveBenchmark();
    });

    for (const btn of this.suiteButtons) {
      btn.addEventListener('click', () => {
        const type = btn.dataset.suite as BenchmarkType;
        const promptLen =
          type === 'needle_256k' ? 262_144 : Number(this.ctxSelect.value) || 4096;
        void this.runSingle({
          type,
          prompt_len: promptLen,
          gen_len: type === 'prefill' ? 32 : 256,
          profile: this.host.getProfile(),
          mtp_steps: this.host.getMtpSteps(),
        });
      });
    }
  }

  public handleSseBenchmarkEvent(res: BenchmarkResult): void {
    this.upsertResult(res);
    if (res.run_id === this.activeRunId) {
      this.progressBar.value = Math.min(100, Math.max(0, res.progress_pct));
      const elapsedSec = this.activeStartedAt > 0 ? (Date.now() - this.activeStartedAt) / 1000 : 0;
      const statusText =
        res.status === 'completed'
          ? '已完成'
          : res.status === 'cancelled'
            ? '已取消'
            : res.status === 'failed'
              ? '失败'
              : `运行中 · ${res.progress_pct.toFixed(0)}% · 已耗时 ${fmtElapsed(elapsedSec)}`;
      this.statusEl.textContent = `${suiteName(res.type)} (${fmtCtx(res.prompt_len)}) · ${statusText}`;
    }
  }

  private async cancelActiveBenchmark(): Promise<void> {
    if (!this.runningSweep) return;
    this.abortController?.abort();
    this.activeRunId = null;
    this.statusEl.textContent = '已手动取消压测，正在通知后端释放资源…';
    try {
      await cancelAllRequests();
      this.statusEl.textContent = '已手动取消压测并释放后端槽位';
      this.host.notify('已手动取消压测并请求后端中止任务', 'warning');
    } catch {
      this.statusEl.textContent = '已停止前端压测轮询';
      this.host.notify('已停止前端压测监听', 'warning');
    }
  }

  public async runQuickSweep(): Promise<void> {
    if (this.runningSweep) return;
    this.runningSweep = true;
    this.abortController = new AbortController();
    this.setControlsRunning(true);
    const profile = this.host.getProfile();
    const mtpSteps = this.host.getMtpSteps();

    const sweepPlan: BenchmarkRequest[] = [
      { type: 'decode', prompt_len: 4096, gen_len: 256, profile, mtp_steps: mtpSteps },
      { type: 'prefill', prompt_len: 32768, gen_len: 128, profile, mtp_steps: mtpSteps },
      { type: 'needle_256k', prompt_len: 262144, gen_len: 128, profile, mtp_steps: mtpSteps },
    ];

    this.host.notify(`已启动 4K / 32K / 256K 全量压测（${fmtProfile(profile)}）`, 'info');
    try {
      for (let i = 0; i < sweepPlan.length; i += 1) {
        const item = sweepPlan[i];
        this.statusEl.textContent = `阶段 ${i + 1}/${sweepPlan.length}：${suiteName(item.type)} @ ${fmtCtx(item.prompt_len)}`;
        await this.executeBenchmark(item, this.abortController.signal);
      }
      this.statusEl.textContent = `全量压测已完成（共 ${sweepPlan.length} 项 · ${fmtProfile(profile)}）`;
      this.progressBar.value = 100;
      this.host.notify('4K / 32K / 256K 全量压测已全部完成', 'success');
    } catch (err) {
      if ((err as Error).name !== 'AbortError') {
        const msg = err instanceof Error ? err.message : String(err);
        this.statusEl.textContent = `⚠ 压测异常：${msg}`;
        this.host.notify(`压测异常：${msg}`, 'danger');
      }
    } finally {
      this.runningSweep = false;
      this.abortController = null;
      this.activeRunId = null;
      this.setControlsRunning(false);
    }
  }

  private async runSingle(req: BenchmarkRequest): Promise<void> {
    if (this.runningSweep) return;
    this.runningSweep = true;
    this.abortController = new AbortController();
    this.setControlsRunning(true);
    try {
      await this.executeBenchmark(req, this.abortController.signal);
      this.statusEl.textContent = `已完成 ${suiteName(req.type)} @ ${fmtCtx(req.prompt_len)}`;
      this.progressBar.value = 100;
      this.host.notify(`${suiteName(req.type)} (${fmtCtx(req.prompt_len)}) 压测完成`, 'success');
    } catch (err) {
      if ((err as Error).name !== 'AbortError') {
        const msg = err instanceof Error ? err.message : String(err);
        this.statusEl.textContent = `⚠ 压测异常：${msg}`;
        this.host.notify(`压测异常：${msg}`, 'danger');
      }
    } finally {
      this.runningSweep = false;
      this.abortController = null;
      this.activeRunId = null;
      this.setControlsRunning(false);
    }
  }

  private async executeBenchmark(req: BenchmarkRequest, signal: AbortSignal): Promise<void> {
    const started = await startBenchmark(req);
    this.activeRunId = started.run_id;
    this.activeStartedAt = Date.now();
    this.progressBar.value = 5;

    // 持续轮询直至长上下文压测（含 256K）自然结束或手动取消，不再设置 57.6s 截断上限
    let consecutiveErrors = 0;
    while (!signal.aborted) {
      await sleepAbortable(600, signal);
      try {
        const res = await fetchBenchmarkResult(started.run_id, signal);
        consecutiveErrors = 0;
        this.upsertResult(res);
        const pct =
          res.status === 'completed'
            ? 100
            : res.status === 'cancelled' || res.status === 'failed'
              ? Math.min(100, Math.max(0, res.progress_pct))
              : Math.min(99, Math.max(2, res.progress_pct));
        this.progressBar.value = pct;
        const elapsedSec = (Date.now() - this.activeStartedAt) / 1000;
        this.statusEl.textContent = `${suiteName(res.type)} (${fmtCtx(res.prompt_len)}) · ${pct.toFixed(0)}% · 已耗时 ${fmtElapsed(elapsedSec)}`;

        if (res.status === 'completed') {
          this.activeRunId = null;
          return;
        }
        if (res.status === 'cancelled') {
          this.activeRunId = null;
          this.statusEl.textContent = `${suiteName(res.type)} (${fmtCtx(res.prompt_len)}) · 已取消`;
          throw new DOMException('压测已取消', 'AbortError');
        }
        if (res.status === 'failed') {
          this.activeRunId = null;
          throw new Error(res.error || '后端返回压测失败');
        }
      } catch (err) {
        if ((err as Error).name === 'AbortError') {
          throw err;
        }
        consecutiveErrors += 1;
        const elapsedSec = (Date.now() - this.activeStartedAt) / 1000;
        this.statusEl.textContent = `网络短暂波动（重试第 ${consecutiveErrors} 次）· 已耗时 ${fmtElapsed(elapsedSec)}`;
        if (consecutiveErrors >= 20) {
          throw new Error('连续多次无法查询压测进度，请检查后端连接');
        }
        await sleepAbortable(1200, signal);
      }
    }

    throw new DOMException('已取消压测', 'AbortError');
  }

  private setControlsRunning(running: boolean): void {
    this.sweepBtn.disabled = running;
    this.sweepBtn.hidden = running;
    this.cancelBtn.hidden = !running;
    this.ctxSelect.disabled = running;
    for (const btn of this.suiteButtons) {
      btn.disabled = running;
    }
  }

  private upsertResult(res: BenchmarkResult): void {
    const idx = this.results.findIndex((r) => r.run_id === res.run_id);
    if (idx >= 0) {
      this.results[idx] = res;
    } else {
      this.results.push(res);
    }
    this.renderTable();
    renderBenchmarkChart(this.chartSvg, this.results);
  }

  private renderTable(): void {
    if (this.results.length === 0) return;
    this.tbodyEl.innerHTML = '';

    for (const r of [...this.results].reverse()) {
      const tr = document.createElement('tr');
      const isRunning = r.status === 'running' || r.status === 'pending';
      const statusSuffix =
        r.status === 'cancelled'
          ? '（已取消）'
          : r.status === 'failed'
            ? '（失败）'
            : '';
      const suiteLabel =
        r.type === 'needle_256k'
          ? `256K 捞针${r.needle_accuracy > 0 ? ` (${(r.needle_accuracy * 100).toFixed(0)}%)` : ''}${statusSuffix}`
          : `${suiteName(r.type)} · ${fmtCtx(r.prompt_len)}${statusSuffix}`;
      const peakGib = Math.max(r.peak_vram_gpu0_mb, r.peak_vram_gpu1_mb) / 1024;
      const mtpText = r.mtp_accept_rate > 0 ? `${(r.mtp_accept_rate * 100).toFixed(0)}%` : '—';
      const emptyCell = isRunning ? '…' : '—';

      const ttftText =
        r.ttft_ms > 0
          ? r.ttft_ms >= 1000
            ? `${(r.ttft_ms / 1000).toFixed(2)} s`
            : `${Math.round(r.ttft_ms).toLocaleString('zh-CN')} ms`
          : isRunning
            ? '运行中'
            : r.status === 'cancelled'
              ? '已取消'
              : r.status === 'failed'
                ? '失败'
                : '—';

      tr.innerHTML = `
        <th scope="row">${suiteLabel}</th>
        <td class="mono">${fmtProfile(String(r.profile))}</td>
        <td class="mono">${ttftText}</td>
        <td class="mono">${r.prefill_tps > 0 ? Math.round(r.prefill_tps).toLocaleString('zh-CN') : emptyCell}</td>
        <td class="mono accent-cyan">${r.decode_tps > 0 ? r.decode_tps.toFixed(1) : emptyCell}</td>
        <td class="mono">${mtpText}</td>
        <td class="mono">${peakGib > 0 ? `${peakGib.toFixed(2)} GiB` : emptyCell}</td>
      `;
      this.tbodyEl.appendChild(tr);
    }
  }
}
