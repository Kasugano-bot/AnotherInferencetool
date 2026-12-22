import { fetchBenchmarkResult, startBenchmark } from '../api';
import { renderBenchmarkChart } from '../charts';
import type { DemoSimulator } from '../demoSim';
import type {
  BenchmarkRequest,
  BenchmarkResult,
  BenchmarkType,
  ConnectionMode,
  PrecisionProfile,
} from '../types';

export interface BenchmarkHostContext {
  getProfile: () => PrecisionProfile;
  getConnectionMode: () => ConnectionMode;
  getDemoSim: () => DemoSimulator;
  announce: (msg: string) => void;
}

function fmtCtx(len: number): string {
  if (len >= 1024) return `${Math.round(len / 1024)}K`;
  return String(len);
}

export class BenchmarkView {
  private container: HTMLElement;
  private host: BenchmarkHostContext;

  private results: BenchmarkResult[] = [];
  private activeRunId: string | null = null;
  private runningSweep = false;

  private sweepBtn!: HTMLButtonElement;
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
          <span class="eyebrow">BUILT-IN BENCHMARK RUNNER</span>
          <span class="k mono bench-endpoint">POST /api/benchmark</span>
        </div>
        <button type="button" class="btn btn-primary btn-sm" id="bench-sweep-btn">
          ▶ Run 4K / 32K / 256K Sweep
        </button>
      </div>

      <div class="bench-controls-row">
        <div class="bench-suite-pills">
          <button type="button" class="btn btn-secondary btn-xs" data-suite="decode">Decode</button>
          <button type="button" class="btn btn-secondary btn-xs" data-suite="prefill">Prefill</button>
          <button type="button" class="btn btn-secondary btn-xs" data-suite="needle_256k">Needle 256K</button>
          <button type="button" class="btn btn-secondary btn-xs" data-suite="vision">ViT Vision</button>
          <button type="button" class="btn btn-secondary btn-xs" data-suite="microbench">Microbench</button>
        </div>
        <div class="bench-ctx-wrap">
          <label for="bench-ctx-select" class="k">Ctx</label>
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
          <span class="mono" id="bench-status">Idle — ready for hardware sweep</span>
          <span class="bench-legend mono">
            <span class="swatch-inline swatch-cyan"></span>MTP
            <span class="swatch-inline swatch-slate"></span>Raw
          </span>
        </div>
        <progress id="bench-progress" class="meter meter-cyan" max="100" value="0" aria-label="Benchmark progress"></progress>
      </div>

      <figure class="bench-chart-fig">
        <svg class="bench-chart-svg" id="bench-chart-svg" role="img" aria-label="Benchmark throughput bar chart"></svg>
      </figure>

      <div tabindex="0" role="region" aria-labelledby="bench-table-caption" class="table-wrapper">
        <table class="bench-table">
          <caption id="bench-table-caption" class="visually-hidden">Live benchmark sweep results</caption>
          <thead>
            <tr>
              <th scope="col">Suite / Ctx</th>
              <th scope="col">Profile</th>
              <th scope="col">TTFT</th>
              <th scope="col">Prefill</th>
              <th scope="col">Decode</th>
              <th scope="col">MTP</th>
              <th scope="col">VRAM</th>
            </tr>
          </thead>
          <tbody id="bench-tbody">
            <tr class="bench-empty-row">
              <td colspan="7">No runs yet — launch the 4K / 32K / 256K sweep or a single suite above.</td>
            </tr>
          </tbody>
        </table>
      </div>
    `;

    this.sweepBtn = this.container.querySelector('#bench-sweep-btn') as HTMLButtonElement;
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
          mtp_steps: 3,
        });
      });
    }
  }

  public handleSseBenchmarkEvent(res: BenchmarkResult): void {
    this.upsertResult(res);
    if (res.run_id === this.activeRunId) {
      this.progressBar.value = Math.min(100, Math.max(0, res.progress_pct));
      this.statusEl.textContent = `${res.type.toUpperCase()} (${fmtCtx(res.prompt_len)}) · ${res.status} · ${res.progress_pct.toFixed(0)}%`;
    }
  }

  public async runQuickSweep(): Promise<void> {
    if (this.runningSweep) return;
    this.runningSweep = true;
    this.setControlsDisabled(true);
    const profile = this.host.getProfile();

    const sweepPlan: BenchmarkRequest[] = [
      { type: 'decode', prompt_len: 4096, gen_len: 256, profile, mtp_steps: 3 },
      { type: 'prefill', prompt_len: 32768, gen_len: 128, profile, mtp_steps: 3 },
      { type: 'needle_256k', prompt_len: 262144, gen_len: 128, profile, mtp_steps: 3 },
    ];

    this.host.announce('Started 4K, 32K, and 256K benchmark sweep');
    try {
      for (let i = 0; i < sweepPlan.length; i += 1) {
        const item = sweepPlan[i];
        this.statusEl.textContent = `Sweep ${i + 1}/${sweepPlan.length}: ${item.type.toUpperCase()} @ ${fmtCtx(item.prompt_len)}`;
        await this.executeBenchmark(item);
      }
      this.statusEl.textContent = `Sweep complete (${sweepPlan.length} stages · ${profile})`;
      this.progressBar.value = 100;
      this.host.announce('4K, 32K, and 256K benchmark sweep completed');
    } catch (err) {
      this.statusEl.textContent = `⚠ ${err instanceof Error ? err.message : String(err)}`;
    } finally {
      this.runningSweep = false;
      this.setControlsDisabled(false);
    }
  }

  private async runSingle(req: BenchmarkRequest): Promise<void> {
    if (this.runningSweep) return;
    this.runningSweep = true;
    this.setControlsDisabled(true);
    try {
      await this.executeBenchmark(req);
      this.statusEl.textContent = `Completed ${req.type.toUpperCase()} @ ${fmtCtx(req.prompt_len)}`;
      this.progressBar.value = 100;
    } catch (err) {
      this.statusEl.textContent = `⚠ ${err instanceof Error ? err.message : String(err)}`;
    } finally {
      this.runningSweep = false;
      this.setControlsDisabled(false);
    }
  }

  private async executeBenchmark(req: BenchmarkRequest): Promise<void> {
    if (this.host.getConnectionMode() === 'demo') {
      const runId = `demo-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
      this.activeRunId = runId;
      for (const pct of [25, 60, 100]) {
        const res = this.host.getDemoSim().simulateBenchmarkResult(req, runId, pct);
        this.upsertResult(res);
        this.progressBar.value = pct;
        this.statusEl.textContent = `${req.type.toUpperCase()} @ ${fmtCtx(req.prompt_len)} · ${pct}%`;
        await new Promise((r) => window.setTimeout(r, 140));
      }
      this.activeRunId = null;
      return;
    }

    const started = await startBenchmark(req);
    this.activeRunId = started.run_id;
    this.progressBar.value = 10;

    // Poll until completed or failed (also updates live from SSE event: benchmark)
    const maxPolls = 180;
    for (let i = 0; i < maxPolls; i += 1) {
      await new Promise((r) => window.setTimeout(r, 320));
      const res = await fetchBenchmarkResult(started.run_id);
      this.upsertResult(res);
      this.progressBar.value = Math.min(100, Math.max(5, res.progress_pct));
      this.statusEl.textContent = `${res.type.toUpperCase()} @ ${fmtCtx(res.prompt_len)} · ${res.progress_pct.toFixed(0)}%`;
      if (res.status === 'completed' || res.status === 'failed') {
        this.activeRunId = null;
        if (res.status === 'failed') {
          throw new Error(res.error || 'Benchmark failed');
        }
        return;
      }
    }
    this.activeRunId = null;
  }

  private setControlsDisabled(disabled: boolean): void {
    this.sweepBtn.disabled = disabled;
    this.ctxSelect.disabled = disabled;
    for (const btn of this.suiteButtons) {
      btn.disabled = disabled;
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
      const suiteLabel =
        r.type === 'needle_256k'
          ? `Needle 256K${r.needle_accuracy > 0 ? ` (${(r.needle_accuracy * 100).toFixed(0)}%)` : ''}`
          : `${r.type.toUpperCase()} · ${fmtCtx(r.prompt_len)}`;
      const peakGib = Math.max(r.peak_vram_gpu0_mb, r.peak_vram_gpu1_mb) / 1024;
      const mtpText =
        r.mtp_accept_rate > 0 ? `${(r.mtp_accept_rate * 100).toFixed(0)}%` : '—';

      const ttftText =
        r.ttft_ms <= 0
          ? '…'
          : r.ttft_ms >= 10_000
            ? `${(r.ttft_ms / 1000).toFixed(1)} s`
            : `${Math.round(r.ttft_ms).toLocaleString('en-US')} ms`;

      tr.innerHTML = `
        <th scope="row" class="mono">${suiteLabel}</th>
        <td class="mono">${r.profile}</td>
        <td class="mono">${ttftText}</td>
        <td class="mono">${r.prefill_tps > 0 ? `${Math.round(r.prefill_tps).toLocaleString('en-US')}` : '…'}</td>
        <td class="mono accent-cyan">${r.decode_tps > 0 ? `${r.decode_tps.toFixed(1)}` : '…'}</td>
        <td class="mono">${mtpText}</td>
        <td class="mono">${peakGib > 0 ? `${peakGib.toFixed(2)}G` : '…'}</td>
      `;
      this.tbodyEl.appendChild(tr);
    }
  }
}
