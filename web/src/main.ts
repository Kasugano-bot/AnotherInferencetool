import './styles/main.css';

import { cancelAllRequests, switchProfile, TelemetryStreamClient } from './api';
import { ToastManager } from './toast';
import type {
  ConnectionMode,
  NormalizedTelemetry,
  PrecisionProfile,
  TpsHistoryPoint,
} from './types';
import { BenchmarkView } from './views/benchmarkView';
import { PlaygroundView } from './views/playgroundView';
import { TelemetryView } from './views/telemetryView';

const HISTORY_WINDOW_MS = 60_000;
const MAX_HISTORY_POINTS = 260;

class ConsoleApp {
  private connectionMode: ConnectionMode = 'reconnecting';
  private activeProfile: PrecisionProfile = 'speed';
  private activeModelId = 'Qwen/Qwen4-35B-A3B';
  private switchingProfile = false;
  private cancellingAll = false;
  private totalInFlight = 0;
  private latestSnapshot: NormalizedTelemetry | null = null;
  private tpsHistory: TpsHistoryPoint[] = [];

  private streamClient: TelemetryStreamClient;
  private toast: ToastManager;

  private telemetryView: TelemetryView;
  private playgroundView: PlaygroundView;
  private benchmarkView: BenchmarkView;

  private connPillEl = document.getElementById('conn-status-pill') as HTMLButtonElement;
  private connGlyphEl = document.getElementById('conn-glyph') as HTMLElement;
  private connLabelEl = document.getElementById('conn-label') as HTMLElement;
  private btnSpeed = document.getElementById('btn-profile-speed') as HTMLButtonElement;
  private btnFidelity = document.getElementById('btn-profile-fidelity') as HTMLButtonElement;
  private btnCancelAll = document.getElementById('btn-cancel-all') as HTMLButtonElement;
  private btnCancelAllLabel = document.getElementById('btn-cancel-all-label') as HTMLElement;

  constructor() {
    this.toast = new ToastManager(
      document.getElementById('toast-region') as HTMLElement,
      document.getElementById('live-announcer') as HTMLElement
    );

    this.telemetryView = new TelemetryView(
      document.getElementById('telemetry-mount') as HTMLElement
    );

    this.playgroundView = new PlaygroundView(
      document.getElementById('playground-chat-mount') as HTMLElement,
      document.getElementById('playground-controls-mount') as HTMLElement,
      {
        getModelId: () => this.activeModelId,
        getMtpSteps: () => this.latestSnapshot?.engine.mtpSteps ?? 4,
        announce: (msg) => this.toast.announce(msg),
        notify: (msg, variant) => this.toast.show(msg, variant),
      }
    );

    this.benchmarkView = new BenchmarkView(
      document.getElementById('playground-bench-mount') as HTMLElement,
      {
        getProfile: () => this.activeProfile,
        getMtpSteps: () => this.latestSnapshot?.engine.mtpSteps ?? 4,
        notify: (msg, variant) => this.toast.show(msg, variant),
      }
    );

    this.streamClient = new TelemetryStreamClient({
      onSnapshot: (snap) => this.handleSnapshot(snap),
      onBenchmarkEvent: (bench) => this.benchmarkView.handleSseBenchmarkEvent(bench),
      onConnectionChange: (mode, detail) => this.handleConnectionChange(mode, detail),
    });

    this.initTabs();
    this.initProfileToggle();
    this.initCancelAllButton();
    this.initConnectionPill();

    // 支持 URL 参数或 Hash 直达标签页 (?tab=playground / #playground)
    const params = new URLSearchParams(window.location.search);
    if (params.get('tab') === 'playground' || window.location.hash === '#playground') {
      this.selectTab('tab-playground', false);
    }

    // A page in the back/forward cache can hold its HTTP/1.1 event stream.
    // Release the connection on navigation and reopen it when restored.
    window.addEventListener('pagehide', () => this.streamClient.stop());
    window.addEventListener('pageshow', (event) => {
      if (event.persisted) this.streamClient.start();
    });
    this.streamClient.start();

    // 供自动化测试检查视图状态（仅真实交互，不含任何假数据模式）
    (window as unknown as Record<string, unknown>).__AIT_CONSOLE__ = {
      selectTab: (id: 'tab-telemetry' | 'tab-playground') => this.selectTab(id, false),
      getConnectionMode: () => this.connectionMode,
      getActiveCount: () => this.totalInFlight,
    };
  }

  private initTabs(): void {
    const tablist = document.getElementById('main-tablist') as HTMLElement;
    const tabs = Array.from(tablist.querySelectorAll<HTMLButtonElement>('[role="tab"]'));
    const panels = tabs.map((t) => document.getElementById(t.dataset.panel || '') as HTMLElement);

    for (const tab of tabs) {
      tab.addEventListener('click', () => {
        this.selectTab(tab.id, true);
      });
    }

    tablist.addEventListener('keydown', (e) => {
      const currentIdx = tabs.indexOf(document.activeElement as HTMLButtonElement);
      if (currentIdx === -1) return;
      let nextIdx = currentIdx;
      if (e.key === 'ArrowRight') nextIdx = (currentIdx + 1) % tabs.length;
      else if (e.key === 'ArrowLeft') nextIdx = (currentIdx - 1 + tabs.length) % tabs.length;
      else if (e.key === 'Home') nextIdx = 0;
      else if (e.key === 'End') nextIdx = tabs.length - 1;
      else return;

      e.preventDefault();
      tabs[nextIdx].focus();
      this.selectTab(tabs[nextIdx].id, true);
    });

    for (const panel of panels) {
      panel.addEventListener('beforematch', () => {
        const ownerTab = tabs.find((t) => t.dataset.panel === panel.id);
        if (ownerTab) this.selectTab(ownerTab.id, false);
      });
    }
  }

  private selectTab(tabId: string, scrollTab: boolean): void {
    const tablist = document.getElementById('main-tablist') as HTMLElement;
    const tabs = Array.from(tablist.querySelectorAll<HTMLButtonElement>('[role="tab"]'));

    for (const tab of tabs) {
      const selected = tab.id === tabId;
      tab.setAttribute('aria-selected', String(selected));
      tab.tabIndex = selected ? 0 : -1;
      tab.toggleAttribute('focusgroupstart', selected);

      const panel = document.getElementById(tab.dataset.panel || '');
      if (panel) {
        if (selected) {
          panel.removeAttribute('hidden');
        } else {
          panel.setAttribute('hidden', 'until-found');
        }
      }

      if (selected && scrollTab) {
        tab.scrollIntoView({ block: 'nearest', inline: 'nearest' });
      }
    }

    document.title =
      tabId === 'tab-playground'
        ? '对话与压测 | Qwen4-35B-A3B 推理控制台'
        : '实时监控 | Qwen4-35B-A3B 推理控制台';
  }

  private initProfileToggle(): void {
    const onPick = (target: PrecisionProfile) => {
      if (this.switchingProfile || target === this.activeProfile) return;
      void this.performProfileSwitch(target);
    };

    this.btnSpeed.addEventListener('click', () => onPick('speed'));
    this.btnFidelity.addEventListener('click', () => onPick('fidelity'));
  }

  private updateProfileButtons(profile: PrecisionProfile, loading = false): void {
    this.activeProfile = profile;
    this.btnSpeed.setAttribute('aria-pressed', String(profile === 'speed'));
    this.btnFidelity.setAttribute('aria-pressed', String(profile === 'fidelity'));
    this.btnSpeed.disabled = loading;
    this.btnFidelity.disabled = loading;
  }

  private async performProfileSwitch(target: PrecisionProfile): Promise<void> {
    this.switchingProfile = true;
    const prev = this.activeProfile;
    this.updateProfileButtons(target, true);

    const kvMode = target === 'speed' ? 'fp4-vram' : 'fp8-tiered';
    const engramMode = this.latestSnapshot?.engine.engramMode ?? 'ram-fp8';
    const mtpSteps = this.latestSnapshot?.engine.mtpSteps ?? 4;
    const label = target === 'speed' ? '极速 W4' : '高保真 W8';

    try {
      const res = await switchProfile({
        profile: target,
        kv_mode: kvMode,
        engram_mode: engramMode,
        mtp_steps: mtpSteps,
      });
      this.activeProfile = res.profile;
      const reload = res.reload_ms ? `（热切换耗时 ${res.reload_ms.toFixed(0)} ms）` : '';
      this.toast.show(`已切换至 ${label} 档位${reload}`, 'success');
      void this.streamClient.refreshOnce();
    } catch (err) {
      this.activeProfile = prev;
      this.toast.show(
        `切换至 ${label} 失败：${err instanceof Error ? err.message : String(err)}`,
        'danger'
      );
    } finally {
      this.switchingProfile = false;
      this.updateProfileButtons(this.activeProfile, false);
    }
  }

  private initCancelAllButton(): void {
    this.btnCancelAll.addEventListener('click', () => {
      if (this.cancellingAll || this.totalInFlight <= 0) return;
      void this.performCancelAll();
    });
  }

  private updateCancelAllButton(activeRequests: number, queuedRequests: number): void {
    this.totalInFlight = Math.max(0, activeRequests + queuedRequests);
    const enabled = this.totalInFlight > 0 && !this.cancellingAll;
    this.btnCancelAll.disabled = !enabled;
    this.btnCancelAll.classList.toggle('is-active', this.totalInFlight > 0);

    if (this.cancellingAll) {
      this.btnCancelAllLabel.textContent = '正在中止…';
      this.btnCancelAll.title = '正在发送中止全部请求指令';
    } else if (this.totalInFlight > 0) {
      this.btnCancelAllLabel.textContent = `中止全部 (${this.totalInFlight})`;
      this.btnCancelAll.title = `立即中止 ${activeRequests} 个运行中与 ${queuedRequests} 个排队请求`;
    } else {
      this.btnCancelAllLabel.textContent = '中止全部';
      this.btnCancelAll.title = '当前无进行中或排队请求';
    }
  }

  private async performCancelAll(): Promise<void> {
    this.cancellingAll = true;
    const snapshotActive = this.latestSnapshot?.engine.activeRequests ?? 0;
    const snapshotQueued = this.latestSnapshot?.engine.queuedRequests ?? 0;
    this.updateCancelAllButton(snapshotActive, snapshotQueued);

    try {
      const res = await cancelAllRequests();
      const count =
        res.cancelled_total ??
        res.cancelled ??
        res.cancelled_requests ??
        ((res.cancelled_active ?? 0) + (res.cancelled_queued ?? 0) || this.totalInFlight);
      this.toast.show(
        count > 0 ? `已中止全部请求（共释放 ${count} 个任务）` : '已发送中止全部请求指令',
        'success'
      );
      void this.streamClient.refreshOnce();
    } catch (err) {
      this.toast.show(
        `中止请求失败：${err instanceof Error ? err.message : String(err)}`,
        'danger'
      );
    } finally {
      this.cancellingAll = false;
      const curA = this.latestSnapshot?.engine.activeRequests ?? 0;
      const curQ = this.latestSnapshot?.engine.queuedRequests ?? 0;
      this.updateCancelAllButton(curA, curQ);
    }
  }

  private initConnectionPill(): void {
    this.connPillEl.addEventListener('click', () => {
      this.streamClient.reconnectNow();
      this.toast.show('正在重新连接后端实时遥测流…', 'info', 2600);
    });
  }

  private handleConnectionChange(mode: ConnectionMode, detail?: string): void {
    this.connectionMode = mode;
    this.updateConnectionPill(mode, detail);
  }

  private updateConnectionPill(mode: ConnectionMode, detail?: string): void {
    this.connPillEl.className = `conn-pill conn-${mode}`;
    if (mode === 'live-sse') {
      this.connGlyphEl.textContent = '●';
      this.connLabelEl.textContent = '实时连接 (SSE)';
      this.connPillEl.title = detail ? `${detail}（点击可手动重连）` : '实时 SSE 已连接（点击手动重连）';
    } else if (mode === 'polling') {
      this.connGlyphEl.textContent = '◌';
      this.connLabelEl.textContent = '轮询模式';
      this.connPillEl.title = detail
        ? `${detail}（点击立即重连 SSE）`
        : '当前使用 HTTP 轮询拉取数据，后台持续尝试恢复 SSE（点击立即重连）';
    } else {
      this.connGlyphEl.textContent = '✕';
      this.connLabelEl.textContent = '断开重连中';
      this.connPillEl.title = detail
        ? `${detail}（点击立即手动重连）`
        : '后端连接中断，正在自动重试（点击立即重连）';
    }
  }

  private handleSnapshot(snap: NormalizedTelemetry): void {
    this.latestSnapshot = snap;
    this.activeModelId = snap.engine.modelId;

    if (!this.switchingProfile && snap.engine.profile !== this.activeProfile) {
      this.updateProfileButtons(snap.engine.profile, false);
    }

    this.updateCancelAllButton(snap.engine.activeRequests, snap.engine.queuedRequests);

    const isIdle = snap.engine.activeRequests === 0 && snap.engine.activeBatchSize === 0;
    const now = snap.timestampMs || Date.now();
    this.tpsHistory.push({
      ts: now,
      decodeTps: isIdle ? 0 : snap.inference.aggregateDecodeTps || snap.inference.decodeTps,
      rawTps: isIdle
        ? 0
        : snap.engine.activeBatchSize > 1
          ? snap.inference.perSlotDecodeTps
          : snap.inference.rawTpsNoMtp,
    });

    const cutoff = now - HISTORY_WINDOW_MS;
    while (
      this.tpsHistory.length > MAX_HISTORY_POINTS ||
      (this.tpsHistory.length > 2 && this.tpsHistory[0].ts < cutoff)
    ) {
      this.tpsHistory.shift();
    }

    this.telemetryView.update(snap, this.tpsHistory);
    this.playgroundView.setMtpSteps(snap.engine.mtpSteps);
  }
}

new ConsoleApp();
