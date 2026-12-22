import './styles/main.css';

import { switchProfile, TelemetryStreamClient } from './api';
import { DemoSimulator } from './demoSim';
import { normalizeTelemetry } from './normalize';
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
  private latestSnapshot: NormalizedTelemetry | null = null;
  private tpsHistory: TpsHistoryPoint[] = [];

  private demoSim = new DemoSimulator();
  private demoTimer: number | null = null;
  private streamClient: TelemetryStreamClient;

  private telemetryView: TelemetryView;
  private playgroundView: PlaygroundView;
  private benchmarkView: BenchmarkView;

  private announcerEl = document.getElementById('live-announcer') as HTMLElement;
  private connPillEl = document.getElementById('conn-status-pill') as HTMLButtonElement;
  private connGlyphEl = document.getElementById('conn-glyph') as HTMLElement;
  private connLabelEl = document.getElementById('conn-label') as HTMLElement;
  private btnSpeed = document.getElementById('btn-profile-speed') as HTMLButtonElement;
  private btnFidelity = document.getElementById('btn-profile-fidelity') as HTMLButtonElement;

  constructor() {
    this.telemetryView = new TelemetryView(
      document.getElementById('telemetry-mount') as HTMLElement
    );

    this.playgroundView = new PlaygroundView(
      document.getElementById('playground-chat-mount') as HTMLElement,
      document.getElementById('playground-controls-mount') as HTMLElement,
      {
        getModelId: () => this.activeModelId,
        getConnectionMode: () => this.connectionMode,
        getProfile: () => this.activeProfile,
        announce: (msg) => this.announce(msg),
      }
    );

    this.benchmarkView = new BenchmarkView(
      document.getElementById('playground-bench-mount') as HTMLElement,
      {
        getProfile: () => this.activeProfile,
        getConnectionMode: () => this.connectionMode,
        getDemoSim: () => this.demoSim,
        announce: (msg) => this.announce(msg),
      }
    );

    this.streamClient = new TelemetryStreamClient({
      onSnapshot: (snap) => this.handleSnapshot(snap),
      onBenchmarkEvent: (bench) => this.benchmarkView.handleSseBenchmarkEvent(bench),
      onConnectionChange: (mode, detail) => this.handleConnectionChange(mode, detail),
    });

    this.initTabs();
    this.initProfileToggle();
    this.initConnectionPill();

    // Support URL hash or query for direct tab deep-linking (?tab=playground)
    const params = new URLSearchParams(window.location.search);
    if (params.get('tab') === 'playground' || window.location.hash === '#playground') {
      this.selectTab('tab-playground', false);
    }

    if (params.get('demo') === '1') {
      this.enterDemoMode();
    } else {
      this.streamClient.start();
    }

    // Expose clean test hook for automated visual verification without touching production paths
    (window as unknown as Record<string, unknown>).__AIT_CONSOLE__ = {
      selectTab: (id: 'tab-telemetry' | 'tab-playground') => this.selectTab(id, false),
      loadSampleChat: () => this.playgroundView.loadMultimodalSample(),
      runQuickSweep: () => this.benchmarkView.runQuickSweep(),
      getConnectionMode: () => this.connectionMode,
    };
  }

  private announce(message: string): void {
    this.announcerEl.textContent = '';
    window.requestAnimationFrame(() => {
      this.announcerEl.textContent = message;
    });
  }

  private initTabs(): void {
    const tablist = document.getElementById('main-tablist') as HTMLElement;
    const tabs = Array.from(tablist.querySelectorAll<HTMLButtonElement>('[role="tab"]'));
    const panels = tabs.map(
      (t) => document.getElementById(t.dataset.panel || '') as HTMLElement
    );

    for (const tab of tabs) {
      tab.addEventListener('click', () => {
        this.selectTab(tab.id, true);
      });
    }

    // Keyboard roving support across all browsers (even without native focusgroup)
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

    // Keep tabs synced when browser find-in-page reveals a hidden="until-found" panel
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
        ? 'Playground & Benchmark | Qwen4-35B-A3B Console'
        : 'Telemetry & Hardware | Qwen4-35B-A3B Console';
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
    const mtpSteps = this.latestSnapshot?.engine.mtpSteps ?? 3;

    try {
      if (this.connectionMode === 'demo') {
        await new Promise((r) => window.setTimeout(r, 140));
        this.demoSim.setProfile(target, mtpSteps);
        this.handleSnapshot(normalizeTelemetry(this.demoSim.nextSnapshot()));
        this.announce(`Switched Demo Preview to ${target} profile`);
      } else {
        const res = await switchProfile({
          profile: target,
          kv_mode: kvMode,
          engram_mode: engramMode,
          mtp_steps: mtpSteps,
        });
        this.activeProfile = res.profile;
        const reload = res.reload_ms ? ` in ${res.reload_ms.toFixed(0)} ms` : '';
        this.announce(`Active precision profile switched to ${res.profile}${reload}`);
      }
    } catch (err) {
      this.activeProfile = prev;
      this.announce(
        `Profile switch failed: ${err instanceof Error ? err.message : String(err)}`
      );
    } finally {
      this.switchingProfile = false;
      this.updateProfileButtons(this.activeProfile, false);
    }
  }

  private initConnectionPill(): void {
    this.connPillEl.addEventListener('click', () => {
      if (this.connectionMode === 'demo') {
        this.stopDemoMode();
        this.streamClient.start();
        this.announce('Reconnecting to live telemetry stream');
      } else {
        this.streamClient.stop();
        this.enterDemoMode();
        this.announce('Switched to Demo Preview telemetry');
      }
    });
  }

  private handleConnectionChange(mode: ConnectionMode, detail?: string): void {
    this.connectionMode = mode;
    if (mode === 'demo') {
      this.enterDemoMode();
      return;
    }

    this.stopDemoMode();
    this.updateConnectionPill(mode);
    if (detail) {
      this.connPillEl.title = `${detail} (Click to toggle Demo Preview)`;
    }
  }

  private updateConnectionPill(mode: ConnectionMode): void {
    this.connPillEl.className = `conn-pill mono conn-${mode}`;
    if (mode === 'live-sse') {
      this.connGlyphEl.textContent = '●';
      this.connLabelEl.textContent = 'LIVE SSE';
      this.connPillEl.title = 'Connected to /api/telemetry/stream (Click for Demo Preview)';
    } else if (mode === 'polling') {
      this.connGlyphEl.textContent = '◐';
      this.connLabelEl.textContent = 'LIVE POLL';
      this.connPillEl.title = 'Polling /api/telemetry fallback while retrying SSE';
    } else if (mode === 'reconnecting') {
      this.connGlyphEl.textContent = '↻';
      this.connLabelEl.textContent = 'RECONNECTING';
      this.connPillEl.title = 'Reconnecting to /api/telemetry/stream (Click for Demo Preview)';
    } else {
      this.connGlyphEl.textContent = '◈';
      this.connLabelEl.textContent = 'DEMO PREVIEW';
      this.connPillEl.title = 'Simulated workstation telemetry (Click to reconnect live)';
    }
  }

  private enterDemoMode(): void {
    this.connectionMode = 'demo';
    this.updateConnectionPill('demo');
    if (this.demoTimer !== null) return;

    // Seed initial 32-second history window so sparkline renders richly immediately in Demo Preview
    if (this.tpsHistory.length < 10) {
      const now = Date.now();
      for (let i = 40; i >= 1; i -= 1) {
        const snap = normalizeTelemetry(this.demoSim.nextSnapshot());
        this.tpsHistory.push({
          ts: now - i * 1000,
          decodeTps: snap.inference.aggregateDecodeTps || snap.inference.decodeTps,
          rawTps: snap.inference.perSlotDecodeTps || snap.inference.rawTpsNoMtp,
        });
      }
    }

    const pushTick = () => {
      const snap = normalizeTelemetry(this.demoSim.nextSnapshot());
      this.handleSnapshot(snap);
    };
    pushTick();
    this.demoTimer = window.setInterval(pushTick, 250);
  }

  private stopDemoMode(): void {
    if (this.demoTimer !== null) {
      window.clearInterval(this.demoTimer);
      this.demoTimer = null;
    }
  }

  private handleSnapshot(snap: NormalizedTelemetry): void {
    this.latestSnapshot = snap;
    this.activeModelId = snap.engine.modelId;

    if (!this.switchingProfile && snap.engine.profile !== this.activeProfile) {
      this.updateProfileButtons(snap.engine.profile, false);
    }

    const now = snap.timestampMs || Date.now();
    this.tpsHistory.push({
      ts: now,
      decodeTps: snap.inference.aggregateDecodeTps || snap.inference.decodeTps,
      rawTps:
        snap.engine.activeBatchSize > 1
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
  }
}

new ConsoleApp();
