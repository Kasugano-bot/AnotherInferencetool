#!/usr/bin/env node
/**
 * Suite H: Real Interactive WebUI E2E Test via Headless Chrome CDP (Zero npm dependencies).
 *
 * Tests live http://192.168.121.3:8080/ in a 1440x900 headless Chrome window:
 *   H1: Telemetry LIVE SSE / 实时连接, 0/4 idle slots, dual RTX 3060 cards, no NaN/Demo remnants
 *   H2: Playground real streaming text chat ("PONG")
 *   H3: Playground real "CODE 9427" PNG file upload -> verifies model reads "9427" in UI
 *   H4: Interactive SPEED <-> FIDELITY profile switch verified against /health
 *   H5: Interactive CANCEL ALL / 中止全部 under active 2-way load -> returns to 0/4 slots
 *   H6: Zero console errors, zero uncaught page errors, zero failed network requests
 */

import { execFileSync, spawn } from 'node:child_process';
import fs from 'node:fs';
import net from 'node:net';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

function parseArgs(argv) {
  const opts = {
    baseUrl: 'http://192.168.121.3:8080',
    outDir: path.join(os.tmpdir(), 'ait_webui_e2e'),
    jsonOut: '',
    chromePath: '',
    profile: 'speed',
  };
  for (let i = 2; i < argv.length; i += 1) {
    const a = argv[i];
    if (a === '--base-url' && argv[i + 1]) opts.baseUrl = argv[++i].replace(/\/+$/, '');
    else if (a === '--out-dir' && argv[i + 1]) opts.outDir = argv[++i];
    else if (a === '--json-out' && argv[i + 1]) opts.jsonOut = argv[++i];
    else if (a === '--chrome' && argv[i + 1]) opts.chromePath = argv[++i];
    else if (a === '--profile' && argv[i + 1]) opts.profile = argv[++i];
  }
  return opts;
}

function findChrome(override) {
  const candidates = [
    override,
    process.env.CHROME_BIN,
    '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    '/Applications/Chromium.app/Contents/MacOS/Chromium',
    '/usr/bin/google-chrome',
    '/usr/bin/chromium',
    '/usr/bin/chromium-browser',
  ].filter(Boolean);
  for (const c of candidates) {
    if (fs.existsSync(c)) return c;
  }
  throw new Error('Could not find Chrome/Chromium binary; pass --chrome <path>');
}

function getFreePort() {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.listen(0, '127.0.0.1', () => {
      const addr = srv.address();
      srv.close(() => resolve(addr.port));
    });
    srv.on('error', reject);
  });
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

class CdpClient {
  constructor(wsUrl) {
    this.wsUrl = wsUrl;
    this.ws = null;
    this.nextId = 1;
    this.pending = new Map();
    this.listeners = new Map();
  }

  async connect() {
    await new Promise((resolve, reject) => {
      const ws = new WebSocket(this.wsUrl);
      this.ws = ws;
      ws.addEventListener('open', () => resolve());
      ws.addEventListener('error', (err) => reject(err));
      ws.addEventListener('message', (evt) => {
        const msg = JSON.parse(String(evt.data));
        if (msg.id && this.pending.has(msg.id)) {
          const { resolve: res, reject: rej } = this.pending.get(msg.id);
          this.pending.delete(msg.id);
          if (msg.error) rej(new Error(`CDP ${msg.error.code}: ${msg.error.message}`));
          else res(msg.result);
        } else if (msg.method) {
          const fns = this.listeners.get(msg.method) || [];
          for (const fn of fns) fn(msg.params);
        }
      });
    });
  }

  on(method, fn) {
    const arr = this.listeners.get(method) || [];
    arr.push(fn);
    this.listeners.set(method, arr);
  }

  send(method, params = {}) {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }

  async eval(expression) {
    const res = await this.send('Runtime.evaluate', {
      expression,
      returnByValue: true,
      awaitPromise: true,
    });
    if (res.exceptionDetails) {
      const desc = res.exceptionDetails.exception?.description || res.exceptionDetails.text;
      throw new Error(`Page eval error: ${desc}`);
    }
    return res.result?.value;
  }

  async waitFor(fnExpr, timeoutMs = 15000, pollMs = 200, label = 'condition') {
    const deadline = Date.now() + timeoutMs;
    let lastVal;
    while (Date.now() < deadline) {
      lastVal = await this.eval(fnExpr);
      if (lastVal) return lastVal;
      await sleep(pollMs);
    }
    throw new Error(`Timed out after ${timeoutMs}ms waiting for ${label} (last=${JSON.stringify(lastVal)})`);
  }

  async screenshot(outFile) {
    const { data } = await this.send('Page.captureScreenshot', { format: 'png' });
    fs.writeFileSync(outFile, Buffer.from(data, 'base64'));
    return outFile;
  }

  close() {
    try {
      this.ws?.close();
    } catch {}
  }
}

async function fetchHealth(baseUrl) {
  const res = await fetch(`${baseUrl}/health`, { cache: 'no-store' });
  if (!res.ok) throw new Error(`/health HTTP ${res.status}`);
  return await res.json();
}

async function main() {
  const opts = parseArgs(process.argv);
  fs.mkdirSync(opts.outDir, { recursive: true });

  // Generate exact deterministic "CODE 9427" PNG via sibling media_gen.py
  const mediaDir = path.join(opts.outDir, 'media');
  execFileSync('python3', [path.join(__dirname, 'media_gen.py'), '--out-dir', mediaDir], {
    stdio: 'pipe',
  });
  const codePngPath = path.join(mediaDir, 'code_9427.png');
  if (!fs.existsSync(codePngPath)) {
    throw new Error(`Missing generated test image: ${codePngPath}`);
  }

  const chromeBin = findChrome(opts.chromePath);
  const debugPort = await getFreePort();
  const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'ait-chrome-'));

  const chrome = spawn(
    chromeBin,
    [
      '--headless=new',
      '--no-sandbox',
      '--disable-gpu',
      '--disable-dev-shm-usage',
      '--window-size=1440,900',
      `--remote-debugging-port=${debugPort}`,
      `--user-data-dir=${userDataDir}`,
      'about:blank',
    ],
    { stdio: 'ignore' }
  );

  const outcomes = [];
  const screenshots = [];
  const consoleErrors = [];
  const pageErrors = [];
  const failedRequests = [];

  const runCase = async (id, fn) => {
    const t0 = Date.now();
    console.log(`  [RUN ] H::${id} ...`);
    try {
      const detail = await fn();
      const dur = Date.now() - t0;
      outcomes.push({ suite: 'H', test_id: id, passed: true, duration_ms: dur, detail });
      console.log(`  [PASS] H::${id} (${dur} ms) — ${detail}`);
    } catch (err) {
      const dur = Date.now() - t0;
      const msg = err instanceof Error ? err.message : String(err);
      outcomes.push({ suite: 'H', test_id: id, passed: false, duration_ms: dur, detail: msg });
      console.log(`  [FAIL] H::${id} (${dur} ms) — ${msg}`);
    }
  };

  let cdp = null;
  try {
    // Wait for Chrome CDP endpoint
    let targetWs = null;
    for (let i = 0; i < 60; i += 1) {
      try {
        const res = await fetch(`http://127.0.0.1:${debugPort}/json/list`);
        const list = await res.json();
        const pageTarget = list.find((t) => t.type === 'page' && t.webSocketDebuggerUrl);
        if (pageTarget) {
          targetWs = pageTarget.webSocketDebuggerUrl;
          break;
        }
      } catch {}
      await sleep(150);
    }
    if (!targetWs) throw new Error('Chrome CDP endpoint did not come up');

    cdp = new CdpClient(targetWs);
    await cdp.connect();
    await cdp.send('Page.enable');
    await cdp.send('Runtime.enable');
    await cdp.send('Log.enable');
    await cdp.send('DOM.enable');
    await cdp.send('Network.enable');
    await cdp.send('Emulation.setDeviceMetricsOverride', {
      width: 1440,
      height: 900,
      deviceScaleFactor: 1,
      mobile: false,
    });

    cdp.on('Runtime.consoleAPICalled', (p) => {
      if (p.type === 'error') {
        const text = (p.args || []).map((a) => a.value ?? a.description ?? '').join(' ');
        consoleErrors.push(text);
      }
    });
    cdp.on('Runtime.exceptionThrown', (p) => {
      pageErrors.push(p.exceptionDetails?.exception?.description || p.exceptionDetails?.text || 'exception');
    });
    cdp.on('Log.entryAdded', (p) => {
      if (p.entry?.level === 'error') consoleErrors.push(p.entry.text || 'log error');
    });
    cdp.on('Network.responseReceived', (p) => {
      const status = p.response?.status || 0;
      const url = p.response?.url || '';
      if (status >= 400 && !url.includes('favicon')) {
        failedRequests.push(`HTTP ${status} ${url}`);
      }
    });
    cdp.on('Network.loadingFailed', (p) => {
      if (p.canceled) return;
      if (p.type === 'EventSource') return; // SSE reconnects on navigation
      failedRequests.push(`${p.errorText || 'load failed'} (${p.type})`);
    });

    console.log(`\n=== SUITE H: Real Interactive WebUI E2E (${opts.baseUrl}, profile=${opts.profile}) ===`);

    // Ensure starting on requested profile & cleanly idle (wait briefly if transient external traffic is finishing)
    for (let i = 0; i < 60; i += 1) {
      const h = await fetchHealth(opts.baseUrl);
      if (Number(h.active_requests || 0) === 0 && Number(h.queued_requests || 0) === 0) break;
      await sleep(500);
    }
    const initHealth = await fetchHealth(opts.baseUrl);
    if (initHealth.profile !== opts.profile) {
      const targetKv = opts.profile === 'fidelity' ? 'fp8-tiered' : 'fp4-vram';
      await fetch(`${opts.baseUrl}/api/config/profile`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ profile: opts.profile, kv_mode: targetKv }),
      });
    }

    await cdp.send('Page.navigate', { url: `${opts.baseUrl}/` });

    // H1: LIVE SSE / 实时连接 + 0/4 idle slots + idle 0.0 tok/s + GPU cards + zero Demo remnants
    await runCase('H1_live_sse_telemetry_idle', async () => {
      const connLabel = await cdp.waitFor(
        `(() => {
          const el = document.querySelector('#conn-label, [data-ref="connLabel"], .conn-pill');
          const t = (el?.textContent || '').trim();
          return /LIVE SSE|实时连接/i.test(t) ? t : null;
        })()`,
        10000,
        200,
        'LIVE SSE / 实时连接 status'
      );
      await sleep(600);
      const diag = await cdp.eval(`(() => {
        const body = document.body.innerText || '';
        const slots = (document.querySelector('#tel-batch-slots')?.textContent || body).trim();
        const tpsEl = document.querySelector('#tel-tps, [data-ref="decodeTps"], .metric-big');
        const tpsText = (tpsEl?.textContent || '').trim();
        const hasIdleHint = /待机|idle/i.test(body);
        const hasGpu0 = /GPU\\s*0/i.test(body);
        const hasGpu1 = /GPU\\s*1/i.test(body);
        const hasNaN = /\\bNaN\\b|\\bundefined\\b/.test(body);
        const hasDemo = /DEMO PREVIEW/i.test(body);
        return { slots, tpsText, hasIdleHint, hasGpu0, hasGpu1, hasNaN, hasDemo, title: document.title };
      })()`);
      if (!diag.hasGpu0 || !diag.hasGpu1) throw new Error(`Missing GPU0/GPU1 telemetry cards: ${JSON.stringify(diag)}`);
      if (diag.hasNaN) throw new Error(`Rendered NaN/undefined in telemetry UI`);
      if (diag.hasDemo) throw new Error(`DEMO PREVIEW remnant still visible in live UI`);
      if (!/0\s*\/\s*\d+/.test(diag.slots)) throw new Error(`Expected 0 / N idle slots, saw: ${diag.slots}`);
      if (diag.tpsText && !/^0(\.0)?$/.test(diag.tpsText.replace(/[^\d.]/g, ''))) {
        throw new Error(`Expected idle Decode TPS = 0.0 tok/s, saw: ${diag.tpsText}`);
      }
      const shot = path.join(opts.outDir, 'webui_h1_telemetry.png');
      await cdp.screenshot(shot);
      screenshots.push({ path: shot, caption: `Live WebUI Telemetry IDLE 0/4 slots (${opts.profile})` });
      return `conn=${connLabel}, slots=${diag.slots.slice(0, 32)}, idle_tps=${diag.tpsText || '0.0'}, idleHint=${diag.hasIdleHint}, GPU0+GPU1 OK`;
    });

    // H2: Interactive Playground Text Chat
    await runCase('H2_playground_text_chat', async () => {
      await cdp.eval(`(() => {
        const tab = document.querySelector('#tab-playground');
        if (!tab) throw new Error('Missing #tab-playground');
        tab.click();
        const toolsChk = document.querySelector('#ctrl-tools-toggle');
        if (toolsChk && toolsChk.checked) {
          toolsChk.click();
        }
        return true;
      })()`);
      await sleep(300);

      await cdp.eval(`(() => {
        const ta = document.querySelector('#pg-input');
        const form = document.querySelector('#pg-form');
        if (!ta || !form) throw new Error('Missing #pg-input or #pg-form');
        ta.value = 'Reply with ONLY the exact word: PONG';
        ta.dispatchEvent(new Event('input', { bubbles: true }));
        form.requestSubmit();
        return true;
      })()`);

      const answer = await cdp.waitFor(
        `(() => {
          const btn = document.querySelector('#pg-send-btn');
          const msgs = document.querySelectorAll('.chat-msg-assistant');
          if (!msgs.length) return null;
          const last = msgs[msgs.length - 1];
          const err = last.querySelector('[data-ref="errEl"]');
          if (err && !err.hidden && err.textContent.trim()) {
            throw new Error('Assistant UI error: ' + err.textContent.trim());
          }
          const streaming = btn && btn.disabled;
          const md = (last.querySelector('[data-ref="mdBody"]')?.textContent || '').trim();
          const metricsVisible = !last.querySelector('[data-ref="metricsBar"]')?.hidden;
          if (!streaming && md.length > 0 && metricsVisible) {
            return { text: md, metrics: last.querySelector('[data-ref="metricsBar"]')?.textContent?.trim() || '' };
          }
          return null;
        })()`,
        45000,
        250,
        'Playground text response completion'
      );
      if (!/pong/i.test(answer.text)) {
        throw new Error(`Expected PONG in Playground response, got: ${JSON.stringify(answer)}`);
      }
      return `UI answered ${JSON.stringify(answer.text.slice(0, 40))} (${answer.metrics.slice(0, 60)})`;
    });

    // H3: Playground Real Image Upload ("CODE 9427" PNG) -> verify UI displays "9427"
    await runCase('H3_playground_image_upload_ocr', async () => {
      // Clear chat for crisp screenshot
      await cdp.eval(`document.querySelector('#pg-clear-btn')?.click();`);
      await sleep(250);

      const { root } = await cdp.send('DOM.getDocument', { depth: -1 });
      const { nodeId } = await cdp.send('DOM.querySelector', {
        nodeId: root.nodeId,
        selector: '#pg-image-file',
      });
      if (!nodeId) throw new Error('Missing #pg-image-file input');

      await cdp.send('DOM.setFileInputFiles', {
        nodeId,
        files: [codePngPath],
      });

      // Wait for attachment thumbnail chip to render
      await cdp.waitFor(
        `(() => {
          const tray = document.querySelector('#pg-attachments');
          return tray && !tray.hidden && tray.querySelectorAll('.attachment-chip').length === 1;
        })()`,
        5000,
        150,
        'image attachment chip'
      );

      await cdp.eval(`(() => {
        const ta = document.querySelector('#pg-input');
        const form = document.querySelector('#pg-form');
        ta.value = 'Read the exact 4-digit code shown in this image. Reply concisely with the code.';
        ta.dispatchEvent(new Event('input', { bubbles: true }));
        form.requestSubmit();
        return true;
      })()`);

      const answer = await cdp.waitFor(
        `(() => {
          const btn = document.querySelector('#pg-send-btn');
          const msgs = document.querySelectorAll('.chat-msg-assistant');
          if (!msgs.length) return null;
          const last = msgs[msgs.length - 1];
          const err = last.querySelector('[data-ref="errEl"]');
          if (err && !err.hidden && err.textContent.trim()) {
            throw new Error('Vision UI error: ' + err.textContent.trim());
          }
          const streaming = btn && btn.disabled;
          const md = (last.querySelector('[data-ref="mdBody"]')?.textContent || '').trim();
          const metricsVisible = !last.querySelector('[data-ref="metricsBar"]')?.hidden;
          if (!streaming && md.length > 0 && metricsVisible) {
            return { text: md, metrics: last.querySelector('[data-ref="metricsBar"]')?.textContent?.trim() || '' };
          }
          return null;
        })()`,
        75000,
        300,
        'Playground vision response completion'
      );
      if (!answer.text.includes('9427')) {
        throw new Error(`WebUI Playground vision failed to read '9427'! Got: ${JSON.stringify(answer)}`);
      }
      const shot = path.join(opts.outDir, 'webui_h3_playground_vision.png');
      await cdp.screenshot(shot);
      screenshots.push({ path: shot, caption: 'Live Playground PNG upload reading CODE 9427' });
      return `UI uploaded PNG & displayed ${JSON.stringify(answer.text.slice(0, 50))} (${answer.metrics.slice(0, 60)})`;
    });

    // H4: Interactive SPEED <-> FIDELITY profile hot-switch (returns to opts.profile!)
    await runCase('H4_profile_switch_speed_fidelity', async () => {
      const first = opts.profile === 'fidelity' ? 'speed' : 'fidelity';
      const back = opts.profile === 'fidelity' ? 'fidelity' : 'speed';

      await cdp.eval(`document.querySelector('#btn-profile-${first}')?.click();`);
      await cdp.waitFor(
        `(() => {
          const b = document.querySelector('#btn-profile-${first}');
          return b && !b.disabled && b.getAttribute('aria-pressed') === 'true';
        })()`,
        25000,
        250,
        `${first} profile button active`
      );
      const h1 = await fetchHealth(opts.baseUrl);
      if (h1.profile !== first) throw new Error(`Expected backend profile=${first}, got ${h1.profile}`);

      await cdp.eval(`document.querySelector('#btn-profile-${back}')?.click();`);
      await cdp.waitFor(
        `(() => {
          const b = document.querySelector('#btn-profile-${back}');
          return b && !b.disabled && b.getAttribute('aria-pressed') === 'true';
        })()`,
        25000,
        250,
        `${back} profile button active`
      );
      const h2 = await fetchHealth(opts.baseUrl);
      if (h2.profile !== back) throw new Error(`Expected backend profile=${back}, got ${h2.profile}`);
      return `UI switched ${back} -> ${first} -> ${back} (verified live /health)`;
    });

    // H5: Interactive CANCEL ALL / 中止全部 button under active 2-way load
    await runCase('H5_cancel_all_button_under_load', async () => {
      await cdp.eval(`document.querySelector('#tab-telemetry')?.click();`);
      await sleep(300);

      // Wait briefly if any unrelated session is active before triggering Cancel All
      for (let i = 0; i < 60; i += 1) {
        const hPre = await fetchHealth(opts.baseUrl);
        if (hPre.active_requests === 0 && hPre.queued_requests === 0) break;
        await sleep(500);
      }

      // Start 2 long streaming requests directly from Node to occupy 2 slots
      const ac = new AbortController();
      const bgReqs = [0, 1].map((idx) =>
        fetch(`${opts.baseUrl}/v1/chat/completions`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            model: initHealth.model || 'Qwen/Qwen4-35B-A3B',
            messages: [{ role: 'user', content: `Write a very long 2000-word treatise #${idx} on distributed systems.` }],
            max_tokens: 1500,
            enable_thinking: false,
            stream: true,
          }),
          signal: ac.signal,
        })
          .then((r) => r.text())
          .catch(() => '')
      );

      try {
        // Wait for UI to show active slots AND enabled CANCEL ALL / 中止全部 button
        const btnInfo = await cdp.waitFor(
          `(() => {
            const btn =
              document.querySelector('#btn-cancel-all, [data-action="cancel-all"]') ||
              Array.from(document.querySelectorAll('button')).find((b) =>
                /cancel\\s*all|中止全部/i.test(b.textContent || '')
              );
            const slots = (document.querySelector('#tel-batch-slots')?.textContent || '').trim();
            const active = /[1-9]\\d*\\s*\\/\\s*\\d+/.test(slots);
            if (btn && !btn.hidden && !btn.disabled && active) {
              return { label: btn.textContent.trim(), slots };
            }
            return null;
          })()`,
          15000,
          200,
          'active slots + enabled CANCEL ALL / 中止全部 button'
        );

        const shotBusy = path.join(opts.outDir, 'webui_h5_busy_before_cancel.png');
        await cdp.screenshot(shotBusy);
        screenshots.push({ path: shotBusy, caption: 'Live Telemetry under active load with Cancel All' });

        // Click the CANCEL ALL / 中止全部 button in the browser!
        await cdp.eval(`(() => {
          const btn =
            document.querySelector('#btn-cancel-all, [data-action="cancel-all"]') ||
            Array.from(document.querySelectorAll('button')).find((b) =>
              /cancel\\s*all|中止全部/i.test(b.textContent || '')
            );
          if (!btn) throw new Error('Cancel All button disappeared');
          btn.click();
          return true;
        })()`);

        // Wait for slots in UI and /health to drop back to 0 / N!
        await cdp.waitFor(
          `(() => {
            const slots = (document.querySelector('#tel-batch-slots')?.textContent || '').trim();
            return /0\\s*\\/\\s*\\d+/.test(slots) ? slots : null;
          })()`,
          6000,
          200,
          '0 / N SLOTS after Cancel All click'
        );

        const hAfter = await fetchHealth(opts.baseUrl);
        if (hAfter.active_requests !== 0 || hAfter.queued_requests !== 0) {
          throw new Error(`Expected 0 active/queued after UI cancel-all, got ${JSON.stringify(hAfter)}`);
        }

        const shotIdle = path.join(opts.outDir, 'webui_h5_after_cancel.png');
        await cdp.screenshot(shotIdle);
        screenshots.push({ path: shotIdle, caption: `Live Telemetry 0/${hAfter.max_batch_size || 16} slots cleanly after Cancel All` });
        return `Clicked ${JSON.stringify(btnInfo.label)} at ${btnInfo.slots} -> 0 / ${hAfter.max_batch_size || 16} SLOTS cleanly`;
      } finally {
        ac.abort();
        await Promise.allSettled(bgReqs);
      }
    });

    // H6: Zero Console / Page / Network Errors
    await runCase('H6_zero_browser_errors', async () => {
      if (consoleErrors.length || pageErrors.length || failedRequests.length) {
        throw new Error(
          `Browser errors detected! console=${JSON.stringify(consoleErrors)} page=${JSON.stringify(
            pageErrors
          )} network=${JSON.stringify(failedRequests)}`
        );
      }
      return '0 console errors, 0 page errors, 0 failed network requests';
    });
  } finally {
    cdp?.close();
    try {
      chrome.kill('SIGTERM');
    } catch {}
    await sleep(300);
    try {
      fs.rmSync(userDataDir, { recursive: true, force: true });
    } catch {}
  }

  const passed = outcomes.filter((o) => o.passed).length;
  const failed = outcomes.length - passed;
  console.log('\n' + '='.repeat(88));
  console.log(`SUITE H (WEBUI) REPORT: ${passed}/${outcomes.length} PASSED, ${failed} FAILED`);
  console.log('='.repeat(88));
  for (const s of screenshots) {
    console.log(`Screenshot: ${s.path} | ${s.caption}`);
  }

  if (opts.jsonOut) {
    fs.mkdirSync(path.dirname(opts.jsonOut), { recursive: true });
    fs.writeFileSync(
      opts.jsonOut,
      JSON.stringify(
        {
          base_url: opts.baseUrl,
          passed,
          failed,
          total: outcomes.length,
          outcomes,
          screenshots,
          console_errors: consoleErrors,
          page_errors: pageErrors,
          failed_requests: failedRequests,
        },
        null,
        2
      )
    );
  }

  process.exit(failed === 0 ? 0 : 1);
}

main().catch((err) => {
  console.error('Fatal WebUI E2E error:', err);
  process.exit(1);
});
