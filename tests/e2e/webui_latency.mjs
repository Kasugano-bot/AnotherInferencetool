#!/usr/bin/env node
// Exercise two built Playgrounds against the same real engine, without changing
// its profile, stopping other requests, or sending the test corpus off-site.
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { once } from 'node:events';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { CdpClient, fetchHealth, findChrome, getFreePort, sleep } from './webui_chrome.mjs';

const [target, before, fixtures, after = fileURLToPath(new URL('../../web/dist', import.meta.url))] =
  process.argv.slice(2);
if (!target || !before || !fixtures) {
  throw Error('Usage: node webui_latency.mjs http://HOST:PORT BASE_DIST (FIXTURES [NEW_DIST] | --navigation)');
}
const navigation = fixtures === '--navigation';
const endpoint = new URL(target);
assert.equal(endpoint.protocol, 'http:');
assert.equal(endpoint.origin, target, 'pass the AIT HTTP origin without a path');
const sha = (value) => createHash('sha256').update(value).digest('hex');
const referenceDir = fileURLToPath(new URL('../../docs/benchmarks/dual-3060/round4-reuse', import.meta.url));
const read = (dir, name) => fs.readFileSync(path.join(dir, name), 'utf8');

function parseStream(chunks) {
  let done = false, text = '', finish, usage, metrics;
  for (const line of Buffer.concat(chunks).toString('utf8').split('\n')) {
    if (!line.startsWith('data:')) continue;
    const data = line.slice(5).trim();
    if (data === '[DONE]') {
      done = true;
      continue;
    }
    const event = JSON.parse(data);
    assert.ok(!event.error);
    const choice = event.choices?.[0];
    text += choice?.delta?.content ?? '';
    if (choice?.finish_reason) finish = choice.finish_reason;
    if (event.usage) {
      usage = event.usage;
      metrics = event.ait_metrics;
    }
  }
  assert.ok(done && finish === 'length' && usage?.completion_tokens === 64);
  assert.equal(metrics.mtp_accept_rate, 0);
  return {
    text, finish, done, generated: usage.completion_tokens, prompt_tokens: usage.prompt_tokens,
    cached: usage.prompt_cache_hit_tokens, ttft_ms: metrics.ttft_ms, decode_tps: metrics.decode_tps,
  };
}

// Same loopback origin for both builds. Forward only telemetry and text chat.
// Record SSE bytes at the relay so the page's rendering path is unmodified.
async function relay(state) {
  const server = http.createServer((req, res) => {
    const route = req.url.split('?')[0];
    const host = '127.0.0.1:' + server.address().port;
    if (req.headers.host !== host) return res.writeHead(403).end();
    const chat = route === '/v1/chat/completions' && req.method === 'POST' &&
      req.headers.origin === 'http://' + host;
    const stats = ['/api/telemetry', '/api/telemetry/stream', '/health'].includes(route);
    if (chat || (stats && req.method === 'GET')) {
      if (route === '/api/telemetry/stream') {
        ++state.streams;
        state.peak = Math.max(state.peak, state.streams);
        res.on('close', () => { --state.streams; });
      }
      const headers = {};
      for (const key of ['accept', 'content-encoding', 'content-type', 'content-length']) {
        if (req.headers[key]) headers[key] = req.headers[key];
      }
      const upstream = http.request(new URL(route, endpoint), { method: req.method, headers }, (r) => {
        if (chat) {
          const chunks = [];
          state.chats.push({
            bytes: Number(headers['content-length']), gzip: headers['content-encoding'] === 'gzip',
            status: r.statusCode, chunks,
          });
          r.on('data', chunk => chunks.push(chunk));
        }
        res.writeHead(r.statusCode, { 'content-type': r.headers['content-type'] });
        r.pipe(res);
      });
      upstream.on('error', () => res.destroy());
      res.on('close', () => upstream.destroy());
      req.pipe(upstream);
      return;
    }
    const file = route === '/' ? '/index.html' : route;
    if (!/^\/(?:index\.html|assets\/[A-Za-z0-9_-]+\.(?:js|css))$/.test(file) ||
        !fs.existsSync(state.dir + file)) return res.writeHead(404).end();
    const mime = file.endsWith('.html') ? 'text/html' : file.endsWith('.js') ? 'text/javascript' : 'text/css';
    res.writeHead(200, { 'content-type': mime, 'cache-control': 'no-store' });
    fs.createReadStream(state.dir + file).pipe(res);
  });
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  return server;
}

// Executed in our isolated test page. Exclude page load and typing, but include
// submission, layout, JSON, optional compression, LAN, inference, and Markdown.
async function measure(prompt) {
  const byId = id => document.getElementById(id);
  for (const [id, value] of [['ctrl-temp', 0], ['ctrl-maxtok', 64], ['ctrl-sys-prompt', ''], ['pg-input', prompt]]) {
    const input = byId(id);
    input.value = value;
    input.dispatchEvent(new Event('input', { bubbles: true }));
  }
  if (byId('ctrl-mtp-toggle').checked) byId('ctrl-mtp-toggle').click();
  document.querySelector('[data-effort="off"]').click();
  await new Promise(resolve => setTimeout(resolve, 80));
  const stream = byId('pg-stream');
  const send = byId('pg-send-btn');
  return new Promise((resolve, reject) => {
    let first, frame, submit;
    const observer = new MutationObserver(() => {
      const el = stream.querySelector('.chat-msg-assistant');
      if (!el) return;
      const body = el.querySelector('[data-ref="mdBody"]');
      if (!first && body.textContent.trim()) {
        first = performance.now() - start;
        requestAnimationFrame(() => { frame = performance.now() - start; });
      }
      if (send.disabled) return;
      const end = performance.now() - start;
      observer.disconnect();
      clearTimeout(timeout);
      if (!el.querySelector('[data-ref="errEl"]').hidden) return reject(Error('Generation failed'));
      // Allow asynchronous sanitization and layout to finish after the SSE tail.
      setTimeout(() => {
        const full = stream.querySelector('.msg-user-text');
        const more = stream.querySelector('details.msg-long-input');
        const metrics = el.querySelector('[data-ref="metricsBar"]');
        if (more) more.open = true;
        resolve({
          submit_ms: submit, dom_ms: first, frame_ms: frame, end_ms: end,
          expanded: !!more && full.offsetHeight > 0, text_equal: full.textContent === prompt,
          first_metric: metrics.textContent.includes('正文到达'), metrics: !metrics.hidden,
          visible: body.offsetHeight > 0, rendered: body.textContent,
        });
      }, 60);
    });
    observer.observe(stream, { childList: true, subtree: true, characterData: true, attributes: true });
    observer.observe(send, { attributes: true, attributeFilter: ['disabled'] });
    const timeout = setTimeout(() => {
      observer.disconnect();
      reject(Error('No response within 150 seconds'));
    }, 150000);
    const start = performance.now();
    byId('pg-form').requestSubmit();
    submit = performance.now() - start;
  });
}

async function checkNavigation(cdp, origin, state) {
  for (let i = 0; i < 12; i++) {
    const start = performance.now();
    if (i === 10) await cdp.eval('history.back()');
    else if (i === 11) await cdp.eval('history.forward()');
    else await cdp.send('Page.navigate', { url: origin + '/?test=' + i });
    const page = i < 10 ? i : i - 2;
    await cdp.waitFor('location.search==="?test=' + page + '" && document.readyState==="complete"' +
      ' && document.getElementById("conn-label")?.textContent.includes("SSE")', 18000, 30);
    const result = await cdp.eval(`(async () => {
      const t = performance.now();
      const h = await (await fetch('/health')).json();
      return {health_ms: performance.now() - t, ready: h.ready,
        bundle: document.querySelector('script[type=module]').src.split('/').pop()};
    })()`);
    assert.ok(result.ready);
    await sleep(80);
    console.log(JSON.stringify({
      i, ...result, streams: state.streams, peak: state.peak, total_ms: performance.now() - start,
    }));
  }
}

async function run(cdp, origin, state) {
  const short = 'List the integers from 1 to 100, one per line, without skipping any.';
  let iteration = 0;
  for (const scenario of ['cold', 'hot', '131072', '262080']) {
    const length = Number(scenario) || 0;
    const fixed = length ? JSON.parse(read(fixtures, 'ledger-' + length + '.json')).prompt : short;
    const ref = length ? JSON.parse(read(referenceDir,
      'cold.' + (length === 131072 ? '128' : '256') + 'k.k0.jsonl').split('\n')[0]) : {};
    if (length) assert.equal(sha(fixed), ref.prompt_sha256);
    const hashes = new Map();
    for (let order = -2; order < 16; ++order) {
      // ABBA pairs. Cold requests rotate eight distinct prompts through four
      // slots, then visit each prompt on the other build in the second pass.
      const cold = scenario === 'cold';
      const abba = [0, 3].includes(order % 4);
      const baseline = order < 0 ? order === -2 : cold && order >= 8 ? !abba : abba;
      const idx = order < 0 ? -1 : cold ? order % 8 : Math.floor(order / 2);
      const prompt = cold ? 'Ticket ' + (673800 + order % 8) + '. ' + short : fixed;
      state.dir = baseline ? before : after;
      state.chats = [];
      const search = '?test=' + (++iteration);
      await cdp.send('Page.navigate', { url: origin + '/' + search });
      await cdp.waitFor('location.search===' + JSON.stringify(search) +
        ' && document.readyState==="complete" && !!document.getElementById("pg-input")');
      await cdp.eval('document.getElementById("tab-playground").click()');
      const bundle = await cdp.eval('document.querySelector("script[type=module]").src.split("/").pop()');
      assert.ok(read(state.dir, 'index.html').includes('assets/' + bundle));
      const h = await fetchHealth(target);
      assert.ok(h.ready && !h.active_requests && !h.queued_requests && h.profile === 'fidelity',
        'expected idle Fidelity server');
      const { rendered, ...ui } = await cdp.eval('(' + measure.toString() + ')(' + JSON.stringify(prompt) + ')');
      assert.equal(state.chats.length, 1);
      const [{ chunks, ...net }] = state.chats;
      assert.equal(net.status, 200);
      const { text, ...stream } = parseStream(chunks);
      const row = {
        scenario, order, idx, variant: baseline ? 'before' : 'after', bundle, ...ui, ...net, ...stream,
        raw_equal: rendered.replace(/\s+/g, '') === text.replace(/\s+/g, ''),
        sha256: sha(text), prompt_sha256: sha(prompt),
      };
      console.log(JSON.stringify(row));
      if (hashes.has(row.prompt_sha256)) assert.equal(row.sha256, hashes.get(row.prompt_sha256));
      hashes.set(row.prompt_sha256, row.sha256);
      if (length) {
        assert.equal(row.sha256, ref.sha256);
        assert.equal(row.prompt_tokens, length);
      }
      assert.ok(row.dom_ms && row.frame_ms && row.visible && row.text_equal && row.metrics && row.raw_equal);
      assert.equal(row.first_metric, !baseline);
      assert.equal(row.expanded, !!length && !baseline);
      assert.equal(row.gzip, row.expanded);
      if (order >= 0) assert.equal(row.cached, cold ? 0 : row.prompt_tokens);
    }
  }
}

const chromePath = findChrome();
const port = await getFreePort();
const state = { dir: before, chats: [], streams: 0, peak: 0 };
const server = await relay(state);
const profile = fs.mkdtempSync(path.join(os.tmpdir(), 'ait-web-latency-'));
const chrome = spawn(chromePath, [
  '--headless=new', '--no-first-run', '--no-default-browser-check', '--disable-gpu',
  // Keep this comparison independent of how many old pages the browser retains.
  ...(navigation ? [] : ['--disable-features=BackForwardCache']), '--window-size=1440,900',
  '--remote-debugging-port=' + port, '--user-data-dir=' + profile, 'about:blank',
], { stdio: 'ignore' });
let cdp;
try {
  for (let i = 0; i < 60 && !cdp; ++i) {
    await sleep(150);
    const res = await fetch('http://127.0.0.1:' + port + '/json/list').catch(() => null);
    const page = res?.ok && (await res.json()).find(tab => tab.type === 'page');
    if (page?.webSocketDebuggerUrl) cdp = new CdpClient(page.webSocketDebuggerUrl);
  }
  assert.ok(cdp, 'Chrome did not start');
  await cdp.connect();
  await cdp.send('Page.enable');
  await cdp.send('Runtime.enable');
  const origin = 'http://127.0.0.1:' + server.address().port;
  if (navigation) await checkNavigation(cdp, origin, state);
  else await run(cdp, origin, state);
} finally {
  cdp?.close();
  server.close();
  server.closeAllConnections();
  if (chrome.exitCode === null && !chrome.signalCode) {
    const exited = once(chrome, 'exit');
    chrome.kill('SIGTERM');
    await exited;
  }
  fs.rmSync(profile, { recursive: true, force: true });
}
