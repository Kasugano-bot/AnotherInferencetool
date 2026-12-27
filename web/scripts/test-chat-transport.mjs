import assert from 'node:assert/strict';
import { test } from 'node:test';
import { gunzipSync } from 'node:zlib';
import { postChat } from '../src/chatTransport.ts';

const signal = new AbortController().signal;
const chinese = JSON.stringify({ content: '双卡推理 🗂️\n'.repeat(18000) });

function intercept(t, handler = () => new Response('ok')) {
  const calls = [];
  t.mock.method(globalThis, 'fetch', async (url, init) => {
    assert.equal(url, '/v1/chat/completions');
    assert.equal(init.method, 'POST');
    assert.equal(init.headers['Content-Type'], 'application/json');
    const gzip = init.headers['Content-Encoding'] === 'gzip';
    const json = gzip ? gunzipSync(Buffer.from(init.body)).toString('utf8') : init.body;
    calls.push({ gzip, json });
    return handler(init, calls.length);
  });
  return calls;
}

test('use UTF-8 byte lengths, preserve JSON and skip media and oversized bodies', async (t) => {
  const calls = intercept(t);
  for (const [json, media, gzip] of [
    ['{"content":"短"}', false, false],
    [' '.repeat(256 * 1024 - 3) + '{}', false, false],
    [' '.repeat(256 * 1024 - 2) + '{}', false, true],
    [chinese, false, true],
    [chinese, true, false],
    [' '.repeat(4 * 1024 * 1024) + '{}', false, false],
  ]) {
    await postChat(json, media, signal);
    assert.deepEqual(calls.pop(), { gzip, json });
  }
  assert.equal(calls.length, 0);
});

test('an absent or failing encoder sends JSON once', async (t) => {
  const calls = intercept(t);
  const original = globalThis.CompressionStream;
  t.after(() => { globalThis.CompressionStream = original; });
  for (const encoder of [undefined, class { constructor() { throw Error('unavailable'); } }]) {
    globalThis.CompressionStream = encoder;
    await postChat(chinese, false, signal);
  }
  assert.deepEqual(calls, Array(2).fill({ gzip: false, json: chinese }));
});

test('aborting before or during compression never submits generation', async (t) => {
  const calls = intercept(t);
  const ac = new AbortController();
  const pending = postChat(chinese, false, ac.signal);
  ac.abort();
  await assert.rejects(pending, { name: 'AbortError' });
  await assert.rejects(postChat(chinese, false, ac.signal), { name: 'AbortError' });
  assert.equal(calls.length, 0);
});

test('no replay after HTTP errors or an interrupted connection', async (t) => {
  const statuses = [400, 413, 429, 500, 503];
  const calls = intercept(t, (_, n) => {
    if (n > statuses.length) throw Error('disconnected');
    return new Response(null, { status: statuses[n - 1] });
  });
  for (const status of statuses) assert.equal((await postChat(chinese, false, signal)).status, status);
  await assert.rejects(postChat(chinese, false, signal), /disconnected/);
  assert.equal(calls.length, statuses.length + 1);
  assert.ok(calls.every(c => c.gzip));
});

test('415 disables compression for this page and replays plain JSON once', async (t) => {
  const { postChat: send } = await import('../src/chatTransport.ts?no-zlib');
  const calls = intercept(t, (_, n) => new Response('result', { status: n === 1 ? 415 : 200 }));
  for (let n = 0; n < 2; ++n) assert.equal(await (await send(chinese, false, signal)).text(), 'result');
  assert.deepEqual(calls.map(c => c.gzip), [true, false, false]);
  assert.ok(calls.every(c => c.json === chinese));
});

test('cancellation also stops a pending 415 fallback', async (t) => {
  const { postChat: send } = await import('../src/chatTransport.ts?cancel');
  const ac = new AbortController();
  const calls = intercept(t, () => {
    ac.abort();
    return new Response(null, { status: 415 });
  });
  await assert.rejects(send(chinese, false, ac.signal), { name: 'AbortError' });
  assert.equal(calls.length, 1);
});
