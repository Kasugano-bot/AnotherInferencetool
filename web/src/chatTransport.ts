// On the office LAN the browser saved time on 326 KB and 651 KB text requests.
// Keep ordinary chats and media uploads on the original fetch path.
const MIN_GZIP_BYTES = 256 * 1024;
const MAX_GZIP_BYTES = 4 * 1024 * 1024;
let acceptsGzip = true;

async function compressText(json: string): Promise<ArrayBuffer | null> {
  try {
    const raw = new Blob([json]);
    if (raw.size < MIN_GZIP_BYTES || raw.size > MAX_GZIP_BYTES) return null;
    const stream = raw.stream().pipeThrough(new CompressionStream('gzip'));
    const compressed = await new Response(stream).arrayBuffer();
    return compressed.byteLength < raw.size ? compressed : null;
  } catch {
    // Some WebViews lack streaming Blob support or a working gzip encoder.
    return null;
  }
}

export async function postChat(json: string, hasMedia: boolean, signal: AbortSignal): Promise<Response> {
  const url = '/v1/chat/completions';
  const headers = { 'Content-Type': 'application/json' };
  // A UTF-16 code unit takes at most three bytes in the UTF-8 JSON body.
  if (
    !hasMedia && acceptsGzip && !signal.aborted && typeof CompressionStream !== 'undefined' &&
    json.length * 3 >= MIN_GZIP_BYTES && json.length <= MAX_GZIP_BYTES
  ) {
    const body = await compressText(json);
    if (body) {
      signal.throwIfAborted?.();
      const response = await fetch(url, {
        method: 'POST',
        headers: { ...headers, 'Content-Encoding': 'gzip' },
        body,
        signal,
      });
      // Builds without zlib return 415 before inference starts. Never replay a
      // network failure or an error from a potentially running generation.
      if (response.status !== 415) return response;
      acceptsGzip = false;
      await response.body?.cancel().catch(() => {});
    }
  }
  signal.throwIfAborted?.();
  return fetch(url, { method: 'POST', headers, body: json, signal });
}
