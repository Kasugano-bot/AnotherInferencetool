type DomPurifyModule = typeof import('dompurify');

let domPurifyPromise: Promise<DomPurifyModule['default']> | null = null;

function loadDOMPurify(): Promise<DomPurifyModule['default']> {
  domPurifyPromise ??= import('dompurify').then((mod) => mod.default ?? (mod as unknown as DomPurifyModule['default']));
  return domPurifyPromise;
}

const ALLOWED_ELEMENTS = [
  'p',
  'br',
  'strong',
  'em',
  'code',
  'pre',
  'ul',
  'ol',
  'li',
  'blockquote',
  'h1',
  'h2',
  'h3',
  'h4',
  'a',
  'hr',
  'table',
  'thead',
  'tbody',
  'tr',
  'th',
  'td',
  'span',
  'div',
];

const ALLOWED_ATTRS = ['class', 'href', 'target', 'rel'];

function escapeHtml(text: string): string {
  return text
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function renderInline(raw: string): string {
  // Protect inline code spans first (supports single and multi-backtick spans like ```code```)
  const codeSpans: string[] = [];
  let text = raw.replace(/(`+)([^`]+?)\1/g, (_m, _ticks: string, code: string) => {
    const idx = codeSpans.push(`<code>${escapeHtml(code.trim())}</code>`) - 1;
    return `\u0000CODE${idx}\u0000`;
  });

  text = escapeHtml(text);

  // Safe links (http/https only)
  text = text.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, (_m, label: string, url: string) => {
    return `<a href="${url}" target="_blank" rel="noopener noreferrer">${label}</a>`;
  });

  // Bold and italic
  text = text.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  text = text.replace(/\*([^*]+)\*/g, '<em>$1</em>');

  // Restore inline code
  text = text.replace(/\u0000CODE(\d+)\u0000/g, (_m, idxStr: string) => codeSpans[Number(idxStr)] ?? '');
  return text;
}

interface FenceInfo {
  markerChar: '`' | '~';
  markerLen: number;
  lang: string;
}

function matchFenceOpen(line: string): FenceInfo | null {
  // CommonMark backtick fence: 3+ backticks, info string may contain spaces/commas/attrs
  // (e.g. ```rust,no_run), but MUST NOT contain another backtick (inline ```code``` stays paragraph).
  const bt = line.match(/^\s*(`{3,})([^`]*)$/);
  if (bt) {
    return {
      markerChar: '`',
      markerLen: bt[1].length,
      lang: bt[2].trim(),
    };
  }
  const tl = line.match(/^\s*(~{3,})(.*)$/);
  if (tl) {
    return {
      markerChar: '~',
      markerLen: tl[1].length,
      lang: tl[2].trim(),
    };
  }
  return null;
}

function isFenceClose(line: string, fence: FenceInfo): boolean {
  const trimmed = line.trim();
  if (trimmed.length < fence.markerLen) return false;
  for (let k = 0; k < trimmed.length; k += 1) {
    if (trimmed[k] !== fence.markerChar) return false;
  }
  return true;
}

export function markdownToHtml(md: string): string {
  if (!md) return '';
  const lines = md.replace(/\r\n/g, '\n').split('\n');
  const out: string[] = [];
  let i = 0;

  while (i < lines.length) {
    const startI = i;
    const line = lines[i];

    // Fenced code block (``` or ```` or ~~~ with arbitrary info strings like rust,no_run)
    const fence = matchFenceOpen(line);
    if (fence) {
      const lang = fence.lang ? escapeHtml(fence.lang) : 'text';
      const codeLines: string[] = [];
      i += 1;
      while (i < lines.length && !isFenceClose(lines[i], fence)) {
        codeLines.push(lines[i]);
        i += 1;
      }
      if (i < lines.length) i += 1; // skip closing fence if present
      out.push(
        `<div class="md-code-block"><div class="md-code-lang"><span>${lang}</span></div><pre><code>${escapeHtml(codeLines.join('\n'))}</code></pre></div>`
      );
      continue;
    }

    // Blank line
    if (!line.trim()) {
      i += 1;
      continue;
    }

    // Headings
    const headingMatch = line.match(/^(#{1,4})\s+(.+)$/);
    if (headingMatch) {
      const level = Math.min(4, headingMatch[1].length);
      out.push(`<h${level}>${renderInline(headingMatch[2].trim())}</h${level}>`);
      i += 1;
      continue;
    }

    // Horizontal rule
    if (/^(-{3,}|\*{3,})$/.test(line.trim())) {
      out.push('<hr>');
      i += 1;
      continue;
    }

    // Blockquote
    if (line.startsWith('>')) {
      const quoteLines: string[] = [];
      while (i < lines.length && lines[i].startsWith('>')) {
        quoteLines.push(lines[i].replace(/^>\s?/, ''));
        i += 1;
      }
      out.push(`<blockquote><p>${quoteLines.map(renderInline).join('<br>')}</p></blockquote>`);
      continue;
    }

    // Unordered list
    if (/^\s*[-*]\s+/.test(line)) {
      const items: string[] = [];
      while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) {
        items.push(`<li>${renderInline(lines[i].replace(/^\s*[-*]\s+/, ''))}</li>`);
        i += 1;
      }
      out.push(`<ul>${items.join('')}</ul>`);
      continue;
    }

    // Ordered list
    if (/^\s*\d+\.\s+/.test(line)) {
      const items: string[] = [];
      while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
        items.push(`<li>${renderInline(lines[i].replace(/^\s*\d+\.\s+/, ''))}</li>`);
        i += 1;
      }
      out.push(`<ol>${items.join('')}</ol>`);
      continue;
    }

    // Markdown table
    if (line.includes('|') && i + 1 < lines.length && /^\s*\|?[\s:-]+\|[\s|:-]*$/.test(lines[i + 1])) {
      const parseRow = (row: string) =>
        row
          .trim()
          .replace(/^\|/, '')
          .replace(/\|$/, '')
          .split('|')
          .map((cell) => cell.trim());

      const headers = parseRow(line);
      i += 2;
      const bodyRows: string[][] = [];
      while (i < lines.length && lines[i].includes('|') && lines[i].trim() !== '') {
        bodyRows.push(parseRow(lines[i]));
        i += 1;
      }
      const thead = `<thead><tr>${headers.map((h) => `<th>${renderInline(h)}</th>`).join('')}</tr></thead>`;
      const tbody = `<tbody>${bodyRows
        .map((r) => `<tr>${r.map((c) => `<td>${renderInline(c)}</td>`).join('')}</tr>`)
        .join('')}</tbody>`;
      out.push(`<div class="md-table-scroll"><table>${thead}${tbody}</table></div>`);
      continue;
    }

    // Paragraph (always consumes at least the current line so `i` strictly advances!)
    const paraLines: string[] = [];
    while (i < lines.length) {
      if (paraLines.length > 0) {
        const next = lines[i];
        if (
          next.trim() === '' ||
          matchFenceOpen(next) !== null ||
          /^(#{1,4})\s+(.+)$/.test(next) ||
          /^(-{3,}|\*{3,})$/.test(next.trim()) ||
          /^\s*[-*]\s+/.test(next) ||
          /^\s*\d+\.\s+/.test(next) ||
          next.startsWith('>')
        ) {
          break;
        }
      }
      paraLines.push(lines[i]);
      i += 1;
    }
    if (paraLines.length > 0) {
      out.push(`<p>${paraLines.map(renderInline).join('<br>')}</p>`);
    }
    // Hard progress invariant: impossible to loop infinitely on any input.
    if (i <= startI) {
      i = startI + 1;
    }
  }

  return out.join('');
}

interface SanitizerElement extends HTMLElement {
  setHTML?: (
    input: string,
    options?: { sanitizer?: { elements?: string[]; attributes?: string[] } }
  ) => void;
}

export async function safeRenderMarkdown(el: HTMLElement, markdown: string): Promise<void> {
  const html = markdownToHtml(markdown);
  const target = el as SanitizerElement;

  if (typeof target.setHTML === 'function') {
    try {
      target.setHTML(html, {
        sanitizer: {
          elements: ALLOWED_ELEMENTS,
          attributes: ALLOWED_ATTRS,
        },
      });
      return;
    } catch {
      // Fallback to DOMPurify below if browser exposes non-standard Sanitizer signature
    }
  }

  const DOMPurify = await loadDOMPurify();
  el.innerHTML = DOMPurify.sanitize(html, {
    ALLOWED_TAGS: [...ALLOWED_ELEMENTS, '#text'],
    ALLOWED_ATTR: ALLOWED_ATTRS,
    ALLOW_ARIA_ATTR: false,
    ALLOW_DATA_ATTR: false,
    KEEP_CONTENT: false,
  });
}
