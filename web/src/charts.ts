import type { BenchmarkResult, TpsHistoryPoint } from './types';

export function renderTpsSparkline(
  svg: SVGSVGElement,
  points: TpsHistoryPoint[],
  compact = false
): { min: number; avg: number; peak: number } {
  const width = 440;
  const height = compact ? 68 : 92;
  const padL = 34;
  const padR = 8;
  const padT = 8;
  const padB = 16;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  if (points.length === 0) {
    svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
    svg.innerHTML = `
      <title>最近 60 秒解码吞吐趋势图</title>
      <text x="${width / 2}" y="${height / 2}" text-anchor="middle" fill="#8698b0" font-size="11">
        等待实时遥测采样…
      </text>
    `;
    return { min: 0, avg: 0, peak: 0 };
  }

  let peak = 0;
  let min = Number.POSITIVE_INFINITY;
  let sum = 0;
  for (const p of points) {
    if (p.decodeTps > peak) peak = p.decodeTps;
    if (p.decodeTps < min) min = p.decodeTps;
    sum += p.decodeTps;
  }
  const avg = sum / points.length;
  const maxY = Math.max(50, Math.ceil((peak * 1.15) / 50) * 50);
  const midY = Math.round(maxY / 2);

  const count = Math.max(2, points.length);
  const xFor = (i: number) => padL + (i / (count - 1)) * plotW;
  const yFor = (val: number) => padT + plotH - (Math.max(0, val) / maxY) * plotH;

  const decodeCoords = points.map((p, i) => [xFor(i), yFor(p.decodeTps)] as const);
  const rawCoords = points.map((p, i) => [xFor(i), yFor(p.rawTps)] as const);

  const toLinePath = (coords: ReadonlyArray<readonly [number, number]>) =>
    coords
      .map(([x, y], idx) => `${idx === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`)
      .join(' ');

  const decodeLine = toLinePath(decodeCoords);
  const rawLine = toLinePath(rawCoords);
  const firstX = decodeCoords[0][0].toFixed(1);
  const lastPoint = decodeCoords[decodeCoords.length - 1];
  const lastX = lastPoint[0].toFixed(1);
  const lastY = lastPoint[1].toFixed(1);
  const baselineY = (padT + plotH).toFixed(1);
  const areaPath = `${decodeLine} L${lastX},${baselineY} L${firstX},${baselineY} Z`;

  const gridMidY = yFor(midY).toFixed(1);
  const gridTopY = yFor(maxY).toFixed(1);

  svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
  svg.innerHTML = `
    <title>最近 60 秒实时生成速度 (Decode TPS) 趋势折线图</title>
    <defs>
      <linearGradient id="ait-tps-grad" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="#38bdf8" stop-opacity="0.32" />
        <stop offset="100%" stop-color="#38bdf8" stop-opacity="0.02" />
      </linearGradient>
    </defs>
    <g class="spark-grid">
      <line x1="${padL}" y1="${gridTopY}" x2="${width - padR}" y2="${gridTopY}" />
      <line x1="${padL}" y1="${gridMidY}" x2="${width - padR}" y2="${gridMidY}" />
      <line x1="${padL}" y1="${baselineY}" x2="${width - padR}" y2="${baselineY}" />
    </g>
    <g class="spark-axis">
      <text x="${padL - 5}" y="${Number(gridTopY) + 3}" text-anchor="end">${maxY}</text>
      <text x="${padL - 5}" y="${Number(gridMidY) + 3}" text-anchor="end">${midY}</text>
      <text x="${padL - 5}" y="${Number(baselineY) + 3}" text-anchor="end">0</text>
      <text x="${padL}" y="${height - 4}" text-anchor="start">-60秒</text>
      <text x="${(padL + plotW / 2).toFixed(1)}" y="${height - 4}" text-anchor="middle">-30秒</text>
      <text x="${width - padR}" y="${height - 4}" text-anchor="end">现在</text>
    </g>
    <path d="${areaPath}" fill="url(#ait-tps-grad)" />
    <path d="${rawLine}" fill="none" stroke="#8294ab" stroke-width="1.35" stroke-dasharray="4 3" />
    <path d="${decodeLine}" fill="none" stroke="#38bdf8" stroke-width="2.1" stroke-linejoin="round" stroke-linecap="round" />
    <circle cx="${lastX}" cy="${lastY}" r="3.4" fill="#38bdf8" stroke="#090c10" stroke-width="1.5" />
  `;

  return { min, avg, peak };
}

export function renderBenchmarkChart(svg: SVGSVGElement, results: BenchmarkResult[]): void {
  const completedWithDecode = results.filter(
    (r) => r.status === 'completed' && r.decode_tps > 0
  );
  const hasAnyCompleted = results.some((r) => r.status === 'completed');
  const width = 460;
  const height = 132;

  if (completedWithDecode.length === 0) {
    svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
    const emptyText = hasAnyCompleted
      ? '已完成项不含解码吞吐数据；运行解码或全量压测后将展示 MTP 对比图'
      : '运行单项或 4K / 32K / 256K 压测后，将在此展示实时 TPS 对比图';
    svg.innerHTML = `
      <title>性能压测吞吐对比图</title>
      <text x="${width / 2}" y="${height / 2}" text-anchor="middle" fill="#8698b0" font-size="11.5">
        ${emptyText}
      </text>
    `;
    return;
  }

  const slice = completedWithDecode.slice(-6);
  const padL = 38;
  const padR = 12;
  const padT = 16;
  const padB = 26;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const maxTps = Math.max(
    100,
    Math.ceil(
      (Math.max(...slice.map((r) => Math.max(r.decode_tps, r.raw_tps_no_mtp))) * 1.18) / 50
    ) * 50
  );

  const groupW = plotW / slice.length;
  const barW = Math.min(22, Math.max(10, groupW * 0.28));
  const gap = 4;

  const formatCtx = (n: number) => (n >= 1024 ? `${Math.round(n / 1024)}K` : `${n}`);

  const barsSvg = slice
    .map((r, idx) => {
      const cx = padL + idx * groupW + groupW / 2;
      const hMtp = (r.decode_tps / maxTps) * plotH;
      const hasRaw = r.raw_tps_no_mtp > 0;
      const hRaw = hasRaw ? (r.raw_tps_no_mtp / maxTps) * plotH : 0;
      const yMtp = padT + plotH - hMtp;
      const yRaw = padT + plotH - hRaw;
      const xRaw = cx - barW - gap / 2;
      const xMtp = hasRaw ? cx + gap / 2 : cx - barW / 2;
      const label =
        r.type === 'needle_256k'
          ? '256K 捞针'
          : r.type === 'vision'
            ? '视觉编码'
            : r.type === 'microbench'
              ? '底层微基准'
              : `${formatCtx(r.prompt_len)} ${r.type === 'prefill' ? '预填充' : '解码'}`;

      const rawRect = hasRaw
        ? `<rect x="${xRaw.toFixed(1)}" y="${yRaw.toFixed(1)}" width="${barW.toFixed(1)}" height="${Math.max(1, hRaw).toFixed(1)}" rx="2" fill="#4f6078" />`
        : '';

      return `
        <g>
          ${rawRect}
          <rect x="${xMtp.toFixed(1)}" y="${yMtp.toFixed(1)}" width="${barW.toFixed(1)}" height="${Math.max(1, hMtp).toFixed(1)}" rx="2" fill="#38bdf8" />
          <text x="${(xMtp + barW / 2).toFixed(1)}" y="${Math.max(11, yMtp - 4).toFixed(1)}" text-anchor="middle" fill="#e2e8f0" font-size="9.5" font-family="var(--font-mono)">${r.decode_tps.toFixed(0)}</text>
          <text x="${cx.toFixed(1)}" y="${height - 8}" text-anchor="middle" fill="#94a3b8" font-size="9.5">${label}</text>
        </g>
      `;
    })
    .join('');

  const midY = padT + plotH / 2;
  const baseY = padT + plotH;

  svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
  svg.innerHTML = `
    <title>性能压测开启 MTP 与原始基线解码速度对比</title>
    <g class="spark-grid">
      <line x1="${padL}" y1="${padT}" x2="${width - padR}" y2="${padT}" />
      <line x1="${padL}" y1="${midY.toFixed(1)}" x2="${width - padR}" y2="${midY.toFixed(1)}" />
      <line x1="${padL}" y1="${baseY}" x2="${width - padR}" y2="${baseY}" />
    </g>
    <g class="spark-axis">
      <text x="${padL - 5}" y="${padT + 3}" text-anchor="end">${maxTps}</text>
      <text x="${padL - 5}" y="${(midY + 3).toFixed(1)}" text-anchor="end">${Math.round(maxTps / 2)}</text>
      <text x="${padL - 5}" y="${baseY + 3}" text-anchor="end">0</text>
    </g>
    ${barsSvg}
  `;
}
