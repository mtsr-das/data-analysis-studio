import React from "react";

function toNumber(v) {
  if (v === null || v === undefined || v === "") return NaN;
  return Number(String(v).replace(/,/g, ""));
}

export function HistogramChart({ rows, column, bins = 14 }) {
  const all = rows.map((r) => r[column]).filter((v) => v !== null && v !== undefined && String(v).trim() !== "");
  const vals = all.map(toNumber).filter((v) => Number.isFinite(v));
  const skipped = all.length - vals.length;
  if (vals.length === 0) return <p className="text-sm text-slate-400">No numeric values for {column}.</p>;
  const min = Math.min(...vals), max = Math.max(...vals);
  const span = max - min || 1;
  const step = span / bins;
  const counts = new Array(bins).fill(0);
  vals.forEach((v) => {
    const idx = Math.min(bins - 1, Math.floor((v - min) / step));
    counts[idx]++;
  });
  const maxC = Math.max(...counts, 1);
  const W = 560, H = 220, padL = 42, padB = 34, padT = 18, padR = 16;
  const innerW = W - padL - padR, innerH = H - padT - padB;
  const barW = innerW / bins;
  return (
    <div>
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto">
      <line x1={padL} y1={padT + innerH} x2={W - padR} y2={padT + innerH} stroke="#cbd5e1" />
      <line x1={padL} y1={padT} x2={padL} y2={padT + innerH} stroke="#cbd5e1" />
      {counts.map((c, i) => {
        const bh = (c / maxC) * innerH;
        const x = padL + i * barW + 1;
        const y = padT + innerH - bh;
        return (
          <g key={i}>
            <rect x={x} y={y} width={Math.max(1, barW - 2)} height={bh} rx={2} fill="#2563eb" fillOpacity={0.85}>
              <title>{`[${(min + i * step).toFixed(1)}, ${(min + (i + 1) * step).toFixed(1)}): ${c}`}</title>
            </rect>
          </g>
        );
      })}
      <text x={padL} y={H - 10} fontSize={10} fill="#64748b">{min.toFixed(1)}</text>
      <text x={padL + innerW / 2} y={H - 10} textAnchor="middle" fontSize={10} fill="#475569">{column} (n={vals.length})</text>
      <text x={W - padR} y={H - 10} textAnchor="end" fontSize={10} fill="#64748b">{max.toFixed(1)}</text>
      <text x={padL - 6} y={padT + 8} textAnchor="end" fontSize={10} fill="#64748b">{maxC}</text>
      <text x={padL - 6} y={padT + innerH} textAnchor="end" fontSize={10} fill="#64748b">0</text>
    </svg>
    {skipped > 0 && (
      <p className="text-[11px] text-amber-700 mt-1">
        {skipped} of {all.length} filled cells in this column are text, not numbers, and are not in the chart.
      </p>
    )}
    </div>
  );
}

export function BarCountChart({ rows, column, maxBars = 12 }) {
  const allLabels = new Set(rows.map((r) => (r[column] === null || r[column] === undefined || r[column] === "" ? "(Missing)" : String(r[column]))));
  const counts = {};
  rows.forEach((r) => {
    const k = r[column] === null || r[column] === undefined || r[column] === "" ? "(Missing)" : String(r[column]);
    counts[k] = (counts[k] || 0) + 1;
  });
  const items = Object.entries(counts).sort((a, b) => b[1] - a[1]).slice(0, maxBars);
  if (!items.length) return <p className="text-sm text-slate-400">No data.</p>;
  const maxC = Math.max(...items.map((x) => x[1]), 1);
  return (
    <div className="space-y-2">
      {allLabels.size > items.length && (
        <p className="text-[11px] text-amber-700">
          Showing the {items.length} most common of {allLabels.size} distinct values. The rest are not in this chart.
        </p>
      )}
      {items.map(([label, c]) => (
        <div key={label} className="flex items-center gap-3 text-xs">
          <div className="w-32 truncate text-right text-slate-600 font-medium" title={label}>{label}</div>
          <div className="flex-1 bg-slate-100 rounded h-5 overflow-hidden">
            <div className="bg-blue-600 h-full rounded transition-all" style={{ width: `${(c / maxC) * 100}%` }} />
          </div>
          <div className="w-16 text-slate-700 font-mono">{c} ({((c / rows.length) * 100).toFixed(1)}%)</div>
        </div>
      ))}
    </div>
  );
}

export function ScatterPlot({ rows, xCol, yCol, colorCol = null }) {
  const pts = rows
    .map((r) => ({ x: Number(r[xCol]), y: Number(r[yCol]), g: colorCol ? String(r[colorCol] ?? "NA") : "All" }))
    .filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y));
  if (pts.length < 2) return <p className="text-sm text-slate-400">Need at least 2 numeric pairs.</p>;
  const palette = ["#2563eb", "#dc2626", "#16a34a", "#d97706", "#7c3aed", "#0891b2"];
  const groups = [...new Set(pts.map((p) => p.g))].sort();
  const minX = Math.min(...pts.map((p) => p.x)), maxX = Math.max(...pts.map((p) => p.x));
  const minY = Math.min(...pts.map((p) => p.y)), maxY = Math.max(...pts.map((p) => p.y));
  const sx = maxX - minX || 1, sy = maxY - minY || 1;
  const W = 560, H = 260, padL = 48, padB = 34, padT = 16, padR = 16;
  const iw = W - padL - padR, ih = H - padT - padB;
  return (
    <div>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto">
        <line x1={padL} y1={padT + ih} x2={W - padR} y2={padT + ih} stroke="#cbd5e1" />
        <line x1={padL} y1={padT} x2={padL} y2={padT + ih} stroke="#cbd5e1" />
        {pts.slice(0, 800).map((p, i) => {
          const cx = padL + ((p.x - minX) / sx) * iw;
          const cy = padT + ih - ((p.y - minY) / sy) * ih;
          const col = palette[groups.indexOf(p.g) % palette.length];
          return (
            <circle key={i} cx={cx} cy={cy} r={3.5} fill={col} fillOpacity={0.65}>
              <title>{`${xCol}=${p.x}, ${yCol}=${p.y}${colorCol ? `, ${colorCol}=${p.g}` : ""}`}</title>
            </circle>
          );
        })}
        <text x={padL + iw / 2} y={H - 8} textAnchor="middle" fontSize={10} fill="#475569">{xCol}</text>
        <text x={14} y={padT + ih / 2} textAnchor="middle" fontSize={10} fill="#475569" transform={`rotate(-90 14 ${padT + ih / 2})`}>{yCol}</text>
        <text x={padL - 6} y={padT + 8} textAnchor="end" fontSize={9} fill="#64748b">{maxY.toFixed(1)}</text>
        <text x={padL - 6} y={padT + ih} textAnchor="end" fontSize={9} fill="#64748b">{minY.toFixed(1)}</text>
      </svg>
      {colorCol && groups.length <= 6 && (
        <div className="flex flex-wrap gap-3 mt-1 justify-center text-xs text-slate-600">
          {groups.map((g, i) => (
            <span key={g} className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: palette[i % palette.length] }} />
              {g}
            </span>
          ))}
        </div>
      )}
    </div>
  );
}

export function CorrelationHeatmap({ rows, numericCols }) {
  const cols = numericCols.slice(0, 10);
  if (cols.length < 2) return <p className="text-sm text-slate-400">Need at least 2 numeric variables.</p>;
  const corr = (a, b) => {
    const pairs = rows
      .map((r) => [Number(r[a]), Number(r[b])])
      .filter(([x, y]) => Number.isFinite(x) && Number.isFinite(y));
    if (pairs.length < 3) return 0;
    const mx = pairs.reduce((s, p) => s + p[0], 0) / pairs.length;
    const my = pairs.reduce((s, p) => s + p[1], 0) / pairs.length;
    let num = 0, dx2 = 0, dy2 = 0;
    for (const [x, y] of pairs) {
      const dx = x - mx, dy = y - my;
      num += dx * dy; dx2 += dx * dx; dy2 += dy * dy;
    }
    return dx2 > 0 && dy2 > 0 ? num / Math.sqrt(dx2 * dy2) : 0;
  };
  const colorFor = (v) => {
    const clamped = Math.max(-1, Math.min(1, v));
    if (clamped >= 0) {
      const alpha = 0.08 + clamped * 0.8;
      return `rgba(220, 38, 38, ${alpha.toFixed(2)})`;
    }
    const alpha = 0.08 + Math.abs(clamped) * 0.8;
    return `rgba(37, 99, 235, ${alpha.toFixed(2)})`;
  };
  return (
    <div className="overflow-x-auto">
      <table className="border-collapse text-[11px]">
        <thead>
          <tr>
            <th className="p-1" />
            {cols.map((c) => (
              <th key={c} className="p-1.5 font-medium text-slate-600 max-w-[72px] truncate" title={c}>{c}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {cols.map((rCol) => (
            <tr key={rCol}>
              <td className="pr-2 py-1 text-right font-medium text-slate-600 whitespace-nowrap">{rCol}</td>
              {cols.map((cCol) => {
                const v = rCol === cCol ? 1 : corr(rCol, cCol);
                return (
                  <td
                    key={cCol}
                    title={`${rCol} vs ${cCol}: r = ${v.toFixed(3)}`}
                    className="w-14 h-9 text-center font-mono border border-white"
                    style={{ backgroundColor: colorFor(v), color: Math.abs(v) > 0.55 ? "#fff" : "#1e293b" }}
                  >
                    {v.toFixed(2)}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
