// Small dependency-free SVG charts. Each chart has a <title>, an aria-label and a "show data" table
// so the numbers are accessible without the graphic.
import { useState } from "react";
import type { Series } from "../types";

const COLORS = ["var(--s0)", "var(--s1)", "var(--s2)", "var(--s3)", "var(--s4)"];

function DataTable({ head, rows }: { head: string[]; rows: (string | number | null)[][] }) {
  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>{head.map((h) => <th key={h}>{h}</th>)}</tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i}>{r.map((c, j) => <td key={j}>{c === null ? "–" : c}</td>)}</tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function LineChart({ title, series, xlabel, ylabel }: { title: string; series: Record<string, Series>; xlabel: string; ylabel: string }) {
  const [table, setTable] = useState(false);
  const names = Object.keys(series).filter((k) => series[k].length);
  const pts = names.flatMap((n) => series[n]);
  if (!pts.length) return <div className="pending">No data yet for “{title}”.</div>;
  const W = 640, H = 260, L = 56, R = 12, T = 12, B = 40;
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs);
  const pad = (Math.max(...ys) - Math.min(...ys)) * 0.08 || 0.1;
  const y0 = Math.min(...ys) - pad, y1 = Math.max(...ys) + pad;
  const sx = (x: number) => L + ((x - x0) / (x1 - x0 || 1)) * (W - L - R);
  const sy = (y: number) => T + (H - T - B) - ((y - y0) / (y1 - y0 || 1)) * (H - T - B);
  const ticks = Array.from({ length: 5 }, (_, i) => y0 + ((y1 - y0) * i) / 4);
  return (
    <figure className="chart">
      <figcaption>
        <strong>{title}</strong>
        <button className="link" onClick={() => setTable(!table)}>{table ? "show chart" : "show data"}</button>
      </figcaption>
      {table ? (
        <DataTable head={["series", xlabel, ylabel]} rows={names.flatMap((n) => series[n].map(([x, y]) => [n, x, +y.toFixed(4)]))} />
      ) : (
        <>
          <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${title}: line chart of ${ylabel} by ${xlabel}`}>
            <title>{title}</title>
            {ticks.map((t) => (
              <g key={t}>
                <line x1={L} x2={W - R} y1={sy(t)} y2={sy(t)} className="grid" />
                <text x={L - 6} y={sy(t) + 4} textAnchor="end" className="tick">{t.toPrecision(3)}</text>
              </g>
            ))}
            <text x={(L + W - R) / 2} y={H - 6} textAnchor="middle" className="tick">{xlabel}</text>
            <text x={L} y={H - 22} className="tick">{x0}</text>
            <text x={W - R} y={H - 22} textAnchor="end" className="tick">{x1}</text>
            {names.map((n, i) => (
              <path key={n} d={[...series[n]].sort((a, b) => a[0] - b[0]).map(([x, y], j) => `${j ? "L" : "M"}${sx(x).toFixed(1)},${sy(y).toFixed(1)}`).join(" ")} fill="none" stroke={COLORS[i % COLORS.length]} strokeWidth={2} />
            ))}
          </svg>
          <div className="legend">
            {names.map((n, i) => (
              <span key={n} className="legend-item"><span className="swatch" style={{ background: COLORS[i % COLORS.length] }} />{n}</span>
            ))}
          </div>
        </>
      )}
    </figure>
  );
}

export interface Bar {
  label: string;
  value: number | null;
  lo?: number | null;
  hi?: number | null;
  note?: string;
  pending?: boolean;
}

export function BarChart({ title, bars, pct = true, max }: { title: string; bars: Bar[]; pct?: boolean; max?: number }) {
  const [table, setTable] = useState(false);
  const top = max ?? Math.max(...bars.map((b) => b.hi ?? b.value ?? 0), 0.0001) * 1.1;
  const fmt = (v: number | null | undefined) => (v === null || v === undefined ? "–" : pct ? `${(v * 100).toFixed(1)}%` : v.toPrecision(3));
  return (
    <figure className="chart">
      <figcaption>
        <strong>{title}</strong>
        <button className="link" onClick={() => setTable(!table)}>{table ? "show chart" : "show data"}</button>
      </figcaption>
      {table ? (
        <DataTable head={["", "value", "95% CI low", "95% CI high", "note"]} rows={bars.map((b) => [b.label, fmt(b.value), fmt(b.lo), fmt(b.hi), b.pending ? "pending" : b.note ?? ""])} />
      ) : (
        <div className="hbars" role="img" aria-label={`${title}: ${bars.map((b) => `${b.label} ${b.pending ? "pending" : fmt(b.value)}`).join(", ")}`}>
          {bars.map((b, i) => (
            <div className="hbar-row" key={b.label}>
              <span className="hbar-label">{b.label}</span>
              {b.pending || b.value === null ? (
                <span className="hbar-pending">pending GPU run</span>
              ) : (
                <>
                  <span className="hbar-track">
                    <span className="hbar" style={{ width: `${(b.value / top) * 100}%`, background: COLORS[i % COLORS.length] }} />
                    {b.lo !== undefined && b.lo !== null && b.hi !== undefined && b.hi !== null && (
                      <span className="hbar-ci" style={{ left: `${(b.lo / top) * 100}%`, width: `${((b.hi - b.lo) / top) * 100}%` }} title={`95% CI ${fmt(b.lo)}–${fmt(b.hi)}`} />
                    )}
                  </span>
                  <span className="hbar-value">
                    <strong>{fmt(b.value)}</strong>
                    {b.lo != null && b.hi != null && <span className="muted"> {fmt(b.lo)}–{fmt(b.hi)}</span>}
                  </span>
                </>
              )}
            </div>
          ))}
        </div>
      )}
    </figure>
  );
}
