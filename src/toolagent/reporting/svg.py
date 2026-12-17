"""Dependency-free SVG charts for reports (line charts and bar charts with confidence intervals).

Charts are deliberately plain: labeled axes, a legend, direct value labels, colorblind-safe palette.
"""

from __future__ import annotations

from html import escape

PALETTE = ["#3366cc", "#e07b00", "#2a9d5c", "#b8338a", "#7a5cc4", "#888888"]


def _ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    if hi <= lo:
        hi = lo + 1
    step = (hi - lo) / n
    return [lo + i * step for i in range(n + 1)]


def line_chart(
    series: dict[str, list[tuple[float, float]]],
    title: str,
    xlabel: str,
    ylabel: str,
    width: int = 640,
    height: int = 340,
) -> str:
    pts = [p for s in series.values() for p in s]
    if not pts:
        return ""
    x0, x1 = min(p[0] for p in pts), max(p[0] for p in pts)
    y0, y1 = min(p[1] for p in pts), max(p[1] for p in pts)
    pad = (y1 - y0) * 0.08 or 0.1
    y0, y1 = y0 - pad, y1 + pad
    L, R, T, B = 64, 150, 36, 46
    W, H = width - L - R, height - T - B

    def sx(x: float) -> float:
        return L + (x - x0) / ((x1 - x0) or 1) * W

    def sy(y: float) -> float:
        return T + H - (y - y0) / ((y1 - y0) or 1) * H

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" font-family="system-ui,sans-serif" font-size="12">'
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>'
    ]
    out.append(f'<text x="{L}" y="20" font-size="14" font-weight="600">{escape(title)}</text>')
    for t in _ticks(y0, y1):
        out.append(f'<line x1="{L}" x2="{L + W}" y1="{sy(t):.1f}" y2="{sy(t):.1f}" stroke="#ddd"/>')
        out.append(f'<text x="{L - 6}" y="{sy(t) + 4:.1f}" text-anchor="end" fill="#555">{t:.3g}</text>')
    for t in _ticks(x0, x1):
        out.append(f'<text x="{sx(t):.1f}" y="{T + H + 16}" text-anchor="middle" fill="#555">{t:.0f}</text>')
    out.append(f'<text x="{L + W / 2}" y="{height - 8}" text-anchor="middle">{escape(xlabel)}</text>')
    out.append(
        f'<text transform="translate(14 {T + H / 2}) rotate(-90)" text-anchor="middle">{escape(ylabel)}</text>'
    )
    for i, (name, s) in enumerate(series.items()):
        c = PALETTE[i % len(PALETTE)]
        d = " ".join(f"{'M' if j == 0 else 'L'}{sx(x):.1f},{sy(y):.1f}" for j, (x, y) in enumerate(sorted(s)))
        out.append(f'<path d="{d}" fill="none" stroke="{c}" stroke-width="2"/>')
        out.append(
            f'<rect x="{L + W + 12}" y="{T + 18 * i}" width="12" height="3" fill="{c}"/><text x="{L + W + 30}" y="{T + 18 * i + 5}">{escape(name)}</text>'
        )
    out.append("</svg>")
    return "\n".join(out)


def bar_chart(
    bars: list[tuple[str, float, float | None, float | None]],
    title: str,
    ylabel: str,
    ymax: float | None = None,
    width: int = 640,
    height: int = 340,
    pct: bool = True,
) -> str:
    """bars: (label, value, ci_lo, ci_hi)."""
    if not bars:
        return ""
    L, R, T, B = 64, 20, 36, 70
    W, H = width - L - R, height - T - B
    top = ymax if ymax is not None else max((b[3] if b[3] is not None else b[1]) for b in bars) * 1.15 or 1
    bw = W / len(bars) * 0.6

    def sy(y: float) -> float:
        return T + H - y / top * H

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" font-family="system-ui,sans-serif" font-size="12">'
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>'
    ]
    out.append(f'<text x="{L}" y="20" font-size="14" font-weight="600">{escape(title)}</text>')
    for t in _ticks(0, top):
        out.append(f'<line x1="{L}" x2="{L + W}" y1="{sy(t):.1f}" y2="{sy(t):.1f}" stroke="#ddd"/>')
        out.append(
            f'<text x="{L - 6}" y="{sy(t) + 4:.1f}" text-anchor="end" fill="#555">{t * 100:.0f}%</text>'
            if pct
            else f'<text x="{L - 6}" y="{sy(t) + 4:.1f}" text-anchor="end" fill="#555">{t:.3g}</text>'
        )
    out.append(
        f'<text transform="translate(14 {T + H / 2}) rotate(-90)" text-anchor="middle">{escape(ylabel)}</text>'
    )
    for i, (label, v, lo, hi) in enumerate(bars):
        cx = L + (i + 0.5) * W / len(bars)
        c = PALETTE[i % len(PALETTE)]
        out.append(
            f'<rect x="{cx - bw / 2:.1f}" y="{sy(v):.1f}" width="{bw:.1f}" height="{T + H - sy(v):.1f}" fill="{c}" opacity="0.85"/>'
        )
        if lo is not None and hi is not None:
            out.append(
                f'<line x1="{cx:.1f}" x2="{cx:.1f}" y1="{sy(lo):.1f}" y2="{sy(hi):.1f}" stroke="#222" stroke-width="1.5"/>'
            )
            for yy in (lo, hi):
                out.append(
                    f'<line x1="{cx - 6:.1f}" x2="{cx + 6:.1f}" y1="{sy(yy):.1f}" y2="{sy(yy):.1f}" stroke="#222" stroke-width="1.5"/>'
                )
        txt = f"{v * 100:.1f}%" if pct else f"{v:.3g}"
        out.append(
            f'<text x="{cx:.1f}" y="{sy(hi if hi is not None else v) - 6:.1f}" text-anchor="middle" font-weight="600">{txt}</text>'
        )
        out.append(f'<text x="{cx:.1f}" y="{T + H + 16}" text-anchor="middle">{escape(label)}</text>')
    out.append("</svg>")
    return "\n".join(out)
