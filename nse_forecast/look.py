"""The app's look beyond the theme file: the header band, which draws a stock's real past year and its forecast range, and its few lines of CSS."""
import base64, html
import numpy as np
import pandas as pd
import streamlit as st
import ui
from core import data, files

CSS = """<style>
.st-key-hero{container-type:inline-size}
.hero{position:relative;overflow:hidden;border-radius:1.4rem;background:linear-gradient(100deg,#083F40,#0C6262);color:#fff;min-height:236px;display:flex;align-items:center}
.hero img{position:absolute;right:0;top:0;width:56%;height:100%;max-width:none;object-fit:fill}
.hero .in{position:relative;padding:1.6rem 2rem;max-width:52%}
.hero .page{margin:0 0 .35rem;font-size:1rem;font-weight:600;color:#FFC45C}
.hero h1{margin:0;padding:0;color:#fff;font-size:clamp(1.7rem,4.2cqi,2.75rem);line-height:1.06;font-weight:800;letter-spacing:-.02em;text-wrap:balance}
.hero .sub{margin:.55rem 0 0;color:#D3EBE8;max-width:46ch;line-height:1.45}
.hero .facts{display:flex;flex-wrap:wrap;gap:.5rem 1.9rem;margin:1.15rem 0 0}
.hero dl,.hero dd,.hero dt{margin:0;padding:0}
.hero dt{font-size:.87rem;color:#BFE0DC;font-weight:500}
.hero dd{font-size:1.4rem;font-weight:700;color:#fff;font-variant-numeric:tabular-nums;line-height:1.25}
.hero .tag{position:absolute;font-size:.82rem;font-weight:600;color:#fff;bottom:.75rem}
@container (max-width:760px){.hero{display:block}.hero .in{max-width:none;padding:1.3rem 1.25rem 9.5rem}.hero img{width:100%;height:9rem;top:auto;bottom:0}.hero .tag{display:none}.hero dd{font-size:1.2rem}}
[data-testid="stMetricValue"]{font-variant-numeric:tabular-nums}
</style>"""

ABOUT = {"All stocks": "Forecast ranges for every modelled stock, side by side.", "Accuracy": "How the forecasts did against real prices, including where they fall short.",
         "Diary": "Forecasts written down before their date, then scored once against the real price.", "Assistant": "Ask about any stock, its accounts, its past or how the forecasts work."}


@st.cache_data
def art(ticker: str) -> tuple[str, float, float]:
    """(drawing, past year's change in %, yearly volatility in %). The line is the year to 30 October 2026, the fan the next six months' 80% range."""
    h = data.history(ticker)["Close"].dropna().iloc[-252:]; s = data.table("signals"); s = s[(s.Ticker == ticker) & (s.model == "Average of all") & (s.days <= 126)].sort_values("days")
    d, lo, mid, hi = (np.r_[a, b] for a, b in zip((0, *[h.iloc[-1]] * 3), (s.days, s.p10, s["median"], s.p90)))
    t = np.linspace(0, d[-1], 25); lo, mid, hi = (np.interp(np.sqrt(t), np.sqrt(d), v) for v in (lo, mid, hi))      # ranges widen with the square root of time
    a, b = min(h.min(), lo.min()), max(h.max(), hi.max()); W, H, cut = 1000, 400, 640; y = lambda v: 45 + (H - 100) * (1 - (np.asarray(v) - a) / (b - a or 1))
    pts = lambda x, v: " ".join(f"{p:.1f},{q:.1f}" for p, q in zip(x, y(v))); x, z = np.linspace(0, cut, len(h)), cut + (W - cut) * t / (d[-1] or 1)
    line = pts(x, h); inner = lambda v, k: mid + (v - mid) * k
    fan = "".join(f'<polygon points="{pts(z, inner(hi, k))} {pts(z[::-1], inner(lo, k)[::-1])}" fill="#FFB02E" fill-opacity="{o}"/>' for k, o in ((1, .26), (.53, .34))) if len(s) else ""
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" preserveAspectRatio="none"><defs><linearGradient id="f" x1="0" x2="1"><stop offset="0" stop-color="#fff" stop-opacity="0"/><stop offset=".45" stop-color="#fff"/></linearGradient>'
           f'<linearGradient id="g" x1="0" x2="1"><stop offset="0" stop-color="#7FE0D6" stop-opacity="0"/><stop offset=".6" stop-color="#7FE0D6" stop-opacity=".16"/><stop offset="1" stop-color="#7FE0D6" stop-opacity="0"/></linearGradient></defs>'
           f'<polygon points="0,{H} {line} {cut},{H}" fill="url(#g)"/><polyline points="{line}" fill="none" stroke="url(#f)" stroke-width="2.5" stroke-linejoin="round" vector-effect="non-scaling-stroke"/>{fan}'
           + (f'<polyline points="{pts(z, mid)}" fill="none" stroke="#FFB02E" stroke-width="3" vector-effect="non-scaling-stroke"/>' if fan else "") + "</svg>")
    svg = f'<img alt="" src="data:image/svg+xml;base64,{base64.b64encode(svg.encode()).decode()}">'      # Streamlit removes inline drawings
    return svg, 100 * (h.iloc[-1] / h.iloc[0] - 1), 100 * float(s.sigma.iloc[0]) if len(s) else float("nan")


def header(page: str) -> None:
    t = st.session_state.stock; co = data.companies().loc[t]; svg, year, vol = art(t); e = html.escape
    if page in ABOUT:
        body = f'<h1>{e(page)}</h1><p class="sub">{e(ABOUT[page])}</p>'; note = f"{t[:-3]}: past year and forecast range"
    else:
        lp = None if files.has(t) or st.session_state.get("anchor") == "30 Oct 2026" else ui.latest(t); p, d = lp if lp and lp[1] > data.CUTOFF else (float(co.Close), data.CUTOFF)
        facts = [(f"{pd.Timestamp(d):%d %b %Y}", ui.rs(p, 2)), ("Year to 30 Oct 2026", f"{year:+.1f}%")] + ([("Yearly volatility", f"{vol:.0f}%")] if vol == vol else [])
        body = (f'<p class="page">{e(page)}</p><h1>{e(co.Name.removesuffix(" Limited"))}</h1><p class="sub">{e(t[:-3])}{", " + e(co.Industry) if isinstance(co.Industry, str) and co.Industry else ""}</p>'
                f'<dl class="facts">{"".join(f"<div><dt>{e(k)}</dt><dd>{e(v)}</dd></div>" for k, v in facts)}</dl>'); note = "Past year"
    st.html(CSS)
    with st.container(key="hero"):
        st.html(f'<div class="hero">{svg}<div class="in">{body}</div><span class="tag" style="right:1.2rem">{"Next 6 months, 80% range" if page not in ABOUT else e(note)}</span></div>')
