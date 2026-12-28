"""
dashboard/splash.py — Reusable cinematic 3-second animated splash screen for TaxPulse.

Presentation-layer only: zero impact on T-GNN model, datasets, registry, or backend logic.
Plays ONCE per Streamlit session (guarded by `st.session_state["splash_shown"]`),
uses pure GPU-composited CSS keyframes + exact layered inline SVG geometry sampled
from the TaxPulse logo, respects `prefers-reduced-motion`, and scales fluidly.

IMPORTANT: Output HTML/CSS/SVG has ZERO blank lines and ZERO leading indentation so
Streamlit's CommonMark parser NEVER misinterprets indented lines as `<pre><code>` blocks.

To adjust total animation duration, change `SPLASH_DURATION_MS` (default: 3000).
All 7 animation phases scale proportionally.
"""

import streamlit as st

# ── Configuration Constant (change this single value to adjust duration) ──────
SPLASH_DURATION_MS = 3000

# Exact brand colors sampled from the official TaxPulse logo
NAVY = "#102248"
ELECTRIC_BLUE = "#1253f2"
BG_LIGHT = "#f5f6f8"
BG_SOFT = "#edf2fa"


def _t(ms: int, total: int) -> int:
    return round(ms * (total / 3000.0))


def _build_splash_css(duration_ms: int = SPLASH_DURATION_MS) -> str:
    d = max(int(duration_ms), 600)
    t_nodes_in = _t(0, d)
    t_nodes_dur = _t(500, d)
    t_edges_in = _t(500, d)
    t_edges_dur = _t(500, d)
    t_tp_in = _t(1000, d)
    t_tp_dur = _t(500, d)
    t_wave_in = _t(1500, d)
    t_wave_dur = _t(420, d)
    t_arrow_in = _t(1860, d)
    t_arrow_dur = _t(180, d)
    t_word_in = _t(2000, d)
    t_word_dur = _t(500, d)
    t_tag_in = _t(2500, d)
    t_tag_dur = _t(220, d)
    t_fade_in = _t(2700, d)
    t_fade_dur = _t(300, d)
    t_slow_in = d + 150

    return (
        "<style>"
        "@import url('https://fonts.googleapis.com/css2?family=Inter:wght@500;600;700;800&display=swap');"
        f"#tp-splash-root{{position:fixed;inset:0;width:100vw;height:100vh;z-index:999999;"
        f"display:flex;align-items:center;justify-content:center;"
        f"background:radial-gradient(circle at 50% 44%,#ffffff 0%,{BG_LIGHT} 52%,{BG_SOFT} 100%);"
        f"font-family:'Inter',-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;"
        f"overflow:hidden;opacity:1;visibility:visible;pointer-events:auto;"
        f"animation:tpSplashFadeOut {t_fade_dur}ms cubic-bezier(0.4,0,0.2,1) {t_fade_in}ms forwards;}}"
        "#tp-splash-grid{position:absolute;inset:0;"
        "background-image:linear-gradient(to right,rgba(16,34,72,0.035) 1px,transparent 1px),"
        "linear-gradient(to bottom,rgba(16,34,72,0.035) 1px,transparent 1px);"
        "background-size:56px 56px;"
        "mask-image:radial-gradient(circle at 50% 48%,rgba(0,0,0,0.85) 0%,rgba(0,0,0,0.12) 72%,transparent 100%);"
        "-webkit-mask-image:radial-gradient(circle at 50% 48%,rgba(0,0,0,0.85) 0%,rgba(0,0,0,0.12) 72%,transparent 100%);"
        "pointer-events:none;}"
        "#tp-splash-network{position:absolute;inset:0;width:100%;height:100%;pointer-events:none;}"
        f".tp-net-node{{opacity:0;transform-box:fill-box;transform-origin:center;"
        f"animation:tpNodeAppear {t_nodes_dur}ms cubic-bezier(0.22,1,0.36,1) forwards;}}"
        f".tp-net-node-pulse{{animation:tpNodeAppear {t_nodes_dur}ms cubic-bezier(0.22,1,0.36,1) forwards,"
        f"tpNodeBreathe 2.6s ease-in-out {t_nodes_dur}ms infinite;}}"
        f".tp-n-d1{{animation-delay:{t_nodes_in + _t(0, d)}ms;}}"
        f".tp-n-d2{{animation-delay:{t_nodes_in + _t(80, d)}ms;}}"
        f".tp-n-d3{{animation-delay:{t_nodes_in + _t(150, d)}ms;}}"
        f".tp-n-d4{{animation-delay:{t_nodes_in + _t(220, d)}ms;}}"
        f".tp-n-d5{{animation-delay:{t_nodes_in + _t(290, d)}ms;}}"
        f".tp-net-edge{{stroke:{ELECTRIC_BLUE};stroke-width:1.25;stroke-linecap:round;opacity:0;"
        f"stroke-dasharray:1000;stroke-dashoffset:1000;"
        f"animation:tpEdgeConnect {t_edges_dur}ms cubic-bezier(0.22,1,0.36,1) forwards;}}"
        f".tp-e-d1{{animation-delay:{t_edges_in + _t(0, d)}ms;}}"
        f".tp-e-d2{{animation-delay:{t_edges_in + _t(70, d)}ms;}}"
        f".tp-e-d3{{animation-delay:{t_edges_in + _t(140, d)}ms;}}"
        f".tp-e-d4{{animation-delay:{t_edges_in + _t(210, d)}ms;}}"
        "#tp-splash-stage{position:relative;z-index:2;display:flex;flex-direction:column;"
        "align-items:center;justify-content:center;padding:24px;text-align:center;}"
        "#tp-splash-halo{position:absolute;width:min(72vw,440px);height:min(72vw,440px);"
        "border-radius:50%;background:radial-gradient(circle,rgba(18,83,242,0.085) 0%,"
        f"rgba(16,34,72,0.03) 45%,transparent 72%);opacity:0;"
        f"animation:tpHaloIn {t_tp_dur + t_wave_dur}ms ease-out {t_tp_in}ms forwards;pointer-events:none;}}"
        "#tp-logo-svg{width:min(74vw,350px);height:auto;overflow:visible;position:relative;z-index:2;}"
        ".tp-letter-t,.tp-letter-p{opacity:0;transform-box:fill-box;transform-origin:center;"
        f"animation:tpLetterReveal {t_tp_dur}ms cubic-bezier(0.16,1,0.3,1) forwards;}}"
        f".tp-letter-t{{animation-delay:{t_tp_in}ms;}}"
        f".tp-letter-p{{animation-delay:{t_tp_in + _t(110, d)}ms;}}"
        f"#tp-wave-stroke{{fill:none;stroke:{ELECTRIC_BLUE};stroke-width:24;stroke-linecap:butt;"
        f"stroke-linejoin:miter;stroke-miterlimit:10;stroke-dasharray:1000;stroke-dashoffset:1000;"
        f"animation:tpWaveDraw {t_wave_dur}ms cubic-bezier(0.4,0,0.2,1) {t_wave_in}ms forwards;}}"
        f"#tp-wave-cutout{{fill:none;stroke:{BG_LIGHT};stroke-width:48;stroke-linecap:butt;"
        f"stroke-linejoin:miter;stroke-miterlimit:10;stroke-dasharray:1000;stroke-dashoffset:1000;"
        f"animation:tpWaveDraw {t_wave_dur}ms cubic-bezier(0.4,0,0.2,1) {t_wave_in}ms forwards;}}"
        f"#tp-wave-arrow{{fill:{ELECTRIC_BLUE};opacity:0;transform-box:fill-box;transform-origin:20% 80%;"
        f"transform:scale(0.45) translate(-8px,8px);"
        f"animation:tpArrowPop {t_arrow_dur}ms cubic-bezier(0.16,1,0.3,1) {t_arrow_in}ms forwards;}}"
        "#tp-wordmark{margin-top:clamp(10px,1.8vw,18px);font-size:clamp(2.15rem,6.2vw,3.35rem);"
        "font-weight:800;letter-spacing:-0.032em;line-height:1.08;opacity:0;transform:translateY(14px);"
        f"animation:tpWordmarkIn {t_word_dur}ms cubic-bezier(0.16,1,0.3,1) {t_word_in}ms forwards;"
        "position:relative;z-index:2;}"
        f"#tp-wordmark .tp-tax{{color:{NAVY};}}"
        f"#tp-wordmark .tp-pulse{{color:{ELECTRIC_BLUE};}}"
        "#tp-tagline{margin-top:10px;font-size:clamp(0.76rem,1.8vw,0.96rem);font-weight:600;"
        "letter-spacing:0.09em;text-transform:uppercase;color:rgba(16,34,72,0.68);opacity:0;"
        f"transform:translateY(6px);animation:tpTaglineIn {t_tag_dur}ms cubic-bezier(0.22,1,0.36,1) {t_tag_in}ms forwards;"
        "position:relative;z-index:2;}"
        "#tp-slow-note{position:absolute;bottom:28px;font-size:0.78rem;font-weight:500;"
        f"color:rgba(16,34,72,0.55);letter-spacing:0.03em;opacity:0;animation:tpSlowNoteIn 350ms ease {t_slow_in}ms forwards;}}"
        "@keyframes tpNodeAppear{0%{opacity:0;transform:scale(0.4);}100%{opacity:1;transform:scale(1);}}"
        "@keyframes tpNodeBreathe{0%,100%{opacity:0.92;}50%{opacity:0.52;}}"
        "@keyframes tpEdgeConnect{0%{stroke-dashoffset:1000;opacity:0;}18%{opacity:0.28;}100%{stroke-dashoffset:0;opacity:0.22;}}"
        "@keyframes tpHaloIn{0%{opacity:0;transform:scale(0.85);}100%{opacity:1;transform:scale(1);}}"
        "@keyframes tpLetterReveal{0%{opacity:0;transform:scale(0.92) translateY(8px);clip-path:inset(0 0 100% 0);}"
        "55%{opacity:1;}100%{opacity:1;transform:scale(1) translateY(0);clip-path:inset(0 0 0% 0);}}"
        "@keyframes tpWaveDraw{to{stroke-dashoffset:0;}}"
        "@keyframes tpArrowPop{0%{opacity:0;transform:scale(0.45) translate(-8px,8px);}100%{opacity:1;transform:scale(1) translate(0,0);}}"
        "@keyframes tpWordmarkIn{0%{opacity:0;transform:translateY(14px);}100%{opacity:1;transform:translateY(0);}}"
        "@keyframes tpTaglineIn{0%{opacity:0;transform:translateY(6px);}100%{opacity:1;transform:translateY(0);}}"
        "@keyframes tpSplashFadeOut{0%{opacity:1;visibility:visible;transform:scale(1);}"
        "99%{opacity:0;visibility:visible;transform:scale(1.015);pointer-events:none;}"
        "100%{opacity:0;visibility:hidden;pointer-events:none;z-index:-1;}}"
        "@keyframes tpSlowNoteIn{to{opacity:1;}}"
        "@media (prefers-reduced-motion:reduce){"
        ".tp-net-node,.tp-net-node-pulse,.tp-net-edge,.tp-letter-t,.tp-letter-p,#tp-wave-stroke,"
        "#tp-wave-cutout,#tp-wave-arrow,#tp-wordmark,#tp-tagline,#tp-splash-halo{"
        "animation:none!important;opacity:1!important;transform:none!important;stroke-dashoffset:0!important;clip-path:none!important;}"
        ".tp-net-edge{opacity:0.16!important;}"
        "#tp-splash-root{animation:tpSplashFadeOut 280ms ease 500ms forwards!important;}}"
        "</style>"
    )


def _build_splash_html(duration_ms: int = SPLASH_DURATION_MS) -> str:
    """Return compact HTML+CSS+SVG (zero blank lines, zero indentation, explicit SVG close tags)."""
    css = _build_splash_css(duration_ms)
    markup = (
        '<div id="tp-splash-root" role="status" aria-label="Loading Tax Pulse">'
        '<div id="tp-splash-grid"></div>'
        '<svg id="tp-splash-network" viewBox="0 0 1440 900" preserveAspectRatio="xMidYMid slice" aria-hidden="true">'
        '<line class="tp-net-edge tp-e-d1" pathLength="1000" x1="120" y1="180" x2="290" y2="270"></line>'
        '<line class="tp-net-edge tp-e-d2" pathLength="1000" x1="290" y1="270" x2="210" y2="490"></line>'
        '<line class="tp-net-edge tp-e-d3" pathLength="1000" x1="210" y1="490" x2="360" y2="660"></line>'
        '<line class="tp-net-edge tp-e-d2" pathLength="1000" x1="120" y1="180" x2="410" y2="120"></line>'
        '<line class="tp-net-edge tp-e-d4" pathLength="1000" x1="410" y1="120" x2="290" y2="270"></line>'
        '<line class="tp-net-edge tp-e-d3" pathLength="1000" x1="140" y1="710" x2="360" y2="660"></line>'
        '<line class="tp-net-edge tp-e-d4" pathLength="1000" x1="360" y1="660" x2="540" y2="790"></line>'
        '<line class="tp-net-edge tp-e-d1" pathLength="1000" x1="1310" y1="170" x2="1140" y2="260"></line>'
        '<line class="tp-net-edge tp-e-d2" pathLength="1000" x1="1140" y1="260" x2="1230" y2="470"></line>'
        '<line class="tp-net-edge tp-e-d3" pathLength="1000" x1="1230" y1="470" x2="1080" y2="650"></line>'
        '<line class="tp-net-edge tp-e-d2" pathLength="1000" x1="1310" y1="170" x2="1020" y2="115"></line>'
        '<line class="tp-net-edge tp-e-d4" pathLength="1000" x1="1020" y1="115" x2="1140" y2="260"></line>'
        '<line class="tp-net-edge tp-e-d3" pathLength="1000" x1="1320" y1="700" x2="1080" y2="650"></line>'
        '<line class="tp-net-edge tp-e-d4" pathLength="1000" x1="1080" y1="650" x2="900" y2="785"></line>'
        f'<g class="tp-net-node tp-n-d1"><circle cx="120" cy="180" r="5" fill="{ELECTRIC_BLUE}" fill-opacity="0.45"></circle><circle cx="1310" cy="170" r="5" fill="{ELECTRIC_BLUE}" fill-opacity="0.45"></circle></g>'
        f'<g class="tp-net-node tp-net-node-pulse tp-n-d2"><circle cx="290" cy="270" r="9" fill="none" stroke="{ELECTRIC_BLUE}" stroke-opacity="0.22" stroke-width="1.2"></circle><circle cx="290" cy="270" r="4.5" fill="{NAVY}" fill-opacity="0.45"></circle><circle cx="1140" cy="260" r="9" fill="none" stroke="{ELECTRIC_BLUE}" stroke-opacity="0.22" stroke-width="1.2"></circle><circle cx="1140" cy="260" r="4.5" fill="{NAVY}" fill-opacity="0.45"></circle></g>'
        f'<g class="tp-net-node tp-n-d3"><circle cx="210" cy="490" r="4.5" fill="{ELECTRIC_BLUE}" fill-opacity="0.40"></circle><circle cx="1230" cy="470" r="4.5" fill="{ELECTRIC_BLUE}" fill-opacity="0.40"></circle><circle cx="410" cy="120" r="3.8" fill="{NAVY}" fill-opacity="0.35"></circle><circle cx="1020" cy="115" r="3.8" fill="{NAVY}" fill-opacity="0.35"></circle></g>'
        f'<g class="tp-net-node tp-net-node-pulse tp-n-d4"><circle cx="360" cy="660" r="8" fill="none" stroke="{ELECTRIC_BLUE}" stroke-opacity="0.20" stroke-width="1.2"></circle><circle cx="360" cy="660" r="4.5" fill="{NAVY}" fill-opacity="0.42"></circle><circle cx="1080" cy="650" r="8" fill="none" stroke="{ELECTRIC_BLUE}" stroke-opacity="0.20" stroke-width="1.2"></circle><circle cx="1080" cy="650" r="4.5" fill="{NAVY}" fill-opacity="0.42"></circle></g>'
        f'<g class="tp-net-node tp-n-d5"><circle cx="140" cy="710" r="3.8" fill="{ELECTRIC_BLUE}" fill-opacity="0.35"></circle><circle cx="540" cy="790" r="3.5" fill="{NAVY}" fill-opacity="0.30"></circle><circle cx="1320" cy="700" r="3.8" fill="{ELECTRIC_BLUE}" fill-opacity="0.35"></circle><circle cx="900" cy="785" r="3.5" fill="{NAVY}" fill-opacity="0.30"></circle></g>'
        '</svg>'
        '<div id="tp-splash-stage">'
        '<div id="tp-splash-halo"></div>'
        '<svg id="tp-logo-svg" viewBox="190 212 645 424" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="TaxPulse Logo">'
        f'<g class="tp-letter-t"><path fill="{NAVY}" d="M 205 230 H 497 V 301 H 389 V 618 H 314 V 301 H 205 Z"></path></g>'
        f'<g class="tp-letter-p"><path fill="{NAVY}" fill-rule="evenodd" d="M 535 230 H 674 C 760 230 818 286 818 372 C 818 459 760 515 674 515 H 611 V 618 H 535 Z M 611 301 V 445 H 667 C 716 445 744 416 744 373 C 744 330 716 301 667 301 Z"></path></g>'
        '<path id="tp-wave-cutout" pathLength="1000" d="M 306 488 L 392 488 L 423 421 L 454 540 L 492 349 L 522 588 L 548 480 L 664 366"></path>'
        '<path id="tp-wave-stroke" pathLength="1000" d="M 314 488 L 392 488 L 423 421 L 454 540 L 492 349 L 522 588 L 548 480 L 664 366"></path>'
        '<polygon id="tp-wave-arrow" points="695,336 639,346 683,390"></polygon>'
        '</svg>'
        '<div id="tp-wordmark"><span class="tp-tax">Tax</span> <span class="tp-pulse">Pulse</span></div>'
        '<div id="tp-tagline">Connecting Transactions. Detecting Fraud.</div>'
        '</div>'
        '<div id="tp-slow-note">Initializing workspace…</div>'
        '</div>'
    )
    return css + "\n" + markup


def render_splash_screen(duration_ms: int = SPLASH_DURATION_MS) -> bool:
    """
    Display the cinematic TaxPulse splash screen ONCE per browser session.

    Uses compact single-line HTML/CSS/SVG via `st.markdown(..., unsafe_allow_html=True)`
    so it renders directly in the top-level DOM (true `100vw × 100vh` overlay with zero
    iframe borders/scrollbars) and NEVER gets parsed as a Markdown code block.
    """
    if st.session_state.get("splash_shown", False):
        return False

    st.session_state["splash_shown"] = True
    try:
        st.markdown(_build_splash_html(duration_ms), unsafe_allow_html=True)
        return True
    except Exception:
        return False
