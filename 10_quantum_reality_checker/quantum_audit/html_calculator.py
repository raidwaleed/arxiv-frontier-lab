from __future__ import annotations

"""Generator for the standalone, zero-dependency dark-mode HTML/JS Web Calculator."""

import json
from pathlib import Path
from typing import Any, Dict, Union

from .benchmarks import femoco_scaling_sensitivity, get_benchmark_catalog
from .criterion import CIRCUIT_NO_QRAM_G_FLOOR, DEFAULT_MARGINAL_MARGIN, R_IDEAL, R_TIME, R_WORK


def _safe_inline_json(obj: Any) -> str:
    """Serialize JSON safely for embedding inside an HTML ``<script>`` tag."""
    return json.dumps(obj, indent=2, allow_nan=False).replace("</", "<\\/")


def build_calculator_payload() -> Dict[str, Any]:
    """Return the exact Python-verified catalog & constant payload embedded in the HTML."""
    presets = []
    for spec in get_benchmark_catalog():
        res = spec.audit()
        presets.append(
            {
                "id": spec.benchmark_id,
                "name": spec.name,
                "short_label": spec.short_label,
                "domain": spec.domain,
                "paper_verdict": spec.paper_verdict,
                "computed_verdict": res.verdict,
                "summary": spec.summary,
                "notes": spec.notes,
                "problem_size_n": spec.problem_size_n,
                "size_unit": spec.size_unit,
                "g_cl": spec.g_cl,
                "g_kappa": spec.g_kappa,
                "g_G": spec.g_G,
                "deliverable": spec.deliverable,
                "data_loading": spec.data_loading,
                "claimed_speedup": spec.claimed_speedup,
                "readout_mode": spec.readout_mode,
                "D": spec.D,
                "D_eff": spec.D_eff,
                "p_succ": spec.p_succ,
                "f": spec.f,
                "eps": spec.eps,
                "C_cl": spec.C_cl,
                "G_tot": spec.G_tot,
            }
        )
    return {
        "constants": {
            "r_ideal": R_IDEAL,
            "r_work": R_WORK,
            "r_time": R_TIME,
            "marginal_margin": DEFAULT_MARGINAL_MARGIN,
            "no_qram_g_floor": CIRCUIT_NO_QRAM_G_FLOOR,
        },
        "presets": presets,
        "femoco_scaling": femoco_scaling_sensitivity(),
    }


def render_web_calculator_html() -> str:
    """Render the complete zero-dependency dark-mode HTML/JS Reality-Checker."""
    payload_json = _safe_inline_json(build_calculator_payload())

    html = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Quantum Speedup Reality-Checker — arXiv:2612.18831</title>
<style>
  :root {
    --bg: #080d1a;
    --panel: #10182b;
    --panel-alt: #16213a;
    --border: #253457;
    --text: #e6eefc;
    --muted: #8ea2c8;
    --accent: #38bdf8;
    --accent-2: #818cf8;
    --pass: #10b981;
    --pass-bg: rgba(16, 185, 129, 0.14);
    --warn: #f59e0b;
    --warn-bg: rgba(245, 158, 11, 0.15);
    --fail: #f43f5e;
    --fail-bg: rgba(244, 63, 94, 0.15);
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: radial-gradient(circle at 18% 0%, #122143 0%, var(--bg) 52%);
    color: var(--text);
    font-family: var(--sans);
    line-height: 1.45;
    min-height: 100vh;
  }
  .container {
    max-width: 1320px;
    margin: 0 auto;
    padding: 20px 22px 44px;
  }
  header {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-end;
    gap: 14px;
    border-bottom: 1px solid var(--border);
    padding-bottom: 16px;
    margin-bottom: 18px;
  }
  .title-block h1 {
    margin: 0;
    font-size: 1.6rem;
    letter-spacing: -0.02em;
    background: linear-gradient(90deg, #f8fafc, #7dd3fc 65%, #a5b4fc);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
  }
  .subtitle {
    margin: 4px 0 0;
    color: var(--muted);
    font-size: 0.9rem;
  }
  .pill-paper {
    font-family: var(--mono);
    font-size: 0.78rem;
    color: var(--accent);
    background: rgba(56, 189, 248, 0.1);
    border: 1px solid rgba(56, 189, 248, 0.35);
    padding: 5px 10px;
    border-radius: 999px;
  }
  .presets-bar {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 18px;
    align-items: center;
  }
  .presets-label {
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--muted);
    margin-right: 4px;
  }
  .preset-btn {
    background: var(--panel);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 7px 11px;
    font-size: 0.82rem;
    cursor: pointer;
    transition: border-color 0.15s, background 0.15s, transform 0.1s;
    display: inline-flex;
    align-items: center;
    gap: 7px;
  }
  .preset-btn:hover {
    border-color: var(--accent);
    background: var(--panel-alt);
  }
  .preset-btn.active {
    border-color: var(--accent);
    background: rgba(56, 189, 248, 0.16);
    box-shadow: 0 0 0 1px rgba(56, 189, 248, 0.35);
  }
  .dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    display: inline-block;
  }
  .dot-pass { background: var(--pass); }
  .dot-warn { background: var(--warn); }
  .dot-fail { background: var(--fail); }

  .verdict-banner {
    border-radius: 12px;
    padding: 14px 18px;
    margin-bottom: 18px;
    border: 1px solid var(--border);
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
  }
  .verdict-banner.v-pass { background: var(--pass-bg); border-color: rgba(16,185,129,0.5); }
  .verdict-banner.v-warn { background: var(--warn-bg); border-color: rgba(245,158,11,0.5); }
  .verdict-banner.v-fail { background: var(--fail-bg); border-color: rgba(244,63,94,0.5); }
  .verdict-tag {
    font-family: var(--mono);
    font-size: 1.15rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    padding: 4px 12px;
    border-radius: 7px;
  }
  .v-pass .verdict-tag { background: rgba(16,185,129,0.25); color: #6ee7b7; }
  .v-warn .verdict-tag { background: rgba(245,158,11,0.25); color: #fcd34d; }
  .v-fail .verdict-tag { background: rgba(244,63,94,0.25); color: #fda4af; }
  .verdict-text { flex: 1; min-width: 240px; font-size: 0.92rem; }
  .verdict-text .bench-title { font-weight: 600; color: #fff; margin-bottom: 2px; }
  .verdict-text .reason { color: #d4e0f7; }

  .main-grid {
    display: grid;
    grid-template-columns: 390px 1fr;
    gap: 18px;
    align-items: start;
  }
  @media (max-width: 980px) {
    .main-grid { grid-template-columns: 1fr; }
  }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px 18px;
    margin-bottom: 16px;
  }
  .card h2 {
    margin: 0 0 12px;
    font-size: 0.92rem;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: var(--accent);
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  .eq-badge {
    font-family: var(--mono);
    font-size: 0.72rem;
    color: var(--muted);
    background: var(--panel-alt);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 2px 7px;
  }
  .control-group {
    margin-bottom: 13px;
  }
  .control-header {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    font-size: 0.84rem;
    margin-bottom: 4px;
  }
  .control-header label { color: #cbd5e1; font-weight: 500; }
  .val-pill {
    font-family: var(--mono);
    font-size: 0.82rem;
    color: #7dd3fc;
    background: rgba(56, 189, 248, 0.1);
    padding: 1px 7px;
    border-radius: 5px;
  }
  input[type="range"] {
    width: 100%;
    accent-color: var(--accent);
    cursor: pointer;
  }
  .row-2 {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
  }
  select, input[type="number"] {
    width: 100%;
    background: var(--panel-alt);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 6px 8px;
    font-family: var(--mono);
    font-size: 0.82rem;
  }
  .seg-toggle {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 6px;
  }
  .seg-btn {
    background: var(--panel-alt);
    color: var(--muted);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 6px 8px;
    font-size: 0.8rem;
    cursor: pointer;
    text-align: center;
  }
  .seg-btn.active {
    background: rgba(56, 189, 248, 0.18);
    color: #fff;
    border-color: var(--accent);
    font-weight: 600;
  }
  .floor-note {
    font-size: 0.76rem;
    color: #fcd34d;
    margin-top: 4px;
    min-height: 16px;
  }
  .metrics-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 10px;
    margin-bottom: 16px;
  }
  @media (max-width: 680px) {
    .metrics-grid { grid-template-columns: 1fr; }
  }
  .metric-box {
    background: var(--panel-alt);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 11px 13px;
  }
  .metric-label {
    font-size: 0.74rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--muted);
  }
  .metric-val {
    font-family: var(--mono);
    font-size: 1.15rem;
    font-weight: 700;
    margin-top: 4px;
    color: #fff;
  }
  .metric-sub {
    font-family: var(--mono);
    font-size: 0.75rem;
    color: var(--muted);
    margin-top: 3px;
  }
  .svg-wrap {
    width: 100%;
    overflow: hidden;
    background: #0a1020;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 6px;
  }
  svg { display: block; width: 100%; height: auto; }
  .femoco-table {
    width: 100%;
    border-collapse: collapse;
    font-family: var(--mono);
    font-size: 0.8rem;
  }
  .femoco-table th, .femoco-table td {
    padding: 7px 8px;
    border-bottom: 1px solid var(--border);
    text-align: right;
  }
  .femoco-table th:first-child, .femoco-table td:first-child { text-align: left; }
  .femoco-table th { color: var(--muted); font-weight: 600; font-size: 0.74rem; text-transform: uppercase; }
  .badge-sm {
    font-family: var(--mono);
    font-size: 0.72rem;
    padding: 2px 7px;
    border-radius: 5px;
    font-weight: 600;
  }
  .b-pass { background: var(--pass-bg); color: #6ee7b7; border: 1px solid rgba(16,185,129,0.4); }
  .b-warn { background: var(--warn-bg); color: #fcd34d; border: 1px solid rgba(245,158,11,0.4); }
  .b-fail { background: var(--fail-bg); color: #fda4af; border: 1px solid rgba(244,63,94,0.4); }
  .action-row {
    display: flex;
    gap: 8px;
    margin-top: 10px;
    align-items: center;
  }
  .btn-copy {
    background: var(--panel-alt);
    color: var(--accent);
    border: 1px solid rgba(56, 189, 248, 0.45);
    border-radius: 7px;
    padding: 6px 11px;
    font-size: 0.78rem;
    cursor: pointer;
    font-family: var(--mono);
  }
  .btn-copy:hover { background: rgba(56, 189, 248, 0.16); }
  .copy-status { font-size: 0.78rem; color: var(--pass); font-family: var(--mono); }
  .notes-box {
    font-size: 0.82rem;
    color: var(--muted);
    background: rgba(15, 23, 42, 0.65);
    border-left: 3px solid var(--accent-2);
    padding: 9px 12px;
    border-radius: 6px;
    margin-top: 10px;
  }
  footer {
    margin-top: 14px;
    font-size: 0.78rem;
    color: var(--muted);
    text-align: center;
  }
</style>
</head>
<body>
<div class="container">
  <header>
    <div class="title-block">
      <h1>Quantum Speedup Reality-Checker</h1>
      <p class="subtitle">Interactive Two-Stage Size&ndash;Precision Admissibility Criterion for Quantum Linear Solvers</p>
    </div>
    <div class="pill-paper">arXiv:2612.18831 &bull; quantum-audit</div>
  </header>

  <div class="presets-bar" id="presets-bar">
    <span class="presets-label">Paper Benchmarks:</span>
  </div>

  <div class="verdict-banner v-warn" id="verdict-banner">
    <div class="verdict-tag" id="verdict-tag">PRICE_DECIDED</div>
    <div class="verdict-text">
      <div class="bench-title" id="active-title">Custom Claim</div>
      <div class="reason" id="verdict-reason">Adjust sliders or click a paper benchmark preset.</div>
    </div>
  </div>

  <div class="main-grid">
    <!-- Left Column: Controls -->
    <div>
      <div class="card">
        <h2>Stage 1 Exponents <span class="eq-badge">Eq. 8: g_R + g_&kappa; + g_G &lt; g_cl</span></h2>

        <div class="control-group">
          <div class="control-header">
            <label for="s-gcl">Classical Exponent g<sub>cl</sub></label>
            <span class="val-pill" id="v-gcl">7.00</span>
          </div>
          <input type="range" id="s-gcl" min="0.5" max="10.0" step="0.05" value="7.0">
        </div>

        <div class="control-group">
          <div class="control-header">
            <label for="s-gkappa">Conditioning Exponent g<sub>&kappa;</sub></label>
            <span class="val-pill" id="v-gkappa">1.50</span>
          </div>
          <input type="range" id="s-gkappa" min="0.0" max="4.0" step="0.05" value="1.5">
        </div>

        <div class="control-group">
          <div class="control-header">
            <label for="s-gg">Gate / Loading Exponent g<sub>G</sub></label>
            <span class="val-pill" id="v-gg">1.00</span>
          </div>
          <input type="range" id="s-gg" min="0.0" max="3.0" step="0.05" value="1.0">
          <div class="floor-note" id="floor-note"></div>
        </div>

        <div class="control-group">
          <div class="control-header"><label>Deliverable Type (Branch Rule)</label></div>
          <div class="seg-toggle">
            <button type="button" class="seg-btn active" id="btn-deliv-func" data-deliverable="functional">Functional (g_R = 0)</button>
            <button type="button" class="seg-btn" id="btn-deliv-vec" data-deliverable="full_vector">Full Vector (g_R = 1)</button>
          </div>
        </div>

        <div class="row-2">
          <div class="control-group">
            <div class="control-header"><label for="sel-loading">Data Loading</label></div>
            <select id="sel-loading">
              <option value="arithmetic_stencil">Arithmetic Stencil (g_G&ge;0)</option>
              <option value="circuit_no_qram">Circuit No-QRAM (g_G&ge;0.5)</option>
              <option value="qram_assumed">QRAM Assumed</option>
              <option value="custom" selected>Custom / Block-Encoded</option>
            </select>
          </div>
          <div class="control-group">
            <div class="control-header"><label for="sel-speedup">Claimed Speedup</label></div>
            <select id="sel-speedup">
              <option value="polynomial" selected>Polynomial</option>
              <option value="exponential">Exponential (g_Q = 0)</option>
            </select>
          </div>
        </div>
      </div>

      <div class="card">
        <h2>Readout &amp; Precision <span class="eq-badge">Eq. 7</span></h2>

        <div class="control-group">
          <div class="control-header">
            <label for="s-eps">Target Accuracy &epsilon; (10<sup>x</sup>)</label>
            <span class="val-pill" id="v-eps">1.60e-3</span>
          </div>
          <input type="range" id="s-eps" min="-8" max="-1" step="0.05" value="-2.80">
        </div>

        <div class="row-2">
          <div class="control-group">
            <div class="control-header"><label for="in-D">Output Dim D</label></div>
            <input type="number" id="in-D" min="1" step="any" value="1">
          </div>
          <div class="control-group">
            <div class="control-header"><label for="in-Deff">Effective D<sub>eff</sub> &le; D</label></div>
            <input type="number" id="in-Deff" min="1" step="any" value="1">
          </div>
        </div>

        <div class="row-2">
          <div class="control-group">
            <div class="control-header"><label for="in-psucc">Success p<sub>succ</sub></label></div>
            <input type="number" id="in-psucc" min="0.0001" max="1" step="0.05" value="0.5">
          </div>
          <div class="control-group">
            <div class="control-header"><label for="in-f">Overlap f</label></div>
            <input type="number" id="in-f" min="0.0001" max="1" step="0.05" value="0.8">
          </div>
        </div>

        <div class="control-group">
          <div class="control-header"><label for="sel-rmode">Readout Scaling Mode</label></div>
          <select id="sel-rmode">
            <option value="coherent" selected>Coherent Amplitude Est. (p = 1)</option>
            <option value="sampling">Incoherent Sampling (p = 2)</option>
            <option value="auto">Auto (Min of Eq. 7 Bounds)</option>
          </select>
        </div>
      </div>

      <div class="card">
        <h2>Stage 2 Resource Counts <span class="eq-badge">Eq. 9: r* = C_cl / G_tot</span></h2>

        <div class="control-group">
          <div class="control-header">
            <label for="s-ccl">Classical Ops log<sub>10</sub>(C<sub>cl</sub>)</label>
            <span class="val-pill" id="v-ccl">1.00e19</span>
          </div>
          <input type="range" id="s-ccl" min="4" max="28" step="0.05" value="19.0">
        </div>

        <div class="control-group">
          <div class="control-header">
            <label for="s-gtot">Logical Toffolis log<sub>10</sub>(G<sub>tot</sub>)</label>
            <span class="val-pill" id="v-gtot">9.99e8</span>
          </div>
          <input type="range" id="s-gtot" min="4" max="22" step="0.05" value="9.0">
        </div>

        <div class="action-row">
          <button type="button" class="btn-copy" id="btn-copy-json">Copy CLI Claim JSON</button>
          <span class="copy-status" id="copy-status"></span>
        </div>
      </div>
    </div>

    <!-- Right Column: Live Visualizations & Metrics -->
    <div>
      <div class="metrics-grid">
        <div class="metric-box">
          <div class="metric-label">Stage 1 Margin (&Delta;g)</div>
          <div class="metric-val" id="m-margin">+4.50</div>
          <div class="metric-sub" id="m-stage1-sub">g_Q = 2.50 vs g_cl = 7.00</div>
        </div>
        <div class="metric-box">
          <div class="metric-label">Crossover Scale n* (Eq. 9)</div>
          <div class="metric-val" id="m-nstar">4.18e0</div>
          <div class="metric-sub" id="m-nstar-sub">eps^(-p / delta_g), p = 1</div>
        </div>
        <div class="metric-box">
          <div class="metric-label">Break-Even Price r*</div>
          <div class="metric-val" id="m-rstar">1.00e10</div>
          <div class="metric-sub" id="m-rstar-sub">PRICE_DECIDED</div>
        </div>
      </div>

      <div class="card">
        <h2>Stage 1 Admissibility Plane <span class="eq-badge">g_Q = g_R + g_&kappa; + g_G vs g_cl</span></h2>
        <div class="svg-wrap">
          <svg id="svg-plane" viewBox="0 0 760 310" role="img" aria-label="Stage 1 Admissibility Plane"></svg>
        </div>
      </div>

      <div class="card">
        <h2>Stage 2 Break-Even Price r* Log-Band Gauge <span class="eq-badge">r_ideal=1 &bull; r_work=1.4e8 &bull; r_time=3.4e13</span></h2>
        <div class="svg-wrap">
          <svg id="svg-gauge" viewBox="0 0 760 155" role="img" aria-label="Stage 2 r* Hardware Band Gauge"></svg>
        </div>
        <div class="metrics-grid" style="margin-top: 12px; margin-bottom: 0;">
          <div class="metric-box">
            <div class="metric-label">Sampling Floor (Eq. 7)</div>
            <div class="metric-val" id="m-rsamp">9.77e5</div>
            <div class="metric-sub">D_eff / (p_succ &middot; f &middot; &epsilon;&sup2;)</div>
          </div>
          <div class="metric-box">
            <div class="metric-label">Coherent Floor (Eq. 7)</div>
            <div class="metric-val" id="m-rcoh">9.88e2</div>
            <div class="metric-sub">&radic;(D &middot; D_eff / (p_succ &middot; f)) / &epsilon;</div>
          </div>
          <div class="metric-box">
            <div class="metric-label">Gap to Exascale r_time</div>
            <div class="metric-val" id="m-gap">+3.53 dec</div>
            <div class="metric-sub" id="m-gap-sub">log10(r_time / r*)</div>
          </div>
        </div>
        <div class="notes-box" id="bench-notes">
          Select any benchmark preset above to inspect its domain assumptions and Eq. (7)&ndash;(9) failure or pass mechanics.
        </div>
      </div>

      <div class="card">
        <h2>
          Nitrogenase FeMoco 76 &rarr; 404 Orbital Scaling Sensitivity
          <span>
            <button type="button" class="seg-btn active" id="btn-gq-25" style="display:inline-block;padding:3px 9px;">g_Q = 2.5 (THC)</button>
            <button type="button" class="seg-btn" id="btn-gq-30" style="display:inline-block;padding:3px 9px;">g_Q = 3.0 (DF)</button>
          </span>
        </h2>
        <p style="margin:0 0 10px;font-size:0.82rem;color:var(--muted);" id="femoco-headline"></p>
        <table class="femoco-table" id="femoco-table">
          <thead>
            <tr>
              <th>Classical Scaling</th>
              <th>&Delta;g</th>
              <th>C_cl (404 orb)</th>
              <th>G_tot (404 orb)</th>
              <th>r* (404 orb)</th>
              <th>Hardware Band</th>
            </tr>
          </thead>
          <tbody></tbody>
        </table>
      </div>
    </div>
  </div>

  <footer>
    Standalone zero-dependency calculator generated by <code>quantum-audit</code> (arXiv:2612.18831). All calculations execute locally in browser JavaScript matching <code>quantum_audit.criterion</code>.
  </footer>
</div>

<script>
const CATALOG_DATA = __PAYLOAD_JSON__;

(function () {
  const C = CATALOG_DATA.constants;
  const PRESETS = CATALOG_DATA.presets;
  const FEMOCO = CATALOG_DATA.femoco_scaling;

  const state = {
    activePresetId: "femoco_76_orbital",
    name: "Nitrogenase FeMoco (76-Orbital Active Space)",
    notes: "",
    g_cl: 7.0,
    g_kappa: 1.5,
    g_G: 1.0,
    deliverable: "functional",
    data_loading: "custom",
    claimed_speedup: "polynomial",
    readout_mode: "coherent",
    D: 1.0,
    D_eff: 1.0,
    p_succ: 0.5,
    f: 0.8,
    eps: 1.6e-3,
    C_cl: 1.0e19,
    G_tot: 9.99e8,
    femocoGqIdx: 0
  };

  function fmtSci(x, digits) {
    const d = digits === undefined ? 2 : digits;
    if (x === null || x === undefined || !isFinite(x)) return "\u221e";
    if (x === 0) return "0";
    const ax = Math.abs(x);
    if (ax >= 0.01 && ax < 1000) return x.toPrecision(3);
    const exp = Math.floor(Math.log10(ax));
    const mant = x / Math.pow(10, exp);
    return mant.toFixed(d) + "e" + exp;
  }

  function evaluateModel(s) {
    const g_R = s.deliverable === "full_vector" ? 1.0 : 0.0;
    const floorApplied = s.data_loading === "circuit_no_qram" && s.g_G < C.no_qram_g_floor;
    const g_G_eff = floorApplied ? C.no_qram_g_floor : s.g_G;
    const g_Q = g_R + s.g_kappa + g_G_eff;
    const delta_g = s.g_cl - g_Q;

    let stage1Status = "PASS";
    let passesStrict = true;
    if (delta_g <= 1e-12) {
      stage1Status = "FAIL_ASYMPTOTIC";
      passesStrict = false;
    } else if (delta_g <= C.marginal_margin) {
      stage1Status = "MARGINAL";
    }

    let expClaimValid = null;
    if (s.claimed_speedup === "exponential") {
      expClaimValid = (g_Q <= 1e-12) && passesStrict;
    }

    const D = Math.max(1.0, Number(s.D) || 1.0);
    const D_eff = Math.min(D, Math.max(1e-9, Number(s.D_eff) || 1.0));
    const p_succ = Math.min(1.0, Math.max(1e-6, Number(s.p_succ) || 0.5));
    const f = Math.min(1.0, Math.max(1e-6, Number(s.f) || 0.5));
    const eps = Math.max(1e-12, Number(s.eps) || 1e-3);

    const pf = p_succ * f;
    const R_samp = D_eff / (pf * eps * eps);
    const R_coh = Math.sqrt((D * D_eff) / pf) / eps;
    const bestMode = R_coh <= R_samp ? "coherent" : "sampling";
    const effMode = s.readout_mode === "auto" ? bestMode : s.readout_mode;
    const p = effMode === "coherent" ? 1.0 : 2.0;

    let log10Nstar = null;
    if (passesStrict && delta_g > 1e-12) {
      log10Nstar = eps >= 1.0 ? 0.0 : (-p / delta_g) * Math.log10(eps);
    }

    const r_star = s.C_cl / s.G_tot;
    const log10Rstar = Math.log10(r_star);
    let band = "PASS_EXASCALE";
    if (r_star < C.r_ideal) band = "IMPOSSIBLE";
    else if (r_star < C.r_work) band = "FAIL_WORK";
    else if (r_star < C.r_time) band = "PRICE_DECIDED";

    let verdict = "PASS";
    let reason = "";
    if (s.claimed_speedup === "exponential" && expClaimValid === false) {
      verdict = "FAIL";
      reason = "Disproved exponential speedup claim: g_Q = " + g_Q.toFixed(2) +
        (stage1Status === "FAIL_ASYMPTOTIC"
          ? " >= g_cl = " + s.g_cl.toFixed(2) + " (fails readout + conditioning gate)."
          : " > 0 (at most polynomial speedup; Stage 2 band: " + band + ").");
    } else if (stage1Status === "FAIL_ASYMPTOTIC") {
      verdict = "FAIL_ASYMPTOTIC";
      reason = "Fails Stage 1 Exponent Gate (Eq. 8): g_R(" + g_R.toFixed(1) + ") + g_kappa(" +
        s.g_kappa.toFixed(2) + ") + g_G(" + g_G_eff.toFixed(2) + ") = " + g_Q.toFixed(2) +
        " >= g_cl(" + s.g_cl.toFixed(2) + ").";
    } else if (band === "IMPOSSIBLE" || band === "FAIL_WORK") {
      verdict = "FAIL";
      reason = "Passes Stage 1 (delta_g = " + delta_g.toFixed(2) + ") but fails Stage 2: r* = " +
        fmtSci(r_star) + " (" + band + ").";
    } else if (stage1Status === "MARGINAL") {
      verdict = "MARGINAL";
      reason = "Marginal Stage 1 exponent gap (delta_g = " + delta_g.toFixed(3) +
        "); precision-driven crossover size n* explodes.";
    } else if (band === "PRICE_DECIDED") {
      verdict = "PRICE_DECIDED";
      reason = "Passes Stage 1 (delta_g = " + delta_g.toFixed(2) + "); Stage 2 r* = " +
        fmtSci(r_star) + " sits between r_work (1.4e8) and r_time (3.4e13).";
    } else {
      verdict = "PASS";
      reason = "Passes Stage 1 (delta_g = " + delta_g.toFixed(2) + ") and clears Stage 2 exascale wall-clock band (r* = " +
        fmtSci(r_star) + " >= 3.4e13).";
    }

    return {
      g_R, g_G_eff, floorApplied, g_Q, delta_g, stage1Status, expClaimValid,
      R_samp, R_coh, effMode, p, log10Nstar, r_star, log10Rstar, band, verdict, reason
    };
  }

  function renderStage1Plane(res) {
    const svg = document.getElementById("svg-plane");
    const W = 760, H = 310;
    const padL = 56, padR = 24, padT = 20, padB = 42;
    const pw = W - padL - padR, ph = H - padT - padB;
    const maxX = 10.0, maxY = 5.0;

    const sx = (x) => padL + (Math.max(0, Math.min(maxX, x)) / maxX) * pw;
    const sy = (y) => padT + ph - (Math.max(0, Math.min(maxY, y)) / maxY) * ph;

    // Diagonal g_Q = g_cl intersects top at (5, 5)
    const diagX1 = sx(0), diagY1 = sy(0);
    const diagX2 = sx(maxY), diagY2 = sy(maxY);

    // Marginal band polygon: g_Q = g_cl - 0.15 to g_Q = g_cl
    const m = C.marginal_margin;
    const failPoly = [
      [sx(0), sy(0)], [sx(0), sy(maxY)], [sx(maxY), sy(maxY)]
    ].map((p) => p.join(",")).join(" ");

    const passPoly = [
      [sx(m), sy(0)], [sx(maxX), sy(0)], [sx(maxX), sy(maxY)],
      [sx(maxY + m), sy(maxY)]
    ].map((p) => p.join(",")).join(" ");

    const margPoly = [
      [sx(0), sy(0)], [sx(m), sy(0)], [sx(maxY + m), sy(maxY)], [sx(maxY), sy(maxY)]
    ].map((p) => p.join(",")).join(" ");

    let grid = "";
    for (let x = 0; x <= 10; x += 1) {
      const px = sx(x);
      grid += `<line x1="${px}" y1="${padT}" x2="${px}" y2="${padT + ph}" stroke="#1c2947" stroke-width="1"/>`;
      grid += `<text x="${px}" y="${padT + ph + 18}" fill="#8ea2c8" font-size="11" font-family="monospace" text-anchor="middle">${x}</text>`;
    }
    for (let y = 0; y <= 5; y += 1) {
      const py = sy(y);
      grid += `<line x1="${padL}" y1="${py}" x2="${padL + pw}" y2="${py}" stroke="#1c2947" stroke-width="1"/>`;
      grid += `<text x="${padL - 10}" y="${py + 4}" fill="#8ea2c8" font-size="11" font-family="monospace" text-anchor="end">${y}</text>`;
    }

    // Plot all 5 benchmark markers
    let benchDots = "";
    const labelOffsets = {
      ac_power_flow: [9, -8],
      elastic_waves_1d: [9, 13],
      coupled_oscillators: [10, -8],
      poisson_3d_functional: [10, -24],
      femoco_76_orbital: [-8, -11]
    };
    PRESETS.forEach((b) => {
      const bRes = evaluateModel(b);
      const bx = sx(b.g_cl);
      const by = sy(bRes.g_Q);
      const col = b.paper_verdict === "PASS" ? "#10b981" : (b.paper_verdict === "PRICE_DECIDED" ? "#f59e0b" : "#f43f5e");
      const off = labelOffsets[b.id] || [8, -8];
      const anchor = b.id === "femoco_76_orbital" ? "end" : "start";
      benchDots += `<circle cx="${bx}" cy="${by}" r="5" fill="${col}" stroke="#080d1a" stroke-width="1.5"/>`;
      benchDots += `<text x="${bx + off[0]}" y="${by + off[1]}" fill="#cbd5e1" font-size="10.5" font-family="sans-serif" text-anchor="${anchor}">${b.short_label}</text>`;
    });

    // Live active point
    const cx = sx(state.g_cl);
    const cy = sy(res.g_Q);
    const curCol = res.verdict === "PASS" ? "#34d399" : (res.verdict === "PRICE_DECIDED" || res.verdict === "MARGINAL" ? "#fbbf24" : "#fb7185");

    svg.innerHTML = `
      <polygon points="${failPoly}" fill="rgba(244,63,94,0.13)"/>
      <polygon points="${margPoly}" fill="rgba(245,158,11,0.22)"/>
      <polygon points="${passPoly}" fill="rgba(16,185,129,0.11)"/>
      ${grid}
      <line x1="${diagX1}" y1="${diagY1}" x2="${diagX2}" y2="${diagY2}" stroke="#f8fafc" stroke-width="2" stroke-dasharray="6,4"/>
      <text x="${sx(1.15)}" y="${sy(4.35)}" fill="#fda4af" font-size="12" font-weight="700" font-family="monospace">FAIL_ASYMPTOTIC (g_Q &ge; g_cl)</text>
      <text x="${sx(6.0)}" y="${sy(0.65)}" fill="#6ee7b7" font-size="12" font-weight="700" font-family="monospace">ADMISSIBLE REGION (g_Q &lt; g_cl)</text>
      ${benchDots}
      <line x1="${cx}" y1="${padT}" x2="${cx}" y2="${padT + ph}" stroke="${curCol}" stroke-opacity="0.45" stroke-dasharray="3,3"/>
      <line x1="${padL}" y1="${cy}" x2="${padL + pw}" y2="${cy}" stroke="${curCol}" stroke-opacity="0.45" stroke-dasharray="3,3"/>
      <circle cx="${cx}" cy="${cy}" r="11" fill="${curCol}" fill-opacity="0.22"/>
      <circle cx="${cx}" cy="${cy}" r="6" fill="${curCol}" stroke="#ffffff" stroke-width="2"/>
      <text x="${padL + pw / 2}" y="${H - 6}" fill="#94a3b8" font-size="12" text-anchor="middle">Classical Solver Exponent g_cl</text>
      <text x="16" y="${padT + ph / 2}" fill="#94a3b8" font-size="12" text-anchor="middle" transform="rotate(-90 16 ${padT + ph / 2})">Quantum Exponent g_Q</text>
    `;
  }

  function renderStage2Gauge(res) {
    const svg = document.getElementById("svg-gauge");
    const W = 760, H = 155;
    const padL = 36, padR = 36, barY = 58, barH = 34;
    const bw = W - padL - padR;
    const minLog = -8, maxLog = 18;
    const mapX = (lg) => padL + ((Math.max(minLog, Math.min(maxLog, lg)) - minLog) / (maxLog - minLog)) * bw;

    const xIdeal = mapX(Math.log10(C.r_ideal));
    const xWork = mapX(Math.log10(C.r_work));
    const xTime = mapX(Math.log10(C.r_time));
    const xCur = mapX(res.log10Rstar);

    let ticks = "";
    for (let t = -8; t <= 18; t += 2) {
      const tx = mapX(t);
      ticks += `<line x1="${tx}" y1="${barY + barH}" x2="${tx}" y2="${barY + barH + 6}" stroke="#475569" stroke-width="1"/>`;
      ticks += `<text x="${tx}" y="${barY + barH + 20}" fill="#8ea2c8" font-size="10.5" font-family="monospace" text-anchor="middle">10^${t}</text>`;
    }

    const needleCol = res.band === "PASS_EXASCALE" ? "#34d399" : (res.band === "PRICE_DECIDED" ? "#fbbf24" : "#fb7185");
    const pillW = 148;
    const pillX = Math.max(padL, Math.min(W - padR - pillW, xCur - pillW / 2));

    svg.innerHTML = `
      <rect x="${padL}" y="${barY}" width="${xIdeal - padL}" height="${barH}" rx="4" fill="rgba(244,63,94,0.34)"/>
      <rect x="${xIdeal}" y="${barY}" width="${xWork - xIdeal}" height="${barH}" fill="rgba(249,115,22,0.28)"/>
      <rect x="${xWork}" y="${barY}" width="${xTime - xWork}" height="${barH}" fill="rgba(245,158,11,0.30)"/>
      <rect x="${xTime}" y="${barY}" width="${padL + bw - xTime}" height="${barH}" rx="4" fill="rgba(16,185,129,0.34)"/>
      <rect x="${padL}" y="${barY}" width="${bw}" height="${barH}" rx="4" fill="none" stroke="#334155" stroke-width="1.2"/>

      <text x="${(padL + xIdeal) / 2}" y="${barY + 21}" fill="#fda4af" font-size="10.5" font-weight="700" font-family="monospace" text-anchor="middle">IMPOSSIBLE</text>
      <text x="${(xIdeal + xWork) / 2}" y="${barY + 21}" fill="#fdba74" font-size="10.5" font-weight="700" font-family="monospace" text-anchor="middle">BELOW WORK</text>
      <text x="${(xWork + xTime) / 2}" y="${barY + 21}" fill="#fde68a" font-size="10.5" font-weight="700" font-family="monospace" text-anchor="middle">PRICE-DECIDED</text>
      <text x="${(xTime + padL + bw) / 2}" y="${barY + 21}" fill="#6ee7b7" font-size="10.5" font-weight="700" font-family="monospace" text-anchor="middle">EXASCALE</text>

      <line x1="${xIdeal}" y1="${barY - 12}" x2="${xIdeal}" y2="${barY + barH + 2}" stroke="#f8fafc" stroke-width="1.8"/>
      <text x="${xIdeal}" y="${barY - 16}" fill="#e2e8f0" font-size="10.5" font-family="monospace" text-anchor="middle">r_ideal = 1</text>

      <line x1="${xWork}" y1="${barY - 12}" x2="${xWork}" y2="${barY + barH + 2}" stroke="#fcd34d" stroke-width="1.8"/>
      <text x="${xWork}" y="${barY - 16}" fill="#fcd34d" font-size="10.5" font-family="monospace" text-anchor="middle">r_work = 1.4e8</text>

      <line x1="${xTime}" y1="${barY - 12}" x2="${xTime}" y2="${barY + barH + 2}" stroke="#6ee7b7" stroke-width="1.8"/>
      <text x="${xTime}" y="${barY - 16}" fill="#6ee7b7" font-size="10.5" font-family="monospace" text-anchor="middle">r_time = 3.4e13</text>

      ${ticks}

      <line x1="${xCur}" y1="${barY - 4}" x2="${xCur}" y2="${barY + barH + 26}" stroke="${needleCol}" stroke-width="3"/>
      <polygon points="${xCur - 6},${barY - 6} ${xCur + 6},${barY - 6} ${xCur},${barY + 2}" fill="${needleCol}"/>
      <rect x="${pillX}" y="${barY + barH + 28}" width="${pillW}" height="24" rx="6" fill="#0f172a" stroke="${needleCol}" stroke-width="1.5"/>
      <text x="${pillX + pillW / 2}" y="${barY + barH + 44}" fill="${needleCol}" font-size="11.5" font-weight="700" font-family="monospace" text-anchor="middle">r* = ${fmtSci(res.r_star)} (${res.log10Rstar.toFixed(1)}d)</text>
    `;
  }

  function renderFemocoTable() {
    const sc = FEMOCO.scenarios[state.femocoGqIdx];
    const headline = document.getElementById("femoco-headline");
    headline.textContent =
      "Anchored at 76 orbitals (9.99e8 Toffolis, r* = " + fmtSci(FEMOCO.r_star_ref) +
      " PRICE_DECIDED). Scaling 5.32x to 404 orbitals with g_Q = " + sc.g_Q.toFixed(1) +
      " requires classical exponent g_cl > " + sc.critical_g_cl_for_exascale.toFixed(2) +
      " to clear exascale r_time (3.4e13).";

    const tbody = document.querySelector("#femoco-table tbody");
    tbody.innerHTML = sc.rows.map((r) => {
      const cls = r.clears_exascale ? "b-pass" : (r.hardware_band === "PRICE_DECIDED" ? "b-warn" : "b-fail");
      return `<tr>
        <td>O(N<sup>${r.g_cl.toFixed(1)}</sup>)</td>
        <td>+${r.delta_g.toFixed(1)}</td>
        <td>${fmtSci(r.C_cl_404)}</td>
        <td>${fmtSci(r.G_tot_404)}</td>
        <td>${fmtSci(r.r_star_404)}</td>
        <td><span class="badge-sm ${cls}">${r.hardware_band}</span></td>
      </tr>`;
    }).join("");
  }

  function syncControlsFromState() {
    document.getElementById("s-gcl").value = state.g_cl;
    document.getElementById("s-gkappa").value = state.g_kappa;
    document.getElementById("s-gg").value = state.g_G;
    document.getElementById("sel-loading").value = state.data_loading;
    document.getElementById("sel-speedup").value = state.claimed_speedup;
    document.getElementById("sel-rmode").value = state.readout_mode;
    document.getElementById("in-D").value = state.D;
    document.getElementById("in-Deff").value = state.D_eff;
    document.getElementById("in-psucc").value = state.p_succ;
    document.getElementById("in-f").value = state.f;
    document.getElementById("s-eps").value = Math.log10(state.eps).toFixed(2);
    document.getElementById("s-ccl").value = Math.log10(state.C_cl).toFixed(2);
    document.getElementById("s-gtot").value = Math.log10(state.G_tot).toFixed(2);

    document.getElementById("btn-deliv-func").classList.toggle("active", state.deliverable === "functional");
    document.getElementById("btn-deliv-vec").classList.toggle("active", state.deliverable === "full_vector");

    document.querySelectorAll(".preset-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.presetId === state.activePresetId);
    });
  }

  function updateUI() {
    const res = evaluateModel(state);

    document.getElementById("v-gcl").textContent = state.g_cl.toFixed(2);
    document.getElementById("v-gkappa").textContent = state.g_kappa.toFixed(2);
    document.getElementById("v-gg").textContent = res.g_G_eff.toFixed(2) + (res.floorApplied ? " (floor)" : "");
    document.getElementById("floor-note").textContent = res.floorApplied
      ? "Circuit No-QRAM floor enforced: g_G elevated from " + state.g_G.toFixed(2) + " to 0.50."
      : "";
    document.getElementById("v-eps").textContent = fmtSci(state.eps);
    document.getElementById("v-ccl").textContent = fmtSci(state.C_cl);
    document.getElementById("v-gtot").textContent = fmtSci(state.G_tot);

    const banner = document.getElementById("verdict-banner");
    banner.className = "verdict-banner " + (
      res.verdict === "PASS" ? "v-pass" : (res.verdict === "PRICE_DECIDED" || res.verdict === "MARGINAL" ? "v-warn" : "v-fail")
    );
    document.getElementById("verdict-tag").textContent = res.verdict;
    document.getElementById("active-title").textContent = state.name;
    document.getElementById("verdict-reason").textContent = res.reason;

    document.getElementById("m-margin").textContent = (res.delta_g >= 0 ? "+" : "") + res.delta_g.toFixed(2);
    document.getElementById("m-stage1-sub").textContent =
      "g_Q = " + res.g_Q.toFixed(2) + " vs g_cl = " + state.g_cl.toFixed(2) + " (" + res.stage1Status + ")";

    if (res.log10Nstar === null) {
      document.getElementById("m-nstar").textContent = "None";
      document.getElementById("m-nstar-sub").textContent = "No asymptotic crossover (delta_g <= 0)";
    } else if (res.log10Nstar > 300) {
      document.getElementById("m-nstar").textContent = "10^" + res.log10Nstar.toFixed(0);
      document.getElementById("m-nstar-sub").textContent = "Astronomical crossover (p = " + res.p + ")";
    } else {
      document.getElementById("m-nstar").textContent = fmtSci(Math.pow(10, res.log10Nstar));
      document.getElementById("m-nstar-sub").textContent =
        "log10(n*) = " + res.log10Nstar.toFixed(2) + " (" + res.effMode + ", p=" + res.p + ")";
    }

    document.getElementById("m-rstar").textContent = fmtSci(res.r_star);
    document.getElementById("m-rstar-sub").textContent = res.band + " (log10 = " + res.log10Rstar.toFixed(2) + ")";
    document.getElementById("m-rsamp").textContent = fmtSci(res.R_samp);
    document.getElementById("m-rcoh").textContent = fmtSci(res.R_coh);

    const gapDec = Math.log10(C.r_time) - res.log10Rstar;
    document.getElementById("m-gap").textContent = (gapDec <= 0 ? "CLEARS (" : "+") + Math.abs(gapDec).toFixed(2) + (gapDec <= 0 ? " dec)" : " dec");
    document.getElementById("m-gap-sub").textContent = gapDec <= 0 ? "Above exascale r_time" : "Orders of magnitude below r_time";

    document.getElementById("bench-notes").textContent = state.notes ||
      "Custom configuration. Use 'Copy CLI Claim JSON' to run the exact same audit with quantum-audit --claim-json.";

    renderStage1Plane(res);
    renderStage2Gauge(res);
  }

  function loadPreset(preset) {
    state.activePresetId = preset.id;
    state.name = preset.name;
    state.notes = preset.summary + " " + preset.notes;
    state.g_cl = preset.g_cl;
    state.g_kappa = preset.g_kappa;
    state.g_G = preset.g_G;
    state.deliverable = preset.deliverable;
    state.data_loading = preset.data_loading;
    state.claimed_speedup = preset.claimed_speedup;
    state.readout_mode = preset.readout_mode;
    state.D = preset.D;
    state.D_eff = preset.D_eff;
    state.p_succ = preset.p_succ;
    state.f = preset.f;
    state.eps = preset.eps;
    state.C_cl = preset.C_cl;
    state.G_tot = preset.G_tot;
    syncControlsFromState();
    updateUI();
  }

  // Build preset buttons
  const bar = document.getElementById("presets-bar");
  PRESETS.forEach((p) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "preset-btn";
    btn.dataset.presetId = p.id;
    const dotCls = p.paper_verdict === "PASS" ? "dot-pass" : (p.paper_verdict === "PRICE_DECIDED" ? "dot-warn" : "dot-fail");
    btn.innerHTML = `<span class="dot ${dotCls}"></span><span>${p.short_label}</span>`;
    btn.addEventListener("click", () => loadPreset(p));
    bar.appendChild(btn);
  });

  function markCustom() {
    state.activePresetId = null;
    state.name = "Custom Quantum Linear-Solver Claim";
    state.notes = "";
    document.querySelectorAll(".preset-btn").forEach((b) => b.classList.remove("active"));
  }

  // Wire controls
  document.getElementById("s-gcl").addEventListener("input", (e) => { markCustom(); state.g_cl = parseFloat(e.target.value); updateUI(); });
  document.getElementById("s-gkappa").addEventListener("input", (e) => { markCustom(); state.g_kappa = parseFloat(e.target.value); updateUI(); });
  document.getElementById("s-gg").addEventListener("input", (e) => { markCustom(); state.g_G = parseFloat(e.target.value); updateUI(); });
  document.getElementById("s-eps").addEventListener("input", (e) => { markCustom(); state.eps = Math.pow(10, parseFloat(e.target.value)); updateUI(); });
  document.getElementById("s-ccl").addEventListener("input", (e) => { markCustom(); state.C_cl = Math.pow(10, parseFloat(e.target.value)); updateUI(); });
  document.getElementById("s-gtot").addEventListener("input", (e) => { markCustom(); state.G_tot = Math.pow(10, parseFloat(e.target.value)); updateUI(); });

  document.getElementById("sel-loading").addEventListener("change", (e) => { markCustom(); state.data_loading = e.target.value; updateUI(); });
  document.getElementById("sel-speedup").addEventListener("change", (e) => { markCustom(); state.claimed_speedup = e.target.value; updateUI(); });
  document.getElementById("sel-rmode").addEventListener("change", (e) => { markCustom(); state.readout_mode = e.target.value; updateUI(); });

  document.getElementById("in-D").addEventListener("input", (e) => {
    markCustom();
    state.D = Math.max(1, parseFloat(e.target.value) || 1);
    if (state.D_eff > state.D) { state.D_eff = state.D; document.getElementById("in-Deff").value = state.D_eff; }
    updateUI();
  });
  document.getElementById("in-Deff").addEventListener("input", (e) => {
    markCustom();
    state.D_eff = Math.min(state.D, Math.max(1, parseFloat(e.target.value) || 1));
    updateUI();
  });
  document.getElementById("in-psucc").addEventListener("input", (e) => { markCustom(); state.p_succ = Math.min(1, Math.max(1e-4, parseFloat(e.target.value) || 0.5)); updateUI(); });
  document.getElementById("in-f").addEventListener("input", (e) => { markCustom(); state.f = Math.min(1, Math.max(1e-4, parseFloat(e.target.value) || 0.5)); updateUI(); });

  ["btn-deliv-func", "btn-deliv-vec"].forEach((id) => {
    document.getElementById(id).addEventListener("click", (e) => {
      markCustom();
      state.deliverable = e.currentTarget.dataset.deliverable;
      if (state.deliverable === "functional") { state.D = 1; state.D_eff = 1; }
      else if (state.D <= 1) { state.D = 10000; state.D_eff = 10000; }
      syncControlsFromState();
      updateUI();
    });
  });

  document.getElementById("btn-gq-25").addEventListener("click", () => {
    state.femocoGqIdx = 0;
    document.getElementById("btn-gq-25").classList.add("active");
    document.getElementById("btn-gq-30").classList.remove("active");
    renderFemocoTable();
  });
  document.getElementById("btn-gq-30").addEventListener("click", () => {
    state.femocoGqIdx = 1;
    document.getElementById("btn-gq-30").classList.add("active");
    document.getElementById("btn-gq-25").classList.remove("active");
    renderFemocoTable();
  });

  document.getElementById("btn-copy-json").addEventListener("click", () => {
    const claim = {
      name: state.name,
      g_cl: Number(state.g_cl.toFixed(3)),
      g_kappa: Number(state.g_kappa.toFixed(3)),
      g_G: Number(state.g_G.toFixed(3)),
      deliverable: state.deliverable,
      data_loading: state.data_loading,
      claimed_speedup: state.claimed_speedup,
      readout_mode: state.readout_mode,
      D: state.D,
      D_eff: state.D_eff,
      p_succ: state.p_succ,
      f: state.f,
      eps: Number(state.eps.toExponential(3)),
      C_cl: Number(state.C_cl.toExponential(3)),
      G_tot: Number(state.G_tot.toExponential(3))
    };
    const txt = JSON.stringify(claim, null, 2);
    const status = document.getElementById("copy-status");
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(txt).then(() => {
        status.textContent = "Copied claim JSON!";
        setTimeout(() => { status.textContent = ""; }, 2200);
      });
    } else {
      status.textContent = txt.slice(0, 48) + "...";
    }
  });

  // Boot with Nitrogenase FeMoco preset
  renderFemocoTable();
  loadPreset(PRESETS[PRESETS.length - 1]);
})();
</script>
</body>
</html>
"""
    return html.replace("__PAYLOAD_JSON__", payload_json)


def export_web_calculator(output_path: Union[str, Path]) -> Path:
    """Write the standalone HTML/JS Web Calculator to ``output_path``."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render_web_calculator_html(), encoding="utf-8")
    return target
