from __future__ import annotations

import json
import math
import os
import sys
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PAPERS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(PAPERS_DIR)
BENCHMARK_JSON = os.path.join(REPO_ROOT, "benchmark_results.json")
SUPPLEMENTAL_JSON = os.path.join(PAPERS_DIR, "supplemental_metrics.json")

PAPER04_FIG_DIR = os.path.join(PAPERS_DIR, "04_treecode_decoy_guard", "figures")
PAPER06_FIG_DIR = os.path.join(PAPERS_DIR, "06_bol_adapt_div", "figures")

# Okabe-Ito inspired publication palette (colorblind-safe, high print contrast)
PALETTE = {
    "navy": (27, 54, 93),        # #1B365D
    "teal": (0, 128, 128),       # #008080
    "blue": (0, 114, 178),       # #0072B2
    "orange": (213, 94, 0),      # #D55E00
    "amber": (230, 159, 0),      # #E69F00
    "purple": (122, 62, 157),    # #7A3E9D
    "green": (0, 158, 115),      # #009E73
    "red": (192, 42, 42),        # #C02A2A
    "slate": (92, 102, 112),     # #5C6670
    "gray": (150, 158, 166),     # #969EA6
    "light_grid": (228, 232, 237),
    "axis": (45, 52, 60),
    "bg": (255, 255, 255),
    "panel_bg": (250, 251, 253),
}


def rgb_hex(rgb: Tuple[int, int, int]) -> str:
    return "#{:02X}{:02X}{:02X}".format(rgb[0], rgb[1], rgb[2])


def pgf_rgb(rgb: Tuple[int, int, int]) -> str:
    return f"{{rgb,255:red,{rgb[0]};green,{rgb[1]};blue,{rgb[2]}}}"


def xml_escape(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/SFNS.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if os.path.isfile(path):
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> Tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return int(bbox[2] - bbox[0]), int(bbox[3] - bbox[1])


def _draw_rotated_label(
    img: Image.Image,
    text: str,
    center_x: int,
    center_y: int,
    font: ImageFont.ImageFont,
    color: Tuple[int, int, int],
) -> None:
    tmp = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    td = ImageDraw.Draw(tmp)
    w, h = _text_size(td, text, font)
    pad = 8
    canvas = Image.new("RGBA", (w + 2 * pad, h + 2 * pad), (0, 0, 0, 0))
    cd = ImageDraw.Draw(canvas)
    cd.text((pad, pad), text, fill=(color[0], color[1], color[2], 255), font=font)
    rot = canvas.rotate(90, expand=True)
    px = int(center_x - rot.width // 2)
    py = int(center_y - rot.height // 2)
    img.paste(rot, (px, py), rot)


def _draw_dashed_line(
    draw: ImageDraw.ImageDraw,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    color: Tuple[int, int, int],
    width: int = 2,
    dash: int = 10,
    gap: int = 6,
) -> None:
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    dist = math.hypot(dx, dy)
    if dist < 1e-6:
        return
    ux, uy = dx / dist, dy / dist
    pos = 0.0
    while pos < dist:
        end = min(pos + dash, dist)
        draw.line(
            [(p0[0] + ux * pos, p0[1] + uy * pos), (p0[0] + ux * end, p0[1] + uy * end)],
            fill=color,
            width=width,
        )
        pos += dash + gap


def _draw_marker(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    shape: str,
    color: Tuple[int, int, int],
    radius: float = 5.5,
) -> None:
    r = radius
    if shape == "circle":
        draw.ellipse((x - r, y - r, x + r, y + r), fill=color, outline=(255, 255, 255), width=1)
    elif shape == "square":
        draw.rectangle((x - r, y - r, x + r, y + r), fill=color, outline=(255, 255, 255), width=1)
    elif shape == "diamond":
        pts = [(x, y - r * 1.2), (x + r * 1.2, y), (x, y + r * 1.2), (x - r * 1.2, y)]
        draw.polygon(pts, fill=color, outline=(255, 255, 255))
    elif shape == "triangle":
        pts = [(x, y - r * 1.25), (x + r * 1.15, y + r * 0.95), (x - r * 1.15, y + r * 0.95)]
        draw.polygon(pts, fill=color, outline=(255, 255, 255))
    else:
        draw.ellipse((x - r, y - r, x + r, y + r), fill=color, outline=(255, 255, 255), width=1)


def _svg_marker(x: float, y: float, shape: str, fill_hex: str, r: float = 4.2) -> str:
    if shape == "circle":
        return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r:.2f}" fill="{fill_hex}" stroke="#FFFFFF" stroke-width="1.0"/>'
    if shape == "square":
        return (
            f'<rect x="{x - r:.2f}" y="{y - r:.2f}" width="{2 * r:.2f}" height="{2 * r:.2f}" '
            f'fill="{fill_hex}" stroke="#FFFFFF" stroke-width="1.0"/>'
        )
    if shape == "diamond":
        rr = r * 1.25
        pts = f"{x:.2f},{y - rr:.2f} {x + rr:.2f},{y:.2f} {x:.2f},{y + rr:.2f} {x - rr:.2f},{y:.2f}"
        return f'<polygon points="{pts}" fill="{fill_hex}" stroke="#FFFFFF" stroke-width="1.0"/>'
    if shape == "triangle":
        pts = f"{x:.2f},{y - r * 1.3:.2f} {x + r * 1.2:.2f},{y + r * 1.0:.2f} {x - r * 1.2:.2f},{y + r * 1.0:.2f}"
        return f'<polygon points="{pts}" fill="{fill_hex}" stroke="#FFFFFF" stroke-width="1.0"/>'
    return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r:.2f}" fill="{fill_hex}"/>'


# ---------------------------------------------------------------------------
# Deterministic supplemental computations (5th-PC needle & 5-seed BOL)
# ---------------------------------------------------------------------------


def compute_supplemental_metrics() -> Dict[str, Any]:
    """Compute exact deterministic supplemental metrics directly from Labs 04 & 06."""
    lab04_dir = os.path.join(REPO_ROOT, "04_treecode_attention")
    lab06_dir = os.path.join(REPO_ROOT, "06_bol_optimizer")

    # 1) Lab 04: 5th-PC hidden needle stress test (exact protocol from test_lab.py seed=777)
    if lab04_dir not in sys.path:
        sys.path.insert(0, lab04_dir)
    from birch_tc import BirchTCConfig, BirchTCIndex, compute_attention_metrics, exact_sdpa  # type: ignore

    rng = np.random.default_rng(777)
    d = 64
    K_parts: List[np.ndarray] = []
    V_parts: List[np.ndarray] = []
    basis_all, _ = np.linalg.qr(rng.normal(size=(d, d)))
    for c in range(12):
        center = 5.0 * basis_all[:, c]
        K_parts.append(center[None, :] + rng.normal(0.0, 0.2, size=(50, d)))
        V_parts.append(rng.normal(0.0, 0.5, size=(50, d)))

    decoy_center = 5.0 * basis_all[:, 19]
    z4_raw = rng.normal(0.0, 1.0, size=(63, 4))
    z4_raw -= z4_raw.mean(axis=0, keepdims=True)
    q4, _ = np.linalg.qr(z4_raw)
    z4 = q4 * math.sqrt(64.0 * 0.28)
    K_dec = decoy_center[None, :] + np.dot(z4, basis_all[:, 20:24].T)
    u_hidden = basis_all[:, 24]
    k_needle = decoy_center + 3.8 * u_hidden
    v_needle = 12.0 * basis_all[:, 30]
    K_dec_full = np.vstack([K_dec, k_needle[None, :]])
    V_dec_full = np.vstack([rng.normal(0.0, 0.2, size=(63, d)), v_needle[None, :]])

    K = np.vstack(K_parts + [K_dec_full])
    V = np.vstack(V_parts + [V_dec_full])
    needle_idx = K.shape[0] - 1

    cfg = BirchTCConfig(max_leaf_size=64, threshold=1.8, rank=4, beta=2.2, tau_0=0.05)
    index = BirchTCIndex(cfg).build(K, V)
    needle_lid = next(lf.leaf_id for lf in index.leaves if needle_idx in lf.indices)
    lf = index.leaves[needle_lid]

    q = (3.2 * math.sqrt(d)) * u_hidden + (1.1 * math.sqrt(d)) * basis_all[:, 0]
    q_tilde, _ = index._prepare_query(q)
    ex_out, _, ex_w = exact_sdpa(q, K, V)
    _, _, sigma_sq, _ = index.quadrupole_m2p(q_tilde)

    res_van = index.attend(q, mode="birch_tc")
    res_og = index.attend(q, mode="birch_tc_outlier_guard")
    # Also check blanket Samuelson beta=sqrt(63) on the 5th-PC needle!
    cfg_sam = BirchTCConfig(
        max_leaf_size=64, threshold=1.8, rank=4, beta=math.sqrt(63.0), ucb_cap=12.0, tau_0=0.05
    )
    index_sam = BirchTCIndex(cfg_sam).build(K, V)
    res_sam = index_sam.attend(q, mode="birch_tc")

    m_van = compute_attention_metrics(ex_out, ex_w, res_van, index.leaves)
    m_sam = compute_attention_metrics(ex_out, ex_w, res_sam, index_sam.leaves)
    m_og = compute_attention_metrics(ex_out, ex_w, res_og, index.leaves)

    # Also compute diffuse prose crest factor distribution for Paper 04
    from demo import _make_prose_kv  # type: ignore

    rng_dp = np.random.default_rng(42)
    K_dp, V_dp, _, _ = _make_prose_kv(rng_dp, n_tokens=2048, d=64, n_clusters=40)
    idx_dp = BirchTCIndex(
        BirchTCConfig(max_leaf_size=64, threshold=2.20, rank=4, beta=2.2, tau_0=0.05)
    ).build(K_dp, V_dp)
    dp_crests = [float(x.crest_factor) for x in idx_dp.leaves if x.n > 1]

    fifth_pc = {
        "seed": 777,
        "num_tokens": int(K.shape[0]),
        "num_leaves": int(index.num_leaves),
        "needle_leaf_size": int(lf.n),
        "needle_leaf_radius": float(lf.radius),
        "needle_leaf_r_max": float(lf.r_max),
        "needle_leaf_crest_factor": float(lf.crest_factor),
        "needle_leaf_r_max_eff": float(lf.r_max_eff),
        "exact_needle_mass": float(ex_w[needle_idx]),
        "rank4_sigma_hat_sq": float(sigma_sq[0, needle_lid]),
        "vanilla_p2p_recall": 1.0 if bool(res_van.routing and res_van.routing.p2p_mask[needle_lid]) else 0.0,
        "vanilla_rel_l2": float(m_van["rel_l2_error"]),
        "vanilla_cosine_sim": float(m_van["cosine_sim"]),
        "samuelson_p2p_recall": 1.0 if bool(res_sam.routing and res_sam.routing.p2p_mask[needle_lid]) else 0.0,
        "samuelson_rel_l2": float(m_sam["rel_l2_error"]),
        "samuelson_cosine_sim": float(m_sam["cosine_sim"]),
        "outlier_guard_p2p_recall": 1.0 if bool(res_og.routing and res_og.routing.p2p_mask[needle_lid]) else 0.0,
        "outlier_guard_rel_l2": float(m_og["rel_l2_error"]),
        "outlier_guard_cosine_sim": float(m_og["cosine_sim"]),
        "diffuse_crest_min": float(min(dp_crests)),
        "diffuse_crest_max": float(max(dp_crests)),
        "diffuse_crest_mean": float(np.mean(dp_crests)),
        "diffuse_leaves_gt1": int(len(dp_crests)),
    }

    # 2) Lab 06: 5-seed robustness evaluation (un-cherry-picked sequential seeds 0..4)
    if lab06_dir not in sys.path:
        sys.path.insert(0, lab06_dir)
    from bol_opt.benchmark import run_scenario_a, run_scenario_b  # type: ignore

    seeds = [0, 1, 2, 3, 4]
    methods_a = [
        "Random Search",
        "GP-BO (Kriging Believer)",
        "Vanilla BOL (c=0.5)",
        "BOL-Adapt",
        "BOL-Div",
        "BOL-AdaptDiv",
    ]
    methods_b = [
        "Random Search",
        "GP-BO (Kriging Believer)",
        "Vanilla BOL (c=0.1)",
        "BOL-Adapt",
        "BOL-Div",
        "BOL-AdaptDiv",
    ]

    raw_a: Dict[str, Dict[str, List[float]]] = {
        m: {"regret": [], "diversity": [], "mean_c_t": []} for m in methods_a
    }
    raw_b: Dict[str, Dict[str, List[float]]] = {
        m: {"regret": [], "diversity": [], "mean_c_t": []} for m in methods_b
    }

    for s in seeds:
        sa = run_scenario_a(seed=s)["methods"]
        sb = run_scenario_b(seed=s)["methods"]
        for m in methods_a:
            raw_a[m]["regret"].append(float(sa[m]["final_regret"]))
            raw_a[m]["diversity"].append(float(sa[m]["mean_batch_diversity"]))
            if "mean_c_t" in sa[m]:
                raw_a[m]["mean_c_t"].append(float(sa[m]["mean_c_t"]))
        for m in methods_b:
            raw_b[m]["regret"].append(float(sb[m]["final_regret"]))
            raw_b[m]["diversity"].append(float(sb[m]["mean_batch_diversity"]))
            if "mean_c_t" in sb[m]:
                raw_b[m]["mean_c_t"].append(float(sb[m]["mean_c_t"]))

    def _summarize(raw: Dict[str, Dict[str, List[float]]]) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        for m, vals in raw.items():
            regs = vals["regret"]
            out[m] = {
                "regret_mean": float(np.mean(regs)),
                "regret_std": float(np.std(regs)),
                "regret_per_seed": regs,
                "diversity_mean": float(np.mean(vals["diversity"])),
                "mean_c_t": float(np.mean(vals["mean_c_t"])) if vals["mean_c_t"] else None,
                "zero_regret_hits": int(sum(r == 0.0 for r in regs)),
                "num_seeds": int(len(regs)),
            }
        return out

    return {
        "04_treecode_fifth_pc": fifth_pc,
        "06_bol_multiseed": {
            "seeds": seeds,
            "scenario_a": _summarize(raw_a),
            "scenario_b": _summarize(raw_b),
        },
    }


# ---------------------------------------------------------------------------
# Paper 04 Figure 1: Adversarial Decoy Failure vs. Diffuse Prose Overhead
# ---------------------------------------------------------------------------


def generate_paper04_fig1(bench: Dict[str, Any], supp: Dict[str, Any]) -> None:
    lab04 = bench["labs"]["04_treecode_attention"]["result"]["scenarios"]
    adv = lab04["adversarial_decoy_needle"]["methods"]
    diff = lab04["diffuse_prose"]["methods"]
    fpc = supp["04_treecode_fifth_pc"]

    # Panel A: Rel L2 error on Adversarial Decoy (high-z) and 5th-PC Hidden Needle
    methods_a = [
        ("Vanilla\n(beta=2.2)", adv["birch_tc"]["rel_l2_error"], fpc["vanilla_rel_l2"], "0%", "0%"),
        ("Samuelson\n(beta=7.81)", adv["samuelson_beta"]["rel_l2_error"], fpc["samuelson_rel_l2"], "100%", "0%"),
        ("Outlier Guard\n(Ours, +1f)", adv["birch_tc_outlier_guard"]["rel_l2_error"], fpc["outlier_guard_rel_l2"], "100%", "100%"),
    ]
    # Panel B: Diffuse Prose Pareto — P2P Token % vs Rel L2 Error
    pts_b = [
        ("BIRCH-TC (Vanilla)", diff["birch_tc"]["p2p_token_fraction"] * 100.0, diff["birch_tc"]["rel_l2_error"], PALETTE["blue"], "circle"),
        ("Outlier Guard (Ours)", diff["birch_tc_outlier_guard"]["p2p_token_fraction"] * 100.0, diff["birch_tc_outlier_guard"]["rel_l2_error"], PALETTE["green"], "diamond"),
        ("4-Bit P2P (Ours)", diff["birch_tc_4bit_p2p"]["p2p_token_fraction"] * 100.0, diff["birch_tc_4bit_p2p"]["rel_l2_error"], PALETTE["teal"], "square"),
        ("Samuelson (beta=7.35)", diff["samuelson_beta"]["p2p_token_fraction"] * 100.0, diff["samuelson_beta"]["rel_l2_error"], PALETTE["orange"], "triangle"),
        ("Monopole (p=0)", diff["monopole"]["p2p_token_fraction"] * 100.0, diff["monopole"]["rel_l2_error"], PALETTE["slate"], "square"),
    ]

    # ---- 1. LaTeX PGFPlots (.tex) ----
    tex_lines = [
        "% Auto-generated by papers/generate_figures.py from benchmark_results.json",
        "\\begin{tikzpicture}",
        "\\begin{groupplot}[",
        "  group style={group size=2 by 1, horizontal sep=1.55cm},",
        "  width=0.47\\textwidth,",
        "  height=4.8cm,",
        "  grid=major,",
        "  grid style={dashed, gray!30},",
        "  tick label style={font=\\scriptsize},",
        "  label style={font=\\footnotesize},",
        "  title style={font=\\footnotesize\\bfseries, yshift=-2pt},",
        "  legend style={font=\\scriptsize, cells={anchor=west}, draw=gray!40, fill=white, fill opacity=0.92},",
        "]",
        "% Panel (a): Adversarial Decoy & 5th-PC Rel L2 Error",
        "\\nextgroupplot[",
        "  title={(a) Adversarial Decoy \\& 5th-PC Error},",
        "  ybar=3pt,",
        "  bar width=11pt,",
        "  ymin=0, ymax=1.42,",
        "  ylabel={Relative $L_2$ Error ($\\downarrow$)},",
        "  xtick={0,1,2},",
        "  xticklabels={{Vanilla\\\\($\\beta{=}2.2$)}, {Samuelson\\\\(blanket $\\beta$)}, {Outlier Guard\\\\(Ours, $+1$f)}},",
        "  xticklabel style={align=center, font=\\scriptsize},",
        "  enlarge x limits=0.25,",
        "  nodes near coords,",
        "  nodes near coords style={font=\\tiny, rotate=0, anchor=south, yshift=1pt},",
        "  point meta=explicit symbolic,",
        "  legend pos=north east,",
        "]",
        f"\\addplot[fill={pgf_rgb(PALETTE['red'])}, draw={pgf_rgb(PALETTE['axis'])}] coordinates {{",
        f"  (0,{adv['birch_tc']['rel_l2_error']:.5f}) [{adv['birch_tc']['rel_l2_error']:.3f}]",
        f"  (1,{adv['samuelson_beta']['rel_l2_error']:.5f}) [{adv['samuelson_beta']['rel_l2_error']:.3f}]",
        f"  (2,{adv['birch_tc_outlier_guard']['rel_l2_error']:.5f}) [{adv['birch_tc_outlier_guard']['rel_l2_error']:.3f}]",
        "};",
        "\\addlegendentry{High-$z$ Decoy ($z{=}7.75\\sigma$)}",
        f"\\addplot[fill={pgf_rgb(PALETTE['purple'])}, draw={pgf_rgb(PALETTE['axis'])}] coordinates {{",
        f"  (0,{fpc['vanilla_rel_l2']:.5f}) [{fpc['vanilla_rel_l2']:.3f}]",
        f"  (1,{fpc['samuelson_rel_l2']:.5f}) [{fpc['samuelson_rel_l2']:.3f}]",
        f"  (2,{fpc['outlier_guard_rel_l2']:.5f}) [{fpc['outlier_guard_rel_l2']:.3f}]",
        "};",
        "\\addlegendentry{5th-PC Needle ($\\hat{\\sigma}{=}0$)}",
        "% Panel (b): Diffuse Prose P2P Token % vs Rel L2",
        "\\nextgroupplot[",
        "  title={(b) Diffuse Prose: Accuracy vs.\\ P2P Traffic},",
        "  xlabel={P2P Token Fraction (\\%, $\\downarrow$)},",
        "  ylabel={Diffuse Prose Rel.\\ $L_2$ ($\\downarrow$)},",
        "  xmin=7.6, xmax=12.4,",
        "  ymin=0.015, ymax=0.043,",
        "  ytick={0.015,0.020,0.025,0.030,0.035,0.040},",
        "  yticklabels={0.015,0.020,0.025,0.030,0.035,0.040},",
        "]",
        f"\\addplot[only marks, mark=*, mark size=3.2pt, color={pgf_rgb(PALETTE['blue'])}] coordinates {{({diff['birch_tc']['p2p_token_fraction']*100:.2f},{diff['birch_tc']['rel_l2_error']:.5f})}};",
        f"\\addplot[only marks, mark=diamond*, mark size=4.2pt, color={pgf_rgb(PALETTE['green'])}] coordinates {{({diff['birch_tc_outlier_guard']['p2p_token_fraction']*100:.2f},{diff['birch_tc_outlier_guard']['rel_l2_error']:.5f})}};",
        f"\\addplot[only marks, mark=square*, mark size=2.8pt, color={pgf_rgb(PALETTE['teal'])}] coordinates {{({diff['birch_tc_4bit_p2p']['p2p_token_fraction']*100:.2f},{diff['birch_tc_4bit_p2p']['rel_l2_error']:.5f})}};",
        f"\\addplot[only marks, mark=triangle*, mark size=3.8pt, color={pgf_rgb(PALETTE['orange'])}] coordinates {{({diff['samuelson_beta']['p2p_token_fraction']*100:.2f},{diff['samuelson_beta']['rel_l2_error']:.5f})}};",
        f"\\addplot[only marks, mark=pentagon*, mark size=3.0pt, color={pgf_rgb(PALETTE['slate'])}] coordinates {{({diff['monopole']['p2p_token_fraction']*100:.2f},{diff['monopole']['rel_l2_error']:.5f})}};",
        f"\\node[font=\\tiny, anchor=north west, color={pgf_rgb(PALETTE['green'])}] at (axis cs:8.52,0.0182) {{\\textbf{{Guard \\& Vanilla (8.43\\%, 0.0185)}}}};",
        f"\\node[font=\\tiny, anchor=south west, color={pgf_rgb(PALETTE['teal'])}] at (axis cs:8.52,0.0204) {{4-Bit P2P (8.43\\%, 0.0192)}};",
        f"\\node[font=\\tiny, anchor=south east, color={pgf_rgb(PALETTE['orange'])}] at (axis cs:12.25,0.0238) {{Samuelson (+35.1\\% P2P, 0.0224)}};",
        f"\\node[font=\\tiny, anchor=west, color={pgf_rgb(PALETTE['slate'])}] at (axis cs:8.60,0.0388) {{Monopole $p{{=}}0$ (0.0388)}};",
        f"\\draw[->, thick, dashed, color={pgf_rgb(PALETTE['orange'])}] (axis cs:8.55,0.0188) -- (axis cs:11.22,0.0221);",
        "\\end{groupplot}",
        "\\end{tikzpicture}",
        "",
    ]
    with open(os.path.join(PAPER04_FIG_DIR, "fig1_decoy_vs_diffuse.tex"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(tex_lines))

    # ---- 2. Vector SVG & High-Res PIL PNG ----
    W, H = 1200, 480
    svg: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        '<rect width="100%" height="100%" fill="#FFFFFF"/>',
        '<style>text { font-family: Arial, Helvetica, sans-serif; }</style>',
    ]
    scale = 2
    img = Image.new("RGB", (W * scale, H * scale), PALETTE["bg"])
    draw = ImageDraw.Draw(img)
    f_title = _load_font(15 * scale, bold=True)
    f_axis = _load_font(12 * scale, bold=True)
    f_tick = _load_font(11 * scale, bold=False)
    f_small = _load_font(10 * scale, bold=False)
    f_small_b = _load_font(10 * scale, bold=True)

    # Panel A geometry
    ax1 = (90, 62, 560, 390)
    # Panel B geometry
    ax2 = (680, 62, 1160, 390)

    def _draw_panel_frame(box: Tuple[int, int, int, int], title: str) -> None:
        x0, y0, x1, y1 = box
        svg.append(
            f'<rect x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}" '
            f'fill="{rgb_hex(PALETTE["panel_bg"])}" stroke="{rgb_hex(PALETTE["axis"])}" stroke-width="1.2"/>'
        )
        svg.append(
            f'<text x="{(x0 + x1) / 2:.1f}" y="{y0 - 16}" text-anchor="middle" '
            f'font-size="15" font-weight="bold" fill="{rgb_hex(PALETTE["navy"])}">{xml_escape(title)}</text>'
        )
        draw.rectangle(
            (x0 * scale, y0 * scale, x1 * scale, y1 * scale),
            fill=PALETTE["panel_bg"],
            outline=PALETTE["axis"],
            width=2,
        )
        tw, _ = _text_size(draw, title, f_title)
        draw.text(((x0 + x1) * scale / 2 - tw / 2, (y0 - 30) * scale), title, fill=PALETTE["navy"], font=f_title)

    _draw_panel_frame(ax1, "(a) Adversarial Decoy & 5th-PC Needle Error")
    _draw_panel_frame(ax2, "(b) Diffuse Prose: Accuracy vs. P2P Traffic")

    # Panel A: Grouped Bar Chart
    x0, y0, x1, y1 = ax1
    y_max_a = 1.42
    for yt in [0.0, 0.25, 0.50, 0.75, 1.00, 1.25]:
        py = y1 - (yt / y_max_a) * (y1 - y0)
        svg.append(f'<line x1="{x0}" y1="{py:.1f}" x2="{x1}" y2="{py:.1f}" stroke="{rgb_hex(PALETTE["light_grid"])}" stroke-dasharray="4,3"/>')
        svg.append(f'<text x="{x0 - 8}" y="{py + 4:.1f}" text-anchor="end" font-size="11" fill="{rgb_hex(PALETTE["axis"])}">{yt:.2f}</text>')
        _draw_dashed_line(draw, (x0 * scale, py * scale), (x1 * scale, py * scale), PALETTE["light_grid"], width=1)
        lbl = f"{yt:.2f}"
        tw, th = _text_size(draw, lbl, f_tick)
        draw.text((x0 * scale - 14 - tw, py * scale - th / 2), lbl, fill=PALETTE["axis"], font=f_tick)

    # Y label A
    svg.append(
        f'<text x="26" y="{(y0 + y1) / 2:.1f}" text-anchor="middle" font-size="12" font-weight="bold" '
        f'fill="{rgb_hex(PALETTE["axis"])}" transform="rotate(-90 26 {(y0 + y1) / 2:.1f})">Relative L2 Error (lower is better)</text>'
    )
    _draw_rotated_label(img, "Relative L2 Error (lower is better)", 26 * scale, int((y0 + y1) * scale / 2), f_axis, PALETTE["axis"])

    group_centers = [x0 + (x1 - x0) * f for f in (0.20, 0.50, 0.80)]
    bar_w = 46
    for idx, (label, v_decoy, v_5pc, r_dec, r_5pc) in enumerate(methods_a):
        cx = group_centers[idx]
        for b_idx, (val, col, rec_txt) in enumerate([(v_decoy, PALETTE["red"], r_dec), (v_5pc, PALETTE["purple"], r_5pc)]):
            bx0 = cx - bar_w - 3 if b_idx == 0 else cx + 3
            bh = max(2.0, (val / y_max_a) * (y1 - y0))
            by0 = y1 - bh
            svg.append(
                f'<rect x="{bx0:.1f}" y="{by0:.1f}" width="{bar_w}" height="{bh:.1f}" '
                f'fill="{rgb_hex(col)}" stroke="{rgb_hex(PALETTE["axis"])}" stroke-width="0.9"/>'
            )
            draw.rectangle(
                (bx0 * scale, by0 * scale, (bx0 + bar_w) * scale, y1 * scale),
                fill=col,
                outline=PALETTE["axis"],
                width=2,
            )
            val_str = f"{val:.3f}"
            svg.append(
                f'<text x="{bx0 + bar_w / 2:.1f}" y="{by0 - 5:.1f}" text-anchor="middle" font-size="10" '
                f'font-weight="bold" fill="{rgb_hex(PALETTE["axis"])}">{val_str}</text>'
            )
            tw, th = _text_size(draw, val_str, f_small_b)
            draw.text(((bx0 + bar_w / 2) * scale - tw / 2, (by0 - 15) * scale), val_str, fill=PALETTE["axis"], font=f_small_b)

        for li, line in enumerate(label.split("\n")):
            svg.append(
                f'<text x="{cx:.1f}" y="{y1 + 18 + li * 14}" text-anchor="middle" font-size="11" '
                f'fill="{rgb_hex(PALETTE["axis"])}">{xml_escape(line)}</text>'
            )
            tw, _ = _text_size(draw, line, f_tick)
            draw.text((cx * scale - tw / 2, (y1 + 8 + li * 15) * scale), line, fill=PALETTE["axis"], font=f_tick)

    # Legend for Panel A (positioned cleanly above bars in top-right headroom)
    leg_a = [(PALETTE["red"], "High-z Decoy (z=7.75σ, n=62)"), (PALETTE["purple"], "5th-PC Needle (rank-4 σ=0)")]
    lx, ly = x1 - 216, y0 + 10
    svg.append(f'<rect x="{lx}" y="{ly}" width="206" height="44" fill="#FFFFFF" fill-opacity="0.95" stroke="#CCCCCC"/>')
    draw.rectangle((lx * scale, ly * scale, (lx + 206) * scale, (ly + 44) * scale), fill=(255, 255, 255), outline=(204, 204, 204), width=2)
    for li, (col, txt) in enumerate(leg_a):
        ry = ly + 9 + li * 18
        svg.append(f'<rect x="{lx + 8}" y="{ry}" width="12" height="10" fill="{rgb_hex(col)}"/>')
        svg.append(f'<text x="{lx + 26}" y="{ry + 9}" font-size="10.5" fill="{rgb_hex(PALETTE["axis"])}">{xml_escape(txt)}</text>')
        draw.rectangle(((lx + 8) * scale, ry * scale, (lx + 20) * scale, (ry + 10) * scale), fill=col)
        draw.text(((lx + 26) * scale, (ry - 1) * scale), txt, fill=PALETTE["axis"], font=f_small)

    # Panel B: Scatter Pareto
    x0, y0, x1, y1 = ax2
    xmin_b, xmax_b = 7.6, 12.4
    ymin_b, ymax_b = 0.015, 0.043

    def _map_b(xv: float, yv: float) -> Tuple[float, float]:
        px = x0 + (xv - xmin_b) / (xmax_b - xmin_b) * (x1 - x0)
        py = y1 - (yv - ymin_b) / (ymax_b - ymin_b) * (y1 - y0)
        return px, py

    for xt in [8.0, 9.0, 10.0, 11.0, 12.0]:
        px, _ = _map_b(xt, ymin_b)
        svg.append(f'<line x1="{px:.1f}" y1="{y0}" x2="{px:.1f}" y2="{y1}" stroke="{rgb_hex(PALETTE["light_grid"])}" stroke-dasharray="4,3"/>')
        svg.append(f'<text x="{px:.1f}" y="{y1 + 17}" text-anchor="middle" font-size="11" fill="{rgb_hex(PALETTE["axis"])}">{xt:.0f}%</text>')
        _draw_dashed_line(draw, (px * scale, y0 * scale), (px * scale, y1 * scale), PALETTE["light_grid"], width=1)
        lbl = f"{xt:.0f}%"
        tw, _ = _text_size(draw, lbl, f_tick)
        draw.text((px * scale - tw / 2, (y1 + 8) * scale), lbl, fill=PALETTE["axis"], font=f_tick)

    for yt in [0.015, 0.020, 0.025, 0.030, 0.035, 0.040]:
        _, py = _map_b(xmin_b, yt)
        svg.append(f'<line x1="{x0}" y1="{py:.1f}" x2="{x1}" y2="{py:.1f}" stroke="{rgb_hex(PALETTE["light_grid"])}" stroke-dasharray="4,3"/>')
        svg.append(f'<text x="{x0 - 8}" y="{py + 4:.1f}" text-anchor="end" font-size="11" fill="{rgb_hex(PALETTE["axis"])}">{yt:.3f}</text>')
        _draw_dashed_line(draw, (x0 * scale, py * scale), (x1 * scale, py * scale), PALETTE["light_grid"], width=1)
        lbl = f"{yt:.3f}"
        tw, th = _text_size(draw, lbl, f_tick)
        draw.text((x0 * scale - 14 - tw, py * scale - th / 2), lbl, fill=PALETTE["axis"], font=f_tick)

    svg.append(f'<text x="{(x0 + x1) / 2:.1f}" y="{y1 + 42}" text-anchor="middle" font-size="12" font-weight="bold" fill="{rgb_hex(PALETTE["axis"])}">P2P Token Fraction (%, lower is better)</text>')
    lbl_xb = "P2P Token Fraction (%, lower is better)"
    tw, _ = _text_size(draw, lbl_xb, f_axis)
    draw.text(((x0 + x1) * scale / 2 - tw / 2, (y1 + 30) * scale), lbl_xb, fill=PALETTE["axis"], font=f_axis)

    svg.append(
        f'<text x="615" y="{(y0 + y1) / 2:.1f}" text-anchor="middle" font-size="12" font-weight="bold" '
        f'fill="{rgb_hex(PALETTE["axis"])}" transform="rotate(-90 615 {(y0 + y1) / 2:.1f})">Diffuse Prose Rel. L2</text>'
    )
    _draw_rotated_label(img, "Diffuse Prose Rel. L2", 615 * scale, int((y0 + y1) * scale / 2), f_axis, PALETTE["axis"])

    # Arrow from Guard to Samuelson bloat
    p_guard = _map_b(diff["birch_tc_outlier_guard"]["p2p_token_fraction"] * 100.0, diff["birch_tc_outlier_guard"]["rel_l2_error"])
    p_sam = _map_b(diff["samuelson_beta"]["p2p_token_fraction"] * 100.0, diff["samuelson_beta"]["rel_l2_error"])
    svg.append(
        f'<line x1="{p_guard[0] + 10:.1f}" y1="{p_guard[1] - 2:.1f}" x2="{p_sam[0] - 10:.1f}" y2="{p_sam[1] + 2:.1f}" '
        f'stroke="{rgb_hex(PALETTE["orange"])}" stroke-width="1.8" stroke-dasharray="6,4"/>'
    )
    _draw_dashed_line(
        draw,
        ((p_guard[0] + 10) * scale, (p_guard[1] - 2) * scale),
        ((p_sam[0] - 10) * scale, (p_sam[1] + 2) * scale),
        PALETTE["orange"],
        width=3,
    )

    label_offsets = {
        "BIRCH-TC (Vanilla)": (12, 26),
        "Outlier Guard (Ours)": (12, 11),
        "4-Bit P2P (Ours)": (12, -26),
        "Samuelson (beta=7.35)": (-156, -24),
        "Monopole (p=0)": (12, 4),
    }
    for name, xv, yv, col, shape in pts_b:
        px, py = _map_b(xv, yv)
        svg.append(_svg_marker(px, py, shape, rgb_hex(col), r=6.2 if "Guard" in name else 5.2))
        _draw_marker(draw, px * scale, py * scale, shape, col, radius=11.0 if "Guard" in name else 9.0)
        dx, dy = label_offsets[name]
        txt = f"{name} ({xv:.2f}%, {yv:.4f})"
        svg.append(
            f'<text x="{px + dx:.1f}" y="{py + dy:.1f}" font-size="10.5" font-weight="{"bold" if "Guard" in name else "normal"}" '
            f'fill="{rgb_hex(col)}">{xml_escape(txt)}</text>'
        )
        draw.text(
            ((px + dx) * scale, (py + dy - 10) * scale),
            txt,
            fill=col,
            font=f_small_b if "Guard" in name else f_small,
        )

    svg.append("</svg>\n")
    with open(os.path.join(PAPER04_FIG_DIR, "fig1_decoy_vs_diffuse.svg"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(svg))
    img.save(os.path.join(PAPER04_FIG_DIR, "fig1_decoy_vs_diffuse.png"), format="PNG")


# ---------------------------------------------------------------------------
# Paper 04 Figure 2: 4-Bit P2P + Cold-Leaf Offload VRAM Compression
# ---------------------------------------------------------------------------


def generate_paper04_fig2(bench: Dict[str, Any]) -> None:
    dp = bench["labs"]["04_treecode_attention"]["result"]["scenarios"]["diffuse_prose"]
    vram = dp["vram"]
    methods = dp["methods"]

    # 128K single KV head MB projections (exact from benchmark_results.json)
    fp16_mb = vram["proj_128k_fp16_mb"]
    van_mb = vram["proj_128k_vanilla_birch_fp16_mb"]
    allres_mb = vram["proj_128k_quant_all_resident_mb"]
    offload_mb = vram["proj_128k_quant_offload_mb"]
    # Exact summary MB at 128K (scale_128k = 131072 / 2048 = 64)
    scale_128k = 131072.0 / vram["num_tokens"]
    sum_mb = (vram["summary_bytes"] * scale_128k) / (1024.0 * 1024.0)
    quant_all_kv_mb = allres_mb - sum_mb
    quant_hot_kv_mb = offload_mb - sum_mb

    # ---- 1. LaTeX PGFPlots (.tex) ----
    tex_lines = [
        "% Auto-generated by papers/generate_figures.py from benchmark_results.json",
        "\\begin{tikzpicture}",
        "\\begin{groupplot}[",
        "  group style={group size=2 by 1, horizontal sep=1.55cm},",
        "  width=0.47\\textwidth,",
        "  height=4.8cm,",
        "  grid=major,",
        "  grid style={dashed, gray!30},",
        "  tick label style={font=\\scriptsize},",
        "  label style={font=\\footnotesize},",
        "  title style={font=\\footnotesize\\bfseries, yshift=-2pt},",
        "  legend style={font=\\scriptsize, cells={anchor=west}, draw=gray!40, fill=white, fill opacity=0.92},",
        "]",
        "% Panel (a): Stacked 128K Single KV-Head VRAM Breakdown",
        "\\nextgroupplot[",
        "  title={(a) 128K Context VRAM per KV Head (MB)},",
        "  ybar stacked,",
        "  bar width=18pt,",
        "  ymin=0, ymax=46,",
        "  ylabel={GPU VRAM Footprint (MB, $\\downarrow$)},",
        "  xtick={0,1,2,3},",
        "  xticklabels={Dense\\\\FP16, Vanilla\\\\BIRCH-TC, 4-Bit P2P\\\\All-Res., 4-Bit P2P\\\\+ Offload},",
        "  xticklabel style={align=center, font=\\scriptsize},",
        "  enlarge x limits=0.20,",
        "  legend pos=north east,",
        "]",
        f"\\addplot[fill={pgf_rgb(PALETTE['blue'])}, draw={pgf_rgb(PALETTE['axis'])}] coordinates {{",
        f"  (0,{fp16_mb:.2f}) (1,{fp16_mb:.2f}) (2,{quant_all_kv_mb:.2f}) (3,{quant_hot_kv_mb:.2f})",
        "};",
        "\\addlegendentry{Resident KV Payload}",
        f"\\addplot[fill={pgf_rgb(PALETTE['amber'])}, draw={pgf_rgb(PALETTE['axis'])}] coordinates {{",
        f"  (0,0.00) (1,{sum_mb:.2f}) (2,{sum_mb:.2f}) (3,{sum_mb:.2f})",
        "};",
        "\\addlegendentry{FP16 P2M Summaries}",
        f"\\node[font=\\tiny\\bfseries, anchor=south] at (axis cs:0,{fp16_mb:.2f}) {{{fp16_mb:.1f}}};",
        f"\\node[font=\\tiny\\bfseries, anchor=south, color={pgf_rgb(PALETTE['red'])}] at (axis cs:1,{van_mb:.2f}) {{{van_mb:.1f} (+20\\%)}};",
        f"\\node[font=\\tiny\\bfseries, anchor=south, color={pgf_rgb(PALETTE['teal'])}] at (axis cs:2,{allres_mb:.2f}) {{{allres_mb:.1f}}};",
        f"\\node[font=\\tiny\\bfseries, anchor=south, color={pgf_rgb(PALETTE['green'])}] at (axis cs:3,{offload_mb:.2f}) {{{offload_mb:.1f}}};",
        "% Panel (b): Compression Ratio vs FP16 and FP32",
        "\\nextgroupplot[",
        "  title={(b) VRAM Compression Ratio vs.\\ Dense KV},",
        "  ybar=3pt,",
        "  bar width=11pt,",
        "  ymin=0, ymax=5.6,",
        "  ylabel={Compression Ratio ($\\times$, $\\uparrow$)},",
        "  xtick={0,1,2},",
        "  xticklabels={Vanilla\\\\BIRCH-TC, 4-Bit P2P\\\\All-Res., 4-Bit P2P\\\\+ Offload},",
        "  xticklabel style={align=center, font=\\scriptsize},",
        "  enlarge x limits=0.25,",
        "  nodes near coords,",
        "  nodes near coords style={font=\\tiny, anchor=south, yshift=1pt},",
        "  point meta=explicit symbolic,",
        "  legend pos=north west,",
        "]",
        f"\\addplot[fill={pgf_rgb(PALETTE['teal'])}, draw={pgf_rgb(PALETTE['axis'])}] coordinates {{",
        f"  (0,{1.0/vram['vanilla_overhead_vs_fp16']:.3f}) [{1.0/vram['vanilla_overhead_vs_fp16']:.2f}$\\times$]",
        f"  (1,{vram['total_compression_vs_fp16']:.3f}) [{vram['total_compression_vs_fp16']:.2f}$\\times$]",
        f"  (2,{vram['offload_compression_vs_fp16']:.3f}) [{vram['offload_compression_vs_fp16']:.2f}$\\times$]",
        "};",
        "\\addlegendentry{vs.\\ Dense FP16}",
        f"\\addplot[fill={pgf_rgb(PALETTE['navy'])}, draw={pgf_rgb(PALETTE['axis'])}] coordinates {{",
        f"  (0,{1.0/vram['vanilla_overhead_vs_fp32']:.3f}) [{1.0/vram['vanilla_overhead_vs_fp32']:.2f}$\\times$]",
        f"  (1,{vram['total_compression_vs_fp32']:.3f}) [{vram['total_compression_vs_fp32']:.2f}$\\times$]",
        f"  (2,{vram['offload_compression_vs_fp32']:.3f}) [{vram['offload_compression_vs_fp32']:.2f}$\\times$]",
        "};",
        "\\addlegendentry{vs.\\ Dense FP32}",
        "\\draw[dashed, gray!80, thick] (axis cs:-0.5,1.0) -- (axis cs:2.5,1.0);",
        "\\node[font=\\tiny, anchor=south west, color=gray!80, fill=white, inner sep=1pt] at (axis cs:-0.45,1.32) {dashed: 1.0$\\times$ dense parity};",
        "\\end{groupplot}",
        "\\end{tikzpicture}",
        "",
    ]
    with open(os.path.join(PAPER04_FIG_DIR, "fig2_vram_compression.tex"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(tex_lines))

    # ---- 2. Vector SVG & High-Res PIL PNG ----
    W, H = 1200, 480
    svg: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        '<rect width="100%" height="100%" fill="#FFFFFF"/>',
        '<style>text { font-family: Arial, Helvetica, sans-serif; }</style>',
    ]
    scale = 2
    img = Image.new("RGB", (W * scale, H * scale), PALETTE["bg"])
    draw = ImageDraw.Draw(img)
    f_title = _load_font(15 * scale, bold=True)
    f_axis = _load_font(12 * scale, bold=True)
    f_tick = _load_font(11 * scale, bold=False)
    f_small = _load_font(10 * scale, bold=False)
    f_small_b = _load_font(10 * scale, bold=True)

    ax1 = (90, 62, 560, 390)
    ax2 = (680, 62, 1160, 390)

    for box, title in [(ax1, "(a) 128K Context VRAM per KV Head (MB)"), (ax2, "(b) VRAM Compression Ratio vs. Dense KV")]:
        x0, y0, x1, y1 = box
        svg.append(
            f'<rect x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}" '
            f'fill="{rgb_hex(PALETTE["panel_bg"])}" stroke="{rgb_hex(PALETTE["axis"])}" stroke-width="1.2"/>'
        )
        svg.append(
            f'<text x="{(x0 + x1) / 2:.1f}" y="{y0 - 16}" text-anchor="middle" '
            f'font-size="15" font-weight="bold" fill="{rgb_hex(PALETTE["navy"])}">{xml_escape(title)}</text>'
        )
        draw.rectangle(
            (x0 * scale, y0 * scale, x1 * scale, y1 * scale),
            fill=PALETTE["panel_bg"],
            outline=PALETTE["axis"],
            width=2,
        )
        tw, _ = _text_size(draw, title, f_title)
        draw.text(((x0 + x1) * scale / 2 - tw / 2, (y0 - 30) * scale), title, fill=PALETTE["navy"], font=f_title)

    # Panel A: Stacked bars
    x0, y0, x1, y1 = ax1
    y_max = 46.0
    for yt in [0, 10, 20, 30, 40]:
        py = y1 - (yt / y_max) * (y1 - y0)
        svg.append(f'<line x1="{x0}" y1="{py:.1f}" x2="{x1}" y2="{py:.1f}" stroke="{rgb_hex(PALETTE["light_grid"])}" stroke-dasharray="4,3"/>')
        svg.append(f'<text x="{x0 - 8}" y="{py + 4:.1f}" text-anchor="end" font-size="11" fill="{rgb_hex(PALETTE["axis"])}">{yt}</text>')
        _draw_dashed_line(draw, (x0 * scale, py * scale), (x1 * scale, py * scale), PALETTE["light_grid"], width=1)
        lbl = str(yt)
        tw, th = _text_size(draw, lbl, f_tick)
        draw.text((x0 * scale - 14 - tw, py * scale - th / 2), lbl, fill=PALETTE["axis"], font=f_tick)

    svg.append(
        f'<text x="28" y="{(y0 + y1) / 2:.1f}" text-anchor="middle" font-size="12" font-weight="bold" '
        f'fill="{rgb_hex(PALETTE["axis"])}" transform="rotate(-90 28 {(y0 + y1) / 2:.1f})">GPU VRAM (MB, 128K 1 KV Head)</text>'
    )
    _draw_rotated_label(img, "GPU VRAM (MB, 128K 1 KV Head)", 28 * scale, int((y0 + y1) * scale / 2), f_axis, PALETTE["axis"])

    bars_a = [
        ("Dense\nFP16", fp16_mb, 0.0, f"{fp16_mb:.1f} MB", PALETTE["axis"]),
        ("Vanilla\nBIRCH-TC", fp16_mb, sum_mb, f"{van_mb:.1f} MB", PALETTE["red"]),
        ("4-Bit P2P\nAll-Res.", quant_all_kv_mb, sum_mb, f"{allres_mb:.1f} MB", PALETTE["teal"]),
        ("4-Bit P2P\n+ Offload", quant_hot_kv_mb, sum_mb, f"{offload_mb:.1f} MB", PALETTE["green"]),
    ]
    centers_a = [x0 + (x1 - x0) * (0.14 + 0.24 * i) for i in range(4)]
    bw = 58
    for cx, (lbl, kv_v, s_v, top_txt, top_col) in zip(centers_a, bars_a):
        h_kv = (kv_v / y_max) * (y1 - y0)
        h_s = (s_v / y_max) * (y1 - y0)
        bx0 = cx - bw / 2
        by_kv = y1 - h_kv
        by_top = y1 - h_kv - h_s
        svg.append(f'<rect x="{bx0:.1f}" y="{by_kv:.1f}" width="{bw}" height="{h_kv:.1f}" fill="{rgb_hex(PALETTE["blue"])}" stroke="{rgb_hex(PALETTE["axis"])}" stroke-width="0.9"/>')
        draw.rectangle((bx0 * scale, by_kv * scale, (bx0 + bw) * scale, y1 * scale), fill=PALETTE["blue"], outline=PALETTE["axis"], width=2)
        if h_s > 0.5:
            svg.append(f'<rect x="{bx0:.1f}" y="{by_top:.1f}" width="{bw}" height="{h_s:.1f}" fill="{rgb_hex(PALETTE["amber"])}" stroke="{rgb_hex(PALETTE["axis"])}" stroke-width="0.9"/>')
            draw.rectangle((bx0 * scale, by_top * scale, (bx0 + bw) * scale, by_kv * scale), fill=PALETTE["amber"], outline=PALETTE["axis"], width=2)
        svg.append(f'<text x="{cx:.1f}" y="{by_top - 6:.1f}" text-anchor="middle" font-size="10.5" font-weight="bold" fill="{rgb_hex(top_col)}">{top_txt}</text>')
        tw, _ = _text_size(draw, top_txt, f_small_b)
        draw.text((cx * scale - tw / 2, (by_top - 16) * scale), top_txt, fill=top_col, font=f_small_b)
        for li, ln in enumerate(lbl.split("\n")):
            svg.append(f'<text x="{cx:.1f}" y="{y1 + 18 + li * 14}" text-anchor="middle" font-size="11" fill="{rgb_hex(PALETTE["axis"])}">{xml_escape(ln)}</text>')
            tw, _ = _text_size(draw, ln, f_tick)
            draw.text((cx * scale - tw / 2, (y1 + 8 + li * 15) * scale), ln, fill=PALETTE["axis"], font=f_tick)

    # Legend A
    lx, ly = x1 - 196, y0 + 12
    svg.append(f'<rect x="{lx}" y="{ly}" width="186" height="46" fill="#FFFFFF" fill-opacity="0.92" stroke="#CCCCCC"/>')
    draw.rectangle((lx * scale, ly * scale, (lx + 186) * scale, (ly + 46) * scale), fill=(255, 255, 255), outline=(204, 204, 204), width=2)
    for li, (col, txt) in enumerate([(PALETTE["blue"], "Resident KV Payload"), (PALETTE["amber"], "FP16 P2M Summaries")]):
        ry = ly + 10 + li * 19
        svg.append(f'<rect x="{lx + 8}" y="{ry}" width="12" height="10" fill="{rgb_hex(col)}"/>')
        svg.append(f'<text x="{lx + 26}" y="{ry + 9}" font-size="10.5" fill="{rgb_hex(PALETTE["axis"])}">{txt}</text>')
        draw.rectangle(((lx + 8) * scale, ry * scale, (lx + 20) * scale, (ry + 10) * scale), fill=col)
        draw.text(((lx + 26) * scale, (ry - 1) * scale), txt, fill=PALETTE["axis"], font=f_small)

    # Panel B: Compression Ratios
    x0, y0, x1, y1 = ax2
    y_max_b = 5.6
    for yt in [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]:
        py = y1 - (yt / y_max_b) * (y1 - y0)
        is_parity = abs(yt - 1.0) < 1e-9
        col = PALETTE["slate"] if is_parity else PALETTE["light_grid"]
        svg.append(f'<line x1="{x0}" y1="{py:.1f}" x2="{x1}" y2="{py:.1f}" stroke="{rgb_hex(col)}" stroke-width="{"1.5" if is_parity else "1.0"}" stroke-dasharray="5,3"/>')
        svg.append(f'<text x="{x0 - 8}" y="{py + 4:.1f}" text-anchor="end" font-size="11" fill="{rgb_hex(PALETTE["axis"])}">{yt:.0f}x</text>')
        _draw_dashed_line(draw, (x0 * scale, py * scale), (x1 * scale, py * scale), col, width=3 if is_parity else 1)
        lbl = f"{yt:.0f}x"
        tw, th = _text_size(draw, lbl, f_tick)
        draw.text((x0 * scale - 14 - tw, py * scale - th / 2), lbl, fill=PALETTE["axis"], font=f_tick)

    svg.append(
        f'<text x="615" y="{(y0 + y1) / 2:.1f}" text-anchor="middle" font-size="12" font-weight="bold" '
        f'fill="{rgb_hex(PALETTE["axis"])}" transform="rotate(-90 615 {(y0 + y1) / 2:.1f})">Compression Ratio (higher is better)</text>'
    )
    _draw_rotated_label(img, "Compression Ratio (higher is better)", 615 * scale, int((y0 + y1) * scale / 2), f_axis, PALETTE["axis"])

    groups_b = [
        ("Vanilla\nBIRCH-TC", 1.0 / vram["vanilla_overhead_vs_fp16"], 1.0 / vram["vanilla_overhead_vs_fp32"]),
        ("4-Bit P2P\nAll-Res.", vram["total_compression_vs_fp16"], vram["total_compression_vs_fp32"]),
        ("4-Bit P2P\n+ Offload", vram["offload_compression_vs_fp16"], vram["offload_compression_vs_fp32"]),
    ]
    g_centers = [x0 + (x1 - x0) * f for f in (0.20, 0.50, 0.80)]
    bw2 = 46
    for cx, (lbl, r16, r32) in zip(g_centers, groups_b):
        for bi, (val, col) in enumerate([(r16, PALETTE["teal"]), (r32, PALETTE["navy"])]):
            bx0 = cx - bw2 - 3 if bi == 0 else cx + 3
            bh = (val / y_max_b) * (y1 - y0)
            by0 = y1 - bh
            svg.append(f'<rect x="{bx0:.1f}" y="{by0:.1f}" width="{bw2}" height="{bh:.1f}" fill="{rgb_hex(col)}" stroke="{rgb_hex(PALETTE["axis"])}" stroke-width="0.9"/>')
            draw.rectangle((bx0 * scale, by0 * scale, (bx0 + bw2) * scale, y1 * scale), fill=col, outline=PALETTE["axis"], width=2)
            vtxt = f"{val:.2f}x"
            if val < 1.0:
                # Place inside bar in crisp white so it never crosses the 1x parity line
                svg.append(f'<text x="{bx0 + bw2 / 2:.1f}" y="{by0 + 18:.1f}" text-anchor="middle" font-size="10.5" font-weight="bold" fill="#FFFFFF">{vtxt}</text>')
                tw, _ = _text_size(draw, vtxt, f_small_b)
                draw.text(((bx0 + bw2 / 2) * scale - tw / 2, (by0 + 8) * scale), vtxt, fill=(255, 255, 255), font=f_small_b)
            else:
                svg.append(f'<text x="{bx0 + bw2 / 2:.1f}" y="{by0 - 5:.1f}" text-anchor="middle" font-size="10.5" font-weight="bold" fill="{rgb_hex(PALETTE["axis"])}">{vtxt}</text>')
                tw, _ = _text_size(draw, vtxt, f_small_b)
                draw.text(((bx0 + bw2 / 2) * scale - tw / 2, (by0 - 15) * scale), vtxt, fill=PALETTE["axis"], font=f_small_b)
        for li, ln in enumerate(lbl.split("\n")):
            svg.append(f'<text x="{cx:.1f}" y="{y1 + 18 + li * 14}" text-anchor="middle" font-size="11" fill="{rgb_hex(PALETTE["axis"])}">{xml_escape(ln)}</text>')
            tw, _ = _text_size(draw, ln, f_tick)
            draw.text((cx * scale - tw / 2, (y1 + 8 + li * 15) * scale), ln, fill=PALETTE["axis"], font=f_tick)

    # Legend B
    lx, ly = x0 + 14, y0 + 12
    svg.append(f'<rect x="{lx}" y="{ly}" width="166" height="46" fill="#FFFFFF" fill-opacity="0.92" stroke="#CCCCCC"/>')
    draw.rectangle((lx * scale, ly * scale, (lx + 166) * scale, (ly + 46) * scale), fill=(255, 255, 255), outline=(204, 204, 204), width=2)
    for li, (col, txt) in enumerate([(PALETTE["teal"], "vs. Dense FP16 KV"), (PALETTE["navy"], "vs. Dense FP32 KV")]):
        ry = ly + 10 + li * 19
        svg.append(f'<rect x="{lx + 8}" y="{ry}" width="12" height="10" fill="{rgb_hex(col)}"/>')
        svg.append(f'<text x="{lx + 26}" y="{ry + 9}" font-size="10.5" fill="{rgb_hex(PALETTE["axis"])}">{txt}</text>')
        draw.rectangle(((lx + 8) * scale, ry * scale, (lx + 20) * scale, (ry + 10) * scale), fill=col)
        draw.text(((lx + 26) * scale, (ry - 1) * scale), txt, fill=PALETTE["axis"], font=f_small)

    # Subtle accuracy callout footer note on Panel B
    acc_note = f"Diffuse Prose Rel L2: Vanilla {methods['birch_tc']['rel_l2_error']:.5f} vs. 4-Bit P2P {methods['birch_tc_4bit_p2p']['rel_l2_error']:.5f} (Δ=+0.00070)"
    svg.append(f'<text x="{(x0 + x1) / 2:.1f}" y="{y1 + 52}" text-anchor="middle" font-size="10.5" fill="{rgb_hex(PALETTE["slate"])}">{xml_escape(acc_note)}</text>')
    tw, _ = _text_size(draw, acc_note, f_small)
    draw.text(((x0 + x1) * scale / 2 - tw / 2, (y1 + 42) * scale), acc_note, fill=PALETTE["slate"], font=f_small)

    svg.append("</svg>\n")
    with open(os.path.join(PAPER04_FIG_DIR, "fig2_vram_compression.svg"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(svg))
    img.save(os.path.join(PAPER04_FIG_DIR, "fig2_vram_compression.png"), format="PNG")


# ---------------------------------------------------------------------------
# Paper 06 Figure 1: Scenario A & Scenario B Regret Trajectories
# ---------------------------------------------------------------------------


def generate_paper06_fig1(bench: Dict[str, Any]) -> None:
    lab06 = bench["labs"]["06_bol_optimizer"]["result"]
    sa = lab06["scenario_a"]["methods"]
    sb = lab06["scenario_b"]["methods"]

    series_spec = [
        ("Random Search", "Random Search", "Random", PALETTE["gray"], "dotted", "circle", "o"),
        ("GP-BO (Kriging Believer)", "GP-BO (Kriging Believer)", "GP-BO", PALETTE["slate"], "dashed", "square", "square*"),
        ("Vanilla BOL (c=0.5)", "Vanilla BOL (c=0.1)", "Vanilla BOL", PALETTE["orange"], "dashdot", "triangle", "triangle*"),
        ("BOL-Adapt", "BOL-Adapt", "BOL-Adapt", PALETTE["purple"], "solid", "diamond", "diamond*"),
        ("BOL-Div", "BOL-Div", "BOL-Div", PALETTE["blue"], "solid", "circle", "*"),
        ("BOL-AdaptDiv", "BOL-AdaptDiv", "BOL-AdaptDiv", PALETTE["green"], "solid", "square", "pentagon*"),
    ]

    # ---- 1. LaTeX PGFPlots (.tex) ----
    tex_lines = [
        "% Auto-generated by papers/generate_figures.py from benchmark_results.json",
        "\\begin{tikzpicture}",
        "\\begin{groupplot}[",
        "  group style={group size=2 by 1, horizontal sep=1.45cm},",
        "  width=0.47\\textwidth,",
        "  height=4.8cm,",
        "  grid=major,",
        "  grid style={dashed, gray!30},",
        "  xlabel={BO Batch Round $t$ ($q{=}16$)},",
        "  ylabel={Simple Regret $f^* - f_{\\text{best}}$ ($\\downarrow$)},",
        "  xmin=0, xmax=10,",
        "  xtick={0,2,4,6,8,10},",
        "  tick label style={font=\\scriptsize},",
        "  label style={font=\\footnotesize},",
        "  title style={font=\\footnotesize\\bfseries, yshift=-2pt},",
        "]",
        "% Panel (a): Scenario A (High-D Multimodal)",
        "\\nextgroupplot[",
        "  title={(a) Scenario A: High-$D$ Multimodal ($N{=}4000, d{=}24$)},",
        "  ymin=0, ymax=2.85,",
        "  legend to name=bolregretlegend,",
        "  legend columns=6,",
        "  legend style={font=\\scriptsize, /tikz/every even column/.append style={column sep=6pt}, draw=gray!40},",
        "]",
    ]
    for ka, _kb, label, col, style, _sh, pgf_mark in series_spec:
        curve = sa[ka]["regret_curve"]
        coords = " ".join(f"({r},{v:.4f})" for r, v in enumerate(curve))
        lw = "1.45pt" if label.startswith("BOL-") else "1.05pt"
        ls = "" if style == "solid" else (", densely dashed" if style == "dashed" else (", densely dotted" if style == "dotted" else ", dashdotted"))
        tex_lines.append(
            f"\\addplot[color={pgf_rgb(col)}, line width={lw}{ls}, mark={pgf_mark}, mark size=1.8pt] coordinates {{{coords}}};"
        )
        tex_lines.append(f"\\addlegendentry{{{label}}}")

    tex_lines.extend([
        "% Panel (b): Scenario B (Misspecified Non-Stationary)",
        "\\nextgroupplot[",
        "  title={(b) Scenario B: Misspecified Non-Stat.\\ ($N{=}3200, d{=}16$)},",
        "  ymin=-0.1, ymax=3.65,",
        "  ylabel={},",
        "]",
    ])
    for _ka, kb, label, col, style, _sh, pgf_mark in series_spec:
        curve = sb[kb]["regret_curve"]
        coords = " ".join(f"({r},{v:.4f})" for r, v in enumerate(curve))
        lw = "1.45pt" if label.startswith("BOL-") else "1.05pt"
        ls = "" if style == "solid" else (", densely dashed" if style == "dashed" else (", densely dotted" if style == "dotted" else ", dashdotted"))
        tex_lines.append(
            f"\\addplot[color={pgf_rgb(col)}, line width={lw}{ls}, mark={pgf_mark}, mark size=1.8pt] coordinates {{{coords}}};"
        )

    tex_lines.extend([
        "\\end{groupplot}",
        "\\node[anchor=north] at ($(group c1r1.south)!0.5!(group c2r1.south) + (0,-0.88cm)$) {\\pgfplotslegendfromname{bolregretlegend}};",
        "\\end{tikzpicture}",
        "",
    ])
    with open(os.path.join(PAPER06_FIG_DIR, "fig1_regret_curves.tex"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(tex_lines))

    # ---- 2. Vector SVG & High-Res PIL PNG ----
    W, H = 1200, 500
    svg: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        '<rect width="100%" height="100%" fill="#FFFFFF"/>',
        '<style>text { font-family: Arial, Helvetica, sans-serif; }</style>',
    ]
    scale = 2
    img = Image.new("RGB", (W * scale, H * scale), PALETTE["bg"])
    draw = ImageDraw.Draw(img)
    f_title = _load_font(15 * scale, bold=True)
    f_axis = _load_font(12 * scale, bold=True)
    f_tick = _load_font(11 * scale, bold=False)
    f_small = _load_font(11 * scale, bold=False)

    panels = [
        ((88, 58, 565, 378), "(a) Scenario A: High-D Multimodal (N=4000, d=24)", sa, 0, 2.85, [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]),
        ((675, 58, 1152, 378), "(b) Scenario B: Misspecified Non-Stationary (N=3200, d=16)", sb, 1, 3.65, [0.0, 0.7, 1.4, 2.1, 2.8, 3.5]),
    ]

    for box, title, data_dict, key_idx, ymax, yticks in panels:
        x0, y0, x1, y1 = box
        svg.append(
            f'<rect x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}" '
            f'fill="{rgb_hex(PALETTE["panel_bg"])}" stroke="{rgb_hex(PALETTE["axis"])}" stroke-width="1.2"/>'
        )
        svg.append(
            f'<text x="{(x0 + x1) / 2:.1f}" y="{y0 - 16}" text-anchor="middle" '
            f'font-size="14.5" font-weight="bold" fill="{rgb_hex(PALETTE["navy"])}">{xml_escape(title)}</text>'
        )
        draw.rectangle(
            (x0 * scale, y0 * scale, x1 * scale, y1 * scale),
            fill=PALETTE["panel_bg"],
            outline=PALETTE["axis"],
            width=2,
        )
        tw, _ = _text_size(draw, title, f_title)
        draw.text(((x0 + x1) * scale / 2 - tw / 2, (y0 - 30) * scale), title, fill=PALETTE["navy"], font=f_title)

        def _map(rx: float, ry: float) -> Tuple[float, float]:
            px = x0 + (rx / 10.0) * (x1 - x0)
            py = y1 - (ry / ymax) * (y1 - y0)
            return px, py

        for xt in [0, 2, 4, 6, 8, 10]:
            px, _ = _map(float(xt), 0.0)
            svg.append(f'<line x1="{px:.1f}" y1="{y0}" x2="{px:.1f}" y2="{y1}" stroke="{rgb_hex(PALETTE["light_grid"])}" stroke-dasharray="4,3"/>')
            svg.append(f'<text x="{px:.1f}" y="{y1 + 17}" text-anchor="middle" font-size="11" fill="{rgb_hex(PALETTE["axis"])}">{xt}</text>')
            _draw_dashed_line(draw, (px * scale, y0 * scale), (px * scale, y1 * scale), PALETTE["light_grid"], width=1)
            tw, _ = _text_size(draw, str(xt), f_tick)
            draw.text((px * scale - tw / 2, (y1 + 7) * scale), str(xt), fill=PALETTE["axis"], font=f_tick)

        for yt in yticks:
            _, py = _map(0.0, yt)
            svg.append(f'<line x1="{x0}" y1="{py:.1f}" x2="{x1}" y2="{py:.1f}" stroke="{rgb_hex(PALETTE["light_grid"])}" stroke-dasharray="4,3"/>')
            svg.append(f'<text x="{x0 - 8}" y="{py + 4:.1f}" text-anchor="end" font-size="11" fill="{rgb_hex(PALETTE["axis"])}">{yt:.1f}</text>')
            _draw_dashed_line(draw, (x0 * scale, py * scale), (x1 * scale, py * scale), PALETTE["light_grid"], width=1)
            lbl = f"{yt:.1f}"
            tw, th = _text_size(draw, lbl, f_tick)
            draw.text((x0 * scale - 14 - tw, py * scale - th / 2), lbl, fill=PALETTE["axis"], font=f_tick)

        xlbl = "BO Batch Round t (q = 16)"
        svg.append(f'<text x="{(x0 + x1) / 2:.1f}" y="{y1 + 40}" text-anchor="middle" font-size="12" font-weight="bold" fill="{rgb_hex(PALETTE["axis"])}">{xlbl}</text>')
        tw, _ = _text_size(draw, xlbl, f_axis)
        draw.text(((x0 + x1) * scale / 2 - tw / 2, (y1 + 28) * scale), xlbl, fill=PALETTE["axis"], font=f_axis)

        if key_idx == 0:
            svg.append(
                f'<text x="26" y="{(y0 + y1) / 2:.1f}" text-anchor="middle" font-size="12" font-weight="bold" '
                f'fill="{rgb_hex(PALETTE["axis"])}" transform="rotate(-90 26 {(y0 + y1) / 2:.1f})">Simple Regret f* - f_best</text>'
            )
            _draw_rotated_label(img, "Simple Regret f* - f_best", 26 * scale, int((y0 + y1) * scale / 2), f_axis, PALETTE["axis"])

        for spec in series_spec:
            mkey = spec[key_idx]
            col, style, shape = spec[3], spec[4], spec[5]
            curve = data_dict[mkey]["regret_curve"]
            pts = [_map(float(r), float(v)) for r, v in enumerate(curve)]
            dash_attr = (
                ' stroke-dasharray="6,4"'
                if style == "dashed"
                else (' stroke-dasharray="2,3"' if style == "dotted" else (' stroke-dasharray="8,3,2,3"' if style == "dashdot" else ""))
            )
            sw = 2.6 if spec[2].startswith("BOL-") else 1.8
            pts_str = " ".join(f"{px:.1f},{py:.1f}" for px, py in pts)
            svg.append(f'<polyline fill="none" stroke="{rgb_hex(col)}" stroke-width="{sw}"{dash_attr} points="{pts_str}"/>')

            for i in range(len(pts) - 1):
                p0 = (pts[i][0] * scale, pts[i][1] * scale)
                p1 = (pts[i + 1][0] * scale, pts[i + 1][1] * scale)
                if style == "solid":
                    draw.line([p0, p1], fill=col, width=5 if spec[2].startswith("BOL-") else 3)
                else:
                    _draw_dashed_line(draw, p0, p1, col, width=3, dash=10 if style != "dotted" else 4, gap=6)
            for px, py in pts:
                svg.append(_svg_marker(px, py, shape, rgb_hex(col), r=4.0))
                _draw_marker(draw, px * scale, py * scale, shape, col, radius=7.5)

    # Unified horizontal legend at bottom
    lx0, ly0 = 105, 444
    svg.append(f'<rect x="{lx0 - 15}" y="{ly0 - 14}" width="1020" height="36" rx="4" fill="#FFFFFF" stroke="#D0D5DD"/>')
    draw.rectangle(((lx0 - 15) * scale, (ly0 - 14) * scale, (lx0 + 1005) * scale, (ly0 + 22) * scale), fill=(255, 255, 255), outline=(208, 213, 221), width=2)
    step_x = 168
    for idx, spec in enumerate(series_spec):
        label, col, shape = spec[2], spec[3], spec[5]
        cx = lx0 + idx * step_x
        svg.append(f'<line x1="{cx}" y1="{ly0 + 4}" x2="{cx + 24}" y2="{ly0 + 4}" stroke="{rgb_hex(col)}" stroke-width="2.6"/>')
        svg.append(_svg_marker(cx + 12, ly0 + 4, shape, rgb_hex(col), r=4.2))
        svg.append(f'<text x="{cx + 32}" y="{ly0 + 8}" font-size="12" fill="{rgb_hex(PALETTE["axis"])}">{xml_escape(label)}</text>')
        draw.line([(cx * scale, (ly0 + 4) * scale), ((cx + 24) * scale, (ly0 + 4) * scale)], fill=col, width=4)
        _draw_marker(draw, (cx + 12) * scale, (ly0 + 4) * scale, shape, col, radius=7.5)
        draw.text(((cx + 32) * scale, (ly0 - 5) * scale), label, fill=PALETTE["axis"], font=f_small)

    svg.append("</svg>\n")
    with open(os.path.join(PAPER06_FIG_DIR, "fig1_regret_curves.svg"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(svg))
    img.save(os.path.join(PAPER06_FIG_DIR, "fig1_regret_curves.png"), format="PNG")


# ---------------------------------------------------------------------------
# Paper 06 Figure 2: Online LOO-Calibrated c_t & 5-Seed Robustness
# ---------------------------------------------------------------------------


def generate_paper06_fig2(bench: Dict[str, Any], supp: Dict[str, Any]) -> None:
    sb = bench["labs"]["06_bol_optimizer"]["result"]["scenario_b"]["methods"]
    ms_a = supp["06_bol_multiseed"]["scenario_a"]
    ms_b = supp["06_bol_multiseed"]["scenario_b"]

    c_van = sb["Vanilla BOL (c=0.1)"]["c_history"]
    c_adapt = sb["BOL-Adapt"]["c_history"]
    c_adiv = sb["BOL-AdaptDiv"]["c_history"]

    bar_methods = [
        ("GP-BO", "GP-BO (Kriging Believer)", "GP-BO (Kriging Believer)"),
        ("Vanilla", "Vanilla BOL (c=0.5)", "Vanilla BOL (c=0.1)"),
        ("Adapt", "BOL-Adapt", "BOL-Adapt"),
        ("Div", "BOL-Div", "BOL-Div"),
        ("AdaptDiv", "BOL-AdaptDiv", "BOL-AdaptDiv"),
    ]

    # ---- 1. LaTeX PGFPlots (.tex) ----
    coords_van = " ".join(f"({i + 1},{v:.3f})" for i, v in enumerate(c_van))
    coords_adapt = " ".join(f"({i + 1},{v:.3f})" for i, v in enumerate(c_adapt))
    coords_adiv = " ".join(f"({i + 1},{v:.3f})" for i, v in enumerate(c_adiv))

    bars_a_coords = "\n".join(
        f"  ({i},{ms_a[ka]['regret_mean']:.4f}) +- (0,{ms_a[ka]['regret_std']:.4f})"
        for i, (_lbl, ka, _kb) in enumerate(bar_methods)
    )
    bars_b_coords = "\n".join(
        f"  ({i},{ms_b[kb]['regret_mean']:.4f}) +- (0,{ms_b[kb]['regret_std']:.4f})"
        for i, (_lbl, _ka, kb) in enumerate(bar_methods)
    )

    tex_lines = [
        "% Auto-generated by papers/generate_figures.py from benchmark_results.json + 5-seed robustness",
        "\\begin{tikzpicture}",
        "\\begin{groupplot}[",
        "  group style={group size=2 by 1, horizontal sep=1.50cm},",
        "  width=0.47\\textwidth,",
        "  height=4.8cm,",
        "  grid=major,",
        "  grid style={dashed, gray!30},",
        "  tick label style={font=\\scriptsize},",
        "  label style={font=\\footnotesize},",
        "  title style={font=\\footnotesize\\bfseries, yshift=-2pt},",
        "  legend style={font=\\scriptsize, cells={anchor=west}, draw=gray!40, fill=white, fill opacity=0.92},",
        "]",
        "% Panel (a): Online LOO-Calibrated Inflation c_t on Scenario B",
        "\\nextgroupplot[",
        "  title={(a) Online LOO Calibration $c_t$ (Scenario B)},",
        "  xlabel={BO Batch Round $t$},",
        "  ylabel={Inflation Factor $c_t = \\hat{\\varepsilon}_t^2 / \\sigma^2$},",
        "  xmin=1, xmax=10,",
        "  ymin=0, ymax=21.5,",
        "  xtick={1,2,4,6,8,10},",
        "  legend pos=north east,",
        "]",
        f"\\addplot[color={pgf_rgb(PALETTE['purple'])}, line width=1.45pt, mark=diamond*, mark size=2.1pt] coordinates {{{coords_adapt}}};",
        "\\addlegendentry{BOL-Adapt ($\\bar{c}{=}11.28$)}",
        f"\\addplot[color={pgf_rgb(PALETTE['green'])}, line width=1.45pt, mark=pentagon*, mark size=2.1pt] coordinates {{{coords_adiv}}};",
        "\\addlegendentry{BOL-AdaptDiv ($\\bar{c}{=}7.12$)}",
        f"\\addplot[color={pgf_rgb(PALETTE['orange'])}, line width=1.2pt, densely dashed, mark=triangle*, mark size=1.9pt] coordinates {{{coords_van}}};",
        "\\addlegendentry{Vanilla BOL (fixed $c{=}0.1$)}",
        "% Panel (b): 5-Seed Mean +/- Std Regret across Both Scenarios",
        "\\nextgroupplot[",
        "  title={(b) 5-Seed Robustness (Seeds 0--4, Mean $\\pm$ SD)},",
        "  ybar=2pt,",
        "  bar width=7.5pt,",
        "  ymin=0, ymax=3.65,",
        "  ylabel={Final Simple Regret ($\\downarrow$)},",
        "  xtick={0,1,2,3,4},",
        "  xticklabels={GP-BO, Vanilla, Adapt, Div, AdaptDiv},",
        "  xticklabel style={font=\\scriptsize},",
        "  enlarge x limits=0.16,",
        "  legend pos=north east,",
        "]",
        f"\\addplot[fill={pgf_rgb(PALETTE['blue'])}, draw={pgf_rgb(PALETTE['axis'])}, error bars/y dir=both, error bars/y explicit] coordinates {{\n{bars_a_coords}\n}};",
        "\\addlegendentry{Scenario A (High-$D$)}",
        f"\\addplot[fill={pgf_rgb(PALETTE['green'])}, draw={pgf_rgb(PALETTE['axis'])}, error bars/y dir=both, error bars/y explicit] coordinates {{\n{bars_b_coords}\n}};",
        "\\addlegendentry{Scenario B (Misspec.)}",
        "\\end{groupplot}",
        "\\end{tikzpicture}",
        "",
    ]
    with open(os.path.join(PAPER06_FIG_DIR, "fig2_adaptive_ct_and_seeds.tex"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(tex_lines))

    # ---- 2. Vector SVG & High-Res PIL PNG ----
    W, H = 1200, 480
    svg: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        '<rect width="100%" height="100%" fill="#FFFFFF"/>',
        '<style>text { font-family: Arial, Helvetica, sans-serif; }</style>',
    ]
    scale = 2
    img = Image.new("RGB", (W * scale, H * scale), PALETTE["bg"])
    draw = ImageDraw.Draw(img)
    f_title = _load_font(15 * scale, bold=True)
    f_axis = _load_font(12 * scale, bold=True)
    f_tick = _load_font(11 * scale, bold=False)
    f_small = _load_font(10 * scale, bold=False)

    ax1 = (90, 62, 560, 390)
    ax2 = (680, 62, 1160, 390)

    for box, title in [(ax1, "(a) Online LOO Calibration c_t (Scenario B)"), (ax2, "(b) 5-Seed Robustness (Seeds 0-4, Mean +/- SD)")]:
        x0, y0, x1, y1 = box
        svg.append(
            f'<rect x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}" '
            f'fill="{rgb_hex(PALETTE["panel_bg"])}" stroke="{rgb_hex(PALETTE["axis"])}" stroke-width="1.2"/>'
        )
        svg.append(
            f'<text x="{(x0 + x1) / 2:.1f}" y="{y0 - 16}" text-anchor="middle" '
            f'font-size="15" font-weight="bold" fill="{rgb_hex(PALETTE["navy"])}">{xml_escape(title)}</text>'
        )
        draw.rectangle(
            (x0 * scale, y0 * scale, x1 * scale, y1 * scale),
            fill=PALETTE["panel_bg"],
            outline=PALETTE["axis"],
            width=2,
        )
        tw, _ = _text_size(draw, title, f_title)
        draw.text(((x0 + x1) * scale / 2 - tw / 2, (y0 - 30) * scale), title, fill=PALETTE["navy"], font=f_title)

    # Panel A: c_t line chart
    x0, y0, x1, y1 = ax1
    ymax_a = 21.5

    def _map_a(rx: float, ry: float) -> Tuple[float, float]:
        px = x0 + ((rx - 1.0) / 9.0) * (x1 - x0)
        py = y1 - (ry / ymax_a) * (y1 - y0)
        return px, py

    for xt in [1, 2, 4, 6, 8, 10]:
        px, _ = _map_a(float(xt), 0.0)
        svg.append(f'<line x1="{px:.1f}" y1="{y0}" x2="{px:.1f}" y2="{y1}" stroke="{rgb_hex(PALETTE["light_grid"])}" stroke-dasharray="4,3"/>')
        svg.append(f'<text x="{px:.1f}" y="{y1 + 17}" text-anchor="middle" font-size="11" fill="{rgb_hex(PALETTE["axis"])}">{xt}</text>')
        _draw_dashed_line(draw, (px * scale, y0 * scale), (px * scale, y1 * scale), PALETTE["light_grid"], width=1)
        tw, _ = _text_size(draw, str(xt), f_tick)
        draw.text((px * scale - tw / 2, (y1 + 7) * scale), str(xt), fill=PALETTE["axis"], font=f_tick)

    for yt in [0, 5, 10, 15, 20]:
        _, py = _map_a(1.0, float(yt))
        svg.append(f'<line x1="{x0}" y1="{py:.1f}" x2="{x1}" y2="{py:.1f}" stroke="{rgb_hex(PALETTE["light_grid"])}" stroke-dasharray="4,3"/>')
        svg.append(f'<text x="{x0 - 8}" y="{py + 4:.1f}" text-anchor="end" font-size="11" fill="{rgb_hex(PALETTE["axis"])}">{yt}</text>')
        _draw_dashed_line(draw, (x0 * scale, py * scale), (x1 * scale, py * scale), PALETTE["light_grid"], width=1)
        tw, th = _text_size(draw, str(yt), f_tick)
        draw.text((x0 * scale - 14 - tw, py * scale - th / 2), str(yt), fill=PALETTE["axis"], font=f_tick)

    xlbl = "BO Batch Round t"
    svg.append(f'<text x="{(x0 + x1) / 2:.1f}" y="{y1 + 40}" text-anchor="middle" font-size="12" font-weight="bold" fill="{rgb_hex(PALETTE["axis"])}">{xlbl}</text>')
    tw, _ = _text_size(draw, xlbl, f_axis)
    draw.text(((x0 + x1) * scale / 2 - tw / 2, (y1 + 28) * scale), xlbl, fill=PALETTE["axis"], font=f_axis)

    svg.append(
        f'<text x="26" y="{(y0 + y1) / 2:.1f}" text-anchor="middle" font-size="12" font-weight="bold" '
        f'fill="{rgb_hex(PALETTE["axis"])}" transform="rotate(-90 26 {(y0 + y1) / 2:.1f})">Inflation Factor c_t</text>'
    )
    _draw_rotated_label(img, "Inflation Factor c_t", 26 * scale, int((y0 + y1) * scale / 2), f_axis, PALETTE["axis"])

    ct_series = [
        ("BOL-Adapt (mean 11.28)", c_adapt, PALETTE["purple"], "solid", "diamond"),
        ("BOL-AdaptDiv (mean 7.12)", c_adiv, PALETTE["green"], "solid", "square"),
        ("Vanilla BOL (fixed c=0.10)", c_van, PALETTE["orange"], "dashed", "triangle"),
    ]
    for _lbl, vals, col, style, shape in ct_series:
        pts = [_map_a(float(i + 1), float(v)) for i, v in enumerate(vals)]
        pts_str = " ".join(f"{px:.1f},{py:.1f}" for px, py in pts)
        dash = ' stroke-dasharray="6,4"' if style == "dashed" else ""
        svg.append(f'<polyline fill="none" stroke="{rgb_hex(col)}" stroke-width="2.6"{dash} points="{pts_str}"/>')
        for i in range(len(pts) - 1):
            p0 = (pts[i][0] * scale, pts[i][1] * scale)
            p1 = (pts[i + 1][0] * scale, pts[i + 1][1] * scale)
            if style == "solid":
                draw.line([p0, p1], fill=col, width=5)
            else:
                _draw_dashed_line(draw, p0, p1, col, width=4, dash=10, gap=6)
        for px, py in pts:
            svg.append(_svg_marker(px, py, shape, rgb_hex(col), r=4.3))
            _draw_marker(draw, px * scale, py * scale, shape, col, radius=8.0)

    lx, ly = x1 - 210, y0 + 12
    svg.append(f'<rect x="{lx}" y="{ly}" width="198" height="64" fill="#FFFFFF" fill-opacity="0.92" stroke="#CCCCCC"/>')
    draw.rectangle((lx * scale, ly * scale, (lx + 198) * scale, (ly + 64) * scale), fill=(255, 255, 255), outline=(204, 204, 204), width=2)
    for li, (lbl, _vals, col, _st, shape) in enumerate(ct_series):
        ry = ly + 13 + li * 19
        svg.append(f'<line x1="{lx + 8}" y1="{ry}" x2="{lx + 26}" y2="{ry}" stroke="{rgb_hex(col)}" stroke-width="2.4"/>')
        svg.append(_svg_marker(lx + 17, ry, shape, rgb_hex(col), r=3.8))
        svg.append(f'<text x="{lx + 32}" y="{ry + 4}" font-size="10.5" fill="{rgb_hex(PALETTE["axis"])}">{xml_escape(lbl)}</text>')
        draw.line([((lx + 8) * scale, ry * scale), ((lx + 26) * scale, ry * scale)], fill=col, width=4)
        _draw_marker(draw, (lx + 17) * scale, ry * scale, shape, col, radius=6.5)
        draw.text(((lx + 32) * scale, (ry - 6) * scale), lbl, fill=PALETTE["axis"], font=f_small)

    # Panel B: 5-seed grouped bar chart with error bars
    x0, y0, x1, y1 = ax2
    ymax_b = 3.65
    for yt in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]:
        py = y1 - (yt / ymax_b) * (y1 - y0)
        svg.append(f'<line x1="{x0}" y1="{py:.1f}" x2="{x1}" y2="{py:.1f}" stroke="{rgb_hex(PALETTE["light_grid"])}" stroke-dasharray="4,3"/>')
        svg.append(f'<text x="{x0 - 8}" y="{py + 4:.1f}" text-anchor="end" font-size="11" fill="{rgb_hex(PALETTE["axis"])}">{yt:.1f}</text>')
        _draw_dashed_line(draw, (x0 * scale, py * scale), (x1 * scale, py * scale), PALETTE["light_grid"], width=1)
        lbl = f"{yt:.1f}"
        tw, th = _text_size(draw, lbl, f_tick)
        draw.text((x0 * scale - 14 - tw, py * scale - th / 2), lbl, fill=PALETTE["axis"], font=f_tick)

    svg.append(
        f'<text x="615" y="{(y0 + y1) / 2:.1f}" text-anchor="middle" font-size="12" font-weight="bold" '
        f'fill="{rgb_hex(PALETTE["axis"])}" transform="rotate(-90 615 {(y0 + y1) / 2:.1f})">Final Simple Regret (lower is better)</text>'
    )
    _draw_rotated_label(img, "Final Simple Regret (lower is better)", 615 * scale, int((y0 + y1) * scale / 2), f_axis, PALETTE["axis"])

    bw = 30
    centers_b = [x0 + (x1 - x0) * (0.12 + 0.19 * i) for i in range(len(bar_methods))]
    for cx, (short_lbl, ka, kb) in zip(centers_b, bar_methods):
        ma = ms_a[ka]
        mb = ms_b[kb]
        for bi, (rec, col) in enumerate([(ma, PALETTE["blue"]), (mb, PALETTE["green"])]):
            bx0 = cx - bw - 2 if bi == 0 else cx + 2
            mean_v = rec["regret_mean"]
            std_v = rec["regret_std"]
            bh = max(2.0, (mean_v / ymax_b) * (y1 - y0))
            by0 = y1 - bh
            svg.append(f'<rect x="{bx0:.1f}" y="{by0:.1f}" width="{bw}" height="{bh:.1f}" fill="{rgb_hex(col)}" stroke="{rgb_hex(PALETTE["axis"])}" stroke-width="0.9"/>')
            draw.rectangle((bx0 * scale, by0 * scale, (bx0 + bw) * scale, y1 * scale), fill=col, outline=PALETTE["axis"], width=2)
            # Error bar (clamped at y >= 0)
            y_hi = y1 - (min(ymax_b - 0.05, mean_v + std_v) / ymax_b) * (y1 - y0)
            y_lo = y1 - (max(0.0, mean_v - std_v) / ymax_b) * (y1 - y0)
            ex = bx0 + bw / 2
            svg.append(f'<line x1="{ex:.1f}" y1="{y_hi:.1f}" x2="{ex:.1f}" y2="{y_lo:.1f}" stroke="{rgb_hex(PALETTE["axis"])}" stroke-width="1.3"/>')
            svg.append(f'<line x1="{ex - 4:.1f}" y1="{y_hi:.1f}" x2="{ex + 4:.1f}" y2="{y_hi:.1f}" stroke="{rgb_hex(PALETTE["axis"])}" stroke-width="1.3"/>')
            svg.append(f'<line x1="{ex - 4:.1f}" y1="{y_lo:.1f}" x2="{ex + 4:.1f}" y2="{y_lo:.1f}" stroke="{rgb_hex(PALETTE["axis"])}" stroke-width="1.3"/>')
            draw.line([(ex * scale, y_hi * scale), (ex * scale, y_lo * scale)], fill=PALETTE["axis"], width=2)
            draw.line([((ex - 4) * scale, y_hi * scale), ((ex + 4) * scale, y_hi * scale)], fill=PALETTE["axis"], width=2)
            draw.line([((ex - 4) * scale, y_lo * scale), ((ex + 4) * scale, y_lo * scale)], fill=PALETTE["axis"], width=2)

        svg.append(f'<text x="{cx:.1f}" y="{y1 + 19}" text-anchor="middle" font-size="11" fill="{rgb_hex(PALETTE["axis"])}">{xml_escape(short_lbl)}</text>')
        tw, _ = _text_size(draw, short_lbl, f_tick)
        draw.text((cx * scale - tw / 2, (y1 + 9) * scale), short_lbl, fill=PALETTE["axis"], font=f_tick)

    lx, ly = x1 - 190, y0 + 12
    svg.append(f'<rect x="{lx}" y="{ly}" width="178" height="46" fill="#FFFFFF" fill-opacity="0.92" stroke="#CCCCCC"/>')
    draw.rectangle((lx * scale, ly * scale, (lx + 178) * scale, (ly + 46) * scale), fill=(255, 255, 255), outline=(204, 204, 204), width=2)
    for li, (col, txt) in enumerate([(PALETTE["blue"], "Scenario A (High-D)"), (PALETTE["green"], "Scenario B (Misspec.)")]):
        ry = ly + 10 + li * 19
        svg.append(f'<rect x="{lx + 8}" y="{ry}" width="12" height="10" fill="{rgb_hex(col)}"/>')
        svg.append(f'<text x="{lx + 26}" y="{ry + 9}" font-size="10.5" fill="{rgb_hex(PALETTE["axis"])}">{txt}</text>')
        draw.rectangle(((lx + 8) * scale, ry * scale, (lx + 20) * scale, (ry + 10) * scale), fill=col)
        draw.text(((lx + 26) * scale, (ry - 1) * scale), txt, fill=PALETTE["axis"], font=f_small)

    svg.append("</svg>\n")
    with open(os.path.join(PAPER06_FIG_DIR, "fig2_adaptive_ct_and_seeds.svg"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(svg))
    img.save(os.path.join(PAPER06_FIG_DIR, "fig2_adaptive_ct_and_seeds.png"), format="PNG")


def generate_all() -> Dict[str, Any]:
    os.makedirs(PAPER04_FIG_DIR, exist_ok=True)
    os.makedirs(PAPER06_FIG_DIR, exist_ok=True)

    with open(BENCHMARK_JSON, "r", encoding="utf-8") as fh:
        bench = json.load(fh)

    supp = compute_supplemental_metrics()
    with open(SUPPLEMENTAL_JSON, "w", encoding="utf-8") as fh:
        json.dump(supp, fh, indent=2)

    generate_paper04_fig1(bench, supp)
    generate_paper04_fig2(bench)
    generate_paper06_fig1(bench)
    generate_paper06_fig2(bench, supp)

    generated = [
        os.path.join(PAPER04_FIG_DIR, "fig1_decoy_vs_diffuse.svg"),
        os.path.join(PAPER04_FIG_DIR, "fig1_decoy_vs_diffuse.png"),
        os.path.join(PAPER04_FIG_DIR, "fig1_decoy_vs_diffuse.tex"),
        os.path.join(PAPER04_FIG_DIR, "fig2_vram_compression.svg"),
        os.path.join(PAPER04_FIG_DIR, "fig2_vram_compression.png"),
        os.path.join(PAPER04_FIG_DIR, "fig2_vram_compression.tex"),
        os.path.join(PAPER06_FIG_DIR, "fig1_regret_curves.svg"),
        os.path.join(PAPER06_FIG_DIR, "fig1_regret_curves.png"),
        os.path.join(PAPER06_FIG_DIR, "fig1_regret_curves.tex"),
        os.path.join(PAPER06_FIG_DIR, "fig2_adaptive_ct_and_seeds.svg"),
        os.path.join(PAPER06_FIG_DIR, "fig2_adaptive_ct_and_seeds.png"),
        os.path.join(PAPER06_FIG_DIR, "fig2_adaptive_ct_and_seeds.tex"),
        SUPPLEMENTAL_JSON,
    ]
    return {"generated_files": generated, "supplemental": supp}


if __name__ == "__main__":
    report = generate_all()
    print(f"Generated {len(report['generated_files'])} figure & metric artifacts:")
    for p in report["generated_files"]:
        print(f"  - {os.path.relpath(p, REPO_ROOT)} ({os.path.getsize(p):,} bytes)")
