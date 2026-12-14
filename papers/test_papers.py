from __future__ import annotations

import json
import math
import os
import re
import sys
import unittest
import xml.etree.ElementTree as ET
from typing import Dict, List, Set, Tuple

import numpy as np
from PIL import Image

PAPERS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(PAPERS_DIR)
BENCHMARK_JSON = os.path.join(REPO_ROOT, "benchmark_results.json")
SUPPLEMENTAL_JSON = os.path.join(PAPERS_DIR, "supplemental_metrics.json")

PAPER04_DIR = os.path.join(PAPERS_DIR, "04_treecode_decoy_guard")
PAPER06_DIR = os.path.join(PAPERS_DIR, "06_bol_adapt_div")

if PAPERS_DIR not in sys.path:
    sys.path.insert(0, PAPERS_DIR)

import generate_figures  # noqa: E402


# ---------------------------------------------------------------------------
# LaTeX / BibTeX / Table parsing utilities
# ---------------------------------------------------------------------------


def _strip_tex_comments(text: str) -> str:
    """Remove unescaped % comments line-by-line."""
    out_lines: List[str] = []
    for line in text.splitlines():
        cleaned: List[str] = []
        i = 0
        while i < len(line):
            ch = line[i]
            if ch == "\\" and i + 1 < len(line):
                cleaned.append(ch)
                cleaned.append(line[i + 1])
                i += 2
                continue
            if ch == "%":
                break
            cleaned.append(ch)
            i += 1
        out_lines.append("".join(cleaned))
    return "\n".join(out_lines)


def _check_balanced_braces(text: str) -> Tuple[bool, str]:
    stripped = _strip_tex_comments(text)
    depth = 0
    i = 0
    while i < len(stripped):
        ch = stripped[i]
        if ch == "\\" and i + 1 < len(stripped):
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return False, f"Unmatched closing brace at offset {i}"
        i += 1
    if depth != 0:
        return False, f"Unclosed braces remaining: depth={depth}"
    return True, "ok"


def _check_balanced_environments(text: str) -> Tuple[bool, str]:
    stripped = _strip_tex_comments(text)
    stack: List[str] = []
    for match in re.finditer(r"\\(begin|end)\{([A-Za-z0-9_*]+)\}", stripped):
        kind, env = match.group(1), match.group(2)
        if kind == "begin":
            stack.append(env)
        else:
            if not stack:
                return False, f"Unexpected \\end{{{env}}} with empty environment stack"
            top = stack.pop()
            if top != env:
                return False, f"Mismatched environment: \\begin{{{top}}} closed by \\end{{{env}}}"
    if stack:
        return False, f"Unclosed environments: {stack}"
    return True, "ok"


def _check_balanced_inline_math(text: str) -> Tuple[bool, str]:
    stripped = _strip_tex_comments(text)
    # Count unescaped single $ signs (skipping \$ and $$)
    count = 0
    i = 0
    while i < len(stripped):
        if stripped[i] == "\\" and i + 1 < len(stripped):
            i += 2
            continue
        if stripped[i] == "$":
            if i + 1 < len(stripped) and stripped[i + 1] == "$":
                i += 2
                continue
            count += 1
        i += 1
    if count % 2 != 0:
        return False, f"Odd number of inline math '$' delimiters ({count})"
    # Check \[ and \] balance
    opens = len(re.findall(r"(?<!\\)\\\[", stripped))
    closes = len(re.findall(r"(?<!\\)\\\]", stripped))
    if opens != closes:
        return False, f"Mismatched display math \\[ ({opens}) vs \\] ({closes})"
    return True, "ok"


def _extract_bib_keys(bib_text: str) -> Set[str]:
    return set(re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", bib_text))


def _extract_cited_keys(tex_text: str) -> Set[str]:
    stripped = _strip_tex_comments(tex_text)
    keys: Set[str] = set()
    # Match \cite, \citet, \citep, \citeauthor, \citeyear, \citealt with up to two optional [...] args
    pattern = re.compile(
        r"\\cite(?:t|p|author|year|alt|alp)?\*?(?:\[[^\]]*\]){0,2}\{([^}]+)\}"
    )
    for m in pattern.finditer(stripped):
        for raw_key in m.group(1).split(","):
            k = raw_key.strip()
            if k:
                keys.add(k)
    return keys


def _extract_labels_and_refs(tex_text: str) -> Tuple[Set[str], Set[str]]:
    stripped = _strip_tex_comments(tex_text)
    labels = set(re.findall(r"\\label\{([^}]+)\}", stripped))
    refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", stripped))
    return labels, refs


def _extract_table_rows(tex_text: str, label: str) -> List[List[str]]:
    """Extract tabular data rows (between \\midrule and \\bottomrule) for the table with ``label``."""
    target_block = None
    for m in re.finditer(r"\\begin\{table\*?\}.*?\\end\{table\*?\}", tex_text, re.DOTALL):
        if f"\\label{{{label}}}" in m.group(0):
            target_block = m.group(0)
            break
    if target_block is None:
        raise AssertionError(f"Could not locate table with label '{label}'")
    tab_m = re.search(r"\\begin\{tabular\}.*?\\end\{tabular\}", target_block, re.DOTALL)
    if not tab_m:
        raise AssertionError(f"No tabular inside table '{label}'")
    body = tab_m.group(0)
    rows: List[List[str]] = []
    in_data = False
    for line in body.splitlines():
        s = line.strip()
        if s.startswith("\\midrule"):
            in_data = True
            continue
        if s.startswith("\\bottomrule"):
            break
        if not in_data or not s or s.startswith("%"):
            continue
        if s.startswith("\\multirow"):
            continue
        if "&" not in s:
            continue
        row_str = s.lstrip("&").strip()
        if row_str.endswith("\\\\"):
            row_str = row_str[:-2].strip()
        cells = [c.strip() for c in row_str.split("&")]
        rows.append(cells)
    return rows


def _clean_num(cell: str) -> float:
    """Extract the leading floating-point value from a LaTeX table cell."""
    s = re.sub(r"\\(?:textbf|mathbf|textsc|texttt)\{([^}]*)\}", r"\1", cell)
    s = s.replace("$", "").replace("\\times", "").replace("\\%", "").replace("+", "")
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    if not m:
        raise ValueError(f"No float found in cell: {cell!r}")
    return float(m.group(0))


def _clean_mean_std(cell: str) -> Tuple[float, float]:
    s = re.sub(r"\\(?:textbf|mathbf)\{([^}]*)\}", r"\1", cell)
    s = s.replace("$", "")
    m = re.search(r"(-?\d+\.\d+)\s*\\pm\s*(\d+\.\d+)", s)
    if not m:
        raise ValueError(f"No mean +- std found in cell: {cell!r}")
    return float(m.group(1)), float(m.group(2))


# ---------------------------------------------------------------------------
# Test Suites
# ---------------------------------------------------------------------------


class TestFigureGenerationAndAssets(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.gen_report = generate_figures.generate_all()

    def test_all_expected_files_exist_and_nonempty(self) -> None:
        expected = [
            os.path.join(PAPER04_DIR, "main.tex"),
            os.path.join(PAPER04_DIR, "references.bib"),
            os.path.join(PAPER04_DIR, "figures", "fig1_decoy_vs_diffuse.svg"),
            os.path.join(PAPER04_DIR, "figures", "fig1_decoy_vs_diffuse.png"),
            os.path.join(PAPER04_DIR, "figures", "fig1_decoy_vs_diffuse.tex"),
            os.path.join(PAPER04_DIR, "figures", "fig2_vram_compression.svg"),
            os.path.join(PAPER04_DIR, "figures", "fig2_vram_compression.png"),
            os.path.join(PAPER04_DIR, "figures", "fig2_vram_compression.tex"),
            os.path.join(PAPER06_DIR, "main.tex"),
            os.path.join(PAPER06_DIR, "references.bib"),
            os.path.join(PAPER06_DIR, "figures", "fig1_regret_curves.svg"),
            os.path.join(PAPER06_DIR, "figures", "fig1_regret_curves.png"),
            os.path.join(PAPER06_DIR, "figures", "fig1_regret_curves.tex"),
            os.path.join(PAPER06_DIR, "figures", "fig2_adaptive_ct_and_seeds.svg"),
            os.path.join(PAPER06_DIR, "figures", "fig2_adaptive_ct_and_seeds.png"),
            os.path.join(PAPER06_DIR, "figures", "fig2_adaptive_ct_and_seeds.tex"),
            SUPPLEMENTAL_JSON,
            os.path.join(PAPERS_DIR, "README.md"),
        ]
        for path in expected:
            self.assertTrue(os.path.isfile(path), f"Missing artifact: {path}")
            self.assertGreater(os.path.getsize(path), 200, f"Artifact unexpectedly small: {path}")

    def test_svgs_are_valid_well_formed_vector_xml(self) -> None:
        svg_paths = [
            os.path.join(PAPER04_DIR, "figures", "fig1_decoy_vs_diffuse.svg"),
            os.path.join(PAPER04_DIR, "figures", "fig2_vram_compression.svg"),
            os.path.join(PAPER06_DIR, "figures", "fig1_regret_curves.svg"),
            os.path.join(PAPER06_DIR, "figures", "fig2_adaptive_ct_and_seeds.svg"),
        ]
        for path in svg_paths:
            with open(path, "r", encoding="utf-8") as fh:
                raw = fh.read()
            root = ET.fromstring(raw)
            self.assertTrue(root.tag.endswith("svg"), f"Root tag not svg in {path}: {root.tag}")
            self.assertIn("viewBox", root.attrib)
            tags = {elem.tag.split("}")[-1] for elem in root.iter()}
            self.assertIn("rect", tags)
            self.assertIn("text", tags)
            self.assertTrue(
                bool(tags & {"line", "polyline", "circle", "polygon"}),
                f"SVG lacks plotted primitives: {path}",
            )

    def test_png_previews_are_high_res_and_non_blank(self) -> None:
        png_paths = [
            os.path.join(PAPER04_DIR, "figures", "fig1_decoy_vs_diffuse.png"),
            os.path.join(PAPER04_DIR, "figures", "fig2_vram_compression.png"),
            os.path.join(PAPER06_DIR, "figures", "fig1_regret_curves.png"),
            os.path.join(PAPER06_DIR, "figures", "fig2_adaptive_ct_and_seeds.png"),
        ]
        for path in png_paths:
            with Image.open(path) as im:
                im.verify()
            with Image.open(path) as im:
                w, h = im.size
                self.assertGreaterEqual(w, 2000, f"PNG width too low in {path}: {w}")
                self.assertGreaterEqual(h, 800, f"PNG height too low in {path}: {h}")
                self.assertEqual(im.mode, "RGB")
                arr = np.asarray(im, dtype=np.float64)
                self.assertGreater(float(np.std(arr)), 10.0, f"PNG looks blank/flat: {path}")

    def test_pgfplots_tex_figures_are_syntactically_valid(self) -> None:
        tex_figs = [
            os.path.join(PAPER04_DIR, "figures", "fig1_decoy_vs_diffuse.tex"),
            os.path.join(PAPER04_DIR, "figures", "fig2_vram_compression.tex"),
            os.path.join(PAPER06_DIR, "figures", "fig1_regret_curves.tex"),
            os.path.join(PAPER06_DIR, "figures", "fig2_adaptive_ct_and_seeds.tex"),
        ]
        for path in tex_figs:
            with open(path, "r", encoding="utf-8") as fh:
                txt = fh.read()
            ok_b, msg_b = _check_balanced_braces(txt)
            self.assertTrue(ok_b, f"{path}: {msg_b}")
            ok_e, msg_e = _check_balanced_environments(txt)
            self.assertTrue(ok_e, f"{path}: {msg_e}")
            self.assertIn("\\begin{tikzpicture}", txt)
            self.assertIn("\\begin{groupplot}", txt)
            self.assertGreaterEqual(txt.count("\\nextgroupplot"), 2)
            # Every \addplot must be terminated with ';'
            addplots = re.findall(r"\\addplot\[[^\]]*\].*?;", txt, re.DOTALL)
            self.assertEqual(len(addplots), txt.count("\\addplot"), f"Unterminated \\addplot in {path}")
            # Pure ASCII check for maximum Overleaf/arXiv pdflatex portability
            self.assertTrue(all(ord(ch) < 128 for ch in txt), f"Non-ASCII character found in {path}")


class TestLatexAndBibtexIntegrity(unittest.TestCase):
    def _audit_paper(self, paper_dir: str) -> None:
        main_path = os.path.join(paper_dir, "main.tex")
        bib_path = os.path.join(paper_dir, "references.bib")

        with open(main_path, "r", encoding="utf-8") as fh:
            main_tex = fh.read()
        with open(bib_path, "r", encoding="utf-8") as fh:
            bib_txt = fh.read()

        # 1. Pure ASCII in .tex and .bib (bulletproof on arXiv pdflatex)
        self.assertTrue(all(ord(ch) < 128 for ch in main_tex), f"Non-ASCII char in {main_path}")
        self.assertTrue(all(ord(ch) < 128 for ch in bib_txt), f"Non-ASCII char in {bib_path}")

        # 2. Balanced braces, environments, and math delimiters
        ok_b, msg_b = _check_balanced_braces(main_tex)
        self.assertTrue(ok_b, f"{main_path}: {msg_b}")
        ok_bib, msg_bib = _check_balanced_braces(bib_txt)
        self.assertTrue(ok_bib, f"{bib_path}: {msg_bib}")
        ok_e, msg_e = _check_balanced_environments(main_tex)
        self.assertTrue(ok_e, f"{main_path}: {msg_e}")
        ok_m, msg_m = _check_balanced_inline_math(main_tex)
        self.assertTrue(ok_m, f"{main_path}: {msg_m}")

        # 3. Every \input{...} file exists
        inputs = re.findall(r"\\input\{([^}]+)\}", _strip_tex_comments(main_tex))
        self.assertGreaterEqual(len(inputs), 2)
        for rel in inputs:
            target = os.path.join(paper_dir, rel if rel.endswith(".tex") else rel + ".tex")
            self.assertTrue(os.path.isfile(target), f"Missing \\input target: {target}")

        # 4. Every \ref and \eqref resolves to a defined \label
        labels, refs = _extract_labels_and_refs(main_tex)
        missing_refs = refs - labels
        self.assertEqual(missing_refs, set(), f"Undefined \\ref/\\eqref in {main_path}: {missing_refs}")

        # 5. BibTeX citation keys resolve 100% with zero missing and zero unused entries
        bib_keys = _extract_bib_keys(bib_txt)
        cited_keys = _extract_cited_keys(main_tex)
        self.assertGreaterEqual(len(bib_keys), 10)
        missing_cites = cited_keys - bib_keys
        unused_bib = bib_keys - cited_keys
        self.assertEqual(missing_cites, set(), f"Undefined citation keys in {main_path}: {missing_cites}")
        self.assertEqual(unused_bib, set(), f"Unused BibTeX entries in {bib_path}: {unused_bib}")

        # 6. Required structural elements for workshop paper
        for marker in (
            "\\documentclass",
            "\\begin{abstract}",
            "\\begin{theorem}",
            "\\begin{proof}",
            "\\begin{algorithm}",
            "\\section{Limitations",
            "\\bibliographystyle{plainnat}",
            "\\bibliography{references}",
        ):
            self.assertIn(marker, main_tex, f"Missing structural marker '{marker}' in {main_path}")

    def test_paper04_latex_and_bibtex(self) -> None:
        self._audit_paper(PAPER04_DIR)

    def test_paper06_latex_and_bibtex(self) -> None:
        self._audit_paper(PAPER06_DIR)


class TestPaper04ZeroHallucinatedMetrics(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with open(BENCHMARK_JSON, "r", encoding="utf-8") as fh:
            cls.bench = json.load(fh)
        if not os.path.isfile(SUPPLEMENTAL_JSON):
            generate_figures.generate_all()
        with open(SUPPLEMENTAL_JSON, "r", encoding="utf-8") as fh:
            cls.supp = json.load(fh)
        with open(os.path.join(PAPER04_DIR, "main.tex"), "r", encoding="utf-8") as fh:
            cls.tex = fh.read()

    def test_main_table_matches_benchmark_results_exactly(self) -> None:
        scenarios = self.bench["labs"]["04_treecode_attention"]["result"]["scenarios"]
        dp = scenarios["diffuse_prose"]["methods"]
        niah = scenarios["standard_niah"]["methods"]
        adv = scenarios["adversarial_decoy_needle"]["methods"]
        fpc = self.supp["04_treecode_fifth_pc"]

        rows = _extract_table_rows(self.tex, "tab:main")
        # 6 diffuse + 3 NIAH + 4 adversarial + 3 fifth-PC = 16 rows
        self.assertEqual(len(rows), 16, f"Expected 16 rows in tab:main, got {len(rows)}")

        # (a) Diffuse Prose rows 0..5
        dp_keys = [
            "birch_drop",
            "monopole",
            "birch_tc",
            "samuelson_beta",
            "birch_tc_outlier_guard",
            "birch_tc_4bit_p2p",
        ]
        for idx, k in enumerate(dp_keys):
            row = rows[idx]
            m = dp[k]
            self.assertAlmostEqual(_clean_num(row[1]), m["rel_l2_error"], places=5, msg=f"DP rel_l2 {k}")
            self.assertAlmostEqual(_clean_num(row[2]), m["cosine_sim"], places=5, msg=f"DP cos {k}")
            self.assertAlmostEqual(_clean_num(row[3]), m["leaf_kl_div"], places=5, msg=f"DP kl {k}")
            self.assertAlmostEqual(_clean_num(row[4]), m["p2p_token_fraction"] * 100.0, places=2, msg=f"DP p2p {k}")
            self.assertAlmostEqual(_clean_num(row[5]), m["p2_leaf_fraction"] * 100.0, places=2, msg=f"DP p2 {k}")

        # (b) Standard NIAH rows 6..8
        niah_keys = ["birch_drop", "birch_tc", "birch_tc_4bit_p2p"]
        for offset, k in enumerate(niah_keys):
            row = rows[6 + offset]
            m = niah[k]
            self.assertAlmostEqual(_clean_num(row[1]), m["rel_l2_error"], places=5, msg=f"NIAH rel_l2 {k}")
            self.assertAlmostEqual(_clean_num(row[2]), m["cosine_sim"], places=5, msg=f"NIAH cos {k}")
            self.assertAlmostEqual(_clean_num(row[3]), m["leaf_kl_div"], places=5, msg=f"NIAH kl {k}")
            self.assertAlmostEqual(_clean_num(row[4]), m["p2p_token_fraction"] * 100.0, places=2, msg=f"NIAH p2p {k}")
            self.assertAlmostEqual(_clean_num(row[5]), m["p2_leaf_fraction"] * 100.0, places=2, msg=f"NIAH p2 {k}")
            self.assertAlmostEqual(_clean_num(row[6]), 100.0, places=1)

        # (c) Adversarial Decoy rows 9..12
        adv_keys = ["birch_drop", "birch_tc", "samuelson_beta", "birch_tc_outlier_guard"]
        expected_recalls = [0.0, 0.0, 100.0, 100.0]
        for offset, (k, rec_pct) in enumerate(zip(adv_keys, expected_recalls)):
            row = rows[9 + offset]
            m = adv[k]
            self.assertAlmostEqual(_clean_num(row[1]), m["rel_l2_error"], places=5, msg=f"Adv rel_l2 {k}")
            self.assertAlmostEqual(_clean_num(row[2]), m["cosine_sim"], places=5, msg=f"Adv cos {k}")
            self.assertAlmostEqual(_clean_num(row[3]), m["leaf_kl_div"], places=5, msg=f"Adv kl {k}")
            self.assertAlmostEqual(_clean_num(row[4]), m["p2p_token_fraction"] * 100.0, places=2, msg=f"Adv p2p {k}")
            self.assertAlmostEqual(_clean_num(row[5]), m["p2_leaf_fraction"] * 100.0, places=2, msg=f"Adv p2 {k}")
            self.assertAlmostEqual(_clean_num(row[6]), rec_pct, places=1)

        # (d) 5th-PC Needle rows 13..15
        fpc_expected = [
            (fpc["vanilla_rel_l2"], fpc["vanilla_cosine_sim"], fpc["vanilla_p2p_recall"] * 100.0),
            (fpc["samuelson_rel_l2"], fpc["samuelson_cosine_sim"], fpc["samuelson_p2p_recall"] * 100.0),
            (fpc["outlier_guard_rel_l2"], fpc["outlier_guard_cosine_sim"], fpc["outlier_guard_p2p_recall"] * 100.0),
        ]
        for offset, (rl2, cos, rec) in enumerate(fpc_expected):
            row = rows[13 + offset]
            self.assertAlmostEqual(_clean_num(row[1]), rl2, places=5)
            self.assertAlmostEqual(_clean_num(row[2]), cos, places=5)
            self.assertAlmostEqual(_clean_num(row[6]), rec, places=1)

    def test_vram_table_and_prose_match_benchmark_results(self) -> None:
        dp = self.bench["labs"]["04_treecode_attention"]["result"]["scenarios"]["diffuse_prose"]
        vram = dp["vram"]
        adv = self.bench["labs"]["04_treecode_attention"]["result"]["scenarios"]["adversarial_decoy_needle"]
        rows = _extract_table_rows(self.tex, "tab:vram")
        self.assertEqual(len(rows), 4)

        # Row 0: Dense FP16
        self.assertAlmostEqual(_clean_num(rows[0][4]), vram["proj_128k_fp16_mb"], places=2)
        # Row 1: Vanilla BIRCH-TC
        self.assertAlmostEqual(_clean_num(rows[1][1]), dp["methods"]["birch_tc"]["rel_l2_error"], places=5)
        self.assertAlmostEqual(_clean_num(rows[1][2]), vram["vanilla_overhead_vs_fp16"], places=2)
        self.assertAlmostEqual(_clean_num(rows[1][3]), vram["vanilla_overhead_vs_fp32"], places=2)
        self.assertAlmostEqual(_clean_num(rows[1][4]), vram["proj_128k_vanilla_birch_fp16_mb"], places=2)
        # Row 2: 4-Bit All-Res
        self.assertAlmostEqual(_clean_num(rows[2][1]), dp["methods"]["birch_tc_4bit_p2p"]["rel_l2_error"], places=5)
        self.assertAlmostEqual(_clean_num(rows[2][2]), vram["total_compression_vs_fp16"], places=2)
        self.assertAlmostEqual(_clean_num(rows[2][3]), vram["total_compression_vs_fp32"], places=2)
        self.assertAlmostEqual(_clean_num(rows[2][4]), vram["proj_128k_quant_all_resident_mb"], places=2)
        # Row 3: 4-Bit + Offload
        self.assertAlmostEqual(_clean_num(rows[3][1]), dp["methods"]["birch_tc_4bit_p2p"]["rel_l2_error"], places=5)
        self.assertAlmostEqual(_clean_num(rows[3][2]), vram["offload_compression_vs_fp16"], places=2)
        self.assertAlmostEqual(_clean_num(rows[3][3]), vram["offload_compression_vs_fp32"], places=2)
        self.assertAlmostEqual(_clean_num(rows[3][4]), vram["proj_128k_quant_offload_mb"], places=2)

        # Key headline prose metrics cross-checked directly against benchmark_results.json
        for needle_str in (
            f"{adv['needle_z_score']:.2f}",
            f"{adv['needle_leaf_radius']:.4f}",
            f"{adv['needle_leaf_r_max']:.4f}",
            f"{adv['needle_leaf_crest_factor']:.4f}",
            f"{adv['needle_leaf_max_p_ucb']:.5f}",
            f"{adv['tau_p2p']:.5f}",
            f"{adv['outlier_guard_mitigation']['needle_leaf_max_p_ucb']:.5f}",
            f"{adv['needle_true_attention_mass']:.4f}",
            f"{vram['cold_leaf_pcie_fetch_us']:.3f}",
        ):
            self.assertIn(needle_str, self.tex, f"Missing exact benchmark number {needle_str} in Paper 04")

        # Verify Samuelson relative P2P bloat calculation matches prose (+35.1%)
        bloat_pct = (
            (dp["methods"]["samuelson_beta"]["p2p_token_fraction"] - dp["methods"]["birch_tc"]["p2p_token_fraction"])
            / dp["methods"]["birch_tc"]["p2p_token_fraction"]
            * 100.0
        )
        self.assertAlmostEqual(bloat_pct, 35.1, places=1)
        self.assertIn("35.1\\%", self.tex)

        # Verify 58.3x Rel L2 reduction ratio matches prose
        l2_ratio = adv["methods"]["birch_tc"]["rel_l2_error"] / adv["methods"]["birch_tc_outlier_guard"]["rel_l2_error"]
        self.assertAlmostEqual(l2_ratio, 58.3, places=1)
        self.assertIn("58.3", self.tex)

    def test_paper04_pgfplots_coordinates_match_json(self) -> None:
        scenarios = self.bench["labs"]["04_treecode_attention"]["result"]["scenarios"]
        dp = scenarios["diffuse_prose"]
        adv = scenarios["adversarial_decoy_needle"]["methods"]
        vram = dp["vram"]
        fpc = self.supp["04_treecode_fifth_pc"]

        with open(os.path.join(PAPER04_DIR, "figures", "fig1_decoy_vs_diffuse.tex"), "r", encoding="utf-8") as fh:
            f1 = fh.read()
        blocks1 = re.findall(r"coordinates\s*\{([^}]+)\}", f1)
        self.assertEqual(len(blocks1), 7)  # 2 bar series + 5 scatter points
        decoy_pts = [float(y) for _, y in re.findall(r"\((\d+),(-?\d+\.\d+)\)", blocks1[0])]
        fpc_pts = [float(y) for _, y in re.findall(r"\((\d+),(-?\d+\.\d+)\)", blocks1[1])]
        self.assertAlmostEqual(decoy_pts[0], adv["birch_tc"]["rel_l2_error"], places=5)
        self.assertAlmostEqual(decoy_pts[1], adv["samuelson_beta"]["rel_l2_error"], places=5)
        self.assertAlmostEqual(decoy_pts[2], adv["birch_tc_outlier_guard"]["rel_l2_error"], places=5)
        self.assertAlmostEqual(fpc_pts[0], fpc["vanilla_rel_l2"], places=5)
        self.assertAlmostEqual(fpc_pts[1], fpc["samuelson_rel_l2"], places=5)
        self.assertAlmostEqual(fpc_pts[2], fpc["outlier_guard_rel_l2"], places=5)

        with open(os.path.join(PAPER04_DIR, "figures", "fig2_vram_compression.tex"), "r", encoding="utf-8") as fh:
            f2 = fh.read()
        blocks2 = re.findall(r"coordinates\s*\{([^}]+)\}", f2)
        self.assertEqual(len(blocks2), 4)  # 2 stacked series + 2 compression bar series
        fp16_ratios = [float(y) for _, y in re.findall(r"\((\d+),(-?\d+\.\d+)\)", blocks2[2])]
        fp32_ratios = [float(y) for _, y in re.findall(r"\((\d+),(-?\d+\.\d+)\)", blocks2[3])]
        self.assertAlmostEqual(fp16_ratios[0], 1.0 / vram["vanilla_overhead_vs_fp16"], places=3)
        self.assertAlmostEqual(fp16_ratios[1], vram["total_compression_vs_fp16"], places=3)
        self.assertAlmostEqual(fp16_ratios[2], vram["offload_compression_vs_fp16"], places=3)
        self.assertAlmostEqual(fp32_ratios[0], 1.0 / vram["vanilla_overhead_vs_fp32"], places=3)
        self.assertAlmostEqual(fp32_ratios[1], vram["total_compression_vs_fp32"], places=3)
        self.assertAlmostEqual(fp32_ratios[2], vram["offload_compression_vs_fp32"], places=3)


class TestPaper06ZeroHallucinatedMetrics(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with open(BENCHMARK_JSON, "r", encoding="utf-8") as fh:
            cls.bench = json.load(fh)
        if not os.path.isfile(SUPPLEMENTAL_JSON):
            generate_figures.generate_all()
        with open(SUPPLEMENTAL_JSON, "r", encoding="utf-8") as fh:
            cls.supp = json.load(fh)
        with open(os.path.join(PAPER06_DIR, "main.tex"), "r", encoding="utf-8") as fh:
            cls.tex = fh.read()

    def test_primary_table_matches_benchmark_results_exactly(self) -> None:
        lab06 = self.bench["labs"]["06_bol_optimizer"]["result"]
        sa = lab06["scenario_a"]["methods"]
        sb = lab06["scenario_b"]["methods"]

        rows = _extract_table_rows(self.tex, "tab:primary")
        self.assertEqual(len(rows), 12, f"Expected 12 rows in tab:primary, got {len(rows)}")

        keys_a = [
            "Random Search",
            "GP-BO (Kriging Believer)",
            "Vanilla BOL (c=0.5)",
            "BOL-Adapt",
            "BOL-Div",
            "BOL-AdaptDiv",
        ]
        for idx, k in enumerate(keys_a):
            row = rows[idx]
            m = sa[k]
            self.assertAlmostEqual(_clean_num(row[1]), m["final_regret"], places=4, msg=f"Scen A regret {k}")
            self.assertAlmostEqual(_clean_num(row[2]), m["best_value"], places=4, msg=f"Scen A best {k}")
            self.assertAlmostEqual(_clean_num(row[3]), m["mean_batch_diversity"], places=3, msg=f"Scen A div {k}")
            # Timing speedup is host-load dependent if benchmark_results.json is re-run; check positive & within band
            paper_spd = _clean_num(row[4])
            if k.startswith("Vanilla") or k.startswith("BOL-"):
                self.assertGreater(m["speedup_vs_gp"], 1.5, f"Live BOL speedup too low for {k}")
                self.assertLess(abs(paper_spd - m["speedup_vs_gp"]) / max(m["speedup_vs_gp"], 1e-6), 0.50)
            if "mean_c_t" in m:
                self.assertAlmostEqual(_clean_num(row[5]), m["mean_c_t"], places=2, msg=f"Scen A c_t {k}")
            if "mean_hyp_angle_deg" in m:
                self.assertAlmostEqual(_clean_num(row[6]), m["mean_hyp_angle_deg"], places=1, msg=f"Scen A angle {k}")

        keys_b = [
            "Random Search",
            "GP-BO (Kriging Believer)",
            "Vanilla BOL (c=0.1)",
            "BOL-Adapt",
            "BOL-Div",
            "BOL-AdaptDiv",
        ]
        for offset, k in enumerate(keys_b):
            row = rows[6 + offset]
            m = sb[k]
            self.assertAlmostEqual(_clean_num(row[1]), m["final_regret"], places=4, msg=f"Scen B regret {k}")
            self.assertAlmostEqual(_clean_num(row[2]), m["best_value"], places=4, msg=f"Scen B best {k}")
            self.assertAlmostEqual(_clean_num(row[3]), m["mean_batch_diversity"], places=3, msg=f"Scen B div {k}")
            paper_spd = _clean_num(row[4])
            if k.startswith("Vanilla") or k.startswith("BOL-"):
                self.assertGreater(m["speedup_vs_gp"], 1.5, f"Live BOL speedup too low for {k}")
                self.assertLess(abs(paper_spd - m["speedup_vs_gp"]) / max(m["speedup_vs_gp"], 1e-6), 0.50)
            if "mean_c_t" in m:
                self.assertAlmostEqual(_clean_num(row[5]), m["mean_c_t"], places=2, msg=f"Scen B c_t {k}")
            if "mean_hyp_angle_deg" in m:
                self.assertAlmostEqual(_clean_num(row[6]), m["mean_hyp_angle_deg"], places=1, msg=f"Scen B angle {k}")

    def test_multiseed_table_matches_supplemental_metrics_exactly(self) -> None:
        ms_a = self.supp["06_bol_multiseed"]["scenario_a"]
        ms_b = self.supp["06_bol_multiseed"]["scenario_b"]
        rows = _extract_table_rows(self.tex, "tab:seeds")
        self.assertEqual(len(rows), 6)

        pairs = [
            ("Random Search", "Random Search"),
            ("GP-BO (Kriging Believer)", "GP-BO (Kriging Believer)"),
            ("Vanilla BOL (c=0.5)", "Vanilla BOL (c=0.1)"),
            ("BOL-Adapt", "BOL-Adapt"),
            ("BOL-Div", "BOL-Div"),
            ("BOL-AdaptDiv", "BOL-AdaptDiv"),
        ]
        for idx, (ka, kb) in enumerate(pairs):
            row = rows[idx]
            ma_mean, ma_sd = _clean_mean_std(row[1])
            mb_mean, mb_sd = _clean_mean_std(row[2])
            self.assertAlmostEqual(ma_mean, ms_a[ka]["regret_mean"], places=4)
            self.assertAlmostEqual(ma_sd, ms_a[ka]["regret_std"], places=4)
            self.assertAlmostEqual(mb_mean, ms_b[kb]["regret_mean"], places=4)
            self.assertAlmostEqual(mb_sd, ms_b[kb]["regret_std"], places=4)
            self.assertIn(f"{ms_b[kb]['zero_regret_hits']}/5", row[3])

    def test_pgfplots_curves_match_benchmark_json_coordinates(self) -> None:
        lab06 = self.bench["labs"]["06_bol_optimizer"]["result"]
        sa = lab06["scenario_a"]["methods"]
        sb = lab06["scenario_b"]["methods"]

        with open(os.path.join(PAPER06_DIR, "figures", "fig1_regret_curves.tex"), "r", encoding="utf-8") as fh:
            fig1_tex = fh.read()
        coord_blocks = re.findall(r"coordinates\s*\{([^}]+)\}", fig1_tex)
        self.assertEqual(len(coord_blocks), 12)  # 6 methods * 2 scenarios

        keys_a = [
            "Random Search",
            "GP-BO (Kriging Believer)",
            "Vanilla BOL (c=0.5)",
            "BOL-Adapt",
            "BOL-Div",
            "BOL-AdaptDiv",
        ]
        keys_b = [
            "Random Search",
            "GP-BO (Kriging Believer)",
            "Vanilla BOL (c=0.1)",
            "BOL-Adapt",
            "BOL-Div",
            "BOL-AdaptDiv",
        ]
        for i, k in enumerate(keys_a):
            pts = [(int(x), float(y)) for x, y in re.findall(r"\((\d+),(-?\d+\.\d+)\)", coord_blocks[i])]
            self.assertEqual(len(pts), len(sa[k]["regret_curve"]))
            for (r, y_tex), y_true in zip(pts, sa[k]["regret_curve"]):
                self.assertAlmostEqual(y_tex, y_true, places=4, msg=f"fig1 Scen A {k} round {r}")

        for i, k in enumerate(keys_b):
            pts = [(int(x), float(y)) for x, y in re.findall(r"\((\d+),(-?\d+\.\d+)\)", coord_blocks[6 + i])]
            self.assertEqual(len(pts), len(sb[k]["regret_curve"]))
            for (r, y_tex), y_true in zip(pts, sb[k]["regret_curve"]):
                self.assertAlmostEqual(y_tex, y_true, places=4, msg=f"fig1 Scen B {k} round {r}")

        # Verify Theorem 2 analytic geometry formulas match exact json stats for q=16
        q = 16
        self.assertAlmostEqual(-1.0 / (q - 1), sa["BOL-Div"]["mean_hyp_cosine"], places=6)
        self.assertAlmostEqual(90.0 * (1.0 + 1.0 / (q - 1)), sa["BOL-Div"]["mean_hyp_angle_deg"], places=5)
        self.assertAlmostEqual(-1.0 / (q - 1), sb["BOL-AdaptDiv"]["mean_hyp_cosine"], places=6)
        self.assertAlmostEqual(90.0 * (1.0 + 1.0 / (q - 1)), sb["BOL-AdaptDiv"]["mean_hyp_angle_deg"], places=5)

    def test_paper06_fig2_ct_and_multiseed_coordinates_match_json(self) -> None:
        sb = self.bench["labs"]["06_bol_optimizer"]["result"]["scenario_b"]["methods"]
        ms_a = self.supp["06_bol_multiseed"]["scenario_a"]
        ms_b = self.supp["06_bol_multiseed"]["scenario_b"]

        with open(os.path.join(PAPER06_DIR, "figures", "fig2_adaptive_ct_and_seeds.tex"), "r", encoding="utf-8") as fh:
            f2 = fh.read()
        blocks = re.findall(r"coordinates\s*\{([^}]+)\}", f2)
        self.assertEqual(len(blocks), 5)  # 3 c_t curves + 2 5-seed bar series

        for b_idx, key in enumerate(["BOL-Adapt", "BOL-AdaptDiv", "Vanilla BOL (c=0.1)"]):
            pts = [float(y) for _, y in re.findall(r"\((\d+),(-?\d+\.\d+)\)", blocks[b_idx])]
            self.assertEqual(len(pts), len(sb[key]["c_history"]))
            for y_tex, y_true in zip(pts, sb[key]["c_history"]):
                self.assertAlmostEqual(y_tex, y_true, places=3)

        # Verify 5-seed bar means & SDs
        a_bars = [
            (float(m), float(sd))
            for m, sd in re.findall(r"\(\d+,(\d+\.\d+)\)\s*\+-\s*\(0,(\d+\.\d+)\)", blocks[3])
        ]
        b_bars = [
            (float(m), float(sd))
            for m, sd in re.findall(r"\(\d+,(\d+\.\d+)\)\s*\+-\s*\(0,(\d+\.\d+)\)", blocks[4])
        ]
        keys_a = ["GP-BO (Kriging Believer)", "Vanilla BOL (c=0.5)", "BOL-Adapt", "BOL-Div", "BOL-AdaptDiv"]
        keys_b = ["GP-BO (Kriging Believer)", "Vanilla BOL (c=0.1)", "BOL-Adapt", "BOL-Div", "BOL-AdaptDiv"]
        self.assertEqual(len(a_bars), 5)
        self.assertEqual(len(b_bars), 5)
        for (m_tex, sd_tex), k in zip(a_bars, keys_a):
            self.assertAlmostEqual(m_tex, ms_a[k]["regret_mean"], places=4)
            self.assertAlmostEqual(sd_tex, ms_a[k]["regret_std"], places=4)
        for (m_tex, sd_tex), k in zip(b_bars, keys_b):
            self.assertAlmostEqual(m_tex, ms_b[k]["regret_mean"], places=4)
            self.assertAlmostEqual(sd_tex, ms_b[k]["regret_std"], places=4)

        # Verify calc library loaded in main.tex since fig1 uses $(...)$ coordinate math
        self.assertIn("\\usetikzlibrary{calc}", self.tex)


if __name__ == "__main__":
    unittest.main()
