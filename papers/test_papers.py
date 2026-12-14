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
RUNPOD_RESULTS_DIR = os.path.join(REPO_ROOT, "runpod", "runpod_results")
TREECODE_GPU_JSON = os.path.join(RUNPOD_RESULTS_DIR, "treecode_gpu_results.json")
VLM_QF_JSON = os.path.join(RUNPOD_RESULTS_DIR, "vlm_question_first_results.json")
BOL_REAL_JSON = os.path.join(RUNPOD_RESULTS_DIR, "bol_real_results.json")

PAPER03_DIR = os.path.join(PAPERS_DIR, "03_question_first_vlm")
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
        if s.startswith("\\multirow") or s.startswith("\\cmidrule"):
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


def _clean_all_nums(cell: str) -> List[float]:
    s = re.sub(r"\\(?:textbf|mathbf|textsc|texttt)\{([^}]*)\}", r"\1", cell)
    s = s.replace("$", "").replace("\\times", "").replace("\\%", "").replace("^\\circ", "")
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", s)]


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
            os.path.join(PAPER03_DIR, "main.tex"),
            os.path.join(PAPER03_DIR, "references.bib"),
            os.path.join(PAPER03_DIR, "figures", "fig1_qwen25vl_question_first.svg"),
            os.path.join(PAPER03_DIR, "figures", "fig1_qwen25vl_question_first.png"),
            os.path.join(PAPER03_DIR, "figures", "fig1_qwen25vl_question_first.tex"),
            os.path.join(PAPER04_DIR, "main.tex"),
            os.path.join(PAPER04_DIR, "references.bib"),
            os.path.join(PAPER04_DIR, "figures", "fig1_decoy_vs_diffuse.svg"),
            os.path.join(PAPER04_DIR, "figures", "fig1_decoy_vs_diffuse.png"),
            os.path.join(PAPER04_DIR, "figures", "fig1_decoy_vs_diffuse.tex"),
            os.path.join(PAPER04_DIR, "figures", "fig2_vram_compression.svg"),
            os.path.join(PAPER04_DIR, "figures", "fig2_vram_compression.png"),
            os.path.join(PAPER04_DIR, "figures", "fig2_vram_compression.tex"),
            os.path.join(PAPER04_DIR, "figures", "fig3_qwen25_7b_rtx4090.svg"),
            os.path.join(PAPER04_DIR, "figures", "fig3_qwen25_7b_rtx4090.png"),
            os.path.join(PAPER04_DIR, "figures", "fig3_qwen25_7b_rtx4090.tex"),
            os.path.join(PAPER06_DIR, "main.tex"),
            os.path.join(PAPER06_DIR, "references.bib"),
            os.path.join(PAPER06_DIR, "figures", "fig1_regret_curves.svg"),
            os.path.join(PAPER06_DIR, "figures", "fig1_regret_curves.png"),
            os.path.join(PAPER06_DIR, "figures", "fig1_regret_curves.tex"),
            os.path.join(PAPER06_DIR, "figures", "fig2_adaptive_ct_and_seeds.svg"),
            os.path.join(PAPER06_DIR, "figures", "fig2_adaptive_ct_and_seeds.png"),
            os.path.join(PAPER06_DIR, "figures", "fig2_adaptive_ct_and_seeds.tex"),
            os.path.join(PAPER06_DIR, "figures", "fig3_real_datasets.svg"),
            os.path.join(PAPER06_DIR, "figures", "fig3_real_datasets.png"),
            os.path.join(PAPER06_DIR, "figures", "fig3_real_datasets.tex"),
            SUPPLEMENTAL_JSON,
            os.path.join(PAPERS_DIR, "README.md"),
        ]
        for path in expected:
            self.assertTrue(os.path.isfile(path), f"Missing artifact: {path}")
            self.assertGreater(os.path.getsize(path), 200, f"Artifact unexpectedly small: {path}")

    def test_svgs_are_valid_well_formed_vector_xml(self) -> None:
        svg_paths = [
            os.path.join(PAPER03_DIR, "figures", "fig1_qwen25vl_question_first.svg"),
            os.path.join(PAPER04_DIR, "figures", "fig1_decoy_vs_diffuse.svg"),
            os.path.join(PAPER04_DIR, "figures", "fig2_vram_compression.svg"),
            os.path.join(PAPER04_DIR, "figures", "fig3_qwen25_7b_rtx4090.svg"),
            os.path.join(PAPER06_DIR, "figures", "fig1_regret_curves.svg"),
            os.path.join(PAPER06_DIR, "figures", "fig2_adaptive_ct_and_seeds.svg"),
            os.path.join(PAPER06_DIR, "figures", "fig3_real_datasets.svg"),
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
            os.path.join(PAPER03_DIR, "figures", "fig1_qwen25vl_question_first.png"),
            os.path.join(PAPER04_DIR, "figures", "fig1_decoy_vs_diffuse.png"),
            os.path.join(PAPER04_DIR, "figures", "fig2_vram_compression.png"),
            os.path.join(PAPER04_DIR, "figures", "fig3_qwen25_7b_rtx4090.png"),
            os.path.join(PAPER06_DIR, "figures", "fig1_regret_curves.png"),
            os.path.join(PAPER06_DIR, "figures", "fig2_adaptive_ct_and_seeds.png"),
            os.path.join(PAPER06_DIR, "figures", "fig3_real_datasets.png"),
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
            os.path.join(PAPER03_DIR, "figures", "fig1_qwen25vl_question_first.tex"),
            os.path.join(PAPER04_DIR, "figures", "fig1_decoy_vs_diffuse.tex"),
            os.path.join(PAPER04_DIR, "figures", "fig2_vram_compression.tex"),
            os.path.join(PAPER04_DIR, "figures", "fig3_qwen25_7b_rtx4090.tex"),
            os.path.join(PAPER06_DIR, "figures", "fig1_regret_curves.tex"),
            os.path.join(PAPER06_DIR, "figures", "fig2_adaptive_ct_and_seeds.tex"),
            os.path.join(PAPER06_DIR, "figures", "fig3_real_datasets.tex"),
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
            addplots = re.findall(r"\\addplot\[[^\]]*\].*?;", txt, re.DOTALL)
            self.assertEqual(len(addplots), txt.count("\\addplot"), f"Unterminated \\addplot in {path}")
            self.assertTrue(all(ord(ch) < 128 for ch in txt), f"Non-ASCII character found in {path}")


class TestLatexAndBibtexIntegrity(unittest.TestCase):
    def _audit_paper(self, paper_dir: str, min_inputs: int = 1) -> None:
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
        self.assertGreaterEqual(len(inputs), min_inputs)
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

    def test_paper03_latex_and_bibtex(self) -> None:
        self._audit_paper(PAPER03_DIR, min_inputs=1)
        with open(os.path.join(PAPER03_DIR, "main.tex"), "r", encoding="utf-8") as fh:
            txt = fh.read()
        self.assertGreaterEqual(txt.count("\\begin{proposition}"), 2, "Paper 03 must include Propositions 1 & 2")

    def test_paper04_latex_and_bibtex(self) -> None:
        self._audit_paper(PAPER04_DIR, min_inputs=3)

    def test_paper06_latex_and_bibtex(self) -> None:
        self._audit_paper(PAPER06_DIR, min_inputs=3)

    def test_honesty_author_disclosure_reproducibility_and_versions(self) -> None:
        banned_re = re.compile(
            r"\b(production-safe|empirical disproof|formal proof|resolve[sd]? (?:this|the) conjecture|provably)\b",
            re.IGNORECASE,
        )
        for pdir in (PAPER03_DIR, PAPER04_DIR, PAPER06_DIR):
            main_path = os.path.join(pdir, "main.tex")
            with open(main_path, "r", encoding="utf-8") as fh:
                txt = fh.read()
            # Author must be Raidh Shaaz Waleed with no email address
            auth_m = re.search(r"\\author\{(.*?)\}", txt, re.DOTALL)
            self.assertIsNotNone(auth_m, f"Missing \\author block in {main_path}")
            auth_body = auth_m.group(1)
            self.assertIn("Raidh Shaaz Waleed", auth_body)
            self.assertNotIn("@", auth_body, f"Email address not allowed in \\author of {main_path}")
            # Required sections: Related Work, Reproducibility, AI coding assistant disclosure
            self.assertIn("\\section{Related Work}", txt, f"Missing Related Work in {main_path}")
            self.assertIn("\\paragraph{Reproducibility.}", txt, f"Missing Reproducibility in {main_path}")
            self.assertIn("AI coding assistants", txt, f"Missing AI disclosure in {main_path}")
            # No overclaiming phrases or 100\% empirical prose claims
            self.assertIsNone(banned_re.search(txt), f"Overclaiming phrase found in {main_path}")
            self.assertNotIn("100\\%", txt, f"Avoid '100%' empirical prose claim in {main_path}")
            self.assertNotIn("100.0\\%", txt, f"Avoid '100.0%' empirical prose claim in {main_path}")

        # Verify version consistency (0.2.1) across the 3 PyPI-published packages
        for pkg_dir, mod_file in (
            ("01_receipts_ledger", os.path.join("01_receipts_ledger", "receipts_mcp", "mcp_server.py")),
            ("02_scar_rl_auditor", os.path.join("02_scar_rl_auditor", "scar_audit", "__init__.py")),
            ("06_bol_optimizer", os.path.join("06_bol_optimizer", "bol_opt", "__init__.py")),
        ):
            with open(os.path.join(REPO_ROOT, pkg_dir, "pyproject.toml"), "r", encoding="utf-8") as fh:
                pyproj = fh.read()
            self.assertIn('version = "0.2.1"', pyproj, f"Version mismatch in {pkg_dir}/pyproject.toml")
            with open(os.path.join(REPO_ROOT, mod_file), "r", encoding="utf-8") as fh:
                mod_src = fh.read()
            self.assertIn('"0.2.1"', mod_src, f"Version mismatch in {mod_file}")


class TestPaper03ZeroHallucinatedMetrics(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with open(VLM_QF_JSON, "r", encoding="utf-8") as fh:
            cls.vlm = json.load(fh)
        with open(BENCHMARK_JSON, "r", encoding="utf-8") as fh:
            cls.bench = json.load(fh)
        with open(os.path.join(PAPER03_DIR, "main.tex"), "r", encoding="utf-8") as fh:
            cls.tex = fh.read()

    def test_vlm_main_table_matches_runpod_and_benchmark_json(self) -> None:
        s_if = self.vlm["summary"]["image_first"]
        s_qf = self.vlm["summary"]["question_first"]
        sim = self.bench["labs"]["03_visual_kv_evictor"]["result"]["question_first_hypothesis"]

        rows = _extract_table_rows(self.tex, "tab:vlm_main")
        # 8 real Qwen2.5-VL-3B rows + 4 simulator rows = 12 rows
        self.assertEqual(len(rows), 12, f"Expected 12 rows in tab:vlm_main, got {len(rows)}")

        # Rows 0..3: Real Image-First
        pol_order = ["full", "static_evict", "guard_evict", "adaptive"]
        for i, pol in enumerate(pol_order):
            row = rows[i]
            m = s_if[pol]
            self.assertAlmostEqual(_clean_num(row[2]), s_if["mean_mid_depth_v2q_attn"], places=4)
            self.assertAlmostEqual(_clean_num(row[3]), m["accuracy"] * 100.0, places=2, msg=f"IF acc {pol}")
            self.assertAlmostEqual(_clean_num(row[4]), m["mean_decode_entropy_nats"], places=4)
            self.assertAlmostEqual(_clean_num(row[5]), m["entropy_delta_pct"], places=2)
            self.assertAlmostEqual(_clean_num(row[6]), m["kv_byte_savings_pct"], places=2)
            self.assertAlmostEqual(_clean_num(row[7]), m["rehydration_rate"] * 100.0, places=2)

        # Rows 4..7: Real Question-First
        for offset, pol in enumerate(pol_order):
            row = rows[4 + offset]
            m = s_qf[pol]
            self.assertAlmostEqual(_clean_num(row[2]), s_qf["mean_mid_depth_v2q_attn"], places=4)
            self.assertAlmostEqual(_clean_num(row[3]), m["accuracy"] * 100.0, places=2, msg=f"QF acc {pol}")
            self.assertAlmostEqual(_clean_num(row[4]), m["mean_decode_entropy_nats"], places=4)
            self.assertAlmostEqual(_clean_num(row[5]), m["entropy_delta_pct"], places=2)
            self.assertAlmostEqual(_clean_num(row[6]), m["kv_byte_savings_pct"], places=2)
            self.assertAlmostEqual(_clean_num(row[7]), m["rehydration_rate"] * 100.0, places=2)

        # Rows 8..11: 6-Layer Causal Simulator cross-check
        sim_expected = [
            sim["image_first_qa"]["static_eviction"],
            sim["question_first_qa"]["full_kv"],
            sim["question_first_qa"]["static_eviction"],
            sim["question_first_qa"]["adaptive_eviction"],
        ]
        for offset, m in enumerate(sim_expected):
            row = rows[8 + offset]
            self.assertAlmostEqual(_clean_num(row[2]), m["mid_depth_v2q_attn"], places=4)
            self.assertAlmostEqual(_clean_num(row[3]), m["accuracy"] * 100.0, places=2)
            self.assertAlmostEqual(_clean_num(row[4]), m["mean_entropy_nats"], places=4)
            self.assertAlmostEqual(_clean_num(row[5]), m["entropy_delta_pct"], places=2)
            self.assertAlmostEqual(_clean_num(row[6]), m["kv_byte_savings_pct"], places=2)
            self.assertAlmostEqual(_clean_num(row[7]), m["rehydration_rate"] * 100.0, places=2)

    def test_per_category_table_matches_records_exactly(self) -> None:
        cats: Dict[str, Dict[str, int]] = {}
        for r in self.vlm["records"]:
            c = r["category"]
            cats.setdefault(c, {"n": 0, "if_f": 0, "if_s": 0, "qf_f": 0, "qf_s": 0, "qf_g": 0, "qf_a": 0})
            cats[c]["n"] += 1
            cats[c]["if_f"] += int(r["image_first"]["full"]["correct"])
            cats[c]["if_s"] += int(r["image_first"]["static_evict"]["correct"])
            cats[c]["qf_f"] += int(r["question_first"]["full"]["correct"])
            cats[c]["qf_s"] += int(r["question_first"]["static_evict"]["correct"])
            cats[c]["qf_g"] += int(r["question_first"]["guard_evict"]["correct"])
            cats[c]["qf_a"] += int(r["question_first"]["adaptive"]["correct"])

        rows = _extract_table_rows(self.tex, "tab:categories")
        self.assertEqual(len(rows), 5)  # 4 categories + Total
        cat_order = ["shape_color", "counting", "spatial_relation", "quadrant_color"]
        for i, c in enumerate(cat_order):
            d = cats[c]
            row = rows[i]
            expected_fracs = [
                f"{d['if_f']}/{d['n']}",
                f"{d['if_s']}/{d['n']}",
                f"{d['qf_f']}/{d['n']}",
                f"{d['qf_s']}/{d['n']}",
                f"{d['qf_g']}/{d['n']}",
                f"{d['qf_a']}/{d['n']}",
            ]
            for ci, frac in enumerate(expected_fracs):
                self.assertIn(frac, row[1 + ci], f"Category {c} col {ci} mismatch: expected {frac} in {row[1 + ci]}")

        # Total row
        tot_n = sum(cats[c]["n"] for c in cat_order)
        tot_row = rows[4]
        for ci, key in enumerate(["if_f", "if_s", "qf_f", "qf_s", "qf_g", "qf_a"]):
            tot_k = sum(cats[c][key] for c in cat_order)
            self.assertIn(f"{tot_k}/{tot_n}", tot_row[1 + ci])

    def test_paper03_pgfplots_coordinates_match_vlm_json(self) -> None:
        s_if = self.vlm["summary"]["image_first"]
        s_qf = self.vlm["summary"]["question_first"]
        with open(os.path.join(PAPER03_DIR, "figures", "fig1_qwen25vl_question_first.tex"), "r", encoding="utf-8") as fh:
            f1 = fh.read()
        blocks = re.findall(r"coordinates\s*\{([^}]+)\}", f1)
        self.assertEqual(len(blocks), 4)  # 2 accuracy series + 2 delta-H series

        pols_a = ["full", "static_evict", "guard_evict", "adaptive"]
        pols_b = ["static_evict", "guard_evict", "adaptive"]
        if_acc = [float(y) for _, y in re.findall(r"\((\d+),(-?\d+\.\d+)\)", blocks[0])]
        qf_acc = [float(y) for _, y in re.findall(r"\((\d+),(-?\d+\.\d+)\)", blocks[1])]
        if_dh = [float(y) for _, y in re.findall(r"\((\d+),(-?\d+\.\d+)\)", blocks[2])]
        qf_dh = [float(y) for _, y in re.findall(r"\((\d+),(-?\d+\.\d+)\)", blocks[3])]

        for i, p in enumerate(pols_a):
            self.assertAlmostEqual(if_acc[i], s_if[p]["accuracy"] * 100.0, places=2)
            self.assertAlmostEqual(qf_acc[i], s_qf[p]["accuracy"] * 100.0, places=2)
        for i, p in enumerate(pols_b):
            self.assertAlmostEqual(if_dh[i], s_if[p]["entropy_delta_pct"], places=2)
            self.assertAlmostEqual(qf_dh[i], s_qf[p]["entropy_delta_pct"], places=2)


class TestPaper04ZeroHallucinatedMetrics(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with open(BENCHMARK_JSON, "r", encoding="utf-8") as fh:
            cls.bench = json.load(fh)
        if not os.path.isfile(SUPPLEMENTAL_JSON):
            generate_figures.generate_all()
        with open(SUPPLEMENTAL_JSON, "r", encoding="utf-8") as fh:
            cls.supp = json.load(fh)
        with open(TREECODE_GPU_JSON, "r", encoding="utf-8") as fh:
            cls.tc_gpu = json.load(fh)
        with open(os.path.join(PAPER04_DIR, "main.tex"), "r", encoding="utf-8") as fh:
            cls.tex = fh.read()

    def test_main_table_matches_benchmark_results_exactly(self) -> None:
        scenarios = self.bench["labs"]["04_treecode_attention"]["result"]["scenarios"]
        dp = scenarios["diffuse_prose"]["methods"]
        niah = scenarios["standard_niah"]["methods"]
        adv = scenarios["adversarial_decoy_needle"]["methods"]
        fpc = self.supp["04_treecode_fifth_pc"]

        rows = _extract_table_rows(self.tex, "tab:main")
        self.assertEqual(len(rows), 16, f"Expected 16 rows in tab:main, got {len(rows)}")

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

        niah_keys = ["birch_drop", "birch_tc", "birch_tc_4bit_p2p"]
        for offset, k in enumerate(niah_keys):
            row = rows[6 + offset]
            m = niah[k]
            self.assertAlmostEqual(_clean_num(row[1]), m["rel_l2_error"], places=5, msg=f"NIAH rel_l2 {k}")
            self.assertAlmostEqual(_clean_num(row[2]), m["cosine_sim"], places=5, msg=f"NIAH cos {k}")
            self.assertAlmostEqual(_clean_num(row[3]), m["leaf_kl_div"], places=5, msg=f"NIAH kl {k}")
            self.assertAlmostEqual(_clean_num(row[4]), m["p2p_token_fraction"] * 100.0, places=2, msg=f"NIAH p2p {k}")
            self.assertAlmostEqual(_clean_num(row[5]), m["p2_leaf_fraction"] * 100.0, places=2, msg=f"NIAH p2 {k}")
            self.assertIn("1/1", row[6])

        adv_keys = ["birch_drop", "birch_tc", "samuelson_beta", "birch_tc_outlier_guard"]
        expected_hits = ["0/1", "0/1", "1/1", "1/1"]
        for offset, (k, hit_str) in enumerate(zip(adv_keys, expected_hits)):
            row = rows[9 + offset]
            m = adv[k]
            self.assertAlmostEqual(_clean_num(row[1]), m["rel_l2_error"], places=5, msg=f"Adv rel_l2 {k}")
            self.assertAlmostEqual(_clean_num(row[2]), m["cosine_sim"], places=5, msg=f"Adv cos {k}")
            self.assertAlmostEqual(_clean_num(row[3]), m["leaf_kl_div"], places=5, msg=f"Adv kl {k}")
            self.assertAlmostEqual(_clean_num(row[4]), m["p2p_token_fraction"] * 100.0, places=2, msg=f"Adv p2p {k}")
            self.assertAlmostEqual(_clean_num(row[5]), m["p2_leaf_fraction"] * 100.0, places=2, msg=f"Adv p2 {k}")
            self.assertIn(hit_str, row[6])

        fpc_expected = [
            (fpc["vanilla_rel_l2"], fpc["vanilla_cosine_sim"], "1/1" if fpc["vanilla_p2p_recall"] >= 0.5 else "0/1"),
            (fpc["samuelson_rel_l2"], fpc["samuelson_cosine_sim"], "1/1" if fpc["samuelson_p2p_recall"] >= 0.5 else "0/1"),
            (fpc["outlier_guard_rel_l2"], fpc["outlier_guard_cosine_sim"], "1/1" if fpc["outlier_guard_p2p_recall"] >= 0.5 else "0/1"),
        ]
        for offset, (rl2, cos, hit_str) in enumerate(fpc_expected):
            row = rows[13 + offset]
            self.assertAlmostEqual(_clean_num(row[1]), rl2, places=5)
            self.assertAlmostEqual(_clean_num(row[2]), cos, places=5)
            self.assertIn(hit_str, row[6])

    def test_vram_table_and_prose_match_benchmark_results(self) -> None:
        dp = self.bench["labs"]["04_treecode_attention"]["result"]["scenarios"]["diffuse_prose"]
        vram = dp["vram"]
        adv = self.bench["labs"]["04_treecode_attention"]["result"]["scenarios"]["adversarial_decoy_needle"]
        rows = _extract_table_rows(self.tex, "tab:vram")
        self.assertEqual(len(rows), 4)

        self.assertAlmostEqual(_clean_num(rows[0][4]), vram["proj_128k_fp16_mb"], places=2)
        self.assertAlmostEqual(_clean_num(rows[1][1]), dp["methods"]["birch_tc"]["rel_l2_error"], places=5)
        self.assertAlmostEqual(_clean_num(rows[1][2]), vram["vanilla_overhead_vs_fp16"], places=2)
        self.assertAlmostEqual(_clean_num(rows[1][3]), vram["vanilla_overhead_vs_fp32"], places=2)
        self.assertAlmostEqual(_clean_num(rows[1][4]), vram["proj_128k_vanilla_birch_fp16_mb"], places=2)
        self.assertAlmostEqual(_clean_num(rows[2][1]), dp["methods"]["birch_tc_4bit_p2p"]["rel_l2_error"], places=5)
        self.assertAlmostEqual(_clean_num(rows[2][2]), vram["total_compression_vs_fp16"], places=2)
        self.assertAlmostEqual(_clean_num(rows[2][3]), vram["total_compression_vs_fp32"], places=2)
        self.assertAlmostEqual(_clean_num(rows[2][4]), vram["proj_128k_quant_all_resident_mb"], places=2)
        self.assertAlmostEqual(_clean_num(rows[3][1]), dp["methods"]["birch_tc_4bit_p2p"]["rel_l2_error"], places=5)
        self.assertAlmostEqual(_clean_num(rows[3][2]), vram["offload_compression_vs_fp16"], places=2)
        self.assertAlmostEqual(_clean_num(rows[3][3]), vram["offload_compression_vs_fp32"], places=2)
        self.assertAlmostEqual(_clean_num(rows[3][4]), vram["proj_128k_quant_offload_mb"], places=2)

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

        bloat_pct = (
            (dp["methods"]["samuelson_beta"]["p2p_token_fraction"] - dp["methods"]["birch_tc"]["p2p_token_fraction"])
            / dp["methods"]["birch_tc"]["p2p_token_fraction"]
            * 100.0
        )
        self.assertAlmostEqual(bloat_pct, 35.1, places=1)
        self.assertIn("35.1\\%", self.tex)

        l2_ratio = adv["methods"]["birch_tc"]["rel_l2_error"] / adv["methods"]["birch_tc_outlier_guard"]["rel_l2_error"]
        self.assertAlmostEqual(l2_ratio, 71.7, places=1)
        self.assertIn("71.7", self.tex)

    def test_real_qwen25_7b_table_and_triton_match_json(self) -> None:
        pl = self.tc_gpu["per_layer"]
        triton = self.tc_gpu["triton_kernel_benchmark"]

        rows = _extract_table_rows(self.tex, "tab:qwen_gpu")
        self.assertEqual(len(rows), 3, f"Expected 3 rows in tab:qwen_gpu, got {len(rows)}")

        for idx, lk in enumerate(["layer_7", "layer_14", "layer_21"]):
            row = rows[idx]
            layer_d = pl[lk]
            dp = layer_d["real_diffuse_prose"]
            dec = layer_d["real_kv_decoy_needle"]
            pc5 = layer_d["real_kv_5th_pc_orthogonal_needle"]

            self.assertIn(f"({layer_d['num_leaves']})", row[0])
            self.assertAlmostEqual(_clean_num(row[1]), dp["leaf_crest_diagnostics"]["crest_max"], places=3)
            self.assertAlmostEqual(_clean_num(row[2]), dp["outlier_guard_1float"]["rel_l2"], places=4)
            self.assertAlmostEqual(_clean_num(row[3]), dp["outlier_guard_4bit_p2p"]["rel_l2"], places=4)

            # Decoy Van, Sam, Grd (each has L2 + binary hit 0/1 or 1/1)
            for ci, mkey in enumerate(["vanilla_birch_tc", "samuelson_beta", "outlier_guard_1float"]):
                nums = _clean_all_nums(row[4 + ci])
                self.assertAlmostEqual(nums[0], dec[mkey]["rel_l2"], places=4, msg=f"{lk} decoy {mkey} L2")
                expected_hit = "1/1" if dec[mkey]["needle_p2p_recall"] >= 0.5 else "0/1"
                self.assertIn(expected_hit, row[4 + ci])

            # 5th-PC Van, Sam, Grd
            for ci, mkey in enumerate(["vanilla_birch_tc", "samuelson_beta", "outlier_guard_1float"]):
                nums = _clean_all_nums(row[7 + ci])
                self.assertAlmostEqual(nums[0], pc5[mkey]["rel_l2"], places=4, msg=f"{lk} pc5 {mkey} L2")
                expected_hit = "1/1" if pc5[mkey]["needle_p2p_recall"] >= 0.5 else "0/1"
                self.assertIn(expected_hit, row[7 + ci])

            # 4-bit Offload compression vs FP16
            self.assertAlmostEqual(
                _clean_num(row[10]),
                dp["outlier_guard_4bit_p2p"]["offload_vram_compression_vs_fp16"],
                places=2,
            )

        # Verify total diffuse leaves (895) and live Triton 3.4.0 numbers in prose
        total_leaves = sum(pl[lk]["num_leaves"] for lk in ["layer_7", "layer_14", "layer_21"])
        self.assertEqual(total_leaves, 895)
        self.assertTrue(triton["patch_detected"])
        for token in (
            "0/895",
            f"{triton['mean_leaves']:.1f}",
            f"{triton['gpu_tree_build_ms']:.2f}",
            f"{triton['guard_rel_l2']:.6f}",
            f"{triton['triton_guard_us']:.2f}",
            f"{triton['triton_vanilla_us']:.2f}",
            f"{triton['vanilla_p2p_leaves_mean']:.2f}",
            f"{triton['sdpa_us']:.2f}",
        ):
            self.assertIn(token, self.tex, f"Missing verified GPU/Triton metric '{token}' in Paper 04")

    def test_paper04_pgfplots_coordinates_match_json(self) -> None:
        scenarios = self.bench["labs"]["04_treecode_attention"]["result"]["scenarios"]
        dp = scenarios["diffuse_prose"]
        adv = scenarios["adversarial_decoy_needle"]["methods"]
        vram = dp["vram"]
        fpc = self.supp["04_treecode_fifth_pc"]

        with open(os.path.join(PAPER04_DIR, "figures", "fig1_decoy_vs_diffuse.tex"), "r", encoding="utf-8") as fh:
            f1 = fh.read()
        blocks1 = re.findall(r"coordinates\s*\{([^}]+)\}", f1)
        self.assertEqual(len(blocks1), 7)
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
        self.assertEqual(len(blocks2), 4)
        fp16_ratios = [float(y) for _, y in re.findall(r"\((\d+),(-?\d+\.\d+)\)", blocks2[2])]
        fp32_ratios = [float(y) for _, y in re.findall(r"\((\d+),(-?\d+\.\d+)\)", blocks2[3])]
        self.assertAlmostEqual(fp16_ratios[0], 1.0 / vram["vanilla_overhead_vs_fp16"], places=3)
        self.assertAlmostEqual(fp16_ratios[1], vram["total_compression_vs_fp16"], places=3)
        self.assertAlmostEqual(fp16_ratios[2], vram["offload_compression_vs_fp16"], places=3)
        self.assertAlmostEqual(fp32_ratios[0], 1.0 / vram["vanilla_overhead_vs_fp32"], places=3)
        self.assertAlmostEqual(fp32_ratios[1], vram["total_compression_vs_fp32"], places=3)
        self.assertAlmostEqual(fp32_ratios[2], vram["offload_compression_vs_fp32"], places=3)

        # Fig 3: Real Qwen2.5-7B RTX 4090 coordinates
        pl = self.tc_gpu["per_layer"]
        with open(os.path.join(PAPER04_DIR, "figures", "fig3_qwen25_7b_rtx4090.tex"), "r", encoding="utf-8") as fh:
            f3 = fh.read()
        blocks3 = re.findall(r"coordinates\s*\{([^}]+)\}", f3)
        self.assertEqual(len(blocks3), 5)  # 3 adversarial method series + 2 crest series
        van3 = [float(y) for _, y in re.findall(r"\((\d+),(-?\d+\.\d+)\)", blocks3[0])]
        sam3 = [float(y) for _, y in re.findall(r"\((\d+),(-?\d+\.\d+)\)", blocks3[1])]
        grd3 = [float(y) for _, y in re.findall(r"\((\d+),(-?\d+\.\d+)\)", blocks3[2])]
        expected_pairs = [
            (pl["layer_7"]["real_kv_decoy_needle"]),
            (pl["layer_14"]["real_kv_decoy_needle"]),
            (pl["layer_21"]["real_kv_decoy_needle"]),
            (pl["layer_7"]["real_kv_5th_pc_orthogonal_needle"]),
            (pl["layer_14"]["real_kv_5th_pc_orthogonal_needle"]),
            (pl["layer_21"]["real_kv_5th_pc_orthogonal_needle"]),
        ]
        for i, d in enumerate(expected_pairs):
            self.assertAlmostEqual(van3[i], d["vanilla_birch_tc"]["rel_l2"], places=6)
            self.assertAlmostEqual(sam3[i], d["samuelson_beta"]["rel_l2"], places=6)
            self.assertAlmostEqual(grd3[i], d["outlier_guard_1float"]["rel_l2"], places=6)

        prose_c = [float(y) for _, y in re.findall(r"\((\d+),(-?\d+\.\d+)\)", blocks3[3])]
        adv_c = [float(y) for _, y in re.findall(r"\((\d+),(-?\d+\.\d+)\)", blocks3[4])]
        self.assertAlmostEqual(prose_c[0], pl["layer_7"]["real_diffuse_prose"]["leaf_crest_diagnostics"]["crest_max"], places=3)
        self.assertAlmostEqual(prose_c[1], pl["layer_14"]["real_diffuse_prose"]["leaf_crest_diagnostics"]["crest_max"], places=3)
        self.assertAlmostEqual(prose_c[2], pl["layer_21"]["real_diffuse_prose"]["leaf_crest_diagnostics"]["crest_max"], places=3)
        self.assertAlmostEqual(adv_c[0], pl["layer_14"]["real_kv_5th_pc_orthogonal_needle"]["diagnostics"]["leaf_crest_factor"], places=3)
        self.assertAlmostEqual(adv_c[1], pl["layer_14"]["real_kv_decoy_needle"]["diagnostics"]["leaf_crest_factor"], places=3)


class TestPaper06ZeroHallucinatedMetrics(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with open(BENCHMARK_JSON, "r", encoding="utf-8") as fh:
            cls.bench = json.load(fh)
        if not os.path.isfile(SUPPLEMENTAL_JSON):
            generate_figures.generate_all()
        with open(SUPPLEMENTAL_JSON, "r", encoding="utf-8") as fh:
            cls.supp = json.load(fh)
        with open(BOL_REAL_JSON, "r", encoding="utf-8") as fh:
            cls.bol_real = json.load(fh)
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

    def test_real_scientific_datasets_table_and_fig3_match_json(self) -> None:
        ds_map = self.bol_real["datasets"]
        rows = _extract_table_rows(self.tex, "tab:real_datasets")
        self.assertEqual(len(rows), 7, f"Expected 7 rows in tab:real_datasets, got {len(rows)}")

        method_order = [
            "Random Search",
            "GP-BO (Kriging Believer)",
            "Vanilla BOL",
            "BOL-Adapt",
            "BOL-Div",
            "BOL-AdaptDiv",
            "BOL-AdaptDiv (c_max=2.0)",
        ]
        ds_names = ["esol", "concrete", "airfoil"]
        for r_idx, mkey in enumerate(method_order):
            row = rows[r_idx]
            for d_idx, dk in enumerate(ds_names):
                m = ds_map[dk]["methods"][mkey]
                reg_m, reg_s = _clean_mean_std(row[1 + 2 * d_idx])
                self.assertAlmostEqual(reg_m, m["final_regret_mean"], places=4, msg=f"{dk} {mkey} mean")
                self.assertAlmostEqual(reg_s, m["final_regret_std"], places=4, msg=f"{dk} {mkey} std")
                if "mean_c_t" in m:
                    nums = _clean_all_nums(row[2 + 2 * d_idx])
                    self.assertAlmostEqual(nums[0], m["mean_c_t"], places=2, msg=f"{dk} {mkey} c_t")
                    self.assertAlmostEqual(nums[1], m["mean_hyp_angle_deg"], places=1, msg=f"{dk} {mkey} angle")

        # Verify Theorem 2 analytic angle for q=8 matches real datasets (102.86 deg)
        self.assertAlmostEqual(90.0 * (1.0 + 1.0 / 7.0), ds_map["esol"]["methods"]["BOL-Div"]["mean_hyp_angle_deg"], places=2)
        # Verify 3.1x ESOL regret reduction ratio
        esol_ratio = (
            ds_map["esol"]["methods"]["BOL-AdaptDiv"]["final_regret_mean"]
            / ds_map["esol"]["methods"]["BOL-AdaptDiv (c_max=2.0)"]["final_regret_mean"]
        )
        self.assertAlmostEqual(esol_ratio, 3.1, places=1)
        self.assertIn("3.1", self.tex)

        # Cross-check Fig 3 PGFPlots coordinates against bol_real_results.json
        with open(os.path.join(PAPER06_DIR, "figures", "fig3_real_datasets.tex"), "r", encoding="utf-8") as fh:
            f3 = fh.read()
        blocks = re.findall(r"coordinates\s*\{([^}]+)\}", f3)
        self.assertEqual(len(blocks), 7)  # 6 dataset bar series + 1 zoomed ESOL error-bar series

        methods_a = [
            "Random Search",
            "Vanilla BOL",
            "BOL-Div",
            "BOL-AdaptDiv",
            "BOL-AdaptDiv (c_max=2.0)",
            "GP-BO (Kriging Believer)",
        ]
        for bi, mk in enumerate(methods_a):
            pts = [float(y) for _, y in re.findall(r"\((\d+),(-?\d+\.\d+)\)", blocks[bi])]
            self.assertEqual(len(pts), 3)
            for di, dk in enumerate(ds_names):
                self.assertAlmostEqual(pts[di], ds_map[dk]["methods"][mk]["final_regret_mean"], places=4)

        esol_bars = [
            (float(mv), float(sv))
            for mv, sv in re.findall(r"\(\d+,(\d+\.\d+)\)\s*\+-\s*\(0,(\d+\.\d+)\)", blocks[6])
        ]
        self.assertEqual(len(esol_bars), 5)
        esol_order = ["Vanilla BOL", "BOL-Div", "BOL-AdaptDiv (c_max=2.0)", "BOL-AdaptDiv", "BOL-Adapt"]
        for (mv, sv), mk in zip(esol_bars, esol_order):
            self.assertAlmostEqual(mv, ds_map["esol"]["methods"][mk]["final_regret_mean"], places=4)
            self.assertAlmostEqual(sv, ds_map["esol"]["methods"][mk]["final_regret_std"], places=4)

    def test_pgfplots_curves_match_benchmark_json_coordinates(self) -> None:
        lab06 = self.bench["labs"]["06_bol_optimizer"]["result"]
        sa = lab06["scenario_a"]["methods"]
        sb = lab06["scenario_b"]["methods"]

        with open(os.path.join(PAPER06_DIR, "figures", "fig1_regret_curves.tex"), "r", encoding="utf-8") as fh:
            fig1_tex = fh.read()
        coord_blocks = re.findall(r"coordinates\s*\{([^}]+)\}", fig1_tex)
        self.assertEqual(len(coord_blocks), 12)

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
        self.assertEqual(len(blocks), 5)

        for b_idx, key in enumerate(["BOL-Adapt", "BOL-AdaptDiv", "Vanilla BOL (c=0.1)"]):
            pts = [float(y) for _, y in re.findall(r"\((\d+),(-?\d+\.\d+)\)", blocks[b_idx])]
            self.assertEqual(len(pts), len(sb[key]["c_history"]))
            for y_tex, y_true in zip(pts, sb[key]["c_history"]):
                self.assertAlmostEqual(y_tex, y_true, places=3)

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

        self.assertIn("\\usetikzlibrary{calc}", self.tex)


if __name__ == "__main__":
    unittest.main()
