"""Comprehensive unittest suite for Lab 07: SCHetch PCB Schematic Reconstruction."""

from __future__ import annotations

import ast
import io
import json
import os
import tempfile
import unittest

import numpy as np
from PIL import Image

import demo
from cv_reconstructor import (
    CVSchematicReconstructor,
    DetectedLabel,
    DetectedSymbol,
    closed_loop_erc_repair,
    naive_pixel_cc_reconstruct,
)
from schematic_api import (
    SPATIAL_OVERLAP_TOL_MM,
    Schematic,
    canonicalize_symbol_name,
    evaluate_schematic,
)


class TestSchematicAPIAndMetrics(unittest.TestCase):
    """Tests for SCHetch Construction API (§3.3), symbol library, ERC, KiCad, PNG, and §4.1 metrics."""

    def test_construction_api_and_rotations(self) -> None:
        s = Schematic(title="API_Test")
        s.add_symbol("R1", "Device:R", (20.0, 30.0), value="10k", rotation=0)
        self.assertEqual(s.get_pin_location("R1", 1), (20.0, 26.19))
        self.assertEqual(s.get_pin_location("R1", "2"), (20.0, 33.81))

        # 90 deg clockwise in top-left screen coords: (0, -3.81) -> (+3.81, 0)
        s.add_symbol("R2", "Device:R_US", (40.0, 30.0), value="4.7k", rotation=90)
        self.assertEqual(s.get_pin_location("R2", 1), (43.81, 30.0))
        self.assertEqual(s.get_pin_location("R2", 2), (36.19, 30.0))

        # 270 deg: pin 1 left, pin 2 right
        s.add_symbol("R3", "Device:R_Small", (60.0, 30.0), value="1k", rotation=270)
        self.assertEqual(s.get_pin_location("R3", 1), (56.19, 30.0))
        self.assertEqual(s.get_pin_location("R3", 2), (63.81, 30.0))

        # Error handling
        with self.assertRaises(ValueError):
            s.add_symbol("R1", "Device:R", (80.0, 30.0), value="1k")
        with self.assertRaises(ValueError):
            s.add_symbol("X1", "Nonexistent:Part", (80.0, 30.0))
        with self.assertRaises(KeyError):
            s.get_pin_location("R1", "99")

    def test_symbol_equivalence_registry(self) -> None:
        self.assertEqual(canonicalize_symbol_name("Device:R"), canonicalize_symbol_name("Device:R_US"))
        self.assertEqual(canonicalize_symbol_name("Device:R"), canonicalize_symbol_name("Device:R_Small_US"))
        self.assertEqual(canonicalize_symbol_name("Device:C"), canonicalize_symbol_name("Device:C_Polarized"))
        self.assertEqual(
            canonicalize_symbol_name("Amplifier_Operational:LM358"),
            canonicalize_symbol_name("Amplifier_Operational:TL072"),
        )
        self.assertEqual(
            canonicalize_symbol_name("Regulator_Linear:AMS1117-3.3"),
            canonicalize_symbol_name("Regulator_Linear:LDO"),
        )
        # Distinct power rails must NOT collapse into each other
        self.assertNotEqual(
            canonicalize_symbol_name("power:VCC"),
            canonicalize_symbol_name("power:+3V3"),
        )
        self.assertNotEqual(
            canonicalize_symbol_name("power:VCC"),
            canonicalize_symbol_name("power:GND"),
        )

    def test_kicad_sexpr_export_valid_and_deterministic(self) -> None:
        s = demo.build_dual_rail_sensor_crossings()
        sch1 = s.to_kicad_sch()
        sch2 = s.to_kicad_sch()
        self.assertEqual(sch1, sch2)
        self.assertTrue(demo._check_kicad_sexpr_valid(sch1))
        self.assertIn('(lib_id "Sensor:DualRail")', sch1)
        self.assertIn("(junction (at", sch1)
        self.assertIn("(wire (pts", sch1)
        self.assertIn('(label "SENS_OUT"', sch1)

    def test_png_renderer_outputs_valid_png_file_and_buffer(self) -> None:
        s = demo.build_voltage_divider_led_driver()
        buf = io.BytesIO()
        tf = s.render_png(buf, px_per_mm=10.0)
        raw = buf.getvalue()
        self.assertTrue(raw.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertGreater(len(raw), 2000)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = os.path.join(tmpdir, "schematic.png")
            s.render_png(out_path, px_per_mm=10.0)
            self.assertTrue(os.path.exists(out_path))
            with Image.open(out_path) as img:
                self.assertEqual(img.size, (tf.width_px, tf.height_px))

    def test_erc_detects_all_five_violation_classes(self) -> None:
        # 1. Shorted power rails (VCC <-> GND)
        s_short = Schematic("PowerShort")
        s_short.add_symbol("#P1", "power:VCC", (20.0, 20.0), "VCC")
        s_short.add_symbol("#P2", "power:GND", (20.0, 40.0), "GND")
        s_short.add_wire((20.0, 20.0), (20.0, 40.0))
        codes = {e.code for e in s_short.erc_errors()}
        self.assertIn("power_short", codes)

        # 2. Floating / unconnected input pin
        s_float = Schematic("FloatingInput")
        s_float.add_symbol("U1", "Amplifier_Operational:LM358", (50.0, 50.0))
        codes = {e.code for e in s_float.erc_errors()}
        self.assertIn("unconnected_input", codes)

        # 3. Multi-driver output conflict (two op-amp outputs wired together)
        s_conflict = Schematic("OutputConflict")
        s_conflict.add_symbol("U1", "Amplifier_Operational:LM358", (30.0, 40.0))
        s_conflict.add_symbol("U2", "Amplifier_Operational:LM358", (70.0, 40.0), rotation=180)
        s_conflict.add_wire(s_conflict.get_pin_location("U1", 1), s_conflict.get_pin_location("U2", 1))
        codes = {e.code for e in s_conflict.erc_errors()}
        self.assertIn("output_conflict", codes)

        # 4. Dangling wire & missing T-junction
        s_dang = Schematic("DanglingWire")
        s_dang.add_symbol("R1", "Device:R", (20.0, 30.0))
        s_dang.add_wire(s_dang.get_pin_location("R1", 1), (20.0, 15.0))
        codes = {e.code for e in s_dang.erc_errors()}
        self.assertIn("dangling_wire", codes)

        # 5. Spatial overlap > 0.01 mm vs touching <= 0.01 mm
        s_ov = Schematic("SpatialOverlap")
        s_ov.add_symbol("R1", "Device:R", (30.0, 30.0))  # bbox x in [28.73, 31.27]
        s_ov.add_symbol("R2", "Device:R", (32.0, 30.0))  # bbox x in [30.73, 33.27] -> overlap 0.54 mm
        codes = {e.code for e in s_ov.erc_errors()}
        self.assertIn("spatial_overlap", codes)
        self.assertGreater(len(s_ov.spatial_collisions(SPATIAL_OVERLAP_TOL_MM)), 0)

        # Touching within 0.005 mm (<= 0.01 mm) must NOT trigger a spatial violation
        s_touch = Schematic("SpatialTouch")
        s_touch.add_symbol("R1", "Device:R", (30.0, 30.0))       # max_x = 31.27
        s_touch.add_symbol("R2", "Device:R", (32.535, 30.0))     # min_x = 31.265 -> overlap 0.005 mm
        self.assertEqual(len(s_touch.spatial_collisions(SPATIAL_OVERLAP_TOL_MM)), 0)

    def test_four_schetech_metrics_exact(self) -> None:
        gt = demo.build_voltage_divider_led_driver()
        # Failed execution must yield SV = 1.0, VC = 0.0, SA = 0.0, NA = 0.0
        m_fail = evaluate_schematic(None, gt, execution_failed=True)
        self.assertEqual(m_fail["SV"], 1.0)
        self.assertEqual(m_fail["VC"], 0.0)
        self.assertEqual(m_fail["SA"], 0.0)
        self.assertEqual(m_fail["NA_jaccard"], 0.0)

        # Equivalent alias clone must yield SA=1.0, VC=1.0, SV=0.0, NA=1.0
        alias_clone = Schematic("AliasClone")
        for ref in gt.symbol_order:
            sym = gt.symbols[ref]
            alias_name = "Device:R_US" if sym.canonical_name == "Device:R" else sym.name
            alias_clone.add_symbol(sym.reference, alias_name, sym.position, sym.value, sym.rotation)
        for w in gt.wires:
            alias_clone.add_wire(w.point_A, w.point_B)
        for lbl in gt.labels:
            alias_clone.add_label(lbl.text, lbl.position)
        for j in gt.junctions:
            alias_clone.add_junction(j.point)

        m_exact = evaluate_schematic(alias_clone, gt)
        self.assertEqual(m_exact["SA"], 1.0)
        self.assertEqual(m_exact["VC"], 1.0)
        self.assertEqual(m_exact["SV"], 0.0)
        self.assertEqual(m_exact["NA_jaccard"], 1.0)
        self.assertEqual(m_exact["NA_precision"], 1.0)
        self.assertEqual(m_exact["NA_recall"], 1.0)

        # Missing one symbol lowers SA strictly below 1.0
        partial = Schematic("Partial")
        for ref in gt.symbol_order[:-1]:
            sym = gt.symbols[ref]
            partial.add_symbol(sym.reference, sym.name, sym.position, sym.value, sym.rotation)
        m_part = evaluate_schematic(partial, gt)
        self.assertLess(float(m_part["SA"]), 1.0)

    def test_non_connecting_crossing_vs_explicit_junction_semantics(self) -> None:
        # Two resistors R1 (horizontal top) and R2 (vertical left) whose wires cross at (40, 40)
        def make_cross(with_junction: bool) -> Schematic:
            s = Schematic("CrossTest")
            s.add_symbol("R1", "Device:R", (20.0, 40.0), "1k", rotation=270)
            s.add_symbol("R2", "Device:R", (60.0, 40.0), "1k", rotation=270)
            s.add_symbol("R3", "Device:R", (40.0, 20.0), "1k", rotation=0)
            s.add_symbol("R4", "Device:R", (40.0, 60.0), "1k", rotation=0)
            s.add_wire(s.get_pin_location("R1", 2), s.get_pin_location("R2", 1))
            s.add_wire(s.get_pin_location("R3", 2), s.get_pin_location("R4", 1))
            if with_junction:
                s.add_junction((40.0, 40.0))
            return s

        s_no_j = make_cross(with_junction=False)
        nets_no_j = s_no_j.extract_netlist()
        self.assertEqual(len(nets_no_j), 2)
        self.assertIn(frozenset({"R1:2", "R2:1"}), nets_no_j)
        self.assertIn(frozenset({"R3:2", "R4:1"}), nets_no_j)

        s_with_j = make_cross(with_junction=True)
        nets_with_j = s_with_j.extract_netlist()
        self.assertEqual(len(nets_with_j), 1)
        self.assertIn(frozenset({"R1:2", "R2:1", "R3:2", "R4:1"}), nets_with_j)


class TestCVReconstructorAndERCRepair(unittest.TestCase):
    """Tests for pixel-level CV wire/junction vs crossing tracing and closed-loop ERC repair."""

    def _build_crossing_probe(self, with_junction: bool) -> Schematic:
        s = Schematic("Probe")
        s.add_symbol("#P1", "power:VCC", (12.0, 40.0), "VCC")
        s.add_symbol("R1", "Device:R", (22.0, 40.0), "1k", rotation=270)
        s.add_symbol("R2", "Device:R", (58.0, 40.0), "1k", rotation=270)
        s.add_symbol("#P2", "power:GND", (68.0, 40.0), "GND")

        s.add_symbol("#P3", "power:+3V3", (40.0, 12.0), "+3V3")
        s.add_symbol("R3", "Device:R", (40.0, 22.0), "10k", rotation=0)
        s.add_symbol("R4", "Device:R", (40.0, 58.0), "10k", rotation=0)
        s.add_symbol("#P4", "power:GND", (40.0, 68.0), "GND")

        s.add_wire(s.get_pin_location("#P1", 1), s.get_pin_location("R1", 1))
        s.add_wire(s.get_pin_location("R1", 2), s.get_pin_location("R2", 1))
        s.add_wire(s.get_pin_location("R2", 2), s.get_pin_location("#P2", 1))

        s.add_wire(s.get_pin_location("#P3", 1), s.get_pin_location("R3", 1))
        s.add_wire(s.get_pin_location("R3", 2), s.get_pin_location("R4", 1))
        s.add_wire(s.get_pin_location("R4", 2), s.get_pin_location("#P4", 1))

        if with_junction:
            s.add_junction((40.0, 40.0))
        return s

    def test_cv_distinguishes_4way_crossing_from_filled_junction_dot(self) -> None:
        reconstructor = CVSchematicReconstructor()

        # Case A: 4-way non-connecting crossing (NO junction dot)
        gt_cross = self._build_crossing_probe(with_junction=False)
        img_cross, tf_cross = gt_cross.render_image(px_per_mm=10.0)
        dets = [
            DetectedSymbol(sym.reference, sym.name, sym.position, sym.value, sym.rotation)
            for sym in gt_cross.symbols.values()
        ]
        rep_cross = reconstructor.reconstruct(img_cross, tf_cross, dets, enable_erc_repair=False)
        self.assertEqual(len(rep_cross.detected_junctions_mm), 0)
        self.assertEqual(len(rep_cross.detected_crossings_mm), 1)
        m_cross = evaluate_schematic(rep_cross.schematic, gt_cross)
        self.assertEqual(m_cross["NA_jaccard"], 1.0)
        self.assertEqual(m_cross["VC"], 1.0)

        # Case B: 4-way connected crossing (WITH filled junction dot)
        gt_junc = self._build_crossing_probe(with_junction=True)
        img_junc, tf_junc = gt_junc.render_image(px_per_mm=10.0)
        rep_junc = reconstructor.reconstruct(img_junc, tf_junc, dets, enable_erc_repair=False)
        self.assertEqual(len(rep_junc.detected_junctions_mm), 1)
        self.assertEqual(len(rep_junc.detected_crossings_mm), 0)
        m_junc = evaluate_schematic(rep_junc.schematic, gt_junc)
        self.assertEqual(m_junc["NA_jaccard"], 1.0)
        self.assertEqual(m_junc["VC"], 1.0)

    def test_cv_monochrome_and_noisy_image_robustness(self) -> None:
        reconstructor = CVSchematicReconstructor()
        gt = self._build_crossing_probe(with_junction=False)
        dets = [
            DetectedSymbol(sym.reference, sym.name, sym.position, sym.value, sym.rotation)
            for sym in gt.symbols.values()
        ]

        # 1. Monochrome black-and-white rendered PNG
        mono_img, tf_mono = gt.render_image(px_per_mm=10.0, monochrome=True)
        rep_mono = reconstructor.reconstruct(mono_img, tf_mono, dets, enable_erc_repair=True)
        m_mono = evaluate_schematic(rep_mono.schematic, gt)
        self.assertEqual(m_mono["NA_jaccard"], 1.0)
        self.assertEqual(m_mono["VC"], 1.0)

        # 2. Additive Gaussian pixel noise on color schematic PNG
        color_img, tf_col = gt.render_image(px_per_mm=10.0, monochrome=False)
        rng = np.random.default_rng(42)
        arr = np.asarray(color_img, dtype=np.float32)
        noisy_arr = np.clip(arr + rng.normal(0.0, 10.0, size=arr.shape), 0.0, 255.0).astype(np.uint8)
        noisy_img = Image.fromarray(noisy_arr)
        rep_noisy = reconstructor.reconstruct(noisy_img, tf_col, dets, enable_erc_repair=True)
        m_noisy = evaluate_schematic(rep_noisy.schematic, gt)
        self.assertEqual(m_noisy["NA_jaccard"], 1.0)
        self.assertEqual(m_noisy["VC"], 1.0)

    def test_naive_pixel_cc_fails_on_crossings_while_ours_succeeds(self) -> None:
        gt = demo.build_dual_rail_sensor_crossings()
        img, tf = gt.render_image(px_per_mm=10.0)
        dets = [
            DetectedSymbol(sym.reference, sym.name, sym.position, sym.value, sym.rotation)
            for sym in gt.symbols.values()
        ]
        lbls = [DetectedLabel(l.text, l.position) for l in gt.labels]

        naive_sch = naive_pixel_cc_reconstruct(img, tf, dets, lbls)
        naive_m = evaluate_schematic(naive_sch, gt)
        self.assertEqual(naive_m["VC"], 0.0)
        self.assertIn("power_short", naive_m["erc_error_codes"])
        self.assertLess(float(naive_m["NA_jaccard"]), 0.35)

        ours_rep = CVSchematicReconstructor().reconstruct(img, tf, dets, lbls)
        ours_m = evaluate_schematic(ours_rep.schematic, gt)
        self.assertEqual(ours_m["VC"], 1.0)
        self.assertEqual(ours_m["NA_jaccard"], 1.0)
        self.assertGreaterEqual(len(ours_rep.detected_crossings_mm), 3)

    def test_closed_loop_erc_repair_fixes_all_vlm_fault_modes(self) -> None:
        # Take the corrupted Open-Loop VLM schematic for Dual-Rail Sensor (which has a
        # power_short from false crossing junction + off-grid wire + label overlap!)
        gt = demo.build_dual_rail_sensor_crossings()
        corrupted = demo.build_noisy_open_loop_vlm("dual_rail_sensor_crossings", gt)
        m_before = evaluate_schematic(corrupted, gt)
        self.assertEqual(m_before["VC"], 0.0)
        self.assertIn("power_short", m_before["erc_error_codes"])
        self.assertGreater(float(m_before["SV"]), 0.0)

        repaired, actions = closed_loop_erc_repair(corrupted)
        m_after = evaluate_schematic(repaired, gt)
        self.assertGreater(len(actions), 0)
        self.assertEqual(m_after["VC"], 1.0)
        self.assertEqual(m_after["SV"], 0.0)
        self.assertEqual(m_after["NA_jaccard"], 1.0)

        # Also test direct symbol-to-symbol collision repair (> 0.01 mm overlap)
        s_sym_ov = Schematic("SymOverlapRepair")
        s_sym_ov.add_symbol("#P1", "power:VCC", (30.0, 14.0), "VCC")
        s_sym_ov.add_symbol("R1", "Device:R", (30.0, 28.0), "10k")
        s_sym_ov.add_symbol("R2", "Device:R", (31.5, 28.0), "10k")  # collides with R1!
        s_sym_ov.add_symbol("#P2", "power:GND", (30.0, 44.0), "GND")
        s_sym_ov.add_wire(s_sym_ov.get_pin_location("#P1", 1), s_sym_ov.get_pin_location("R1", 1))
        s_sym_ov.add_wire(s_sym_ov.get_pin_location("R1", 2), s_sym_ov.get_pin_location("#P2", 1))
        s_sym_ov.add_wire(s_sym_ov.get_pin_location("#P1", 1), (31.5, 14.0))
        s_sym_ov.add_wire((31.5, 14.0), s_sym_ov.get_pin_location("R2", 1))
        s_sym_ov.add_wire(s_sym_ov.get_pin_location("R2", 2), (31.5, 44.0))
        s_sym_ov.add_wire((31.5, 44.0), s_sym_ov.get_pin_location("#P2", 1))
        self.assertGreater(len(s_sym_ov.spatial_collisions()), 0)

        fixed_sym, sym_actions = closed_loop_erc_repair(s_sym_ov)
        self.assertGreater(len(sym_actions), 0)
        self.assertEqual(len(fixed_sym.spatial_collisions()), 0)
        self.assertEqual(len(fixed_sym.erc_errors()), 0)

    def test_closed_loop_erc_repair_missing_t_junction_and_safety_guard(self) -> None:
        # 1. Missing T-junction on unbroken wire (LDO circuit missing C2 junction)
        gt = demo.build_ldo_regulator_decoupling()
        missing_j = gt.clone()
        missing_j.junctions.pop(1)  # drop C2 junction dot on +3V3 bus
        self.assertGreater(len(missing_j.erc_errors()), 0)

        repaired, actions = closed_loop_erc_repair(missing_j)
        m = evaluate_schematic(repaired, gt)
        self.assertGreater(len(actions), 0)
        self.assertEqual(m["VC"], 1.0)
        self.assertEqual(m["NA_jaccard"], 1.0)

        # 2. Safety rollback guard: repair must NEVER short VCC to GND even when a wire dangles nearby
        s_guard = Schematic("RollbackGuard")
        s_guard.add_symbol("#P1", "power:VCC", (20.0, 20.0), "VCC")
        s_guard.add_symbol("#P2", "power:GND", (20.0, 22.0), "GND")  # only 2 mm away!
        s_guard.add_wire((20.0, 20.0), (20.0, 21.0))  # dangling wire 1 mm from GND!
        repaired_guard, _ = closed_loop_erc_repair(s_guard)
        codes = {e.code for e in repaired_guard.erc_errors()}
        self.assertNotIn("power_short", codes)


class TestDemoAndRepoHygiene(unittest.TestCase):
    """End-to-end demo benchmark and Python 3.9.6 compliance checks."""

    def test_run_demo_end_to_end(self) -> None:
        result = demo.run_demo()
        # JSON serializable
        encoded = json.dumps(result)
        decoded = json.loads(encoded)

        self.assertEqual(decoded["circuits_evaluated"], 4)
        self.assertLess(decoded["runtime_seconds"], 5.0)

        vlm = decoded["summary"]["open_loop_vlm"]
        ours = decoded["summary"]["neuro_symbolic_cv_erc"]

        # Open-loop VLM reproduces SCHetch ~50% netlist Jaccard failure profile
        self.assertGreaterEqual(vlm["NA_jaccard"], 0.40)
        self.assertLessEqual(vlm["NA_jaccard"], 0.65)
        self.assertLess(vlm["VC"], 1.0)
        self.assertGreater(vlm["SV"], 0.0)

        # Neuro-Symbolic CV Tracer + Closed-Loop ERC Repair closes Type B errors completely
        self.assertEqual(ours["SA"], 1.0)
        self.assertEqual(ours["VC"], 1.0)
        self.assertEqual(ours["SV"], 0.0)
        self.assertEqual(ours["NA_jaccard"], 1.0)
        self.assertEqual(ours["NA_precision"], 1.0)
        self.assertEqual(ours["NA_recall"], 1.0)

        for cname, cdata in decoded["per_circuit"].items():
            self.assertEqual(cdata["gt_erc_errors"], 0, f"GT circuit {cname} had ERC errors")
            self.assertTrue(cdata["neuro_symbolic_cv_erc"]["kicad_sch_valid"])
            self.assertGreater(cdata["neuro_symbolic_cv_erc"]["erc_before_repair"], 0)
            self.assertEqual(cdata["neuro_symbolic_cv_erc"]["erc_after_repair"], 0)

    def test_python39_future_annotations_and_clean_imports(self) -> None:
        lab_dir = os.path.dirname(os.path.abspath(__file__))
        forbidden = {"torch", "cv2", "pytest"}
        for fname in sorted(os.listdir(lab_dir)):
            if not fname.endswith(".py"):
                continue
            fpath = os.path.join(lab_dir, fname)
            with open(fpath, "r", encoding="utf-8") as fh:
                src = fh.read()
            tree = ast.parse(src, filename=fpath)
            has_future = any(
                isinstance(node, ast.ImportFrom)
                and node.module == "__future__"
                and any(alias.name == "annotations" for alias in node.names)
                for node in tree.body[:4]
            )
            self.assertTrue(has_future, f"{fname} missing `from __future__ import annotations`")
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn(alias.name.split(".")[0], forbidden)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn(node.module.split(".")[0], forbidden)


if __name__ == "__main__":
    unittest.main()
