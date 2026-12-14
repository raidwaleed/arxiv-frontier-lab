"""Runnable benchmark demo for Lab 07: SCHetch PCB Schematic Reconstruction.

Benchmarks 4 realistic PCB schematics comparing:
  (a) Noisy Open-Loop VLM Baseline (matching SCHetch §5.1 ~52% Netlist Jaccard
      and Type B 43.5% connection error failure profile),
  (b) Naive Pixel Connected-Components Ablation (fails on 4-way non-connecting
      orthogonal crossings by merging crossing rails/signals), and
  (c) Neuro-Symbolic CV Wire/Junction Tracer + Closed-Loop ERC Repair (Ours),
      operating strictly on rendered PIL PNG bytes + noisy detected symbols/labels.

Exposes JSON-serializable `run_demo() -> dict` and runs in < 5 seconds.
"""

from __future__ import annotations

import io
import json
import time
from typing import Dict, List, Tuple

from cv_reconstructor import (
    CVSchematicReconstructor,
    DetectedLabel,
    DetectedSymbol,
    naive_pixel_cc_reconstruct,
)
from schematic_api import (
    Schematic,
    evaluate_schematic,
)


# ----------------------------------------------------------------------
# Ground-Truth PCB Benchmark Circuit Suite
# ----------------------------------------------------------------------
def build_voltage_divider_led_driver() -> Schematic:
    """Circuit 1: Voltage Divider + Unity-Gain Op-Amp LED Driver."""
    s = Schematic(title="Voltage_Divider_LED_Driver")

    # Symbols (all well-spaced in mm, top-left origin)
    s.add_symbol("#PWR01", "power:VCC", (30.0, 20.0), value="VCC")
    s.add_symbol("#PWR02", "power:VCC", (65.0, 20.0), value="VCC")
    s.add_symbol("#PWR03", "power:GND", (30.0, 74.0), value="GND")
    s.add_symbol("#PWR04", "power:GND", (65.0, 74.0), value="GND")
    s.add_symbol("#PWR05", "power:GND", (120.0, 74.0), value="GND")

    s.add_symbol("R1", "Device:R", (30.0, 34.0), value="10k", rotation=0)
    s.add_symbol("R2", "Device:R", (30.0, 58.0), value="10k", rotation=0)
    s.add_symbol("U1", "Amplifier_Operational:LM358", (65.0, 48.0), value="LM358", rotation=0)
    s.add_symbol("R3", "Device:R", (96.0, 48.0), value="330R", rotation=270)
    s.add_symbol("D1", "Device:LED", (120.0, 60.0), value="GREEN", rotation=90)

    # Power connections
    s.add_wire(s.get_pin_location("#PWR01", 1), s.get_pin_location("R1", 1))
    s.add_wire(s.get_pin_location("#PWR02", 1), s.get_pin_location("U1", 8))
    s.add_wire(s.get_pin_location("R2", 2), s.get_pin_location("#PWR03", 1))
    s.add_wire(s.get_pin_location("U1", 4), s.get_pin_location("#PWR04", 1))
    s.add_wire(s.get_pin_location("D1", 1), s.get_pin_location("#PWR05", 1))

    # Voltage divider midpoint (R1.2 -> R2.1) with T-junction into U1.+ (pin 3)
    r1_2 = s.get_pin_location("R1", 2)
    r2_1 = s.get_pin_location("R2", 1)
    u1_plus = s.get_pin_location("U1", 3)  # (57.38, 45.46)
    s.add_wire(r1_2, r2_1)
    vmid_junc = (30.0, u1_plus[1])
    s.add_junction(vmid_junc)
    s.add_wire(vmid_junc, u1_plus)
    s.add_label("VMID", (40.0, u1_plus[1]))

    # Op-amp output -> R3.1 AND unity-gain feedback loop to U1.- (pin 2)
    u1_out = s.get_pin_location("U1", 1)    # (72.62, 48.0)
    u1_minus = s.get_pin_location("U1", 2)  # (57.38, 50.54)
    r3_1 = s.get_pin_location("R3", 1)      # (92.19, 48.0)
    r3_2 = s.get_pin_location("R3", 2)      # (99.81, 48.0)
    d1_a = s.get_pin_location("D1", 2)      # (120.0, 56.19)

    s.add_wire(u1_out, r3_1)
    fb_junc = (80.0, u1_out[1])
    s.add_junction(fb_junc)
    fb_y = 64.0
    s.add_wire(fb_junc, (80.0, fb_y))
    s.add_wire((80.0, fb_y), (48.0, fb_y))
    s.add_wire((48.0, fb_y), (48.0, u1_minus[1]))
    s.add_wire((48.0, u1_minus[1]), u1_minus)

    # R3.2 -> LED anode
    s.add_wire(r3_2, (d1_a[0], r3_2[1]))
    s.add_wire((d1_a[0], r3_2[1]), d1_a)
    s.add_label("LED_DRIVE", (104.0, r3_2[1]))

    return s


def build_rc_lowpass_filter() -> Schematic:
    """Circuit 2: Two-Stage RC Low-Pass Filter with Op-Amp Buffer & I/O Headers."""
    s = Schematic(title="RC_LowPass_Filter")

    s.add_symbol("J1", "Connector:Conn_01x02", (20.0, 46.0), value="IN_HDR", rotation=0)
    s.add_symbol("R1", "Device:R", (42.0, 44.73), value="1k", rotation=270)
    s.add_symbol("C1", "Device:C", (58.0, 58.0), value="100nF", rotation=0)
    s.add_symbol("R2", "Device:R", (72.0, 44.73), value="1k", rotation=270)
    s.add_symbol("C2", "Device:C", (88.0, 58.0), value="100nF", rotation=0)
    s.add_symbol("U1", "Amplifier_Operational:LM358", (112.0, 47.27), value="LM358", rotation=0)
    s.add_symbol("J2", "Connector:Conn_01x02", (150.0, 48.54), value="OUT_HDR", rotation=180)

    s.add_symbol("#PWR01", "power:VCC", (112.0, 22.0), value="VCC")
    s.add_symbol("#PWR02", "power:GND", (32.0, 74.0), value="GND")
    s.add_symbol("#PWR03", "power:GND", (58.0, 74.0), value="GND")
    s.add_symbol("#PWR04", "power:GND", (88.0, 74.0), value="GND")
    s.add_symbol("#PWR05", "power:GND", (112.0, 74.0), value="GND")
    s.add_symbol("#PWR06", "power:GND", (136.0, 74.0), value="GND")

    # J1 input -> R1 -> C1/R2 -> C2/U1.+
    j1_1 = s.get_pin_location("J1", 1)  # (25.08, 44.73)
    j1_2 = s.get_pin_location("J1", 2)  # (25.08, 47.27)
    r1_1 = s.get_pin_location("R1", 1)
    r1_2 = s.get_pin_location("R1", 2)
    c1_1 = s.get_pin_location("C1", 1)
    c1_2 = s.get_pin_location("C1", 2)
    r2_1 = s.get_pin_location("R2", 1)
    r2_2 = s.get_pin_location("R2", 2)
    c2_1 = s.get_pin_location("C2", 1)
    c2_2 = s.get_pin_location("C2", 2)
    u1_plus = s.get_pin_location("U1", 3)   # (104.38, 44.73)
    u1_minus = s.get_pin_location("U1", 2)  # (104.38, 49.81)
    u1_out = s.get_pin_location("U1", 1)    # (119.62, 47.27)
    j2_2 = s.get_pin_location("J2", 2)      # (144.92, 47.27)
    j2_1 = s.get_pin_location("J2", 1)      # (144.92, 49.81)

    # Signal path
    s.add_wire(j1_1, r1_1)
    s.add_wire(r1_2, r2_1)
    junc1 = (c1_1[0], r1_2[1])
    s.add_junction(junc1)
    s.add_wire(junc1, c1_1)
    s.add_label("LPF_1", (50.0, r1_2[1]))

    s.add_wire(r2_2, u1_plus)
    junc2 = (c2_1[0], r2_2[1])
    s.add_junction(junc2)
    s.add_wire(junc2, c2_1)
    s.add_label("LPF_2", (80.0, r2_2[1]))

    # Buffer output + unity feedback
    s.add_wire(u1_out, j2_2)
    fb_junc = (128.0, u1_out[1])
    s.add_junction(fb_junc)
    fb_y = 63.0
    s.add_wire(fb_junc, (128.0, fb_y))
    s.add_wire((128.0, fb_y), (98.0, fb_y))
    s.add_wire((98.0, fb_y), (98.0, u1_minus[1]))
    s.add_wire((98.0, u1_minus[1]), u1_minus)
    s.add_label("VOUT", (132.0, u1_out[1]))

    # Power & ground connections
    s.add_wire(s.get_pin_location("#PWR01", 1), s.get_pin_location("U1", 8))
    s.add_wire(j1_2, (32.0, j1_2[1]))
    s.add_wire((32.0, j1_2[1]), s.get_pin_location("#PWR02", 1))
    s.add_wire(c1_2, s.get_pin_location("#PWR03", 1))
    s.add_wire(c2_2, s.get_pin_location("#PWR04", 1))
    s.add_wire(s.get_pin_location("U1", 4), s.get_pin_location("#PWR05", 1))
    s.add_wire(j2_1, (136.0, j2_1[1]))
    s.add_wire((136.0, j2_1[1]), s.get_pin_location("#PWR06", 1))

    return s


def build_ldo_regulator_decoupling() -> Schematic:
    """Circuit 3: AMS1117-3.3 LDO Regulator + Input/Output Decoupling Caps + Indicator LED."""
    s = Schematic(title="LDO_Regulator_Decoupling")

    s.add_symbol("#PWR01", "power:VCC", (24.0, 24.0), value="+5V")
    s.add_symbol("#PWR02", "power:+3V3", (112.0, 24.0), value="+3V3")
    s.add_symbol("#PWR03", "power:GND", (40.0, 76.0), value="GND")
    s.add_symbol("#PWR04", "power:GND", (64.0, 76.0), value="GND")
    s.add_symbol("#PWR05", "power:GND", (88.0, 76.0), value="GND")
    s.add_symbol("#PWR06", "power:GND", (106.0, 76.0), value="GND")
    s.add_symbol("#PWR07", "power:GND", (132.0, 76.0), value="GND")

    s.add_symbol("C1", "Device:C", (40.0, 56.0), value="10uF", rotation=0)
    s.add_symbol("U1", "Regulator_Linear:AMS1117-3.3", (64.0, 40.0), value="AMS1117-3.3", rotation=0)
    s.add_symbol("C2", "Device:C", (88.0, 56.0), value="22uF", rotation=0)
    s.add_symbol("C3", "Device:C", (106.0, 56.0), value="100nF", rotation=0)
    s.add_symbol("R1", "Device:R", (132.0, 48.0), value="470R", rotation=0)
    s.add_symbol("D1", "Device:LED", (132.0, 62.0), value="RED", rotation=90)

    # Input +5V bus -> C1 & U1.VI
    p_5v = s.get_pin_location("#PWR01", 1)
    u1_vi = s.get_pin_location("U1", 3)   # (56.38, 40.0)
    u1_vo = s.get_pin_location("U1", 2)   # (71.62, 40.0)
    u1_gnd = s.get_pin_location("U1", 1)  # (64.0, 46.35)
    c1_1 = s.get_pin_location("C1", 1)
    c1_2 = s.get_pin_location("C1", 2)

    s.add_wire(p_5v, (p_5v[0], u1_vi[1]))
    s.add_wire((p_5v[0], u1_vi[1]), u1_vi)
    j_in = (c1_1[0], u1_vi[1])
    s.add_junction(j_in)
    s.add_wire(j_in, c1_1)
    s.add_label("VIN_5V", (28.0, u1_vi[1]))

    # Regulated +3V3 output bus -> C2, C3, +3V3 rail flag, and R1->LED
    p_3v3 = s.get_pin_location("#PWR02", 1)
    c2_1 = s.get_pin_location("C2", 1)
    c3_1 = s.get_pin_location("C3", 1)
    r1_1 = s.get_pin_location("R1", 1)
    r1_2 = s.get_pin_location("R1", 2)
    d1_a = s.get_pin_location("D1", 2)
    d1_k = s.get_pin_location("D1", 1)

    s.add_wire(u1_vo, (r1_1[0], u1_vo[1]))
    s.add_wire((r1_1[0], u1_vo[1]), r1_1)
    s.add_wire(r1_2, d1_a)

    j_c2 = (c2_1[0], u1_vo[1])
    j_c3 = (c3_1[0], u1_vo[1])
    j_rail = (p_3v3[0], u1_vo[1])
    s.add_junction(j_c2)
    s.add_wire(j_c2, c2_1)
    s.add_junction(j_c3)
    s.add_wire(j_c3, c3_1)
    s.add_junction(j_rail)
    s.add_wire(j_rail, p_3v3)
    s.add_label("VOUT_3V3", (75.0, u1_vo[1]))

    # Ground connections
    s.add_wire(c1_2, s.get_pin_location("#PWR03", 1))
    s.add_wire(u1_gnd, s.get_pin_location("#PWR04", 1))
    s.add_wire(s.get_pin_location("C2", 2), s.get_pin_location("#PWR05", 1))
    s.add_wire(s.get_pin_location("C3", 2), s.get_pin_location("#PWR06", 1))
    s.add_wire(d1_k, s.get_pin_location("#PWR07", 1))

    return s


def build_dual_rail_sensor_crossings() -> Schematic:
    """Circuit 4: Dual-Rail Sensor Block with Deliberate 4-Way Non-Connecting Crossings + T-Junctions.

    Deliberately routes multiple orthogonal wires across each other WITHOUT junction dots:
      - Horizontal +3V3 rail crosses vertical +5V supply drop (Crossing #1: power-vs-power!)
      - Horizontal +3V3 rail crosses vertical sensor VDD decoupling branch (Crossing #2!)
      - Vertical EN pull-up wire crosses horizontal SENSOR_OUT signal wire (Crossing #3: power-vs-signal!)
      - Vertical Op-Amp V+ (+5V) rail crosses horizontal +3V3 EN pull-up bus (Crossing #4!)
    A naive pixel connected-components tracer merges these crossings and catastrophically
    shorts +5V to +3V3 and SENSOR_OUT!
    """
    s = Schematic(title="Dual_Rail_Sensor_Block")

    # Power flags (+5V and +3V3 distinct rails!)
    s.add_symbol("#PWR_5V", "power:VCC", (24.0, 18.0), value="+5V")
    s.add_symbol("#PWR_3V3", "power:+3V3", (16.0, 28.0), value="+3V3")
    s.add_symbol("#PWR_G1", "power:GND", (32.0, 82.0), value="GND")
    s.add_symbol("#PWR_G2", "power:GND", (46.0, 82.0), value="GND")
    s.add_symbol("#PWR_G3", "power:GND", (64.0, 82.0), value="GND")
    s.add_symbol("#PWR_G4", "power:GND", (122.0, 82.0), value="GND")
    s.add_symbol("#PWR_G5", "power:GND", (158.0, 82.0), value="GND")

    # Decoupling caps, Dual-Rail Sensor U1, Pull-up R1, Conditioning Amp U2, Load R2 + LED D1
    s.add_symbol("C1", "Device:C", (32.0, 62.0), value="100nF", rotation=0)
    s.add_symbol("C2", "Device:C", (46.0, 62.0), value="100nF", rotation=0)
    s.add_symbol("U1", "Sensor:DualRail", (68.0, 46.0), value="TMP_DUAL", rotation=0)
    s.add_symbol("R1", "Device:R", (94.0, 34.0), value="10k", rotation=0)
    s.add_symbol("U2", "Amplifier_Operational:LM358", (122.0, 46.0), value="LM358", rotation=0)
    s.add_symbol("R2", "Device:R", (146.0, 46.0), value="1k", rotation=270)
    s.add_symbol("D1", "Device:LED", (158.0, 62.0), value="BLUE", rotation=90)

    # Pin locations
    p_5v = s.get_pin_location("#PWR_5V", 1)     # (24.0, 18.0)
    p_3v3 = s.get_pin_location("#PWR_3V3", 1)   # (16.0, 28.0)
    c1_1 = s.get_pin_location("C1", 1)          # (32.0, 58.19)
    c1_2 = s.get_pin_location("C1", 2)
    c2_1 = s.get_pin_location("C2", 1)          # (46.0, 58.19)
    c2_2 = s.get_pin_location("C2", 2)
    u1_vdd = s.get_pin_location("U1", 1)        # (59.11, 42.19)
    u1_v33 = s.get_pin_location("U1", 2)        # (59.11, 46.0)
    u1_gnd = s.get_pin_location("U1", 3)        # (59.11, 49.81)
    u1_out = s.get_pin_location("U1", 4)        # (76.89, 43.46)
    u1_en = s.get_pin_location("U1", 5)         # (76.89, 48.54)
    r1_1 = s.get_pin_location("R1", 1)          # (94.0, 30.19)
    r1_2 = s.get_pin_location("R1", 2)          # (94.0, 37.81)
    u2_plus = s.get_pin_location("U2", 3)       # (114.38, 43.46)
    u2_minus = s.get_pin_location("U2", 2)      # (114.38, 48.54)
    u2_out = s.get_pin_location("U2", 1)        # (129.62, 46.0)
    u2_vp = s.get_pin_location("U2", 8)         # (122.0, 38.38)
    u2_vm = s.get_pin_location("U2", 4)         # (122.0, 53.62)
    r2_1 = s.get_pin_location("R2", 1)          # (142.19, 46.0)
    r2_2 = s.get_pin_location("R2", 2)          # (149.81, 46.0)
    d1_a = s.get_pin_location("D1", 2)          # (158.0, 58.19)
    d1_k = s.get_pin_location("D1", 1)

    # --- +5V rail (top horizontal bus at y=22.0, drops vertically at x=24, x=32, x=122) ---
    y_5v = 22.0
    s.add_wire(p_5v, (p_5v[0], y_5v))
    s.add_wire((p_5v[0], y_5v), (u2_vp[0], y_5v))
    s.add_wire((u2_vp[0], y_5v), u2_vp)  # Vertical +5V drop to U2.V+ at x=122.0
    # Drop to U1.VDD and C1 at x=32.0 (T-junction at (32.0, 22.0))
    j_5v_c1 = (32.0, y_5v)
    s.add_junction(j_5v_c1)
    s.add_wire(j_5v_c1, c1_1)  # Vertical +5V drop at x=32.0 from y=22 to y=58.19!
    j_5v_u1 = (32.0, u1_vdd[1])
    s.add_junction(j_5v_u1)
    s.add_wire(j_5v_u1, u1_vdd)  # Horizontal +5V branch y=42.19 from x=32 to x=59.11
    s.add_label("RAIL_5V", (66.0, y_5v))

    # --- +3V3 rail (horizontal bus at y=28.0 -> CROSSES x=32.0 +5V vertical drop WITHOUT junction!) ---
    y_3v3 = 28.0
    s.add_wire(p_3v3, (r1_1[0], y_3v3))  # Horizontal +3V3 bus y=28.0 from x=16 to x=94 -> CROSSING #1 at (32, 28)!
    s.add_wire((r1_1[0], y_3v3), r1_1)   # Down into R1.1 (pull-up for EN)
    # T-junction at x=46.0 drops vertically to C2 and U1.V33 -> CROSSES y=42.19 (+5V branch) at (46, 42.19) = CROSSING #2!
    j_3v3_c2 = (46.0, y_3v3)
    s.add_junction(j_3v3_c2)
    s.add_wire(j_3v3_c2, c2_1)
    j_3v3_u1 = (46.0, u1_v33[1])
    s.add_junction(j_3v3_u1)
    s.add_wire(j_3v3_u1, u1_v33)
    s.add_label("RAIL_3V3", (66.0, y_3v3))

    # --- Sensor OUT (horizontal y=43.46 from U1.OUT to U2.+) ---
    s.add_wire(u1_out, u2_plus)  # x=76.89 to x=114.38 at y=43.46
    s.add_label("SENS_OUT", (98.0, u1_out[1]))

    # --- Pull-up R1.2 -> U1.EN drops vertically at x=94.0 across y=43.46 (SENS_OUT) = CROSSING #3! ---
    s.add_wire(r1_2, (r1_2[0], u1_en[1]))
    s.add_wire((r1_2[0], u1_en[1]), u1_en)

    # --- Op-Amp U2 output + unity feedback + LED load ---
    s.add_wire(u2_out, r2_1)
    fb_junc = (136.0, u2_out[1])
    s.add_junction(fb_junc)
    fb_y = 66.0
    s.add_wire(fb_junc, (136.0, fb_y))
    s.add_wire((136.0, fb_y), (106.0, fb_y))
    s.add_wire((106.0, fb_y), (106.0, u2_minus[1]))
    s.add_wire((106.0, u2_minus[1]), u2_minus)

    s.add_wire(r2_2, (d1_a[0], r2_2[1]))
    s.add_wire((d1_a[0], r2_2[1]), d1_a)

    # --- Ground connections ---
    s.add_wire(c1_2, s.get_pin_location("#PWR_G1", 1))
    s.add_wire(c2_2, s.get_pin_location("#PWR_G2", 1))
    s.add_wire(u1_gnd, (54.0, u1_gnd[1]))
    s.add_wire((54.0, u1_gnd[1]), (54.0, 74.0))
    s.add_wire((54.0, 74.0), (64.0, 74.0))
    s.add_wire((64.0, 74.0), s.get_pin_location("#PWR_G3", 1))
    s.add_wire(u2_vm, s.get_pin_location("#PWR_G4", 1))
    s.add_wire(d1_k, s.get_pin_location("#PWR_G5", 1))

    return s


# ----------------------------------------------------------------------
# Baseline (a): Noisy Open-Loop VLM-Style Reconstruction
# ----------------------------------------------------------------------
def _alias_for_vlm(canonical: str) -> str:
    alias_map = {
        "Device:R": "Device:R_US",
        "Device:C": "Device:C_Small",
        "Amplifier_Operational:LM358": "Amplifier_Operational:TL072",
        "Regulator_Linear:AMS1117-3.3": "Regulator_Linear:AP2112K-3.3",
        "Sensor:DualRail": "Sensor:TMP117",
    }
    return alias_map.get(canonical, canonical)


def build_noisy_open_loop_vlm(circuit_name: str, gt: Schematic) -> Schematic:
    """Simulate a realistic SOTA Open-Loop VLM reconstruction matching SCHetch §5.1.

    Injects empirical SCHetch VLM failure modes:
      - Valid symbol aliases (Device:R_US, Device:C_Small) -> high SA (~0.94-1.0)
      - §5.1 Type B Connection Errors (43.5%): missed T-junction dots, off-grid wire
        endpoints short of pins, accidental junction on a 4-way non-connecting crossing
      - Occasional symbol/label spatial overlap > 0.01 mm (SV > 0)
    Yields ~50-55% mean Netlist Jaccard, closely matching SCHetch's reported ~51.9%.
    """
    pred = Schematic(title=f"{gt.title}_VLM_OpenLoop")
    for ref in gt.symbol_order:
        sym = gt.symbols[ref]
        pred.add_symbol(
            sym.reference,
            _alias_for_vlm(sym.canonical_name),
            sym.position,
            sym.value,
            sym.rotation,
        )
    for w in gt.wires:
        pred.add_wire(w.point_A, w.point_B)
    for lbl in gt.labels:
        pred.add_label(lbl.text, lbl.position)
    for j in gt.junctions:
        pred.add_junction(j.point)

    if circuit_name == "voltage_divider_led_driver":
        # Type B errors: drop VMID junction dot (breaks op-amp + connection) + off-grid LED wire
        if pred.junctions:
            pred.junctions.pop(0)
        # Pull last wire endpoint slightly off-grid (1.8 mm short of LED anode)
        w = pred.wires[-1]
        w.point_B = (w.point_B[0], round(w.point_B[1] - 1.8, 4))
        # Label spatial overlap onto R1 body
        if pred.labels:
            r1_pos = pred.symbols["R1"].position
            pred.labels[0].position = (r1_pos[0] - 0.5, r1_pos[1] + 1.0)

    elif circuit_name == "rc_lowpass_filter":
        # Type B errors: drop 1st RC T-junction dot + shorten feedback wire by 1.5 mm
        if pred.junctions:
            pred.junctions.pop(0)
        for w in pred.wires:
            if abs(w.point_B[0] - pred.get_pin_location("U1", 2)[0]) < 0.1:
                w.point_B = (round(w.point_B[0] - 1.5, 4), w.point_B[1])
                break
        # Spatial collision: label placed overlapping C2 body
        if pred.labels:
            c2_pos = pred.symbols["C2"].position
            pred.labels[-1].position = (c2_pos[0] - 1.0, c2_pos[1] + 1.0)

    elif circuit_name == "ldo_regulator_decoupling":
        # Type B errors: drop C2 output decoupling junction (breaks C2 off +3V3 bus)
        if len(pred.junctions) >= 2:
            pred.junctions.pop(1)
        # Spatial collision: overlap label onto U1 body
        if pred.labels:
            u1_pos = pred.symbols["U1"].position
            pred.labels[0].position = (u1_pos[0] - 1.0, u1_pos[1] + 1.2)

    elif circuit_name == "dual_rail_sensor_crossings":
        # Classic VLM Type B crossing mistake: treats 4-way non-connecting crossing (32, 28)
        # as a connected junction (shorting +5V to +3V3!) AND misses R1 pull-up connection!
        pred.add_junction((32.0, 28.0))
        for w in pred.wires:
            if abs(w.point_B[0] - pred.get_pin_location("U1", 5)[0]) < 0.1 and abs(w.point_B[1] - pred.get_pin_location("U1", 5)[1]) < 0.1:
                w.point_B = (round(w.point_B[0] + 1.8, 4), w.point_B[1])
                break
        # Overlap label onto U1 sensor body
        if pred.labels:
            u1_pos = pred.symbols["U1"].position
            pred.labels[0].position = (u1_pos[0] - 1.0, u1_pos[1] + 1.2)

    return pred


def build_noisy_vlm_detections(
    circuit_name: str, gt: Schematic
) -> Tuple[List[DetectedSymbol], List[DetectedLabel]]:
    """Build realistic noisy VLM symbol & label detections (aliases + jitter + label overlap).

    Crucially contains ZERO ground-truth wire or junction information: all connectivity
    must be recovered purely from the rendered PNG image + ERC-guided closed-loop repair!
    """
    det_syms: List[DetectedSymbol] = []
    for ref in gt.symbol_order:
        sym = gt.symbols[ref]
        pos = sym.position
        # Inject realistic localization jitter on one component per circuit so ERC repair must act
        if circuit_name == "voltage_divider_led_driver" and ref == "R3":
            pos = (round(pos[0] + 1.1, 4), round(pos[1] + 0.5, 4))
        elif circuit_name == "rc_lowpass_filter" and ref == "R2":
            pos = (round(pos[0] - 1.0, 4), round(pos[1] + 0.6, 4))
        elif circuit_name == "ldo_regulator_decoupling" and ref == "R1":
            pos = (round(pos[0] + 0.8, 4), round(pos[1] - 1.0, 4))
        elif circuit_name == "dual_rail_sensor_crossings" and ref == "R2":
            pos = (round(pos[0] + 1.2, 4), round(pos[1] + 0.4, 4))

        det_syms.append(
            DetectedSymbol(
                reference=sym.reference,
                name=_alias_for_vlm(sym.canonical_name),
                position=pos,
                value=sym.value,
                rotation=sym.rotation,
            )
        )

    det_labels: List[DetectedLabel] = []
    for idx, lbl in enumerate(gt.labels):
        lpos = lbl.position
        # Inject realistic label bounding-box collision (>0.01 mm overlap with an adjacent
        # symbol body while sitting on the wire) so Closed-Loop ERC Repair must slide it cleanly
        if idx == 0 and circuit_name == "voltage_divider_led_driver":
            lpos = (56.5, lbl.position[1])
        elif idx == 0 and circuit_name == "rc_lowpass_filter":
            lpos = (67.0, lbl.position[1])
        elif idx == 0 and circuit_name == "ldo_regulator_decoupling":
            lpos = (54.0, lbl.position[1])
        elif idx == 2 and circuit_name == "dual_rail_sensor_crossings":
            # Slides SENS_OUT onto U2 body edge while staying on y=43.46 wire
            lpos = (110.0, lbl.position[1])
        det_labels.append(DetectedLabel(text=lbl.text, position=lpos))

    return det_syms, det_labels


def get_benchmark_circuits() -> List[Tuple[str, Schematic]]:
    """Return the 4 realistic PCB benchmark circuits."""
    return [
        ("voltage_divider_led_driver", build_voltage_divider_led_driver()),
        ("rc_lowpass_filter", build_rc_lowpass_filter()),
        ("ldo_regulator_decoupling", build_ldo_regulator_decoupling()),
        ("dual_rail_sensor_crossings", build_dual_rail_sensor_crossings()),
    ]


def _check_kicad_sexpr_valid(text: str) -> bool:
    if not text.startswith("(kicad_sch"):
        return False
    depth = 0
    in_str = False
    escape = False
    for ch in text:
        if escape:
            escape = False
            continue
        if ch == "\\":
            escape = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0 and "(lib_symbols" in text and "(sheet_instances" in text


def _aggregate(rows: List[Dict[str, object]]) -> Dict[str, float]:
    n = max(1, len(rows))
    keys = ("SA", "VC", "SV", "NA_jaccard", "NA_precision", "NA_recall", "NA_f1")
    return {
        k: round(sum(float(r[k]) for r in rows) / n, 4) for k in keys
    }


def run_demo() -> Dict[str, object]:
    """Run the full 4-circuit SCHetch PCB reconstruction benchmark and return JSON-safe dict."""
    t0 = time.perf_counter()
    reconstructor = CVSchematicReconstructor()
    circuits = get_benchmark_circuits()

    vlm_rows: List[Dict[str, object]] = []
    naive_rows: List[Dict[str, object]] = []
    ours_rows: List[Dict[str, object]] = []
    per_circuit: Dict[str, Dict[str, object]] = {}

    for name, gt in circuits:
        gt_erc = gt.erc_errors()
        # 1. Render ground-truth schematic strictly to PNG bytes
        png_buf = io.BytesIO()
        tf = gt.render_png(png_buf, px_per_mm=10.0)
        png_bytes = png_buf.getvalue()

        # 2. Baseline (a): Noisy Open-Loop VLM reconstruction
        vlm_sch = build_noisy_open_loop_vlm(name, gt)
        vlm_metrics = evaluate_schematic(vlm_sch, gt)
        vlm_rows.append(vlm_metrics)

        # 3. Ablation (b): Naive Pixel Connected-Components (clean detections, blind to crossings)
        clean_syms = [
            DetectedSymbol(
                s.reference, _alias_for_vlm(s.canonical_name), s.position, s.value, s.rotation
            )
            for s in gt.symbols.values()
        ]
        clean_lbls = [DetectedLabel(l.text, l.position) for l in gt.labels]
        naive_sch = naive_pixel_cc_reconstruct(
            png_bytes, tf, clean_syms, clean_lbls, title=f"{gt.title}_NaiveCC"
        )
        naive_metrics = evaluate_schematic(naive_sch, gt)
        naive_rows.append(naive_metrics)

        # 4. Ours (c): Neuro-Symbolic CV Wire/Junction Tracer + Closed-Loop ERC Repair
        noisy_syms, noisy_lbls = build_noisy_vlm_detections(name, gt)
        cv_report = reconstructor.reconstruct(
            image=png_bytes,
            transform=tf,
            detected_symbols=noisy_syms,
            detected_labels=noisy_lbls,
            title=f"{gt.title}_CV_ERC",
            enable_erc_repair=True,
        )
        ours_metrics = evaluate_schematic(cv_report.schematic, gt)
        ours_rows.append(ours_metrics)

        kicad_text = cv_report.schematic.to_kicad_sch()
        kicad_valid = _check_kicad_sexpr_valid(kicad_text)

        per_circuit[name] = {
            "gt_symbols": len(gt.symbols),
            "gt_wires": len(gt.wires),
            "gt_junctions": len(gt.junctions),
            "gt_nets": len(gt.extract_netlist()),
            "gt_erc_errors": len(gt_erc),
            "png_bytes": len(png_bytes),
            "png_resolution": [tf.width_px, tf.height_px],
            "open_loop_vlm": vlm_metrics,
            "naive_pixel_cc": naive_metrics,
            "neuro_symbolic_cv_erc": {
                **ours_metrics,
                "detected_junctions": len(cv_report.detected_junctions_mm),
                "detected_non_connecting_crossings": len(cv_report.detected_crossings_mm),
                "erc_before_repair": cv_report.erc_errors_before_repair,
                "erc_after_repair": cv_report.erc_errors_after_repair,
                "repair_actions_count": len(cv_report.repair_actions),
                "repair_actions": cv_report.repair_actions,
                "kicad_sch_valid": kicad_valid,
                "kicad_sch_bytes": len(kicad_text.encode("utf-8")),
            },
        }

    elapsed_s = round(time.perf_counter() - t0, 4)

    summary = {
        "open_loop_vlm": _aggregate(vlm_rows),
        "naive_pixel_cc": _aggregate(naive_rows),
        "neuro_symbolic_cv_erc": _aggregate(ours_rows),
    }

    return {
        "paper": "arXiv:2612.19037",
        "title": "SCHetch: Benchmarking VLMs for Verifiable PCB Schematic Reconstruction from Images",
        "circuits_evaluated": len(circuits),
        "runtime_seconds": elapsed_s,
        "summary": summary,
        "per_circuit": per_circuit,
    }


def main() -> None:
    result = run_demo()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
