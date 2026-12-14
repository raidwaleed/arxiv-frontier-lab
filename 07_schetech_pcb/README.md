# Lab 07: SCHetch — Verifiable PCB Schematic Reconstruction & Neuro-Symbolic CV/ERC Repair

Implementation and novel neuro-symbolic extension of **arXiv:2612.19037** (*"SCHetch: Benchmarking VLMs for Verifiable PCB Schematic Reconstruction from Images"*, Luo et al.).

## Overview

SCHetch (§5.1) reveals that even state-of-the-art Vision-Language Models achieve only ~51.9% mean Netlist Jaccard on PCB schematic reconstruction, with **Type B Connection Errors accounting for 43.5% of failures** (dropped junction dots, accidentally merged 4-way non-connecting crossings, off-grid dangling wire endpoints, and bounding-box spatial overlaps).

This lab provides:

1. **[`schematic_api.py`](schematic_api.py)** — Complete verifiable SCHetch engine:
   - **Exact SCHetch Construction API (§3.3)** in millimeter coordinates (top-left origin, `+x` right, `+y` down): `add_symbol(reference, name, position, value, rotation=0)`, `get_pin_location(reference, pin_number)`, `add_wire(point_A, point_B)`, `add_label(text, position)`, and `add_junction(point)`.
   - **Standard PCB Symbol Library & Equivalence Registry**: resistors (`Device:R` == `Device:R_US`), capacitors (`Device:C` == `Device:C_Small`), LEDs/diodes (`Device:LED`, `Device:D`), op-amps (`Amplifier_Operational:LM358` == `TL072`), linear regulators (`Regulator_Linear:AMS1117-3.3` == `LDO`), dual-rail sensors, MCUs, connectors, and distinct power rails (`power:VCC`, `power:+3V3`, `power:GND`).
   - **Real KiCad `.kicad_sch` S-Expression Exporter (`to_kicad_sch()`)**: deterministic, balanced-parenthesis KiCad 7/8 schematic export with `(lib_symbols ...)`, `(wire ...)`, `(junction ...)`, `(label ...)`, `(symbol ...)`, and `(sheet_instances ...)`.
   - **Real PIL PNG Schematic Renderer (`render_png()`)**: renders crisp KiCad-styled (or monochrome) schematics with symbols, pins, Manhattan wires, explicit filled junction dots, non-connecting orthogonal crossings, and net labels.
   - **Electrical Rules Checker (ERC)**: detects shorted power rails (`power_short`), floating/unconnected input & power pins (`unconnected_input`), multi-driver output conflicts (`output_conflict`), dangling wire endpoints & un-junctioned T-ends (`dangling_wire`), and spatial bounding-box overlaps `> 0.01 mm` (`spatial_overlap`).
   - **Exact 4 SCHetch Metrics (§4.1)**:
     - **SA** (Symbol Accuracy via canonical equivalence registry),
     - **VC** (Valid Circuit: clean execution + zero critical ERC errors),
     - **SV** (Spatial Violation: bbox collisions `> 0.01 mm` normalized by `C = S + L`, failed=`1.0`),
     - **NA** (Netlist Accuracy: Jaccard, Precision, Recall, F1 over canonical pin-node sets `G = {N_1, ..., N_m}`).

2. **[`cv_reconstructor.py`](cv_reconstructor.py)** — **Novel Contribution closing §5.1 Type B (43.5%) Connection Errors**:
   - **Pixel-Level Morphological Junction-Dot vs 4-Way Crossing Disambiguation** (pure `PIL` + `numpy` + `scipy.ndimage`):
     - Uses Euclidean Distance Transform (`distance_transform_edt`) + morphological disk opening (`binary_opening`) to provably separate filled junction dots (`r_dot >= 6 px`) from 4-way non-connecting orthogonal crossings of width-`w` wires (whose maximum inscribed circle is bounded by `w / sqrt(2) <= 2.83 px` with empty diagonals).
   - **Directional Orthogonal Manhattan Wire Tracing**:
     - Applies directional openings `(1, k)` and `(k, 1)` so crossing horizontal and vertical wires trace cleanly straight through 4-way non-connecting crossings without merging nets, while bridging across detected junction dots and snapping L-corners/pins. Supports both KiCad color schematics and monochrome/noisy images.
   - **Closed-Loop ERC-Guided Repair (with Speculative Rollback)**:
     - Iteratively removes false crossing junctions causing power shorts, re-aligns jittered symbols onto their traced pixel wire stubs, slides colliding net labels along their attached wires (and separates colliding symbols) to eliminate spatial overlaps `> 0.01 mm`, and snaps off-grid dangling endpoints / missing T-junctions. Every edit is accepted only if critical ERC errors strictly decrease without introducing a power short or output conflict.

3. **[`demo.py`](demo.py)** — Benchmarks 4 realistic PCB circuits (`voltage_divider_led_driver`, `rc_lowpass_filter`, `ldo_regulator_decoupling`, and `dual_rail_sensor_crossings` with 4 deliberate non-connecting crossings + 5 T-junction dots) in ~1.3s.

## Benchmark Results (`python3 demo.py`)

| Method | SA | VC | SV (↓) | NA Jaccard | NA Precision | NA Recall |
|---|---:|---:|---:|---:|---:|---:|
| **Noisy Open-Loop VLM Baseline** (§5.1 profile) | 1.000 | 0.000 | 0.0678 | 0.5071 | 0.7042 | 0.6470 |
| **Naive Pixel Connected-Components** (ablation) | 1.000 | 0.250 | 0.1085 | 0.5429 | 0.7000 | 0.6024 |
| **Neuro-Symbolic CV Tracer + Closed-Loop ERC (Ours)** | **1.000** | **1.000** | **0.0000** | **1.0000** | **1.0000** | **1.0000** |

Per-circuit highlights (Ours operates strictly on rendered PNG bytes + noisy aliased/jittered symbol & label detections):
- `voltage_divider_led_driver`: 2 junctions, 1 crossing; ERC `5 -> 0`; NA Jaccard `0.4286 -> 1.0000`.
- `rc_lowpass_filter`: 3 junctions, 1 crossing; ERC `5 -> 0`; NA Jaccard `0.5000 -> 1.0000`.
- `ldo_regulator_decoupling`: 4 junctions, 0 crossings; ERC `6 -> 0`; NA Jaccard `0.6000 -> 1.0000` (Naive Pixel-CC gets `1.0000` here when no crossings exist, confirming fair ablation).
- `dual_rail_sensor_crossings`: 5 junctions, 4 non-connecting crossings; Naive Pixel-CC collapses to `0.1000` with `power_short`; Ours achieves `1.0000` NA Jaccard, `0` ERC errors (`6 -> 0`), `0.0` SV, and valid `.kicad_sch` export.

## Usage & Verification

```bash
# Run unit tests
python3 -m unittest discover -s /Users/a2251/.gemini/antigravity/scratch/arxiv-frontier-lab/07_schetech_pcb -v

# Run end-to-end JSON benchmark (<5s)
python3 /Users/a2251/.gemini/antigravity/scratch/arxiv-frontier-lab/07_schetech_pcb/demo.py
```

Requires only Python 3.9+, `numpy`, `scipy`, and `Pillow` (no `torch`, `cv2`, or `pytest`).
