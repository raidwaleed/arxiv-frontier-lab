"""Neuro-Symbolic Pixel-Level CV Wire/Junction Tracer & Closed-Loop ERC Repair.

Closes SCHetch §5.1 Type B Connection Errors (43.5% of VLM failures) using pure
PIL + NumPy + SciPy (`scipy.ndimage`) pixel-level computer vision:
  1. Extracts wire pixel masks from rendered schematic PNGs (KiCad color or monochrome).
  2. Separates **filled junction dots** from **4-way non-connecting orthogonal crossings**
     via Euclidean Distance Transform + morphological disk opening.
  3. Traces unbroken horizontal and vertical Manhattan wire segments across crossings
     via directional morphological opening (`(1, k)` and `(k, 1)`), preserving crossing
     separation while merging segments at detected junction dots and L-corners.
  4. Runs **Closed-Loop ERC-Guided Repair** with speculative rollback to fix off-grid
     endpoints, missing T-junctions, jittered symbol alignment, false crossing merges,
     and spatial bounding-box collisions (> 0.01 mm).
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
from PIL import Image
from scipy import ndimage

from schematic_api import (
    CONNECT_TOL_MM,
    SPATIAL_OVERLAP_TOL_MM,
    RenderTransform,
    Schematic,
    WireSegment,
    _bbox_overlap_area_axes,
    _dist,
    _point_on_segment,
    _point_strictly_interior_on_segment,
)


@dataclass(frozen=True)
class DetectedSymbol:
    """Symbol detection provided by an upstream VLM/detector (may include noise/aliases)."""

    reference: str
    name: str
    position: Tuple[float, float]
    value: str = ""
    rotation: float = 0.0


@dataclass(frozen=True)
class DetectedLabel:
    """Net label detection provided by an upstream VLM/OCR detector."""

    text: str
    position: Tuple[float, float]


@dataclass
class CVTraceReport:
    """Structured output of the pixel-level CV tracer & closed-loop ERC repair."""

    schematic: Schematic
    detected_junctions_mm: List[Tuple[float, float]] = field(default_factory=list)
    detected_crossings_mm: List[Tuple[float, float]] = field(default_factory=list)
    traced_horizontal_count: int = 0
    traced_vertical_count: int = 0
    wire_pixel_count: int = 0
    estimated_wire_width_px: float = 0.0
    erc_errors_before_repair: int = 0
    erc_errors_after_repair: int = 0
    repair_actions: List[str] = field(default_factory=list)


@dataclass
class _HSeg:
    y: float
    x0: float
    x1: float


@dataclass
class _VSeg:
    x: float
    y0: float
    y1: float


def _load_rgb_array(image: Union[Image.Image, str, bytes, io.BytesIO]) -> np.ndarray:
    if isinstance(image, Image.Image):
        pil_img = image.convert("RGB")
    elif isinstance(image, bytes):
        pil_img = Image.open(io.BytesIO(image)).convert("RGB")
    elif isinstance(image, io.BytesIO):
        image.seek(0)
        pil_img = Image.open(image).convert("RGB")
    else:
        pil_img = Image.open(image).convert("RGB")
    return np.asarray(pil_img, dtype=np.uint8)


def _disk_kernel(radius: int) -> np.ndarray:
    r = max(1, int(radius))
    yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
    return (xx * xx + yy * yy) <= (r * r)


def extract_wire_mask(
    rgb: np.ndarray,
    transform: RenderTransform,
    detected_symbols: Sequence[DetectedSymbol] = (),
    detected_labels: Sequence[DetectedLabel] = (),
) -> Tuple[np.ndarray, bool]:
    """Segment wire + junction foreground pixels from RGB schematic image.

    Returns (binary_mask, used_color_channel).
    Supports both classic KiCad green wire schematics and monochrome scans.
    """
    r = rgb[..., 0].astype(np.int16)
    g = rgb[..., 1].astype(np.int16)
    b = rgb[..., 2].astype(np.int16)

    # KiCad green wire & junction channel: strong green dominance over R & B
    green_mask = ((g - np.maximum(r, b)) > 35) & (g > 60)
    if int(green_mask.sum()) >= 25:
        mask = green_mask
        used_color = True
    else:
        # Monochrome / grayscale schematic fallback
        gray = 0.299 * r + 0.587 * g + 0.114 * b
        mask = gray < 180
        used_color = False

        # Mask out symbol body interiors & label text boxes (preserving pin tips!)
        temp_sch = Schematic()
        for ds in detected_symbols:
            try:
                temp_sch.add_symbol(ds.reference, ds.name, ds.position, ds.value, ds.rotation)
            except Exception:
                continue

        h_px, w_px = mask.shape
        pin_keep = np.zeros_like(mask, dtype=bool)
        for ref in temp_sch.symbol_order:
            sym = temp_sch.symbols[ref]
            bx0, by0, bx1, by1 = sym.world_bbox()
            # Mask body + adjacent reference/value text box to the right
            px0, py0 = transform.mm_to_px((bx0 - 0.3, by0 - 0.3))
            px1, py1 = transform.mm_to_px((bx1 + 0.3, by1 + 0.3))
            ix0, ix1 = max(0, int(math.floor(px0))), min(w_px, int(math.ceil(px1)))
            iy0, iy1 = max(0, int(math.floor(py0))), min(h_px, int(math.ceil(py1)))
            mask[iy0:iy1, ix0:ix1] = False

            # Mask reference/value text region to the right of non-power symbols
            if not sym.spec.is_power:
                tx0 = min(w_px, int(round(px1)) + 1)
                tx1 = min(w_px, tx0 + 48)
                ty0 = max(0, int(round(py0)) - 2)
                ty1 = min(h_px, ty0 + 26)
                mask[ty0:ty1, tx0:tx1] = False

            # Preserve small keep-zone right at pin tips so wires touching pins survive
            for pxy in sym.all_pin_locations().values():
                ppx, ppy = transform.mm_to_px(pxy)
                cx, cy = int(round(ppx)), int(round(ppy))
                x_a, x_b = max(0, cx - 2), min(w_px, cx + 3)
                y_a, y_b = max(0, cy - 2), min(h_px, cy + 3)
                pin_keep[y_a:y_b, x_a:x_b] = True

        # Mask out net label text boxes above label anchor
        for dl in detected_labels:
            lx, ly = transform.mm_to_px(dl.position)
            cx, cy = int(round(lx)), int(round(ly))
            tx0 = max(0, cx + 2)
            tx1 = min(w_px, cx + max(25, len(dl.text) * 8 + 8))
            ty0 = max(0, cy - 18)
            ty1 = max(0, cy - 2)
            if ty0 < ty1 and tx0 < tx1:
                mask[ty0:ty1, tx0:tx1] = False

        mask = mask | (pin_keep & (gray < 180))

    # Remove tiny isolated pixel noise speckles (< 6 px area)
    labeled, n_comp = ndimage.label(mask)
    if n_comp > 0:
        sizes = np.bincount(labeled.ravel())
        keep = sizes >= 6
        keep[0] = False
        mask = keep[labeled]

    return mask, used_color


def estimate_wire_width_px(wire_mask: np.ndarray, default_px: float = 3.0) -> float:
    """Estimate straight wire stroke width in pixels using Euclidean distance transform."""
    if int(wire_mask.sum()) == 0:
        return default_px
    edt = ndimage.distance_transform_edt(wire_mask)
    # Centerline pixels are local maxima along BOTH axes simultaneously
    v_max = (edt >= np.roll(edt, 1, axis=0)) & (edt >= np.roll(edt, -1, axis=0))
    h_max = (edt >= np.roll(edt, 1, axis=1)) & (edt >= np.roll(edt, -1, axis=1))
    ridge = wire_mask & v_max & h_max & (edt > 0.5)
    vals = edt[ridge]
    if vals.size == 0:
        return default_px
    # 40th percentile isolates straight wire centerlines vs wider junction dot centers
    ridge_edt = float(np.percentile(vals, 40))
    # For discrete binary band of width w, centerline EDT ~ (w + 1) / 2
    est_w = max(2.0, min(8.0, 2.0 * ridge_edt - 1.0))
    return est_w


def detect_junction_dots(
    wire_mask: np.ndarray,
    transform: RenderTransform,
    wire_width_px: float,
) -> Tuple[List[Tuple[float, float]], np.ndarray]:
    """Detect filled junction dots while rejecting 4-way non-connecting wire crossings.

    Mathematical principle:
      - A 4-way non-connecting crossing of orthogonal wires of width `w` has maximum
        inscribed circle radius <= w / sqrt(2) (for w=3 px, peak EDT <= 2.83 px),
        and its four diagonal quadrants outside the w x w center are empty (0% fill).
      - A filled junction dot of radius R_dot >= 5 px survives morphological opening
        with a disk structuring element of radius r_open = ceil(0.75 * w * sqrt(2))
        (e.g. r_open = 4 px for w = 3 px), which provably erases all straight wires,
        L-corners, and 4-way crossings.
    """
    if int(wire_mask.sum()) == 0:
        return [], np.zeros_like(wire_mask, dtype=bool)

    edt = ndimage.distance_transform_edt(wire_mask)
    # Opening radius strictly larger than max inscribed disk of a w-pixel crossing
    r_open = max(3, int(math.ceil(0.85 * wire_width_px * math.sqrt(2.0))))
    disk = _disk_kernel(r_open)
    opened = ndimage.binary_opening(wire_mask, structure=disk)

    labeled, n_dots = ndimage.label(opened)
    junctions_mm: List[Tuple[float, float]] = []
    dot_mask = np.zeros_like(wire_mask, dtype=bool)
    h_px, w_px = wire_mask.shape

    for cid in range(1, n_dots + 1):
        comp = labeled == cid
        peak_edt = float(edt[comp].max())
        # Verify peak distance exceeds crossing bound
        if peak_edt < r_open + 0.4:
            continue
        cy, cx = ndimage.center_of_mass(comp)
        iy, ix = int(round(cy)), int(round(cx))

        # Verify diagonal fill (4-way crossings have 0% fill on diagonals at offset ~r_open-1)
        d_off = max(2, r_open - 1)
        diag_hits = 0
        for dy in (-d_off, d_off):
            for dx in (-d_off, d_off):
                ny, nx = iy + dy, ix + dx
                if 0 <= ny < h_px and 0 <= nx < w_px and wire_mask[ny, nx]:
                    diag_hits += 1
        if diag_hits < 3:
            continue

        junctions_mm.append(transform.px_to_mm((float(cx), float(cy))))

        # Mark circular erase mask covering the dot bulge so wire tracing gets clean centerlines
        r_erase = int(math.ceil(peak_edt))
        y0, y1 = max(0, iy - r_erase), min(h_px, iy + r_erase + 1)
        x0, x1 = max(0, ix - r_erase), min(w_px, ix + r_erase + 1)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        circle = (xx - cx) ** 2 + (yy - cy) ** 2 <= (r_erase * r_erase)
        dot_mask[y0:y1, x0:x1] |= circle

    return junctions_mm, dot_mask


def _extract_1d_segments(
    pure_wire: np.ndarray,
    transform: RenderTransform,
    wire_width_px: float,
) -> Tuple[List[_HSeg], List[_VSeg]]:
    """Trace unbroken horizontal and vertical wire segments via directional opening."""
    # Kernel length strictly larger than wire width erases orthogonal wires completely
    k_len = max(5, int(math.ceil(wire_width_px)) + 2)
    cap_trim = max(0.0, 0.5 * (wire_width_px - 1.0))

    h_mask = ndimage.binary_opening(pure_wire, structure=np.ones((1, k_len), dtype=bool))
    v_mask = ndimage.binary_opening(pure_wire, structure=np.ones((k_len, 1), dtype=bool))

    h_segs: List[_HSeg] = []
    lab_h, nh = ndimage.label(h_mask)
    for cid in range(1, nh + 1):
        ys, xs = np.where(lab_h == cid)
        if xs.size == 0:
            continue
        x0_px = float(xs.min()) + cap_trim
        x1_px = float(xs.max()) - cap_trim
        if x1_px <= x0_px:
            x0_px, x1_px = float(xs.min()), float(xs.max())
        y_px = float(np.median(ys))
        p0 = transform.px_to_mm((x0_px, y_px))
        p1 = transform.px_to_mm((x1_px, y_px))
        if p1[0] - p0[0] >= 0.35:
            h_segs.append(_HSeg(y=p0[1], x0=p0[0], x1=p1[0]))

    v_segs: List[_VSeg] = []
    lab_v, nv = ndimage.label(v_mask)
    for cid in range(1, nv + 1):
        ys, xs = np.where(lab_v == cid)
        if ys.size == 0:
            continue
        y0_px = float(ys.min()) + cap_trim
        y1_px = float(ys.max()) - cap_trim
        if y1_px <= y0_px:
            y0_px, y1_px = float(ys.min()), float(ys.max())
        x_px = float(np.median(xs))
        p0 = transform.px_to_mm((x_px, y0_px))
        p1 = transform.px_to_mm((x_px, y1_px))
        if p1[1] - p0[1] >= 0.35:
            v_segs.append(_VSeg(x=p0[0], y0=p0[1], y1=p1[1]))

    return h_segs, v_segs


def _merge_collinear_h(segs: List[_HSeg], y_tol: float = 0.35, gap_tol: float = 0.25) -> List[_HSeg]:
    """Merge overlapping or touching collinear horizontal segments."""
    if not segs:
        return []
    ordered = sorted(segs, key=lambda s: (round(s.y / y_tol), s.x0))
    merged: List[_HSeg] = []
    for seg in ordered:
        matched = False
        for m in merged:
            if abs(m.y - seg.y) <= y_tol and seg.x0 <= m.x1 + gap_tol and seg.x1 >= m.x0 - gap_tol:
                m.x0 = min(m.x0, seg.x0)
                m.x1 = max(m.x1, seg.x1)
                matched = True
                break
        if not matched:
            merged.append(_HSeg(y=seg.y, x0=seg.x0, x1=seg.x1))
    return merged


def _merge_collinear_v(segs: List[_VSeg], x_tol: float = 0.35, gap_tol: float = 0.25) -> List[_VSeg]:
    """Merge overlapping or touching collinear vertical segments."""
    if not segs:
        return []
    ordered = sorted(segs, key=lambda s: (round(s.x / x_tol), s.y0))
    merged: List[_VSeg] = []
    for seg in ordered:
        matched = False
        for m in merged:
            if abs(m.x - seg.x) <= x_tol and seg.y0 <= m.y1 + gap_tol and seg.y1 >= m.y0 - gap_tol:
                m.y0 = min(m.y0, seg.y0)
                m.y1 = max(m.y1, seg.y1)
                matched = True
                break
        if not matched:
            merged.append(_VSeg(x=seg.x, y0=seg.y0, y1=seg.y1))
    return merged


def _snap_scalar(val: float, anchors: Sequence[float], tol: float) -> float:
    best = val
    best_d = tol
    for a in anchors:
        d = abs(val - a)
        if d <= best_d:
            best_d = d
            best = a
    return round(best, 4)


def _trace_segments_and_topology(
    wire_mask: np.ndarray,
    dot_mask: np.ndarray,
    raw_junctions_mm: List[Tuple[float, float]],
    transform: RenderTransform,
    wire_width_px: float,
    pin_points: List[Tuple[float, float]],
    label_points: List[Tuple[float, float]],
) -> Tuple[List[WireSegment], List[Tuple[float, float]], List[Tuple[float, float]], int, int]:
    """Convert raw pixel wire masks + junction dots into snapped Manhattan wires & crossings."""
    pure_wire = wire_mask & (~dot_mask)
    h_segs, v_segs = _extract_1d_segments(pure_wire, transform, wire_width_px)

    # 1. Extend segment endpoints into adjacent junction dots (which were masked out of pure_wire)
    dot_reach_mm = max(1.0, (wire_width_px * 2.5 + 3.0) / transform.px_per_mm)
    axis_tol = max(0.45, wire_width_px / transform.px_per_mm)

    for jx, jy in raw_junctions_mm:
        for h in h_segs:
            if abs(h.y - jy) <= axis_tol:
                if abs(h.x0 - jx) <= dot_reach_mm:
                    h.x0 = min(h.x0, jx)
                if abs(h.x1 - jx) <= dot_reach_mm:
                    h.x1 = max(h.x1, jx)
        for v in v_segs:
            if abs(v.x - jx) <= axis_tol:
                if abs(v.y0 - jy) <= dot_reach_mm:
                    v.y0 = min(v.y0, jy)
                if abs(v.y1 - jy) <= dot_reach_mm:
                    v.y1 = max(v.y1, jy)

    # Merge segments bridged across junction dots
    h_segs = _merge_collinear_h(h_segs, y_tol=axis_tol, gap_tol=0.35)
    v_segs = _merge_collinear_v(v_segs, x_tol=axis_tol, gap_tol=0.35)

    # 2. Snap orthogonal line axes (h.y and v.x) to exact anchor coordinates from pins/labels
    anchor_xs = sorted({pt[0] for pt in pin_points} | {pt[0] for pt in label_points})
    anchor_ys = sorted({pt[1] for pt in pin_points} | {pt[1] for pt in label_points})

    snap_axis_tol = 0.45
    for h in h_segs:
        h.y = _snap_scalar(h.y, anchor_ys, snap_axis_tol)
    for v in v_segs:
        v.x = _snap_scalar(v.x, anchor_xs, snap_axis_tol)

    # Re-merge after axis snapping
    h_segs = _merge_collinear_h(h_segs, y_tol=0.15, gap_tol=0.35)
    v_segs = _merge_collinear_v(v_segs, x_tol=0.15, gap_tol=0.35)

    # 3. Snap junction dots onto exact (v.x, h.y) or pin intersections
    snapped_junctions: List[Tuple[float, float]] = []
    for jx, jy in raw_junctions_mm:
        best_x = _snap_scalar(jx, [v.x for v in v_segs] + anchor_xs, 0.75)
        best_y = _snap_scalar(jy, [h.y for h in h_segs] + anchor_ys, 0.75)
        snapped_junctions.append((best_x, best_y))

    # 4. Snap L-corners, T-junctions, and distinguish 4-way crossings vs 4-way junctions
    corner_tol = 0.70
    detected_crossings: List[Tuple[float, float]] = []

    for h in h_segs:
        for v in v_segs:
            cx, cy = v.x, h.y
            h_near_x0 = abs(h.x0 - cx) <= corner_tol
            h_near_x1 = abs(h.x1 - cx) <= corner_tol
            v_near_y0 = abs(v.y0 - cy) <= corner_tol
            v_near_y1 = abs(v.y1 - cy) <= corner_tol

            h_covers = (h.x0 - corner_tol) <= cx <= (h.x1 + corner_tol)
            v_covers = (v.y0 - corner_tol) <= cy <= (v.y1 + corner_tol)
            if not (h_covers and v_covers):
                continue

            has_junc = any(_dist((cx, cy), jp) <= 0.85 for jp in snapped_junctions)

            # L-corner: endpoint of h meets endpoint of v
            if (h_near_x0 or h_near_x1) and (v_near_y0 or v_near_y1):
                if h_near_x0:
                    h.x0 = cx
                elif h_near_x1:
                    h.x1 = cx
                if v_near_y0:
                    v.y0 = cy
                elif v_near_y1:
                    v.y1 = cy
            # T-junction: one endpoint meets interior of other segment
            elif h_near_x0 or h_near_x1:
                if has_junc:
                    if h_near_x0:
                        h.x0 = cx
                    else:
                        h.x1 = cx
            elif v_near_y0 or v_near_y1:
                if has_junc:
                    if v_near_y0:
                        v.y0 = cy
                    else:
                        v.y1 = cy
            else:
                # Strictly interior intersection of BOTH segments: 4-way crossing vs 4-way junction!
                if not has_junc:
                    detected_crossings.append((round(cx, 4), round(cy, 4)))

    # 5. Snap wire endpoints to exact pin locations (and recover ultra-short stubs directly touching dots)
    end_snap_tol = 0.70
    for h in h_segs:
        for px, py in pin_points:
            if abs(h.y - py) <= 0.35:
                if abs(h.x0 - px) <= end_snap_tol:
                    h.x0 = px
                if abs(h.x1 - px) <= end_snap_tol:
                    h.x1 = px
        for jx, jy in snapped_junctions:
            if abs(h.y - jy) <= 0.25:
                if abs(h.x0 - jx) <= end_snap_tol:
                    h.x0 = jx
                if abs(h.x1 - jx) <= end_snap_tol:
                    h.x1 = jx

    for v in v_segs:
        for px, py in pin_points:
            if abs(v.x - px) <= 0.35:
                if abs(v.y0 - py) <= end_snap_tol:
                    v.y0 = py
                if abs(v.y1 - py) <= end_snap_tol:
                    v.y1 = py
        for jx, jy in snapped_junctions:
            if abs(v.x - jx) <= 0.25:
                if abs(v.y0 - jy) <= end_snap_tol:
                    v.y0 = jy
                if abs(v.y1 - jy) <= end_snap_tol:
                    v.y1 = jy

    # Recover any ultra-short (< dot_reach) straight pixel-verified stub between a pin and a junction dot
    extra_wires: List[WireSegment] = []
    all_wires: List[WireSegment] = []
    for h in h_segs:
        if h.x1 - h.x0 > CONNECT_TOL_MM:
            all_wires.append(WireSegment((round(h.x0, 4), round(h.y, 4)), (round(h.x1, 4), round(h.y, 4))))
    for v in v_segs:
        if v.y1 - v.y0 > CONNECT_TOL_MM:
            all_wires.append(WireSegment((round(v.x, 4), round(v.y0, 4)), (round(v.x, 4), round(v.y1, 4))))

    for px, py in pin_points:
        attached = any(
            _dist((px, py), w.point_A) <= CONNECT_TOL_MM
            or _dist((px, py), w.point_B) <= CONNECT_TOL_MM
            for w in all_wires
        )
        if attached:
            continue
        # Check if raw wire_mask has an unbroken orthogonal stroke from this pin to a nearby junction
        for jx, jy in snapped_junctions:
            if _dist((px, py), (jx, jy)) <= dot_reach_mm + 1.5 and (
                abs(px - jx) <= 0.35 or abs(py - jy) <= 0.35
            ):
                if _pixel_path_filled(wire_mask, transform, (px, py), (jx, jy)):
                    extra_wires.append(WireSegment((px, py), (jx, jy)))
                    break

    all_wires.extend(extra_wires)
    # Deduplicate crossings
    uniq_crossings: List[Tuple[float, float]] = []
    for c in detected_crossings:
        if not any(_dist(c, u) <= 0.2 for u in uniq_crossings):
            uniq_crossings.append(c)

    return all_wires, snapped_junctions, uniq_crossings, len(h_segs), len(v_segs)


def _pixel_path_filled(
    mask: np.ndarray,
    transform: RenderTransform,
    pt_a: Tuple[float, float],
    pt_b: Tuple[float, float],
    min_ratio: float = 0.80,
) -> bool:
    """Verify that the straight pixel line from pt_a to pt_b lies inside wire_mask."""
    ax, ay = transform.mm_to_px(pt_a)
    bx, by = transform.mm_to_px(pt_b)
    steps = max(2, int(math.ceil(math.hypot(bx - ax, by - ay))))
    xs = np.round(np.linspace(ax, bx, steps)).astype(int)
    ys = np.round(np.linspace(ay, by, steps)).astype(int)
    h_px, w_px = mask.shape
    valid = (xs >= 0) & (xs < w_px) & (ys >= 0) & (ys < h_px)
    if not np.all(valid):
        return False
    hits = 0
    for x, y in zip(xs, ys):
        y0, y1 = max(0, y - 1), min(h_px, y + 2)
        x0, x1 = max(0, x - 1), min(w_px, x + 2)
        if mask[y0:y1, x0:x1].any():
            hits += 1
    return (hits / float(steps)) >= min_ratio


# ----------------------------------------------------------------------
# Closed-Loop ERC-Guided Repair
# ----------------------------------------------------------------------
def _has_critical_short_or_conflict(sch: Schematic) -> bool:
    return any(
        e.code in ("power_short", "output_conflict") for e in sch.erc_errors()
    )


def _add_manhattan_bridge(
    sch: Schematic,
    pt_a: Tuple[float, float],
    pt_b: Tuple[float, float],
) -> None:
    """Connect pt_a to pt_b with 1 straight segment or 2 orthogonal Manhattan segments."""
    if _dist(pt_a, pt_b) <= CONNECT_TOL_MM:
        return
    if abs(pt_a[0] - pt_b[0]) <= CONNECT_TOL_MM or abs(pt_a[1] - pt_b[1]) <= CONNECT_TOL_MM:
        sch.add_wire(pt_a, pt_b)
    else:
        corner = (pt_b[0], pt_a[1])
        sch.add_wire(pt_a, corner)
        sch.add_wire(corner, pt_b)


def _project_point_to_segment(
    pt: Tuple[float, float], seg: WireSegment
) -> Tuple[Tuple[float, float], float]:
    ax, ay = seg.point_A
    bx, by = seg.point_B
    vx, vy = bx - ax, by - ay
    denom = vx * vx + vy * vy
    if denom < 1e-12:
        return seg.point_A, _dist(pt, seg.point_A)
    t = max(0.0, min(1.0, ((pt[0] - ax) * vx + (pt[1] - ay) * vy) / denom))
    proj = (round(ax + t * vx, 4), round(ay + t * vy, 4))
    return proj, _dist(pt, proj)


def _try_realign_jittered_symbols(sch: Schematic, actions: List[str]) -> bool:
    """Fix symbols slightly jittered off their wire stubs or colliding with neighbors."""
    issues = sch.erc_errors()
    dangling_pts = [
        e.location for e in issues if e.code == "dangling_wire" and e.location is not None
    ]
    if not dangling_pts:
        return False

    unconnected_by_sym: Dict[str, List[Tuple[str, Tuple[float, float]]]] = {}
    for e in issues:
        if e.code == "unconnected_input" and e.entities:
            ref, pin_no = e.entities[0].split(":", 1)
            if ref in sch.symbols:
                unconnected_by_sym.setdefault(ref, []).append(
                    (pin_no, sch.symbols[ref].pin_location(pin_no))
                )

    base_err_count = len(issues)
    improved = False

    for ref, pin_list in unconnected_by_sym.items():
        sym = sch.symbols[ref]
        # Candidate shift vectors aligning an unconnected pin to a nearby dangling wire end
        candidates: List[Tuple[float, float]] = []
        for _, pxy in pin_list:
            for dpt in dangling_pts:
                if _dist(pxy, dpt) <= 3.81:
                    dx = round(dpt[0] - pxy[0], 4)
                    dy = round(dpt[1] - pxy[1], 4)
                    if abs(dx) > 1e-4 or abs(dy) > 1e-4:
                        candidates.append((dx, dy))

        best_shift: Optional[Tuple[float, float]] = None
        best_err_count = base_err_count
        for dx, dy in candidates:
            trial = sch.clone()
            tsym = trial.symbols[ref]
            tsym.position = (round(tsym.position[0] + dx, 4), round(tsym.position[1] + dy, 4))
            t_errs = trial.erc_errors()
            if len(t_errs) < best_err_count and not _has_critical_short_or_conflict(trial):
                best_err_count = len(t_errs)
                best_shift = (dx, dy)

        if best_shift is not None:
            dx, dy = best_shift
            sym.position = (round(sym.position[0] + dx, 4), round(sym.position[1] + dy, 4))
            actions.append(
                f"Re-aligned jittered symbol {ref} by ({dx:+.2f}, {dy:+.2f}) mm to snap pins to traced wire stubs"
            )
            base_err_count = best_err_count
            improved = True

    return improved


def _try_resolve_spatial_overlaps(sch: Schematic, actions: List[str]) -> bool:
    """Resolve symbol/label bounding-box collisions (> 0.01 mm) while preserving nets."""
    collisions = sch.spatial_collisions(threshold_mm=SPATIAL_OVERLAP_TOL_MM)
    if not collisions:
        return False

    base_errs = len(sch.erc_errors())
    improved = False

    for a_tag, b_tag, _ in collisions:
        # Prefer moving a colliding net label (slides along attached wire or offsets cleanly)
        lbl_tag = a_tag if a_tag.startswith("LBL:") else (b_tag if b_tag.startswith("LBL:") else None)
        if lbl_tag is not None:
            idx = int(lbl_tag.split("#")[-1])
            if idx >= len(sch.labels):
                continue
            lbl = sch.labels[idx]
            # Find wires currently attached to this label so sliding keeps it on the SAME net
            attached_wires = [
                w for w in sch.wires if _point_on_segment(lbl.position, w.point_A, w.point_B)
            ]
            candidate_positions: List[Tuple[float, float]] = []
            for w in attached_wires:
                for frac in (0.15, 0.30, 0.50, 0.70, 0.85):
                    nx = round(w.point_A[0] + frac * (w.point_B[0] - w.point_A[0]), 4)
                    ny = round(w.point_A[1] + frac * (w.point_B[1] - w.point_A[1]), 4)
                    candidate_positions.append((nx, ny))
            # Also compute exact bounding-box escape positions outside the colliding element
            other_tag = b_tag if a_tag == lbl_tag else a_tag
            lbox = lbl.world_bbox()
            lbl_w = lbox[2] - lbox[0]
            lbl_h = lbox[3] - lbox[1]
            if other_tag.startswith("SYM:"):
                other_ref = other_tag.split(":", 1)[1]
                if other_ref in sch.symbols:
                    ob = sch.symbols[other_ref].world_bbox()
                    candidate_positions.extend(
                        [
                            (round(lbl.position[0], 4), round(ob[1] - 0.5, 4)),
                            (round(lbl.position[0], 4), round(ob[3] + lbl_h + 0.8, 4)),
                            (round(ob[2] + 0.6, 4), round(lbl.position[1], 4)),
                            (round(ob[0] - lbl_w - 0.6, 4), round(lbl.position[1], 4)),
                        ]
                    )
            for dx, dy in ((0.0, -3.0), (0.0, 3.0), (4.0, 0.0), (-4.0, 0.0), (0.0, -6.0)):
                candidate_positions.append((round(lbl.position[0] + dx, 4), round(lbl.position[1] + dy, 4)))

            best_pos: Optional[Tuple[float, float]] = None
            best_score = base_errs
            for cpos in candidate_positions:
                trial = sch.clone()
                trial.labels[idx].position = cpos
                t_errs = len(trial.erc_errors())
                if t_errs < best_score and not _has_critical_short_or_conflict(trial):
                    best_score = t_errs
                    best_pos = cpos
            if best_pos is not None:
                old_pos = lbl.position
                lbl.position = best_pos
                actions.append(
                    f"Resolved label overlap for {lbl.text!r}: moved {old_pos} -> {best_pos}"
                )
                base_errs = best_score
                improved = True
                break

        # Symbol-to-symbol collision: translate the second symbol minimally and re-bridge its pins
        if a_tag.startswith("SYM:") and b_tag.startswith("SYM:"):
            ref_a = a_tag.split(":", 1)[1]
            ref_b = b_tag.split(":", 1)[1]
            if ref_a not in sch.symbols or ref_b not in sch.symbols:
                continue
            box_a = sch.symbols[ref_a].world_bbox()
            box_b = sch.symbols[ref_b].world_bbox()
            ox, oy = _bbox_overlap_area_axes(box_a, box_b)
            if ox <= SPATIAL_OVERLAP_TOL_MM or oy <= SPATIAL_OVERLAP_TOL_MM:
                continue
            step_x = round(ox + 1.27, 4)
            step_y = round(oy + 1.27, 4)
            shifts = [
                (step_x, 0.0),
                (-step_x, 0.0),
                (0.0, step_y),
                (0.0, -step_y),
            ]
            best_trial: Optional[Schematic] = None
            best_desc = ""
            best_score = base_errs
            for dx, dy in shifts:
                trial = sch.clone()
                sym_b = trial.symbols[ref_b]
                old_pins = sym_b.all_pin_locations()
                sym_b.position = (round(sym_b.position[0] + dx, 4), round(sym_b.position[1] + dy, 4))
                new_pins = sym_b.all_pin_locations()
                # Re-bridge moved pins that previously touched a wire
                for pno, old_pt in old_pins.items():
                    had_wire = any(
                        _dist(old_pt, w.point_A) <= CONNECT_TOL_MM
                        or _dist(old_pt, w.point_B) <= CONNECT_TOL_MM
                        for w in trial.wires
                    )
                    if had_wire:
                        _add_manhattan_bridge(trial, new_pins[pno], old_pt)
                t_errs = len(trial.erc_errors())
                if t_errs < best_score and not _has_critical_short_or_conflict(trial):
                    best_score = t_errs
                    best_trial = trial
                    best_desc = f"Separated colliding symbol {ref_b} by ({dx:+.2f}, {dy:+.2f}) mm"

            if best_trial is not None:
                sch.symbols = best_trial.symbols
                sch.wires = best_trial.wires
                sch.junctions = best_trial.junctions
                actions.append(best_desc)
                base_errs = best_score
                improved = True
                break

    return improved


def closed_loop_erc_repair(
    schematic: Schematic,
    max_iters: int = 8,
) -> Tuple[Schematic, List[str]]:
    """Run Closed-Loop ERC-Guided Repair with speculative rollback validation.

    Iteratively diagnoses ERC violations and applies minimal geometry/topology fixes:
      1. Removes false junctions causing shorted power rails / output conflicts at crossings.
      2. Re-aligns jittered symbols onto their traced pixel wire stubs.
      3. Resolves spatial bounding-box collisions (> 0.01 mm) for labels and symbols.
      4. Snaps dangling wire endpoints to nearby unconnected pins, missing T-junctions,
         or companion dangling endpoints (or prunes tiny noise spurs).
      5. Reconnects remaining floating pins to compatible nearby wires.
    Every mutation is accepted ONLY if it strictly reduces critical ERC errors without
    introducing any power short or output conflict.
    """
    sch = schematic.clone()
    actions: List[str] = []

    for _ in range(max_iters):
        issues = sch.erc_errors()
        if not issues:
            break
        start_count = len(issues)
        progressed = False

        # 1. Remove false crossing junctions causing power_short or output_conflict
        if any(e.code in ("power_short", "output_conflict") for e in issues):
            best_j_idx: Optional[int] = None
            best_count = start_count
            for j_idx in range(len(sch.junctions)):
                trial = sch.clone()
                trial.junctions.pop(j_idx)
                t_count = len(trial.erc_errors())
                if t_count < best_count:
                    best_count = t_count
                    best_j_idx = j_idx
            if best_j_idx is not None:
                removed = sch.junctions.pop(best_j_idx)
                actions.append(
                    f"Removed false crossing junction at {removed.point} (cleared short/conflict)"
                )
                continue

        # 2. Re-align jittered symbols onto traced wire stubs
        if _try_realign_jittered_symbols(sch, actions):
            continue

        # 3. Resolve spatial overlaps (> 0.01 mm)
        if _try_resolve_spatial_overlaps(sch, actions):
            continue

        # 4. Repair dangling wire endpoints (off-grid snaps, missing T-junctions, bridges, spurs)
        dangling_issues = [e for e in issues if e.code == "dangling_wire" and e.location is not None]
        unconnected_pins: List[Tuple[str, Tuple[float, float]]] = []
        for e in issues:
            if e.code == "unconnected_input" and e.entities and e.location is not None:
                unconnected_pins.append((e.entities[0], e.location))

        for d_issue in dangling_issues:
            pt = d_issue.location
            assert pt is not None
            w_idx = int(d_issue.entities[0].split(":")[1]) if d_issue.entities else -1
            if not (0 <= w_idx < len(sch.wires)):
                continue

            best_trial: Optional[Schematic] = None
            best_count = len(sch.erc_errors())
            best_msg = ""

            # 4a. Snap/bridge to nearby unconnected pin (<= 4.0 mm)
            for pin_tag, pin_xy in sorted(unconnected_pins, key=lambda item: _dist(pt, item[1])):
                if _dist(pt, pin_xy) > 4.5:
                    continue
                trial = sch.clone()
                w = trial.wires[w_idx]
                # If nearly collinear with the wire, snap the endpoint directly; else add L-bridge
                if (w.is_horizontal and abs(pin_xy[1] - pt[1]) <= 0.6) or (
                    w.is_vertical and abs(pin_xy[0] - pt[0]) <= 0.6
                ):
                    if _dist(w.point_A, pt) <= CONNECT_TOL_MM:
                        w.point_A = pin_xy
                    else:
                        w.point_B = pin_xy
                else:
                    _add_manhattan_bridge(trial, pt, pin_xy)
                t_count = len(trial.erc_errors())
                if t_count < best_count and not _has_critical_short_or_conflict(trial):
                    best_count = t_count
                    best_trial = trial
                    best_msg = f"Snapped dangling wire WIRE:{w_idx} endpoint {pt} -> pin {pin_tag} {pin_xy}"
                    break

            # 4b. Missing T-junction onto interior of another wire (<= 1.0 mm)
            if best_trial is None:
                for o_idx, ow in enumerate(sch.wires):
                    if o_idx == w_idx:
                        continue
                    proj, d_proj = _project_point_to_segment(pt, ow)
                    if d_proj <= 1.2 and _point_strictly_interior_on_segment(proj, ow.point_A, ow.point_B):
                        trial = sch.clone()
                        tw = trial.wires[w_idx]
                        if _dist(tw.point_A, pt) <= CONNECT_TOL_MM:
                            tw.point_A = proj
                        else:
                            tw.point_B = proj
                        trial.add_junction(proj)
                        t_count = len(trial.erc_errors())
                        if t_count < best_count and not _has_critical_short_or_conflict(trial):
                            best_count = t_count
                            best_trial = trial
                            best_msg = f"Inserted missing T-junction at {proj} (WIRE:{w_idx} -> WIRE:{o_idx})"
                            break

            # 4c. Bridge to another dangling wire endpoint (<= 4.0 mm)
            if best_trial is None:
                for other_d in dangling_issues:
                    if other_d is d_issue or other_d.location is None:
                        continue
                    opt = other_d.location
                    if _dist(pt, opt) <= 4.5:
                        trial = sch.clone()
                        _add_manhattan_bridge(trial, pt, opt)
                        t_count = len(trial.erc_errors())
                        if t_count < best_count and not _has_critical_short_or_conflict(trial):
                            best_count = t_count
                            best_trial = trial
                            best_msg = f"Bridged broken wire gap {pt} <-> {opt}"
                            break

            # 4d. Prune tiny stray spur (< 1.5 mm)
            if best_trial is None and sch.wires[w_idx].length < 1.5:
                trial = sch.clone()
                trial.wires.pop(w_idx)
                t_count = len(trial.erc_errors())
                if t_count < best_count:
                    best_count = t_count
                    best_trial = trial
                    best_msg = f"Pruned stray short wire spur WIRE:{w_idx}"

            if best_trial is not None:
                sch = best_trial
                actions.append(best_msg)
                progressed = True
                break

        if progressed:
            continue

        # 5. Reconnect any remaining floating pin to closest compatible wire interior/endpoint
        if unconnected_pins:
            for pin_tag, pin_xy in unconnected_pins:
                best_trial = None
                best_count = len(sch.erc_errors())
                best_msg = ""
                # Try nearest wire segment projection within 3.5 mm
                ranked_wires = sorted(
                    enumerate(sch.wires),
                    key=lambda item: _project_point_to_segment(pin_xy, item[1])[1],
                )
                for o_idx, ow in ranked_wires[:4]:
                    proj, d_proj = _project_point_to_segment(pin_xy, ow)
                    if d_proj > 3.5:
                        continue
                    trial = sch.clone()
                    _add_manhattan_bridge(trial, pin_xy, proj)
                    if _point_strictly_interior_on_segment(proj, ow.point_A, ow.point_B):
                        trial.add_junction(proj)
                    t_count = len(trial.erc_errors())
                    if t_count < best_count and not _has_critical_short_or_conflict(trial):
                        best_count = t_count
                        best_trial = trial
                        best_msg = f"Reconnected floating pin {pin_tag} to WIRE:{o_idx} at {proj}"
                        break
                if best_trial is not None:
                    sch = best_trial
                    actions.append(best_msg)
                    progressed = True
                    break

        if not progressed:
            break

    return sch, actions


# ----------------------------------------------------------------------
# Public Neuro-Symbolic CV Reconstructor Entrypoints
# ----------------------------------------------------------------------
class CVSchematicReconstructor:
    """Pixel-level CV Manhattan Wire & Junction-Dot vs Crossing Tracer + ERC Repair."""

    def reconstruct(
        self,
        image: Union[Image.Image, str, bytes, io.BytesIO],
        transform: RenderTransform,
        detected_symbols: Sequence[DetectedSymbol],
        detected_labels: Sequence[DetectedLabel] = (),
        title: str = "CV Reconstructed Schematic",
        enable_erc_repair: bool = True,
    ) -> CVTraceReport:
        """Reconstruct a verifiable Schematic purely from a rendered PNG + symbol/label boxes."""
        rgb = _load_rgb_array(image)
        wire_mask, _ = extract_wire_mask(
            rgb,
            transform,
            detected_symbols=detected_symbols,
            detected_labels=detected_labels,
        )
        wire_width_px = estimate_wire_width_px(wire_mask)
        raw_juncs_mm, dot_mask = detect_junction_dots(wire_mask, transform, wire_width_px)

        # Build initial schematic with detected symbols & labels
        sch = Schematic(title=title)
        pin_points: List[Tuple[float, float]] = []
        for ds in detected_symbols:
            sym = sch.add_symbol(
                reference=ds.reference,
                name=ds.name,
                position=ds.position,
                value=ds.value,
                rotation=ds.rotation,
            )
            pin_points.extend(sym.all_pin_locations().values())

        label_points: List[Tuple[float, float]] = []
        for dl in detected_labels:
            sch.add_label(dl.text, dl.position)
            label_points.append(dl.position)

        wires, snapped_juncs, crossings, n_h, n_v = _trace_segments_and_topology(
            wire_mask=wire_mask,
            dot_mask=dot_mask,
            raw_junctions_mm=raw_juncs_mm,
            transform=transform,
            wire_width_px=wire_width_px,
            pin_points=pin_points,
            label_points=label_points,
        )

        for w in wires:
            sch.add_wire(w.point_A, w.point_B)
        for jp in snapped_juncs:
            sch.add_junction(jp)

        erc_before = len(sch.erc_errors())
        repair_actions: List[str] = []
        if enable_erc_repair and erc_before > 0:
            sch, repair_actions = closed_loop_erc_repair(sch)
        erc_after = len(sch.erc_errors())

        return CVTraceReport(
            schematic=sch,
            detected_junctions_mm=snapped_juncs,
            detected_crossings_mm=crossings,
            traced_horizontal_count=n_h,
            traced_vertical_count=n_v,
            wire_pixel_count=int(wire_mask.sum()),
            estimated_wire_width_px=round(wire_width_px, 2),
            erc_errors_before_repair=erc_before,
            erc_errors_after_repair=erc_after,
            repair_actions=repair_actions,
        )


def naive_pixel_cc_reconstruct(
    image: Union[Image.Image, str, bytes, io.BytesIO],
    transform: RenderTransform,
    detected_symbols: Sequence[DetectedSymbol],
    detected_labels: Sequence[DetectedLabel] = (),
    title: str = "Naive Pixel-CC Schematic",
) -> Schematic:
    """Ablation baseline: naive `scipy.ndimage.label` pixel connected-components tracer.

    Demonstrates why distinguishing 4-way non-connecting orthogonal crossings from
    filled junction dots is critical: naive connected components merges crossing
    wires into a single electrical net, shorting power rails and corrupting netlists.
    """
    rgb = _load_rgb_array(image)
    wire_mask, _ = extract_wire_mask(
        rgb,
        transform,
        detected_symbols=detected_symbols,
        detected_labels=detected_labels,
    )
    # 8-connectivity connected components over all wire pixels (blind to crossings!)
    labeled, _ = ndimage.label(wire_mask, structure=np.ones((3, 3), dtype=int))
    h_px, w_px = wire_mask.shape

    sch = Schematic(title=title)
    comp_to_pins: Dict[int, List[Tuple[float, float]]] = {}

    for ds in detected_symbols:
        sym = sch.add_symbol(ds.reference, ds.name, ds.position, ds.value, ds.rotation)
        for pxy in sym.all_pin_locations().values():
            px, py = transform.mm_to_px(pxy)
            cx, cy = int(round(px)), int(round(py))
            y0, y1 = max(0, cy - 4), min(h_px, cy + 5)
            x0, x1 = max(0, cx - 4), min(w_px, cx + 5)
            patch = labeled[y0:y1, x0:x1]
            nz = patch[patch > 0]
            if nz.size > 0:
                cid = int(np.bincount(nz).argmax())
                comp_to_pins.setdefault(cid, []).append(pxy)

    for dl in detected_labels:
        sch.add_label(dl.text, dl.position)

    # Wire every pin in each merged connected component together via a star hub
    for pts in comp_to_pins.values():
        if len(pts) < 2:
            continue
        hub = pts[0]
        for target in pts[1:]:
            _add_manhattan_bridge(sch, hub, target)
        if len(pts) >= 3:
            sch.add_junction(hub)

    return sch
