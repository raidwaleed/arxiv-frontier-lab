"""SCHetch PCB Schematic Construction API, KiCad exporter, PIL renderer, ERC, and metrics.

Implements the verifiable schematic construction API, symbol equivalence registry,
KiCad `.kicad_sch` S-expression exporter, PIL PNG schematic renderer, Electrical
Rules Checker (ERC), and the four SCHetch evaluation metrics (SA, VC, SV, NA)
from arXiv:2612.19037 ("SCHetch: Benchmarking VLMs for Verifiable PCB Schematic
Reconstruction from Images").
"""

from __future__ import annotations

import io
import math
import uuid
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple, Union

from PIL import Image, ImageDraw, ImageFont

# Coordinate tolerances (millimeters, top-left origin, +x right, +y down)
SPATIAL_OVERLAP_TOL_MM: float = 0.01
CONNECT_TOL_MM: float = 0.05
GRID_PITCH_MM: float = 1.27


@dataclass(frozen=True)
class PinSpec:
    """Pin specification in symbol-local coordinates (mm)."""

    number: str
    name: str
    offset: Tuple[float, float]
    electrical_type: str  # passive, input, output, power_in, power_out, bidirectional


@dataclass(frozen=True)
class SymbolSpec:
    """Standard schematic symbol definition with exact pin offsets & local body bbox."""

    canonical_name: str
    prefix: str
    pins: Tuple[PinSpec, ...]
    bbox_local: Tuple[float, float, float, float]  # (min_x, min_y, max_x, max_y)
    kind: str  # resistor, capacitor, led, diode, opamp, regulator, sensor, mcu, connector, power_vcc, power_gnd
    is_power: bool = False
    default_rail: Optional[str] = None
    aliases: Tuple[str, ...] = ()


def _build_symbol_library() -> Tuple[Dict[str, SymbolSpec], Dict[str, str]]:
    """Construct the standard PCB schematic symbol library and alias equivalence map."""
    specs: List[SymbolSpec] = [
        SymbolSpec(
            canonical_name="Device:R",
            prefix="R",
            pins=(
                PinSpec("1", "~", (0.0, -3.81), "passive"),
                PinSpec("2", "~", (0.0, 3.81), "passive"),
            ),
            bbox_local=(-1.27, -2.54, 1.27, 2.54),
            kind="resistor",
            aliases=(
                "Device:R_US",
                "Device:R_Small",
                "Device:R_Small_US",
                "R",
                "R_US",
                "Resistor",
            ),
        ),
        SymbolSpec(
            canonical_name="Device:C",
            prefix="C",
            pins=(
                PinSpec("1", "~", (0.0, -3.81), "passive"),
                PinSpec("2", "~", (0.0, 3.81), "passive"),
            ),
            bbox_local=(-2.032, -2.54, 2.032, 2.54),
            kind="capacitor",
            aliases=(
                "Device:C_Small",
                "Device:C_Polarized",
                "Device:C_Polarized_US",
                "Device:CP",
                "C",
                "Capacitor",
            ),
        ),
        SymbolSpec(
            canonical_name="Device:LED",
            prefix="D",
            pins=(
                PinSpec("2", "A", (-3.81, 0.0), "passive"),
                PinSpec("1", "K", (3.81, 0.0), "passive"),
            ),
            bbox_local=(-1.905, -1.905, 1.905, 1.905),
            kind="led",
            aliases=("Device:LED_Small", "LED"),
        ),
        SymbolSpec(
            canonical_name="Device:D",
            prefix="D",
            pins=(
                PinSpec("2", "A", (-3.81, 0.0), "passive"),
                PinSpec("1", "K", (3.81, 0.0), "passive"),
            ),
            bbox_local=(-1.905, -1.905, 1.905, 1.905),
            kind="diode",
            aliases=("Device:D_Small", "Device:D_Schottky", "D", "Diode"),
        ),
        SymbolSpec(
            canonical_name="Amplifier_Operational:LM358",
            prefix="U",
            pins=(
                PinSpec("3", "+", (-7.62, -2.54), "input"),
                PinSpec("2", "-", (-7.62, 2.54), "input"),
                PinSpec("1", "OUT", (7.62, 0.0), "output"),
                PinSpec("8", "V+", (0.0, -7.62), "power_in"),
                PinSpec("4", "V-", (0.0, 7.62), "power_in"),
            ),
            bbox_local=(-5.08, -5.08, 5.08, 5.08),
            kind="opamp",
            aliases=(
                "Amplifier_Operational:TL072",
                "Amplifier_Operational:MCP6002",
                "Amplifier_Operational:OpAmp",
                "LM358",
                "TL072",
                "OpAmp",
            ),
        ),
        SymbolSpec(
            canonical_name="Regulator_Linear:AMS1117-3.3",
            prefix="U",
            pins=(
                PinSpec("3", "VI", (-7.62, 0.0), "power_in"),
                PinSpec("2", "VO", (7.62, 0.0), "power_out"),
                PinSpec("1", "GND", (0.0, 6.35), "power_in"),
            ),
            bbox_local=(-5.08, -3.81, 5.08, 3.81),
            kind="regulator",
            aliases=(
                "Regulator_Linear:AP2112K-3.3",
                "Regulator_Linear:LM7805",
                "Regulator_Linear:LDO",
                "AMS1117-3.3",
                "AMS1117",
                "LDO",
            ),
        ),
        SymbolSpec(
            canonical_name="Sensor:DualRail",
            prefix="U",
            pins=(
                PinSpec("1", "VDD", (-8.89, -3.81), "power_in"),
                PinSpec("2", "V33", (-8.89, 0.0), "power_in"),
                PinSpec("3", "GND", (-8.89, 3.81), "power_in"),
                PinSpec("4", "OUT", (8.89, -2.54), "output"),
                PinSpec("5", "EN", (8.89, 2.54), "input"),
            ),
            bbox_local=(-6.35, -6.35, 6.35, 6.35),
            kind="sensor",
            aliases=(
                "Sensor:TMP117",
                "Sensor:AnalogSensor",
                "DualRailSensor",
                "SensorBlock",
            ),
        ),
        SymbolSpec(
            canonical_name="MCU_Generic:MCU_5Pin",
            prefix="U",
            pins=(
                PinSpec("1", "VCC", (-8.89, -3.81), "power_in"),
                PinSpec("2", "IN", (-8.89, 0.0), "input"),
                PinSpec("3", "GND", (-8.89, 3.81), "power_in"),
                PinSpec("4", "OUT", (8.89, -2.54), "output"),
                PinSpec("5", "SDA", (8.89, 2.54), "bidirectional"),
            ),
            bbox_local=(-6.35, -6.35, 6.35, 6.35),
            kind="mcu",
            aliases=(
                "MCU_Microchip:ATtiny85",
                "MCU_ST:STM32_Simple",
                "IC:MCU",
                "MCU",
            ),
        ),
        SymbolSpec(
            canonical_name="Connector:Conn_01x02",
            prefix="J",
            pins=(
                PinSpec("1", "Pin_1", (5.08, -1.27), "passive"),
                PinSpec("2", "Pin_2", (5.08, 1.27), "passive"),
            ),
            bbox_local=(-2.54, -3.175, 2.54, 3.175),
            kind="connector",
            aliases=(
                "Connector_Generic:Conn_01x02",
                "Conn_01x02",
                "Header_2P",
            ),
        ),
        SymbolSpec(
            canonical_name="power:VCC",
            prefix="#PWR",
            pins=(PinSpec("1", "VCC", (0.0, 0.0), "power_out"),),
            bbox_local=(-1.905, -3.81, 1.905, -0.5),
            kind="power_vcc",
            is_power=True,
            default_rail="VCC",
            aliases=("power:+5V", "power:VDD", "VCC", "+5V", "VDD"),
        ),
        SymbolSpec(
            canonical_name="power:+3V3",
            prefix="#PWR",
            pins=(PinSpec("1", "+3V3", (0.0, 0.0), "power_out"),),
            bbox_local=(-1.905, -3.81, 1.905, -0.5),
            kind="power_vcc",
            is_power=True,
            default_rail="+3V3",
            aliases=("power:+3.3V", "+3V3", "+3.3V", "3V3"),
        ),
        SymbolSpec(
            canonical_name="power:GND",
            prefix="#PWR",
            pins=(PinSpec("1", "GND", (0.0, 0.0), "power_out"),),
            bbox_local=(-1.905, 0.5, 1.905, 3.81),
            kind="power_gnd",
            is_power=True,
            default_rail="GND",
            aliases=("power:GNDA", "power:DGND", "GND", "GNDA", "DGND"),
        ),
    ]

    library: Dict[str, SymbolSpec] = {}
    alias_to_canonical: Dict[str, str] = {}
    for spec in specs:
        library[spec.canonical_name] = spec
        alias_to_canonical[spec.canonical_name] = spec.canonical_name
        alias_to_canonical[spec.canonical_name.lower()] = spec.canonical_name
        for alias in spec.aliases:
            alias_to_canonical[alias] = spec.canonical_name
            alias_to_canonical[alias.lower()] = spec.canonical_name
    return library, alias_to_canonical


SYMBOL_LIBRARY, SYMBOL_ALIAS_REGISTRY = _build_symbol_library()


def canonicalize_symbol_name(name: str) -> str:
    """Resolve a symbol name or alias to its canonical library identifier."""
    if name in SYMBOL_ALIAS_REGISTRY:
        return SYMBOL_ALIAS_REGISTRY[name]
    low = name.strip().lower()
    if low in SYMBOL_ALIAS_REGISTRY:
        return SYMBOL_ALIAS_REGISTRY[low]
    return name.strip()


def get_symbol_spec(name: str) -> SymbolSpec:
    """Return the SymbolSpec for a canonical name or alias."""
    canon = canonicalize_symbol_name(name)
    if canon not in SYMBOL_LIBRARY:
        raise ValueError(f"Unknown schematic symbol: {name!r}")
    return SYMBOL_LIBRARY[canon]


def rotate_offset(dx: float, dy: float, rotation_deg: float) -> Tuple[float, float]:
    """Rotate a local offset (dx, dy) clockwise in top-left screen coordinates."""
    angle = rotation_deg % 360.0
    if abs(angle) < 1e-6:
        return (dx, dy)
    if abs(angle - 90.0) < 1e-6:
        return (-dy, dx)
    if abs(angle - 180.0) < 1e-6:
        return (-dx, -dy)
    if abs(angle - 270.0) < 1e-6:
        return (dy, -dx)
    rad = math.radians(angle)
    c = math.cos(rad)
    s = math.sin(rad)
    return (dx * c - dy * s, dx * s + dy * c)


@dataclass
class SymbolInstance:
    """A placed schematic symbol instance."""

    reference: str
    name: str  # original requested name (may be alias)
    canonical_name: str
    position: Tuple[float, float]
    value: str
    rotation: float = 0.0

    @property
    def spec(self) -> SymbolSpec:
        return SYMBOL_LIBRARY[self.canonical_name]

    def pin_location(self, pin_number: Union[str, int]) -> Tuple[float, float]:
        pin_key = str(pin_number)
        for p in self.spec.pins:
            if p.number == pin_key or p.name == pin_key:
                rx, ry = rotate_offset(p.offset[0], p.offset[1], self.rotation)
                return (round(self.position[0] + rx, 4), round(self.position[1] + ry, 4))
        raise KeyError(
            f"Pin {pin_number!r} not found on symbol {self.reference} ({self.canonical_name})"
        )

    def all_pin_locations(self) -> Dict[str, Tuple[float, float]]:
        return {p.number: self.pin_location(p.number) for p in self.spec.pins}

    def world_bbox(self) -> Tuple[float, float, float, float]:
        x0, y0, x1, y1 = self.spec.bbox_local
        corners = [
            rotate_offset(x0, y0, self.rotation),
            rotate_offset(x0, y1, self.rotation),
            rotate_offset(x1, y0, self.rotation),
            rotate_offset(x1, y1, self.rotation),
        ]
        xs = [self.position[0] + cx for cx, _ in corners]
        ys = [self.position[1] + cy for _, cy in corners]
        return (min(xs), min(ys), max(xs), max(ys))

    def power_rail_name(self) -> Optional[str]:
        if not self.spec.is_power:
            return None
        val = (self.value or "").strip().upper()
        if val in ("VCC", "+5V", "VDD", "5V"):
            return "VCC"
        if val in ("+3V3", "+3.3V", "3V3", "3.3V"):
            return "+3V3"
        if val in ("GND", "GNDA", "DGND", "0V"):
            return "GND"
        return self.spec.default_rail or (val or "VCC")


@dataclass
class WireSegment:
    """A schematic wire segment connecting point_A to point_B (mm)."""

    point_A: Tuple[float, float]
    point_B: Tuple[float, float]

    @property
    def length(self) -> float:
        return math.hypot(
            self.point_B[0] - self.point_A[0], self.point_B[1] - self.point_A[1]
        )

    @property
    def is_horizontal(self) -> bool:
        return abs(self.point_A[1] - self.point_B[1]) <= CONNECT_TOL_MM and self.length > CONNECT_TOL_MM

    @property
    def is_vertical(self) -> bool:
        return abs(self.point_A[0] - self.point_B[0]) <= CONNECT_TOL_MM and self.length > CONNECT_TOL_MM

    def bbox(self) -> Tuple[float, float, float, float]:
        return (
            min(self.point_A[0], self.point_B[0]),
            min(self.point_A[1], self.point_B[1]),
            max(self.point_A[0], self.point_B[0]),
            max(self.point_A[1], self.point_B[1]),
        )


@dataclass
class NetLabel:
    """A schematic net label anchored at position (mm)."""

    text: str
    position: Tuple[float, float]

    def world_bbox(self) -> Tuple[float, float, float, float]:
        # Drawn strictly above the anchor wire so valid labels don't collide with wires/bodies
        width = max(2.54, len(self.text) * 1.15)
        height = 1.60
        x, y = self.position
        return (x, y - 0.30 - height, x + width, y - 0.30)


@dataclass
class Junction:
    """An explicit KiCad wire junction dot at point (mm)."""

    point: Tuple[float, float]


@dataclass(frozen=True)
class ERCIssue:
    """An Electrical Rules Checker finding."""

    code: str  # power_short, unconnected_input, output_conflict, dangling_wire, spatial_overlap
    severity: str  # error | warning
    message: str
    location: Optional[Tuple[float, float]] = None
    entities: Tuple[str, ...] = ()


@dataclass(frozen=True)
class RenderTransform:
    """Affine mapping between schematic mm coordinates and rendered PNG pixels."""

    origin_x_mm: float
    origin_y_mm: float
    px_per_mm: float
    width_px: int
    height_px: int

    def mm_to_px(self, pt: Tuple[float, float]) -> Tuple[float, float]:
        return (
            (pt[0] - self.origin_x_mm) * self.px_per_mm,
            (pt[1] - self.origin_y_mm) * self.px_per_mm,
        )

    def px_to_mm(self, pt: Tuple[float, float]) -> Tuple[float, float]:
        return (
            self.origin_x_mm + pt[0] / self.px_per_mm,
            self.origin_y_mm + pt[1] / self.px_per_mm,
        )


def _dist(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _point_on_segment(
    pt: Tuple[float, float],
    a: Tuple[float, float],
    b: Tuple[float, float],
    tol: float = CONNECT_TOL_MM,
) -> bool:
    """Return True if pt lies on closed segment a-b within tol mm."""
    vx = b[0] - a[0]
    vy = b[1] - a[1]
    seg_len_sq = vx * vx + vy * vy
    if seg_len_sq < 1e-12:
        return _dist(pt, a) <= tol
    t = ((pt[0] - a[0]) * vx + (pt[1] - a[1]) * vy) / seg_len_sq
    if t < -tol / math.sqrt(seg_len_sq) or t > 1.0 + tol / math.sqrt(seg_len_sq):
        return False
    t_clamped = max(0.0, min(1.0, t))
    proj = (a[0] + t_clamped * vx, a[1] + t_clamped * vy)
    return _dist(pt, proj) <= tol


def _point_strictly_interior_on_segment(
    pt: Tuple[float, float],
    a: Tuple[float, float],
    b: Tuple[float, float],
    tol: float = CONNECT_TOL_MM,
) -> bool:
    if not _point_on_segment(pt, a, b, tol=tol):
        return False
    return _dist(pt, a) > tol and _dist(pt, b) > tol


def _bbox_overlap_area_axes(
    b1: Tuple[float, float, float, float],
    b2: Tuple[float, float, float, float],
) -> Tuple[float, float]:
    ox = min(b1[2], b2[2]) - max(b1[0], b2[0])
    oy = min(b1[3], b2[3]) - max(b1[1], b2[1])
    return (ox, oy)


def _segment_intersects_bbox(
    seg: WireSegment,
    box: Tuple[float, float, float, float],
    tol: float = SPATIAL_OVERLAP_TOL_MM,
) -> bool:
    """Check if an axis-aligned (or general) wire segment intrudes into a symbol body bbox by > tol."""
    # Shrink bbox by tol on all sides so touching the boundary is never a violation
    x0, y0, x1, y1 = box[0] + tol, box[1] + tol, box[2] - tol, box[3] - tol
    if x0 >= x1 or y0 >= y1:
        return False
    ax, ay = seg.point_A
    bx, by = seg.point_B
    # Liang-Barsky segment-box intersection
    dx = bx - ax
    dy = by - ay
    t0, t1 = 0.0, 1.0
    for p, q in (
        (-dx, ax - x0),
        (dx, x1 - ax),
        (-dy, ay - y0),
        (dy, y1 - ay),
    ):
        if abs(p) < 1e-12:
            if q < 0.0:
                return False
        else:
            r = q / p
            if p < 0.0:
                if r > t1:
                    return False
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return False
                if r < t1:
                    t1 = r
    # True intrusion requires positive segment length inside the shrunk box
    intrusion_len = max(0.0, t1 - t0) * seg.length
    return intrusion_len > tol


class _UnionFind:
    def __init__(self) -> None:
        self.parent: Dict[str, str] = {}

    def add(self, x: str) -> None:
        if x not in self.parent:
            self.parent[x] = x

    def find(self, x: str) -> str:
        self.add(x)
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            nxt = self.parent[x]
            self.parent[x] = root
            x = nxt
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


class Schematic:
    """SCHetch Verifiable PCB Schematic Construction API (§3.3)."""

    def __init__(self, title: str = "SCHetch Schematic") -> None:
        self.title: str = title
        self.symbols: Dict[str, SymbolInstance] = {}
        self.symbol_order: List[str] = []
        self.wires: List[WireSegment] = []
        self.labels: List[NetLabel] = []
        self.junctions: List[Junction] = []

    # ------------------------------------------------------------------
    # Exact SCHetch Construction API (§3.3)
    # ------------------------------------------------------------------
    def add_symbol(
        self,
        reference: str,
        name: str,
        position: Tuple[float, float],
        value: str = "",
        rotation: float = 0.0,
    ) -> SymbolInstance:
        """Place a library symbol at mm coordinates (top-left origin)."""
        if reference in self.symbols:
            raise ValueError(f"Duplicate symbol reference: {reference!r}")
        spec = get_symbol_spec(name)
        val = value if value else (spec.default_rail or spec.canonical_name.split(":")[-1])
        inst = SymbolInstance(
            reference=reference,
            name=name,
            canonical_name=spec.canonical_name,
            position=(round(float(position[0]), 4), round(float(position[1]), 4)),
            value=val,
            rotation=float(rotation) % 360.0,
        )
        self.symbols[reference] = inst
        self.symbol_order.append(reference)
        return inst

    def get_pin_location(
        self, reference: str, pin_number: Union[str, int]
    ) -> Tuple[float, float]:
        """Return exact world (x, y) mm location of a placed symbol's pin."""
        if reference not in self.symbols:
            raise KeyError(f"Unknown symbol reference: {reference!r}")
        return self.symbols[reference].pin_location(pin_number)

    def add_wire(
        self, point_A: Tuple[float, float], point_B: Tuple[float, float]
    ) -> WireSegment:
        """Add a wire segment between mm coordinates point_A and point_B."""
        pa = (round(float(point_A[0]), 4), round(float(point_A[1]), 4))
        pb = (round(float(point_B[0]), 4), round(float(point_B[1]), 4))
        seg = WireSegment(point_A=pa, point_B=pb)
        self.wires.append(seg)
        return seg

    def add_label(self, text: str, position: Tuple[float, float]) -> NetLabel:
        """Place a net label at mm coordinate position."""
        lbl = NetLabel(
            text=str(text).strip(),
            position=(round(float(position[0]), 4), round(float(position[1]), 4)),
        )
        self.labels.append(lbl)
        return lbl

    def add_junction(self, point: Tuple[float, float]) -> Junction:
        """Place an explicit electrical junction dot at mm coordinate point."""
        pt = (round(float(point[0]), 4), round(float(point[1]), 4))
        for existing in self.junctions:
            if _dist(existing.point, pt) <= CONNECT_TOL_MM:
                return existing
        junc = Junction(point=pt)
        self.junctions.append(junc)
        return junc

    def clone(self) -> "Schematic":
        """Create an independent deep copy of the schematic."""
        copy = Schematic(title=self.title)
        for ref in self.symbol_order:
            s = self.symbols[ref]
            copy.add_symbol(s.reference, s.name, s.position, s.value, s.rotation)
        for w in self.wires:
            copy.add_wire(w.point_A, w.point_B)
        for lbl in self.labels:
            copy.add_label(lbl.text, lbl.position)
        for j in self.junctions:
            copy.add_junction(j.point)
        return copy

    # ------------------------------------------------------------------
    # Connectivity Graph & Netlist Extraction (KiCad Semantics)
    # ------------------------------------------------------------------
    def _build_connectivity(self) -> Tuple[_UnionFind, Dict[str, Tuple[SymbolInstance, PinSpec]]]:
        """Build exact KiCad electrical connectivity graph.

        Rules:
          - Two wires connect if they share an endpoint (<= CONNECT_TOL_MM) OR
            both pass through an explicit Junction dot.
          - Two orthogonal wires crossing in their interiors WITHOUT a Junction
            dot do NOT connect!
          - A symbol pin connects to a wire if it meets a wire endpoint OR lies
            on the wire at an explicit Junction dot.
          - Two pins placed at the exact same coordinate connect directly.
          - Net labels attach to any wire or pin they touch; all labels sharing
            identical text merge into the same electrical net.
          - Global power symbols (e.g. multiple GND or VCC flags) share their
            canonical power rail net.
        """
        uf = _UnionFind()
        pin_meta: Dict[str, Tuple[SymbolInstance, PinSpec]] = {}
        pin_coords: Dict[str, Tuple[float, float]] = {}

        for ref in self.symbol_order:
            sym = self.symbols[ref]
            for pspec in sym.spec.pins:
                pid = f"PIN:{ref}:{pspec.number}"
                uf.add(pid)
                pin_meta[pid] = (sym, pspec)
                pin_coords[pid] = sym.pin_location(pspec.number)
                if sym.spec.is_power:
                    rail = sym.power_rail_name() or "VCC"
                    rail_id = f"PWR:{rail}"
                    uf.add(rail_id)
                    uf.union(pid, rail_id)

        # Direct pin-to-pin touch
        pin_ids = list(pin_coords.keys())
        for i in range(len(pin_ids)):
            for j in range(i + 1, len(pin_ids)):
                if _dist(pin_coords[pin_ids[i]], pin_coords[pin_ids[j]]) <= CONNECT_TOL_MM:
                    uf.union(pin_ids[i], pin_ids[j])

        # Wire nodes
        for idx, w in enumerate(self.wires):
            wid = f"WIRE:{idx}"
            uf.add(wid)

        # Wire-to-wire endpoint connections
        for i in range(len(self.wires)):
            wi = self.wires[i]
            pts_i = (wi.point_A, wi.point_B)
            for j in range(i + 1, len(self.wires)):
                wj = self.wires[j]
                pts_j = (wj.point_A, wj.point_B)
                if any(_dist(a, b) <= CONNECT_TOL_MM for a in pts_i for b in pts_j):
                    uf.union(f"WIRE:{i}", f"WIRE:{j}")

        # Explicit junction connections (merges ALL wires and pins passing through j.point)
        for j_idx, junc in enumerate(self.junctions):
            jid = f"JUNC:{j_idx}"
            uf.add(jid)
            for w_idx, w in enumerate(self.wires):
                if _point_on_segment(junc.point, w.point_A, w.point_B, tol=CONNECT_TOL_MM):
                    uf.union(jid, f"WIRE:{w_idx}")
            for pid, pxy in pin_coords.items():
                if _dist(junc.point, pxy) <= CONNECT_TOL_MM:
                    uf.union(jid, pid)

        # Pin-to-wire endpoint connections
        for pid, pxy in pin_coords.items():
            for w_idx, w in enumerate(self.wires):
                if (
                    _dist(pxy, w.point_A) <= CONNECT_TOL_MM
                    or _dist(pxy, w.point_B) <= CONNECT_TOL_MM
                ):
                    uf.union(pid, f"WIRE:{w_idx}")

        # NetLabel connections
        for lbl in self.labels:
            lid = f"LBL:{lbl.text}"
            uf.add(lid)
            for w_idx, w in enumerate(self.wires):
                if _point_on_segment(lbl.position, w.point_A, w.point_B, tol=CONNECT_TOL_MM):
                    uf.union(lid, f"WIRE:{w_idx}")
            for pid, pxy in pin_coords.items():
                if _dist(lbl.position, pxy) <= CONNECT_TOL_MM:
                    uf.union(lid, pid)

        return uf, pin_meta

    def extract_netlist(self) -> Set[FrozenSet[str]]:
        """Extract canonical pin-node netlist G = {N_1, ..., N_m}.

        Each net N_i is a frozenset of component pin nodes ("REF:PIN") and
        canonical power rail nodes ("PWR:VCC", "PWR:+3V3", "PWR:GND").
        Only non-trivial electrical nets (|N_i| >= 2) are included.
        """
        uf, pin_meta = self._build_connectivity()
        groups: Dict[str, Set[str]] = defaultdict(set)

        for pid, (sym, pspec) in pin_meta.items():
            root = uf.find(pid)
            if sym.spec.is_power:
                rail = sym.power_rail_name() or "VCC"
                groups[root].add(f"PWR:{rail}")
            else:
                groups[root].add(f"{sym.reference}:{pspec.number}")

        # Also track isolated single-pin external port labels if any
        for lbl in self.labels:
            root = uf.find(f"LBL:{lbl.text}")
            if root in groups and len(groups[root]) == 1:
                groups[root].add(f"PORT:{lbl.text}")

        return {frozenset(nodes) for nodes in groups.values() if len(nodes) >= 2}

    # ------------------------------------------------------------------
    # Spatial Overlap Check (> 0.01 mm) & Electrical Rules Checker (ERC)
    # ------------------------------------------------------------------
    def spatial_collisions(
        self, threshold_mm: float = SPATIAL_OVERLAP_TOL_MM
    ) -> List[Tuple[str, str, Tuple[float, float]]]:
        """Return list of colliding layout element pairs exceeding threshold_mm."""
        items: List[Tuple[str, Tuple[float, float, float, float]]] = []
        for ref in self.symbol_order:
            items.append((f"SYM:{ref}", self.symbols[ref].world_bbox()))
        for idx, lbl in enumerate(self.labels):
            items.append((f"LBL:{lbl.text}#{idx}", lbl.world_bbox()))

        collisions: List[Tuple[str, str, Tuple[float, float]]] = []
        n = len(items)
        for i in range(n):
            name_i, box_i = items[i]
            for j in range(i + 1, n):
                name_j, box_j = items[j]
                ox, oy = _bbox_overlap_area_axes(box_i, box_j)
                if ox > threshold_mm and oy > threshold_mm:
                    cx = 0.5 * (max(box_i[0], box_j[0]) + min(box_i[2], box_j[2]))
                    cy = 0.5 * (max(box_i[1], box_j[1]) + min(box_i[3], box_j[3]))
                    collisions.append((name_i, name_j, (round(cx, 3), round(cy, 3))))

        # Wire cutting strictly through a symbol body bbox
        for w_idx, w in enumerate(self.wires):
            for ref in self.symbol_order:
                sym = self.symbols[ref]
                if _segment_intersects_bbox(w, sym.world_bbox(), tol=threshold_mm):
                    mid = (
                        round(0.5 * (w.point_A[0] + w.point_B[0]), 3),
                        round(0.5 * (w.point_A[1] + w.point_B[1]), 3),
                    )
                    collisions.append((f"WIRE:{w_idx}", f"SYM:{ref}", mid))

        return collisions

    def run_erc(self) -> List[ERCIssue]:
        """Run full Electrical Rules Check (ERC).

        Detects:
          1. Shorted power rails (e.g., VCC shorted to GND or +3V3).
          2. Floating / unconnected input & power_in pins (and isolated passive pins).
          3. Multi-driver output conflicts (2+ outputs or IC power_outs on same net).
          4. Dangling wire endpoints (including T-endpoints missing an explicit junction).
          5. Spatial bounding-box overlaps > 0.01 mm.
        """
        issues: List[ERCIssue] = []
        uf, pin_meta = self._build_connectivity()

        # Group connected elements by net root
        net_pins: Dict[str, List[Tuple[SymbolInstance, PinSpec]]] = defaultdict(list)
        net_rails: Dict[str, Set[str]] = defaultdict(set)
        net_labels: Dict[str, Set[str]] = defaultdict(set)

        for pid, (sym, pspec) in pin_meta.items():
            root = uf.find(pid)
            net_pins[root].append((sym, pspec))
            if sym.spec.is_power:
                net_rails[root].add(sym.power_rail_name() or "VCC")

        for lbl in self.labels:
            root = uf.find(f"LBL:{lbl.text}")
            net_labels[root].add(lbl.text)

        # 1. Shorted power rails
        for root, rails in net_rails.items():
            if len(rails) >= 2:
                sorted_rails = tuple(sorted(rails))
                issues.append(
                    ERCIssue(
                        code="power_short",
                        severity="error",
                        message=f"Shorted power rails on single net: {' <-> '.join(sorted_rails)}",
                        entities=sorted_rails,
                    )
                )

        # 2. Floating / unconnected pins
        for pid, (sym, pspec) in pin_meta.items():
            if sym.spec.is_power:
                # Check if a power flag is not connected to any non-power component pin
                root = uf.find(pid)
                non_pwr = [s for s, _ in net_pins[root] if not s.spec.is_power]
                if not non_pwr and not net_labels[root]:
                    issues.append(
                        ERCIssue(
                            code="unconnected_power",
                            severity="warning",
                            message=f"Power symbol {sym.reference} ({sym.value}) has no component load",
                            location=sym.pin_location(pspec.number),
                            entities=(f"{sym.reference}:{pspec.number}",),
                        )
                    )
                continue

            root = uf.find(pid)
            other_pins = [
                (s, p)
                for s, p in net_pins[root]
                if not (s.reference == sym.reference and p.number == pspec.number)
            ]
            has_external_label = bool(net_labels[root])
            if not other_pins and not has_external_label:
                if pspec.electrical_type in ("input", "power_in", "passive", "bidirectional"):
                    issues.append(
                        ERCIssue(
                            code="unconnected_input",
                            severity="error",
                            message=(
                                f"Floating/unconnected {pspec.electrical_type} pin "
                                f"{sym.reference}:{pspec.number} ({pspec.name})"
                            ),
                            location=sym.pin_location(pspec.number),
                            entities=(f"{sym.reference}:{pspec.number}",),
                        )
                    )
                else:
                    issues.append(
                        ERCIssue(
                            code="unconnected_output",
                            severity="warning",
                            message=f"Unconnected output pin {sym.reference}:{pspec.number} ({pspec.name})",
                            location=sym.pin_location(pspec.number),
                            entities=(f"{sym.reference}:{pspec.number}",),
                        )
                    )

        # 3. Multi-driver output conflicts
        for root, members in net_pins.items():
            signal_outputs = [
                f"{s.reference}:{p.number}"
                for s, p in members
                if p.electrical_type == "output"
            ]
            ic_power_outs = [
                f"{s.reference}:{p.number}"
                for s, p in members
                if p.electrical_type == "power_out" and not s.spec.is_power
            ]
            if len(signal_outputs) >= 2:
                issues.append(
                    ERCIssue(
                        code="output_conflict",
                        severity="error",
                        message=f"Multi-driver output conflict: {', '.join(sorted(signal_outputs))}",
                        entities=tuple(sorted(signal_outputs)),
                    )
                )
            if len(ic_power_outs) >= 2:
                issues.append(
                    ERCIssue(
                        code="output_conflict",
                        severity="error",
                        message=f"Multiple IC power outputs driving same net: {', '.join(sorted(ic_power_outs))}",
                        entities=tuple(sorted(ic_power_outs)),
                    )
                )
            if signal_outputs and (ic_power_outs or net_rails[root]):
                drivers = sorted(signal_outputs + ic_power_outs + [f"PWR:{r}" for r in net_rails[root]])
                issues.append(
                    ERCIssue(
                        code="output_conflict",
                        severity="error",
                        message=f"Signal output shorted to power rail/output: {', '.join(drivers)}",
                        entities=tuple(drivers),
                    )
                )

        # 4. Dangling wire endpoints
        all_pin_pts = [
            sym.pin_location(p.number)
            for ref in self.symbol_order
            for sym in (self.symbols[ref],)
            for p in sym.spec.pins
        ]
        all_junc_pts = [j.point for j in self.junctions]
        all_label_pts = [lbl.position for lbl in self.labels]

        for w_idx, w in enumerate(self.wires):
            if w.length <= CONNECT_TOL_MM:
                issues.append(
                    ERCIssue(
                        code="dangling_wire",
                        severity="error",
                        message=f"Degenerate zero-length wire WIRE:{w_idx}",
                        location=w.point_A,
                        entities=(f"WIRE:{w_idx}",),
                    )
                )
                continue
            for end_name, pt in (("A", w.point_A), ("B", w.point_B)):
                attached_pin = any(_dist(pt, pp) <= CONNECT_TOL_MM for pp in all_pin_pts)
                attached_junc = any(_dist(pt, jp) <= CONNECT_TOL_MM for jp in all_junc_pts)
                attached_label = any(_dist(pt, lp) <= CONNECT_TOL_MM for lp in all_label_pts)
                attached_other_end = any(
                    (
                        _dist(pt, ow.point_A) <= CONNECT_TOL_MM
                        or _dist(pt, ow.point_B) <= CONNECT_TOL_MM
                    )
                    for o_idx, ow in enumerate(self.wires)
                    if o_idx != w_idx
                )
                if not (attached_pin or attached_junc or attached_label or attached_other_end):
                    # Check if it's an un-junctioned T-endpoint on another wire
                    on_other_interior = any(
                        _point_strictly_interior_on_segment(pt, ow.point_A, ow.point_B)
                        for o_idx, ow in enumerate(self.wires)
                        if o_idx != w_idx
                    )
                    reason = (
                        "T-junction wire endpoint missing explicit junction dot"
                        if on_other_interior
                        else "Dangling unconnected wire endpoint"
                    )
                    issues.append(
                        ERCIssue(
                            code="dangling_wire",
                            severity="error",
                            message=f"{reason} at WIRE:{w_idx}.{end_name} {pt}",
                            location=pt,
                            entities=(f"WIRE:{w_idx}",),
                        )
                    )

        # 5. Spatial overlaps > 0.01 mm
        for a, b, loc in self.spatial_collisions(threshold_mm=SPATIAL_OVERLAP_TOL_MM):
            issues.append(
                ERCIssue(
                    code="spatial_overlap",
                    severity="error",
                    message=f"Spatial bounding-box overlap > {SPATIAL_OVERLAP_TOL_MM} mm between {a} and {b}",
                    location=loc,
                    entities=(a, b),
                )
            )

        return issues

    def erc_errors(self) -> List[ERCIssue]:
        return [issue for issue in self.run_erc() if issue.severity == "error"]

    # ------------------------------------------------------------------
    # Real KiCad `.kicad_sch` S-expression Exporter
    # ------------------------------------------------------------------
    def _det_uuid(self, tag: str) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"schetech://{self.title}/{tag}"))

    def to_kicad_sch(self) -> str:
        """Export a valid KiCad 7/8 `.kicad_sch` S-expression document."""
        lines: List[str] = [
            "(kicad_sch",
            "  (version 20231120)",
            '  (generator "schetech_pcb")',
            '  (generator_version "1.0")',
            f'  (uuid "{self._det_uuid("root")}")',
            '  (paper "A4")',
            "  (lib_symbols",
        ]

        # Emit unique lib_symbol blocks used in this schematic
        used_specs: Dict[str, SymbolSpec] = {}
        for ref in self.symbol_order:
            sym = self.symbols[ref]
            used_specs[sym.canonical_name] = sym.spec

        for cname in sorted(used_specs.keys()):
            spec = used_specs[cname]
            x0, y0, x1, y1 = spec.bbox_local
            short = cname.split(":")[-1]
            lines.append(f'    (symbol "{cname}"')
            if spec.is_power:
                lines.append("      (power)")
            lines.append("      (in_bom yes)")
            lines.append("      (on_board yes)")
            lines.append(
                f'      (property "Reference" "{spec.prefix}" (at 0 -5.08 0) '
                "(effects (font (size 1.27 1.27))))"
            )
            lines.append(
                f'      (property "Value" "{short}" (at 0 5.08 0) '
                "(effects (font (size 1.27 1.27))))"
            )
            lines.append(f'      (symbol "{short}_0_1"')
            lines.append(
                f"        (rectangle (start {x0:.3f} {y0:.3f}) (end {x1:.3f} {y1:.3f}) "
                "(stroke (width 0.254) (type default)) (fill (type background)))"
            )
            lines.append("      )")
            lines.append(f'      (symbol "{short}_1_1"')
            for p in spec.pins:
                lines.append(
                    f"        (pin {p.electrical_type} line "
                    f"(at {p.offset[0]:.3f} {p.offset[1]:.3f} 0) (length 1.27) "
                    f'(name "{p.name}" (effects (font (size 1.27 1.27)))) '
                    f'(number "{p.number}" (effects (font (size 1.27 1.27)))))'
                )
            lines.append("      )")
            lines.append("    )")
        lines.append("  )")

        # Junctions
        for idx, j in enumerate(self.junctions):
            lines.append(
                f"  (junction (at {j.point[0]:.4f} {j.point[1]:.4f}) "
                "(diameter 0) (color 0 0 0 0)"
            )
            lines.append(f'    (uuid "{self._det_uuid(f"junc:{idx}")}")')
            lines.append("  )")

        # Wires
        for idx, w in enumerate(self.wires):
            lines.append(
                f"  (wire (pts (xy {w.point_A[0]:.4f} {w.point_A[1]:.4f}) "
                f"(xy {w.point_B[0]:.4f} {w.point_B[1]:.4f}))"
            )
            lines.append("    (stroke (width 0) (type default))")
            lines.append(f'    (uuid "{self._det_uuid(f"wire:{idx}")}")')
            lines.append("  )")

        # Net labels
        for idx, lbl in enumerate(self.labels):
            safe_txt = lbl.text.replace('"', '\\"')
            lines.append(
                f'  (label "{safe_txt}" (at {lbl.position[0]:.4f} {lbl.position[1]:.4f} 0) '
                "(fields_autoplaced yes)"
            )
            lines.append("    (effects (font (size 1.27 1.27)) (justify left bottom))")
            lines.append(f'    (uuid "{self._det_uuid(f"label:{idx}")}")')
            lines.append("  )")

        # Symbol instances
        for ref in self.symbol_order:
            sym = self.symbols[ref]
            safe_val = sym.value.replace('"', '\\"')
            lines.append(
                f'  (symbol (lib_id "{sym.canonical_name}") '
                f"(at {sym.position[0]:.4f} {sym.position[1]:.4f} {int(round(sym.rotation))}) "
                "(unit 1)"
            )
            lines.append("    (in_bom yes) (on_board yes) (dnp no)")
            lines.append(f'    (uuid "{self._det_uuid(f"sym:{ref}")}")')
            lines.append(
                f'    (property "Reference" "{ref}" '
                f"(at {sym.position[0] + 2.54:.4f} {sym.position[1] - 1.27:.4f} 0) "
                "(effects (font (size 1.27 1.27))))"
            )
            lines.append(
                f'    (property "Value" "{safe_val}" '
                f"(at {sym.position[0] + 2.54:.4f} {sym.position[1] + 1.27:.4f} 0) "
                "(effects (font (size 1.27 1.27))))"
            )
            for p in sym.spec.pins:
                lines.append(
                    f'    (pin "{p.number}" (uuid "{self._det_uuid(f"pin:{ref}:{p.number}")}"))'
                )
            lines.append("  )")

        lines.append("  (sheet_instances")
        lines.append('    (path "/" (page "1"))')
        lines.append("  )")
        lines.append(")")
        return "\n".join(lines) + "\n"

    # ------------------------------------------------------------------
    # Real PIL PNG Schematic Renderer
    # ------------------------------------------------------------------
    def compute_render_transform(
        self, px_per_mm: float = 10.0, margin_mm: float = 12.0
    ) -> RenderTransform:
        xs: List[float] = []
        ys: List[float] = []
        for ref in self.symbol_order:
            sym = self.symbols[ref]
            b = sym.world_bbox()
            xs.extend([b[0], b[2]])
            ys.extend([b[1], b[3]])
            for px, py in sym.all_pin_locations().values():
                xs.append(px)
                ys.append(py)
        for w in self.wires:
            xs.extend([w.point_A[0], w.point_B[0]])
            ys.extend([w.point_A[1], w.point_B[1]])
        for lbl in self.labels:
            b = lbl.world_bbox()
            xs.extend([b[0], b[2], lbl.position[0]])
            ys.extend([b[1], b[3], lbl.position[1]])
        if not xs:
            xs = [0.0, 100.0]
            ys = [0.0, 80.0]
        ox = math.floor(min(xs) - margin_mm)
        oy = math.floor(min(ys) - margin_mm)
        max_x = math.ceil(max(xs) + margin_mm)
        max_y = math.ceil(max(ys) + margin_mm)
        w_px = max(200, int(round((max_x - ox) * px_per_mm)))
        h_px = max(200, int(round((max_y - oy) * px_per_mm)))
        return RenderTransform(
            origin_x_mm=float(ox),
            origin_y_mm=float(oy),
            px_per_mm=float(px_per_mm),
            width_px=w_px,
            height_px=h_px,
        )

    def render_image(
        self,
        px_per_mm: float = 10.0,
        margin_mm: float = 12.0,
        monochrome: bool = False,
        transform: Optional[RenderTransform] = None,
    ) -> Tuple[Image.Image, RenderTransform]:
        """Render the schematic to a crisp PIL RGB Image and return (image, transform)."""
        tf = transform or self.compute_render_transform(px_per_mm=px_per_mm, margin_mm=margin_mm)
        img = Image.new("RGB", (tf.width_px, tf.height_px), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        font = ImageFont.load_default()

        # Classic KiCad Eeschema palette (or monochrome dark ink)
        if monochrome:
            c_wire = (20, 20, 20)
            c_sym = (20, 20, 20)
            c_fill = (245, 245, 245)
            c_text = (40, 40, 40)
            c_lbl = (30, 30, 30)
            c_pin = (20, 20, 20)
        else:
            c_wire = (0, 132, 0)       # KiCad green wires & junction dots
            c_sym = (132, 0, 0)        # KiCad maroon symbol outlines
            c_fill = (255, 255, 194)   # KiCad pale yellow IC fill
            c_text = (0, 100, 132)     # KiCad teal reference/value text
            c_lbl = (0, 0, 168)        # KiCad dark-blue net labels
            c_pin = (132, 0, 0)        # KiCad maroon pin stubs

        wire_w = max(2, int(round(0.30 * tf.px_per_mm)))  # 3 px at 10 px/mm
        sym_w = max(2, int(round(0.22 * tf.px_per_mm)))
        junc_r = max(5, int(round(0.62 * tf.px_per_mm)))  # 6 px radius (diameter 13 px)

        # 1. Draw symbols & pins first so green wire endpoints cleanly meet pins
        for ref in self.symbol_order:
            sym = self.symbols[ref]
            self._draw_symbol(draw, sym, tf, c_sym, c_fill, c_pin, c_text, sym_w, font)

        # 2. Draw Manhattan wire segments (non-connecting crossings simply cross cleanly)
        for w in self.wires:
            ax, ay = tf.mm_to_px(w.point_A)
            bx, by = tf.mm_to_px(w.point_B)
            draw.line([(round(ax), round(ay)), (round(bx), round(by))], fill=c_wire, width=wire_w)
            # Round tiny endpoint cap (1 px) so L-corners don't leave a notched pixel
            cap = max(1, wire_w // 2)
            for cx, cy in ((round(ax), round(ay)), (round(bx), round(by))):
                draw.rectangle([cx - cap, cy - cap, cx + cap, cy + cap], fill=c_wire)

        # 3. Draw explicit filled junction dots (unmistakably wider than crossing wires!)
        for j in self.junctions:
            jx, jy = tf.mm_to_px(j.point)
            cx, cy = round(jx), round(jy)
            draw.ellipse([cx - junc_r, cy - junc_r, cx + junc_r, cy + junc_r], fill=c_wire)

        # 4. Draw net labels (anchor tick sits cleanly above wire centerline without erasing wire)
        for lbl in self.labels:
            lx, ly = tf.mm_to_px(lbl.position)
            cx, cy = round(lx), round(ly)
            draw.rectangle([cx - 2, cy - 5, cx + 2, cy - 2], fill=c_lbl)
            draw.text((cx + 3, cy - 15), lbl.text, fill=c_lbl, font=font)

        return img, tf

    def _draw_symbol(
        self,
        draw: ImageDraw.ImageDraw,
        sym: SymbolInstance,
        tf: RenderTransform,
        c_sym: Tuple[int, int, int],
        c_fill: Tuple[int, int, int],
        c_pin: Tuple[int, int, int],
        c_text: Tuple[int, int, int],
        sym_w: int,
        font: ImageFont.ImageFont,
    ) -> None:
        spec = sym.spec
        bx0, by0, bx1, by1 = sym.world_bbox()
        p0 = tf.mm_to_px((bx0, by0))
        p1 = tf.mm_to_px((bx1, by1))
        cx, cy = tf.mm_to_px(sym.position)

        def pt(dx: float, dy: float) -> Tuple[int, int]:
            rx, ry = rotate_offset(dx, dy, sym.rotation)
            x, y = tf.mm_to_px((sym.position[0] + rx, sym.position[1] + ry))
            return (round(x), round(y))

        # Draw pin stubs from body boundary to pin tip
        for p in spec.pins:
            px, py = tf.mm_to_px(sym.pin_location(p.number))
            if not spec.is_power:
                # Attach stub to body edge along pin ray
                dx, dy = p.offset
                # Clip inside bbox_local
                lx0, ly0, lx1, ly1 = spec.bbox_local
                anchor_x = max(lx0, min(lx1, dx))
                anchor_y = max(ly0, min(ly1, dy))
                ax, ay = pt(anchor_x, anchor_y)
                draw.line([(ax, ay), (round(px), round(py))], fill=c_pin, width=sym_w)

        # Draw distinctive KiCad symbol body shapes
        if spec.kind == "resistor":
            draw.rectangle([round(p0[0]), round(p0[1]), round(p1[0]), round(p1[1])], fill=c_fill, outline=c_sym, width=sym_w)
        elif spec.kind == "capacitor":
            # Two parallel plates
            draw.line([pt(-1.9, -0.7), pt(1.9, -0.7)], fill=c_sym, width=sym_w + 1)
            draw.line([pt(-1.9, 0.7), pt(1.9, 0.7)], fill=c_sym, width=sym_w + 1)
            draw.line([pt(0.0, -2.54), pt(0.0, -0.7)], fill=c_sym, width=sym_w)
            draw.line([pt(0.0, 0.7), pt(0.0, 2.54)], fill=c_sym, width=sym_w)
        elif spec.kind in ("led", "diode"):
            # Triangle pointing from A (-1.8, 0) to K (+1.6, 0) + cathode bar
            tri = [pt(-1.6, -1.6), pt(-1.6, 1.6), pt(1.5, 0.0)]
            draw.polygon(tri, fill=c_fill, outline=c_sym)
            draw.line([pt(1.5, -1.6), pt(1.5, 1.6)], fill=c_sym, width=sym_w + 1)
            if spec.kind == "led":
                draw.line([pt(-0.2, -2.0), pt(1.1, -3.2)], fill=c_sym, width=max(1, sym_w - 1))
                draw.line([pt(0.9, -1.6), pt(2.2, -2.8)], fill=c_sym, width=max(1, sym_w - 1))
        elif spec.kind == "opamp":
            tri = [pt(-5.08, -5.08), pt(-5.08, 5.08), pt(5.08, 0.0)]
            draw.polygon(tri, fill=c_fill, outline=c_sym)
            draw.line(tri + [tri[0]], fill=c_sym, width=sym_w)
            plus_pt = pt(-3.8, -2.54)
            minus_pt = pt(-3.8, 2.54)
            draw.text((plus_pt[0] - 3, plus_pt[1] - 5), "+", fill=c_sym, font=font)
            draw.text((minus_pt[0] - 3, minus_pt[1] - 5), "-", fill=c_sym, font=font)
        elif spec.kind in ("regulator", "sensor", "mcu", "connector"):
            draw.rectangle([round(p0[0]), round(p0[1]), round(p1[0]), round(p1[1])], fill=c_fill, outline=c_sym, width=sym_w)
            for p in spec.pins:
                lx0, ly0, lx1, ly1 = spec.bbox_local
                ix = max(lx0 + 0.8, min(lx1 - 2.6, p.offset[0] * 0.6))
                iy = max(ly0 + 0.5, min(ly1 - 1.2, p.offset[1]))
                tx, ty = pt(ix, iy)
                draw.text((tx - 4, ty - 5), p.name[:4], fill=c_sym, font=font)
        elif spec.kind == "power_vcc":
            draw.line([pt(0.0, 0.0), pt(0.0, -2.4)], fill=c_sym, width=sym_w)
            draw.line([pt(-1.6, -2.4), pt(1.6, -2.4)], fill=c_sym, width=sym_w + 1)
            tx, ty = pt(-1.6, -3.9)
            draw.text((tx, ty - 8), sym.value, fill=c_text, font=font)
        elif spec.kind == "power_gnd":
            draw.line([pt(0.0, 0.0), pt(0.0, 1.5)], fill=c_sym, width=sym_w)
            tri = [pt(-1.8, 1.5), pt(1.8, 1.5), pt(0.0, 3.6)]
            draw.polygon(tri, fill=c_fill, outline=c_sym)
            draw.line(tri + [tri[0]], fill=c_sym, width=sym_w)

        # Reference & value annotation outside body
        if not spec.is_power:
            tx = round(p1[0]) + 4
            ty = round(p0[1])
            draw.text((tx, ty), sym.reference, fill=c_text, font=font)
            draw.text((tx, ty + 11), sym.value, fill=c_text, font=font)

    def render_png(
        self,
        path_or_buf: Union[str, io.BytesIO],
        px_per_mm: float = 10.0,
        margin_mm: float = 12.0,
        monochrome: bool = False,
        transform: Optional[RenderTransform] = None,
    ) -> RenderTransform:
        """Render the schematic to a PNG file path or BytesIO buffer."""
        img, tf = self.render_image(
            px_per_mm=px_per_mm,
            margin_mm=margin_mm,
            monochrome=monochrome,
            transform=transform,
        )
        img.save(path_or_buf, format="PNG")
        return tf


# ----------------------------------------------------------------------
# Exact 4 SCHetch Evaluation Metrics (§4.1: SA, VC, SV, NA)
# ----------------------------------------------------------------------
def evaluate_schematic(
    predicted: Optional[Schematic],
    ground_truth: Schematic,
    execution_failed: bool = False,
) -> Dict[str, object]:
    """Compute exact SCHetch evaluation metrics (§4.1): SA, VC, SV, NA.

    Metrics:
      - SA (Symbol Accuracy): multiset Jaccard / F1 over canonical symbol types
        using the symbol equivalence registry (e.g., Device:R == Device:R_US).
      - VC (Valid Circuit): 1.0 iff construction executed cleanly AND 0 critical
        ERC errors; otherwise 0.0.
      - SV (Spatial Violation): bounding-box collision count (> 0.01 mm overlap
        along both axes) normalized by C = S + L (symbols + labels). Failed
        reconstructions receive SV = 1.0.
      - NA (Netlist Accuracy): Jaccard, Precision, Recall, F1 over canonical
        pin-node sets G = {N_1, ..., N_m}.
    """
    gt_c = max(1, len(ground_truth.symbols) + len(ground_truth.labels))

    if execution_failed or predicted is None:
        return {
            "SA": 0.0,
            "SA_precision": 0.0,
            "SA_recall": 0.0,
            "SA_f1": 0.0,
            "VC": 0.0,
            "SV": 1.0,
            "SV_collisions": 0,
            "NA_jaccard": 0.0,
            "NA_precision": 0.0,
            "NA_recall": 0.0,
            "NA_f1": 0.0,
            "erc_error_count": -1,
            "erc_error_codes": ["execution_failed"],
            "gt_net_count": len(ground_truth.extract_netlist()),
            "pred_net_count": 0,
        }

    # 1. SA: Symbol Accuracy via canonical equivalence registry
    gt_sym_counts = Counter(
        canonicalize_symbol_name(s.name) for s in ground_truth.symbols.values()
    )
    pred_sym_counts = Counter(
        canonicalize_symbol_name(s.name) for s in predicted.symbols.values()
    )
    inter = sum((gt_sym_counts & pred_sym_counts).values())
    union = sum((gt_sym_counts | pred_sym_counts).values())
    gt_total = sum(gt_sym_counts.values())
    pred_total = sum(pred_sym_counts.values())

    sa_jaccard = inter / union if union > 0 else 1.0
    sa_precision = inter / pred_total if pred_total > 0 else (1.0 if gt_total == 0 else 0.0)
    sa_recall = inter / gt_total if gt_total > 0 else 1.0
    sa_f1 = (
        2.0 * sa_precision * sa_recall / (sa_precision + sa_recall)
        if (sa_precision + sa_recall) > 0
        else 0.0
    )

    # 2. VC: Valid Circuit (executes cleanly + zero critical ERC errors)
    erc_errs = predicted.erc_errors()
    vc = 1.0 if len(erc_errs) == 0 else 0.0

    # 3. SV: Spatial Violation (bbox overlap > 0.01 mm normalized by C = S + L)
    collisions = predicted.spatial_collisions(threshold_mm=SPATIAL_OVERLAP_TOL_MM)
    sv = len(collisions) / float(gt_c)

    # 4. NA: Netlist Accuracy over pin-node sets G = {N_1, ..., N_m}
    gt_nets = ground_truth.extract_netlist()
    pred_nets = predicted.extract_netlist()
    net_inter = len(gt_nets & pred_nets)
    net_union = len(gt_nets | pred_nets)

    na_jaccard = net_inter / net_union if net_union > 0 else 1.0
    na_precision = (
        net_inter / len(pred_nets)
        if len(pred_nets) > 0
        else (1.0 if len(gt_nets) == 0 else 0.0)
    )
    na_recall = net_inter / len(gt_nets) if len(gt_nets) > 0 else 1.0
    na_f1 = (
        2.0 * na_precision * na_recall / (na_precision + na_recall)
        if (na_precision + na_recall) > 0
        else 0.0
    )

    return {
        "SA": round(sa_jaccard, 4),
        "SA_precision": round(sa_precision, 4),
        "SA_recall": round(sa_recall, 4),
        "SA_f1": round(sa_f1, 4),
        "VC": vc,
        "SV": round(sv, 4),
        "SV_collisions": len(collisions),
        "NA_jaccard": round(na_jaccard, 4),
        "NA_precision": round(na_precision, 4),
        "NA_recall": round(na_recall, 4),
        "NA_f1": round(na_f1, 4),
        "erc_error_count": len(erc_errs),
        "erc_error_codes": [e.code for e in erc_errs],
        "gt_net_count": len(gt_nets),
        "pred_net_count": len(pred_nets),
    }
