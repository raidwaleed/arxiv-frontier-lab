"""NAT Traversal & §7.2 Poisoning Simulator with Adaptive Stepping / Binary-Search TTL Prober.

Reproduces the §7.2 probe-order failure mode from PQP2P (arXiv:2612.18453):
  - When Peer A probes Peer B (behind `cgnat-eif` + unfiltered home router)
    before Peer B has opened its outbound NAT mapping, a packet that reaches
    Peer B's NAT perimeter prematurely poisons Peer B's NAT conntrack / port
    binding, causing subsequent hole-punching to fail.
  - Fixed `TTL=7` works on 8-hop lab topologies (expiring in transit before
    reaching Peer B's NAT at hop 8), but FAILS on short operator paths
    (hops 4, 5, 6, 7) where `TTL=7` overshoots into Peer B's NAT and poisons it!

Novel Extension:
  - `AdaptiveTtlProber`: combines non-poisoning decoy-port binary search over
    TTL (handling ICMP-filtered core hops) with safe ascending TTL stepping on
    the WireGuard rendezvous port, guaranteeing local NAT pinhole opening
    without ever overshooting Peer B's NAT perimeter across all hop depths 4..12.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


# =============================================================================
# Packet & ICMP Models
# =============================================================================

@dataclass
class UdpPacket:
    src_ip: str
    src_port: int
    dst_ip: str
    dst_port: int
    ttl: int
    payload: str = "WG_PUNCH"


@dataclass(frozen=True)
class ProbeOutcome:
    """Result observed by sender for a single transmitted UDP probe."""

    delivered_to_peer: bool
    expired_at_hop: Optional[int] = None
    icmp_type: Optional[str] = None      # "TIME_EXCEEDED" | "PORT_UNREACHABLE" | None
    icmp_src_ip: Optional[str] = None
    poisoned_remote_nat: bool = False
    opened_local_nats: int = 0


# =============================================================================
# Stateful NAT & Router Nodes
# =============================================================================

@dataclass
class NatMapping:
    internal_ip: str
    internal_port: int
    external_ip: str
    external_port: int
    poisoned: bool = False


class CoreRouter:
    """Intermediate ISP / IXP transit router."""

    def __init__(self, hop_index: int, ip: str, icmp_filtered: bool = False) -> None:
        self.hop_index = hop_index
        self.ip = ip
        self.icmp_filtered = icmp_filtered


class NatDevice:
    """Stateful NAT / CGNAT modeling Linux netfilter PREROUTING/POSTROUTING + §7.2 poisoning.

    `mode`:
      - "home_unfiltered": home router NAT that allows unsolicited inbound probes
        to create conflicting/poisoned conntrack bindings if no outbound state exists.
      - "cgnat_eif": operator CGNAT with Endpoint-Independent Filtering (EIF)
        that allocates predictable external ports unless an unsolicited inbound
        5-tuple collided/poisoned the binding before the outbound packet arrived.
    """

    def __init__(
        self,
        name: str,
        hop_index: int,
        external_ip: str,
        mode: str = "cgnat_eif",
        icmp_filtered: bool = False,
    ) -> None:
        self.name = name
        self.hop_index = hop_index
        self.external_ip = external_ip
        self.mode = mode
        self.icmp_filtered = icmp_filtered

        # Outbound table: (internal_ip, internal_port) -> NatMapping
        self.outbound_by_internal: Dict[Tuple[str, int], NatMapping] = {}
        # External port lookup: external_port -> NatMapping
        self.outbound_by_ext_port: Dict[int, NatMapping] = {}
        # Poisoned remote tuples: (ext_port, remote_ip, remote_port) -> reason
        self.poisoned_entries: Dict[Tuple[int, str, int], str] = {}

    def reset(self) -> None:
        self.outbound_by_internal.clear()
        self.outbound_by_ext_port.clear()
        self.poisoned_entries.clear()

    def process_outbound(self, pkt: UdpPacket, desired_ext_port: int) -> bool:
        """Install outbound NAT pinhole on POSTROUTING (only if TTL > 0 after decrement).

        Returns True if the outbound packet gets its expected rendezvous port,
        or False if prior NAT poisoning forced a port collision / dropped binding.
        """
        key = (pkt.src_ip, pkt.src_port)
        existing = self.outbound_by_internal.get(key)
        if existing is not None:
            pkt.src_ip = existing.external_ip
            pkt.src_port = existing.external_port
            return not existing.poisoned

        # Check if this rendezvous tuple was poisoned by a premature inbound packet
        poison_key = (desired_ext_port, pkt.dst_ip, pkt.dst_port)
        if poison_key in self.poisoned_entries:
            # Conntrack collision: CGNAT/home-router remaps to a collided port or drops
            collided_port = desired_ext_port + 1000
            mapping = NatMapping(
                internal_ip=pkt.src_ip,
                internal_port=pkt.src_port,
                external_ip=self.external_ip,
                external_port=collided_port,
                poisoned=True,
            )
            self.outbound_by_internal[key] = mapping
            self.outbound_by_ext_port[collided_port] = mapping
            pkt.src_ip = self.external_ip
            pkt.src_port = collided_port
            return False

        mapping = NatMapping(
            internal_ip=pkt.src_ip,
            internal_port=pkt.src_port,
            external_ip=self.external_ip,
            external_port=desired_ext_port,
            poisoned=False,
        )
        self.outbound_by_internal[key] = mapping
        self.outbound_by_ext_port[desired_ext_port] = mapping
        pkt.src_ip = self.external_ip
        pkt.src_port = desired_ext_port
        return True

    def process_inbound(
        self,
        pkt: UdpPacket,
        expected_wg_port: int,
    ) -> Tuple[bool, bool]:
        """Inspect inbound packet at PREROUTING.

        Returns `(forwarded_to_internal, caused_poisoning)`.
        """
        mapping = self.outbound_by_ext_port.get(pkt.dst_port)
        if mapping is not None and not mapping.poisoned:
            # Valid open pinhole! DNAT to internal host.
            pkt.dst_ip = mapping.internal_ip
            pkt.dst_port = mapping.internal_port
            return True, False

        # Unsolicited inbound packet arriving BEFORE outbound pinhole exists!
        # In §7.2 (cgnat-eif + unfiltered home router), an unsolicited inbound
        # packet hitting the target WireGuard rendezvous port creates a poisoned
        # negative/conflicting conntrack state for that 5-tuple.
        if pkt.dst_port == expected_wg_port and self.mode in ("cgnat_eif", "home_unfiltered"):
            poison_key = (pkt.dst_port, pkt.src_ip, pkt.src_port)
            self.poisoned_entries[poison_key] = f"{self.mode}_premature_inbound_poison"
            return False, True

        # Decoy / unrelated port: rejected cleanly without touching WG rendezvous port
        return False, False


# =============================================================================
# End-to-End Multi-Hop Network Topology
# =============================================================================

@dataclass
class NetworkTopology:
    """Simulated NAT-to-NAT internet path with configurable hop depth 4..12.

    Hop numbering from Peer A -> Peer B:
      - Hops 1 .. local_nat_hops: Peer A's local NATs (HomeRouterA, CGNAT_A, ...)
      - Hops (local_nat_hops + 1) .. (path_hops - 1): ISP / IXP core transit routers
      - Hop path_hops: Peer B's CGNAT (`cgnat-eif`) perimeter
      - Hop path_hops + 1: Peer B's HomeRouter (`home_unfiltered`) behind CGNAT
      - Host Peer B behind HomeRouterB

    Linux netfilter TTL semantics:
      - Sending with `TTL = t` decrements TTL by 1 at each forwarding hop.
      - Crossing a NAT requires `ttl > 1` on arrival (so `ttl - 1 >= 1` reaches POSTROUTING).
      - A packet expires at hop `t` (generating ICMP Time Exceeded from hop `t`
        if not ICMP-filtered) BEFORE reaching hop `t + 1`.
      - Wait: arriving at Peer B's perimeter (`hop = path_hops`) with `ttl == 1`
        STILL hits Peer B's PREROUTING conntrack table before `ip_forward` drops it!
      - Therefore, the exact safe pinhole-opening TTL window for Peer A is:
          `local_nat_hops + 1 <= TTL <= path_hops - 1`
        On an 8-hop lab topology (`path_hops = 8`, `local_nat_hops = 2`):
          Safe window = `[3, 7]` -> Fixed `TTL = 7` SUCCEEDS!
        On short operator paths (`path_hops = 5` or `6`):
          Safe window = `[3, 4]` or `[3, 5]` -> Fixed `TTL = 7` OVERSHOOTS & POISONS!
    """

    path_hops: int
    local_nat_hops: int = 2
    remote_nat_mode: str = "cgnat_eif"
    remote_home_mode: str = "home_unfiltered"
    icmp_filtered_hops: Tuple[int, ...] = ()

    peer_a_internal_ip: str = "192.168.1.10"
    peer_a_internal_port: int = 51820
    peer_a_external_ip: str = "198.51.100.10"
    peer_a_external_port: int = 41000

    peer_b_internal_ip: str = "192.168.2.20"
    peer_b_internal_port: int = 51820
    peer_b_external_ip: str = "203.0.113.42"
    peer_b_external_port: int = 42000

    local_nats_a: List[NatDevice] = field(init=False)
    core_routers: List[CoreRouter] = field(init=False)
    cgnat_b: NatDevice = field(init=False)
    home_router_b: NatDevice = field(init=False)

    def __post_init__(self) -> None:
        if self.path_hops < 4 or self.path_hops > 16:
            raise ValueError("path_hops must be in [4, 16]")
        if self.local_nat_hops < 1 or self.local_nat_hops >= self.path_hops - 1:
            raise ValueError("Need at least 1 core transit hop between local NATs and remote NAT")

        self.local_nats_a = []
        for idx in range(1, self.local_nat_hops + 1):
            is_outer = idx == self.local_nat_hops
            ext_ip = self.peer_a_external_ip if is_outer else f"100.64.1.{idx}"
            mode = "cgnat_eif" if is_outer else "home_unfiltered"
            self.local_nats_a.append(
                NatDevice(
                    name=f"NAT_A_{idx}",
                    hop_index=idx,
                    external_ip=ext_ip,
                    mode=mode,
                    icmp_filtered=(idx in self.icmp_filtered_hops),
                )
            )

        self.core_routers = [
            CoreRouter(
                hop_index=h,
                ip=f"192.0.2.{h}",
                icmp_filtered=(h in self.icmp_filtered_hops),
            )
            for h in range(self.local_nat_hops + 1, self.path_hops)
        ]

        self.cgnat_b = NatDevice(
            name="CGNAT_B",
            hop_index=self.path_hops,
            external_ip=self.peer_b_external_ip,
            mode=self.remote_nat_mode,
        )
        self.home_router_b = NatDevice(
            name="HomeRouter_B",
            hop_index=self.path_hops + 1,
            external_ip="100.64.2.1",
            mode=self.remote_home_mode,
        )

    @property
    def safe_ttl_window(self) -> Tuple[int, int]:
        """Exact safe TTL range [min_ttl, max_ttl] that opens A's NATs without poisoning B."""
        return (self.local_nat_hops + 1, self.path_hops - 1)

    def reset(self) -> None:
        for nat in self.local_nats_a:
            nat.reset()
        self.cgnat_b.reset()
        self.home_router_b.reset()

    def send_a_to_b(self, ttl: int, dst_port: Optional[int] = None, payload: str = "WG_PUNCH") -> ProbeOutcome:
        """Simulate a single UDP packet from Peer A -> Peer B with given initial TTL."""
        target_port = self.peer_b_external_port if dst_port is None else dst_port
        pkt = UdpPacket(
            src_ip=self.peer_a_internal_ip,
            src_port=self.peer_a_internal_port,
            dst_ip=self.peer_b_external_ip,
            dst_port=target_port,
            ttl=ttl,
            payload=payload,
        )
        opened_local = 0

        # Traverse Peer A's local NAT chain (hops 1 .. local_nat_hops)
        for nat in self.local_nats_a:
            pkt.ttl -= 1
            if pkt.ttl <= 0:
                return ProbeOutcome(
                    delivered_to_peer=False,
                    expired_at_hop=nat.hop_index,
                    icmp_type=None if nat.icmp_filtered else "TIME_EXCEEDED",
                    icmp_src_ip=None if nat.icmp_filtered else nat.external_ip,
                    poisoned_remote_nat=False,
                    opened_local_nats=opened_local,
                )
            desired_port = self.peer_a_external_port if nat is self.local_nats_a[-1] else self.peer_a_internal_port
            nat.process_outbound(pkt, desired_port)
            opened_local += 1

        # Traverse ISP / IXP core transit routers
        for router in self.core_routers:
            pkt.ttl -= 1
            if pkt.ttl <= 0:
                return ProbeOutcome(
                    delivered_to_peer=False,
                    expired_at_hop=router.hop_index,
                    icmp_type=None if router.icmp_filtered else "TIME_EXCEEDED",
                    icmp_src_ip=None if router.icmp_filtered else router.ip,
                    poisoned_remote_nat=False,
                    opened_local_nats=opened_local,
                )

        # Arrived at Peer B's perimeter CGNAT (hop == path_hops): PREROUTING runs BEFORE TTL drop!
        fwd_cgnat, poisoned_cgnat = self.cgnat_b.process_inbound(pkt, self.peer_b_external_port)
        if not fwd_cgnat:
            return ProbeOutcome(
                delivered_to_peer=False,
                expired_at_hop=self.cgnat_b.hop_index if pkt.ttl <= 1 else None,
                icmp_type="PORT_UNREACHABLE" if target_port != self.peer_b_external_port else None,
                icmp_src_ip=self.cgnat_b.external_ip if target_port != self.peer_b_external_port else None,
                poisoned_remote_nat=poisoned_cgnat,
                opened_local_nats=opened_local,
            )

        pkt.ttl -= 1
        if pkt.ttl <= 0:
            return ProbeOutcome(
                delivered_to_peer=False,
                expired_at_hop=self.cgnat_b.hop_index,
                icmp_type="TIME_EXCEEDED",
                icmp_src_ip=self.cgnat_b.external_ip,
                poisoned_remote_nat=poisoned_cgnat,
                opened_local_nats=opened_local,
            )

        # Arrived at Peer B's HomeRouter (hop == path_hops + 1)
        fwd_home, poisoned_home = self.home_router_b.process_inbound(pkt, self.peer_b_internal_port)
        if not fwd_home:
            return ProbeOutcome(
                delivered_to_peer=False,
                expired_at_hop=self.home_router_b.hop_index if pkt.ttl <= 1 else None,
                icmp_type="PORT_UNREACHABLE",
                icmp_src_ip=self.home_router_b.external_ip,
                poisoned_remote_nat=(poisoned_cgnat or poisoned_home),
                opened_local_nats=opened_local,
            )

        return ProbeOutcome(
            delivered_to_peer=True,
            poisoned_remote_nat=False,
            opened_local_nats=opened_local,
        )

    def send_b_to_a(self, ttl: int = 64, payload: str = "WG_PUNCH") -> ProbeOutcome:
        """Simulate a UDP packet from Peer B -> Peer A (opening B's NATs along the way)."""
        pkt = UdpPacket(
            src_ip=self.peer_b_internal_ip,
            src_port=self.peer_b_internal_port,
            dst_ip=self.peer_a_external_ip,
            dst_port=self.peer_a_external_port,
            ttl=ttl,
            payload=payload,
        )
        # Traverse Peer B's home router then CGNAT_B
        pkt.ttl -= 1
        if pkt.ttl <= 0:
            return ProbeOutcome(delivered_to_peer=False, expired_at_hop=1)
        ok_home = self.home_router_b.process_outbound(pkt, self.peer_b_internal_port)

        pkt.ttl -= 1
        if pkt.ttl <= 0:
            return ProbeOutcome(delivered_to_peer=False, expired_at_hop=2)
        ok_cgnat = self.cgnat_b.process_outbound(pkt, self.peer_b_external_port)
        if not (ok_home and ok_cgnat):
            # Poisoned binding mapped Peer B onto wrong external port; WireGuard peer rejects
            return ProbeOutcome(delivered_to_peer=False, poisoned_remote_nat=True)

        # Traverse core in reverse
        for router in reversed(self.core_routers):
            pkt.ttl -= 1
            if pkt.ttl <= 0:
                return ProbeOutcome(delivered_to_peer=False, expired_at_hop=router.hop_index)

        # Traverse Peer A's NATs inbound (outermost first)
        for nat in reversed(self.local_nats_a):
            expected_port = (
                self.peer_a_external_port if nat is self.local_nats_a[-1] else self.peer_a_internal_port
            )
            fwd, _ = nat.process_inbound(pkt, expected_port)
            if not fwd:
                return ProbeOutcome(delivered_to_peer=False)
            pkt.ttl -= 1
            if pkt.ttl <= 0:
                return ProbeOutcome(delivered_to_peer=False, expired_at_hop=nat.hop_index)

        return ProbeOutcome(delivered_to_peer=True)


# =============================================================================
# Probing Strategies
# =============================================================================

@dataclass(frozen=True)
class HandshakeResult:
    strategy: str
    path_hops: int
    local_nat_hops: int
    connected: bool
    poisoned_remote_nat: bool
    probes_sent: int
    chosen_ttls: Tuple[int, ...]
    estimated_remote_hop: Optional[int] = None
    failure_reason: Optional[str] = None


def run_fixed_ttl_handshake(
    topo: NetworkTopology,
    fixed_ttl: int = 7,
) -> HandshakeResult:
    """Reproduce PQP2P §7.2 baseline: Peer A probes first with fixed TTL, then B punches."""
    topo.reset()
    probes = 0

    # Phase 1: Peer A attempts to open its local NAT pinholes with fixed TTL
    out_a = topo.send_a_to_b(ttl=fixed_ttl)
    probes += 1

    # Phase 2: Peer B sends its punch packet (full TTL)
    out_b = topo.send_b_to_a(ttl=64)
    probes += 1

    # Phase 3: If B reached A, A completes bidirectional handshake with full TTL
    if out_b.delivered_to_peer:
        out_a2 = topo.send_a_to_b(ttl=64)
        probes += 1
        if out_a2.delivered_to_peer:
            return HandshakeResult(
                strategy=f"fixed_ttl_{fixed_ttl}",
                path_hops=topo.path_hops,
                local_nat_hops=topo.local_nat_hops,
                connected=True,
                poisoned_remote_nat=False,
                probes_sent=probes,
                chosen_ttls=(fixed_ttl,),
            )

    if out_a.poisoned_remote_nat or out_b.poisoned_remote_nat:
        reason = f"NAT poisoning: fixed TTL={fixed_ttl} reached remote NAT at hop {topo.path_hops}"
    elif out_a.opened_local_nats < topo.local_nat_hops:
        reason = f"Insufficient TTL={fixed_ttl}: only opened {out_a.opened_local_nats}/{topo.local_nat_hops} local NATs"
    else:
        reason = "Bidirectional punch failed"

    return HandshakeResult(
        strategy=f"fixed_ttl_{fixed_ttl}",
        path_hops=topo.path_hops,
        local_nat_hops=topo.local_nat_hops,
        connected=False,
        poisoned_remote_nat=(out_a.poisoned_remote_nat or out_b.poisoned_remote_nat),
        probes_sent=probes,
        chosen_ttls=(fixed_ttl,),
        failure_reason=reason,
    )


class AdaptiveTtlProber:
    """Novel Adaptive Stepping / Binary-Search TTL Prober closing PQP2P §7.2.

    Stage 1 (Non-Poisoning Binary Search):
      Uses a disjoint decoy UDP port to binary-search the exact hop distance to
      Peer B's NAT perimeter (`remote_nat_hop`) in O(log H_max) probes without
      ever touching Peer B's WireGuard rendezvous 5-tuple. Tolerates isolated
      ICMP-filtered core routers by probing `mid + 1` on silent hops.

    Stage 2 (Safe Ascending Stepping Pinhole Opener):
      Steps TTL upward on the real WireGuard port from `ttl = 2` to
      `upper_safe = estimated_remote_hop - 1` (bounded cleanly inside the safe
      window), guaranteeing every local NAT pinhole opens while strictly
      avoiding remote NAT poisoning across ALL hop depths (4..12+).
    """

    def __init__(self, max_ttl: int = 16) -> None:
        self.max_ttl = max_ttl

    def _is_transit_hop(
        self,
        topo: NetworkTopology,
        ttl: int,
        decoy_port: int,
    ) -> Tuple[bool, int]:
        """Probe `ttl` on `decoy_port`; return `(is_strictly_before_remote_nat, probes_used)`."""
        res = topo.send_a_to_b(ttl=ttl, dst_port=decoy_port, payload="TTL_DISCOVER")
        probes = 1
        if res.icmp_type == "TIME_EXCEEDED" and res.icmp_src_ip != topo.peer_b_external_ip:
            return True, probes
        if res.icmp_type == "PORT_UNREACHABLE" or res.delivered_to_peer:
            return False, probes
        # Silent hop: could be an ICMP-filtered core router OR silent remote NAT.
        # Check `ttl + 1`: if `ttl + 1` returns a transit TIME_EXCEEDED, `ttl` was an
        # ICMP-filtered transit hop strictly before the remote NAT!
        if ttl + 1 <= self.max_ttl:
            res_next = topo.send_a_to_b(ttl=ttl + 1, dst_port=decoy_port, payload="TTL_DISCOVER")
            probes += 1
            if res_next.icmp_type == "TIME_EXCEEDED" and res_next.icmp_src_ip != topo.peer_b_external_ip:
                return True, probes
        return False, probes

    def discover_remote_nat_hop(self, topo: NetworkTopology) -> Tuple[int, int]:
        """Binary-search the hop index of Peer B's NAT perimeter using a decoy port."""
        decoy_port = ((topo.peer_b_external_port + 1337) % 60000) + 1024
        if decoy_port == topo.peer_b_external_port:
            decoy_port += 1

        lo, hi = 1, self.max_ttl
        total_probes = 0
        while lo < hi:
            mid = (lo + hi) // 2
            is_transit, used = self._is_transit_hop(topo, mid, decoy_port)
            total_probes += used
            if is_transit:
                lo = mid + 1
            else:
                hi = mid
        return lo, total_probes

    def run_handshake(self, topo: NetworkTopology) -> HandshakeResult:
        """Execute adaptive discovery + safe stepping pinhole punch + full-TTL completion."""
        topo.reset()

        # Stage 1: Non-poisoning binary-search discovery on decoy port
        est_remote_hop, probes = self.discover_remote_nat_hop(topo)
        upper_safe = max(2, est_remote_hop - 1)

        # Stage 2: Safe ascending TTL stepping on real WireGuard port
        # Start conservatively at TTL=2 and step up to `upper_safe` (capped to avoid excess)
        chosen_ttls: List[int] = []
        step_ttls = sorted({min(t, upper_safe) for t in (2, 3, upper_safe) if t >= 2})
        poisoned = False
        for t in step_ttls:
            out = topo.send_a_to_b(ttl=t)
            probes += 1
            chosen_ttls.append(t)
            if out.poisoned_remote_nat:
                poisoned = True

        # Stage 3: Peer B punches with full TTL through A's cleanly opened pinholes
        out_b = topo.send_b_to_a(ttl=64)
        probes += 1
        if out_b.poisoned_remote_nat:
            poisoned = True

        # Stage 4: Peer A sends full-TTL reply through B's now-open pinholes
        connected = False
        if out_b.delivered_to_peer:
            out_a2 = topo.send_a_to_b(ttl=64)
            probes += 1
            connected = out_a2.delivered_to_peer

        return HandshakeResult(
            strategy="adaptive_binary_stepping",
            path_hops=topo.path_hops,
            local_nat_hops=topo.local_nat_hops,
            connected=connected,
            poisoned_remote_nat=poisoned,
            probes_sent=probes,
            chosen_ttls=tuple(chosen_ttls),
            estimated_remote_hop=est_remote_hop,
            failure_reason=None if connected else "Handshake failed",
        )


def sweep_hop_depths(
    hop_depths: Tuple[int, ...] = tuple(range(4, 13)),
    local_nat_hops: int = 2,
    icmp_filtered_hops: Tuple[int, ...] = (),
) -> Dict[str, object]:
    """Compare Full TTL=64, Fixed TTL=7, and Adaptive Prober across hop depths 4..12."""
    prober = AdaptiveTtlProber(max_ttl=16)
    rows: List[Dict[str, object]] = []

    for depth in hop_depths:
        topo = NetworkTopology(
            path_hops=depth,
            local_nat_hops=local_nat_hops,
            icmp_filtered_hops=icmp_filtered_hops,
        )
        res_full = run_fixed_ttl_handshake(topo, fixed_ttl=64)
        res_fixed7 = run_fixed_ttl_handshake(topo, fixed_ttl=7)
        res_adapt = prober.run_handshake(topo)
        rows.append(
            {
                "path_hops": depth,
                "safe_ttl_window": list(topo.safe_ttl_window),
                "full_ttl64_connected": res_full.connected,
                "fixed_ttl7_connected": res_fixed7.connected,
                "fixed_ttl7_poisoned": res_fixed7.poisoned_remote_nat,
                "adaptive_connected": res_adapt.connected,
                "adaptive_poisoned": res_adapt.poisoned_remote_nat,
                "adaptive_estimated_hop": res_adapt.estimated_remote_hop,
                "adaptive_ttls": list(res_adapt.chosen_ttls),
                "adaptive_probes": res_adapt.probes_sent,
            }
        )

    short_paths = [r for r in rows if r["path_hops"] in (5, 6)]
    lab_8hop = [r for r in rows if r["path_hops"] == 8]

    return {
        "rows": rows,
        "full_ttl64_rate": sum(1 for r in rows if r["full_ttl64_connected"]) / len(rows),
        "fixed_ttl7_overall_rate": sum(1 for r in rows if r["fixed_ttl7_connected"]) / len(rows),
        "fixed_ttl7_short_5_6_rate": (
            sum(1 for r in short_paths if r["fixed_ttl7_connected"]) / len(short_paths)
            if short_paths
            else 0.0
        ),
        "fixed_ttl7_lab_8hop_rate": (
            sum(1 for r in lab_8hop if r["fixed_ttl7_connected"]) / len(lab_8hop)
            if lab_8hop
            else 0.0
        ),
        "adaptive_overall_rate": sum(1 for r in rows if r["adaptive_connected"]) / len(rows),
        "adaptive_avg_probes": sum(int(r["adaptive_probes"]) for r in rows) / len(rows),
    }
