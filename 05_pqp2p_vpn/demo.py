"""End-to-End PQP2P Lab Demonstration & Benchmark (arXiv:2612.18453).

Exposes `run_demo() -> dict` (JSON-serializable, runs in <5s) and prints a
concise structured dashboard when executed directly.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any, Dict

_LAB_DIR = str(Path(__file__).resolve().parent)
if _LAB_DIR not in sys.path:
    sys.path.insert(0, _LAB_DIR)

from crypto_protocol import (
    DEFAULT_MAX_AGE_S,
    DEFAULT_REFRESH_INTERVAL_S,
    MAX_PAIRING_BUNDLE_BYTES,
    EncryptedPairingBundle,
    HybridPqPskPump,
    MLKEM768,
    PairingPeer,
    PairingVerificationError,
    run_pairing_handshake,
)
from nat_sim import sweep_hop_depths
from security_audit import run_full_security_audit
from udp_harness import run_loopback_session


def _run_pairing_benchmark() -> Dict[str, Any]:
    """Benchmark <=558B pairing bundles (IPv4 + IPv6) and Commit-Reveal SAS MITM defense."""
    v4 = run_pairing_handshake(
        init_ip="198.51.100.10",
        init_port=51820,
        resp_ip="203.0.113.42",
        resp_port=51820,
    )
    v6 = run_pairing_handshake(
        init_ip="2001:db8:85a3::8a2e:370:7334",
        init_port=51820,
        resp_ip="2001:db8:1234::1",
        resp_port=51820,
    )

    # Active MITM test 1: equivocating SAS nonce after commit -> rejected
    alice = PairingPeer(0, "198.51.100.10", 51820, "10.66.0.1", peer_label="alice")
    bob = PairingPeer(1, "203.0.113.42", 51820, "10.66.0.2", peer_label="bob")
    bundle_a = alice.create_pairing_bundle(bob.static_pk)
    bundle_b = bob.create_pairing_bundle(alice.static_pk)
    commit_tamper_caught = False
    try:
        alice.complete_pairing(bundle_b, os.urandom(32))
    except PairingVerificationError:
        commit_tamper_caught = True

    # Active MITM test 2: MITM substitutes own keypair on both sides -> SAS mismatches
    mallory_to_a = PairingPeer(1, "203.0.113.99", 51820, "10.66.0.9", peer_label="mallory")
    mallory_to_b = PairingPeer(0, "198.51.100.99", 51820, "10.66.0.8", peer_label="mallory")
    a2 = PairingPeer(0, "198.51.100.10", 51820, "10.66.0.1", peer_label="alice")
    b2 = PairingPeer(1, "203.0.113.42", 51820, "10.66.0.2", peer_label="bob")
    a2_bundle = a2.create_pairing_bundle(mallory_to_a.static_pk)
    m_for_a = mallory_to_a.create_pairing_bundle(a2.static_pk)
    m_for_b = mallory_to_b.create_pairing_bundle(b2.static_pk)
    b2_bundle = b2.create_pairing_bundle(mallory_to_b.static_pk)
    res_a2 = a2.complete_pairing(m_for_a, mallory_to_a.sas_nonce)
    res_b2 = b2.complete_pairing(m_for_b, mallory_to_b.sas_nonce)
    mitm_sas_mismatch = (res_a2.safety_number.digits_6 != res_b2.safety_number.digits_6)

    sn = v4["res_a"].safety_number
    return {
        "max_bundle_limit_bytes": MAX_PAIRING_BUNDLE_BYTES,
        "ipv4_bundle_bytes": int(v4["bundle_a_bytes"]),
        "ipv4_token_bytes": int(v4["token_a_bytes"]),
        "ipv6_bundle_bytes": int(v6["bundle_a_bytes"]),
        "ipv6_token_bytes": int(v6["token_a_bytes"]),
        "within_558b_limit": bool(
            v4["bundle_a_bytes"] <= MAX_PAIRING_BUNDLE_BYTES
            and v4["token_a_bytes"] <= MAX_PAIRING_BUNDLE_BYTES
            and v6["bundle_a_bytes"] <= MAX_PAIRING_BUNDLE_BYTES
            and v6["token_a_bytes"] <= MAX_PAIRING_BUNDLE_BYTES
        ),
        "psk0_agreed": bool(v4["res_a"].psk_0 == v4["res_b"].psk_0),
        "safety_number_6digit": sn.digits_6,
        "sas_20bit_mitm_bound": sn.mitm_bound_20bit,
        "sas_6digit_mitm_bound": sn.mitm_bound_6digit,
        "commit_equivocation_caught": commit_tamper_caught,
        "active_mitm_sas_mismatch": mitm_sas_mismatch,
    }


def _run_pq_psk_pump_benchmark() -> Dict[str, Any]:
    """Benchmark FIPS 203 ML-KEM-768 + multi-epoch hybrid live PQ-PSK pump."""
    t0 = time.perf_counter()
    ek, dk = MLKEM768.keygen()
    t1 = time.perf_counter()
    ct, ss_enc = MLKEM768.encaps(ek)
    t2 = time.perf_counter()
    ss_dec = MLKEM768.decaps(dk, ct)
    t3 = time.perf_counter()

    pair = run_pairing_handshake()
    pump_a = HybridPqPskPump(pair["res_a"].psk_0, pair["res_a"].chain_key_0, created_at=0.0)
    pump_b = HybridPqPskPump(pair["res_b"].psk_0, pair["res_b"].chain_key_0, created_at=0.0)

    psks = [pump_a.active_psk(0.0)]
    epochs_synced = True
    for ep in (1, 2, 3):
        now = ep * DEFAULT_REFRESH_INTERVAL_S
        init_msg = pump_a.initiate_rekey(now)
        resp_msg = pump_b.respond_rekey(init_msg, now)
        psk_a = pump_a.finalize_rekey(resp_msg, now)
        psk_b = pump_b.active_psk(now)
        if psk_a != psk_b or pump_a.epoch != ep or pump_b.epoch != ep:
            epochs_synced = False
        psks.append(psk_a)

    return {
        "mlkem768_pk_bytes": len(ek),
        "mlkem768_dk_bytes": len(dk),
        "mlkem768_ct_bytes": len(ct),
        "mlkem768_ss_bytes": len(ss_enc),
        "mlkem768_roundtrip_ok": bool(ss_enc == ss_dec),
        "mlkem768_keygen_ms": round((t1 - t0) * 1e3, 3),
        "mlkem768_encaps_ms": round((t2 - t1) * 1e3, 3),
        "mlkem768_decaps_ms": round((t3 - t2) * 1e3, 3),
        "epochs_rotated": 3,
        "all_epochs_synced": epochs_synced,
        "all_epoch_psks_distinct": (len(set(psks)) == len(psks)),
        "refresh_interval_s": DEFAULT_REFRESH_INTERVAL_S,
        "max_age_fail_closed_s": DEFAULT_MAX_AGE_S,
    }


def run_demo() -> Dict[str, Any]:
    """Run full PQP2P demonstration and return JSON-serializable metrics dict."""
    t_start = time.perf_counter()

    pairing_metrics = _run_pairing_benchmark()
    pump_metrics = _run_pq_psk_pump_benchmark()
    nat_standard = sweep_hop_depths(hop_depths=tuple(range(4, 13)), local_nat_hops=2)
    nat_icmp_blackhole = sweep_hop_depths(
        hop_depths=tuple(range(4, 13)),
        local_nat_hops=2,
        icmp_filtered_hops=(4,),
    )
    security_metrics = run_full_security_audit()
    udp_metrics = run_loopback_session(epochs=3, test_tamper=True)

    elapsed_s = round(time.perf_counter() - t_start, 4)
    return {
        "lab": "05_pqp2p_vpn",
        "paper": {
            "arxiv_id": "2612.18453",
            "title": "Removing the Last Trusted Server: Self-Hosted VPNs with Live Post-Quantum Rekeying Through NATs",
            "short_name": "PQP2P",
        },
        "pairing": pairing_metrics,
        "pq_psk_pump": pump_metrics,
        "nat_traversal": {
            "hop_depths_tested": list(range(4, 13)),
            "full_ttl64_rate": nat_standard["full_ttl64_rate"],
            "fixed_ttl7_overall_rate": nat_standard["fixed_ttl7_overall_rate"],
            "fixed_ttl7_short_5_6_rate": nat_standard["fixed_ttl7_short_5_6_rate"],
            "fixed_ttl7_lab_8hop_rate": nat_standard["fixed_ttl7_lab_8hop_rate"],
            "adaptive_overall_rate": nat_standard["adaptive_overall_rate"],
            "adaptive_icmp_blackhole_rate": nat_icmp_blackhole["adaptive_overall_rate"],
            "adaptive_avg_probes": round(float(nat_standard["adaptive_avg_probes"]), 2),
            "per_hop_summary": nat_standard["rows"],
        },
        "security_audit": security_metrics,
        "udp_loopback": udp_metrics,
        "runtime_s": elapsed_s,
    }


def _print_summary(res: Dict[str, Any]) -> None:
    p = res["pairing"]
    q = res["pq_psk_pump"]
    n = res["nat_traversal"]
    s = res["security_audit"]

    print("=" * 74)
    print(f"PQP2P Lab Demo (arXiv:{res['paper']['arxiv_id']}) -- Runtime: {res['runtime_s']:.3f}s")
    print("=" * 74)
    print("[1] Compact Encrypted Pairing Bundle + Commit-Reveal SAS")
    print(
        f"    IPv4 bundle: {p['ipv4_bundle_bytes']}B raw / {p['ipv4_token_bytes']}B b64url "
        f"(limit <= {p['max_bundle_limit_bytes']}B)"
    )
    print(
        f"    IPv6 bundle: {p['ipv6_bundle_bytes']}B raw / {p['ipv6_token_bytes']}B b64url "
        f"| psk_0 agreed={p['psk0_agreed']}"
    )
    print(
        f"    SAS={p['safety_number_6digit']} | MITM bound: 2^-20={p['sas_20bit_mitm_bound']:.2e} "
        f"(<=1e-6) | commit_tamper_caught={p['commit_equivocation_caught']} "
        f"| mitm_mismatch={p['active_mitm_sas_mismatch']}"
    )
    print("[2] Hybrid Live PQ-PSK Pump (X25519 + Pure-NumPy FIPS 203 ML-KEM-768)")
    print(
        f"    Sizes: pk={q['mlkem768_pk_bytes']}B, ct={q['mlkem768_ct_bytes']}B, "
        f"ss={q['mlkem768_ss_bytes']}B, dk={q['mlkem768_dk_bytes']}B"
    )
    print(
        f"    Timings: keygen={q['mlkem768_keygen_ms']:.2f}ms, "
        f"encaps={q['mlkem768_encaps_ms']:.2f}ms, decaps={q['mlkem768_decaps_ms']:.2f}ms"
    )
    print(
        f"    Epochs 0->{q['epochs_rotated']} synced={q['all_epochs_synced']} "
        f"| distinct PSKs={q['all_epoch_psks_distinct']} "
        f"| refresh={int(q['refresh_interval_s'])}s / fail-closed={int(q['max_age_fail_closed_s'])}s"
    )
    print("[3] §7.2 NAT Poisoning Reproduction & Adaptive Stepping / Binary-Search TTL Prober")
    print(
        f"    Full TTL=64 success (hops 4..12): {n['full_ttl64_rate']*100:.1f}%"
    )
    print(
        f"    Fixed TTL=7: hop 8 lab={n['fixed_ttl7_lab_8hop_rate']*100:.1f}% "
        f"| short paths (hops 5-6)={n['fixed_ttl7_short_5_6_rate']*100:.1f}% "
        f"| overall (4..12)={n['fixed_ttl7_overall_rate']*100:.1f}%"
    )
    print(
        f"    Adaptive Prober: overall (4..12)={n['adaptive_overall_rate']*100:.1f}% "
        f"| w/ ICMP blackhole={n['adaptive_icmp_blackhole_rate']*100:.1f}% "
        f"| avg probes={n['adaptive_avg_probes']:.2f}"
    )
    print("[4] Formal Security Audit (pqp2p.pv + Symbolic Dolev-Yao/CRQC Verifier)")
    print(
        f"    Passed: {s['checks_passed']}/{s['checks_total']} checks "
        f"| all_passed={s['all_passed']}"
    )
    for name, info in s["details"].items():
        print(f"      - {name}: {'PASS' if info['passed'] else 'FAIL'}")
    u = res["udp_loopback"]
    print(f"[5] Live Loopback Datagram Harness ({u['transport']})")
    print(
        f"    Pairing dgram={u['pairing_dgram_a_bytes']}B (<=558B: {u['within_558b_limit']}) "
        f"| SAS match={u['sas_matched']} | psk_0 match={u['psk0_matched']}"
    )
    print(
        f"    3-Epoch PQ-PSK: synced={u['all_epoch_psks_matched']} | data={u['data_frames_verified']}/{u['epochs_completed']} "
        f"| wire={u['total_wire_bytes_sent']}B ({u['total_datagrams_sent']} dgrams) | avg_rekey={u['avg_rekey_latency_ms']:.2f}ms"
    )
    print(
        f"    Tamper drop fail-closed: init_mac={u['tamper_init_dropped_fail_closed']} "
        f"| mlkem_ct={u['tamper_resp_ct_dropped_fail_closed']} | state_intact={u['epochs_preserved_after_tamper']}"
    )
    print("=" * 74)


if __name__ == "__main__":
    result = run_demo()
    _print_summary(result)
