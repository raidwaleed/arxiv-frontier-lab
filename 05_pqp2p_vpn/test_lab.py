"""Comprehensive unittest suite for Lab 05: PQP2P (arXiv:2612.18453)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

_LAB_DIR = str(Path(__file__).resolve().parent)
if _LAB_DIR not in sys.path:
    sys.path.insert(0, _LAB_DIR)

import crypto_protocol as cp
import demo
import nat_sim
import security_audit
import udp_harness


class TestMLKEM768(unittest.TestCase):
    """Verify exact FIPS 203 ML-KEM-768 algebra, wire sizes, and FO implicit rejection."""

    def test_ntt_roundtrip_and_negacyclic_mul(self) -> None:
        rng = np.random.default_rng(42)
        f = rng.integers(0, cp.MLKEM768_Q, size=256, dtype=np.int32)
        g = rng.integers(0, cp.MLKEM768_Q, size=256, dtype=np.int32)
        self.assertTrue(np.array_equal(cp.inv_ntt(cp.ntt(f)), f))

        # Reference schoolbook multiplication mod (X^256 + 1, q=3329)
        conv = np.convolve(f.astype(np.int64), g.astype(np.int64))
        ref = np.zeros(256, dtype=np.int64)
        ref[:256] += conv[:256]
        ref[: len(conv) - 256] -= conv[256:]
        ref = (ref % cp.MLKEM768_Q).astype(np.int32)

        got = cp.inv_ntt(cp.multiply_ntts(cp.ntt(f), cp.ntt(g)))
        self.assertTrue(np.array_equal(got, ref))

    def test_exact_sizes_and_repeated_roundtrips(self) -> None:
        for _ in range(5):
            ek, dk = cp.MLKEM768.keygen()
            self.assertEqual(len(ek), 1184)
            self.assertEqual(len(dk), 2400)
            ct, ss_enc = cp.MLKEM768.encaps(ek)
            self.assertEqual(len(ct), 1088)
            self.assertEqual(len(ss_enc), 32)
            ss_dec = cp.MLKEM768.decaps(dk, ct)
            self.assertEqual(ss_enc, ss_dec)

    def test_deterministic_seeded_keygen_and_encaps(self) -> None:
        d = bytes(range(32))
        z = bytes(range(32, 64))
        m = bytes(range(64, 96))
        ek1, dk1 = cp.MLKEM768.keygen(seed_d=d, seed_z=z)
        ek2, dk2 = cp.MLKEM768.keygen(seed_d=d, seed_z=z)
        self.assertEqual(ek1, ek2)
        self.assertEqual(dk1, dk2)

        ct1, ss1 = cp.MLKEM768.encaps(ek1, seed_m=m)
        ct2, ss2 = cp.MLKEM768.encaps(ek2, seed_m=m)
        self.assertEqual(ct1, ct2)
        self.assertEqual(ss1, ss2)
        self.assertEqual(cp.MLKEM768.decaps(dk1, ct1), ss1)

    def test_fo_implicit_rejection_on_bitflip(self) -> None:
        ek, dk = cp.MLKEM768.keygen()
        ct, ss_valid = cp.MLKEM768.encaps(ek)
        # Flip 1 bit in c1 and 1 bit in c2
        for byte_idx in (0, 500, 1087):
            ct_corrupt = ct[:byte_idx] + bytes([ct[byte_idx] ^ 0x01]) + ct[byte_idx + 1 :]
            ss_rej = cp.MLKEM768.decaps(dk, ct_corrupt)
            self.assertEqual(len(ss_rej), 32)
            self.assertNotEqual(ss_rej, ss_valid)

    def test_encaps_rejects_invalid_modulus_key(self) -> None:
        ek, _ = cp.MLKEM768.keygen()
        # Craft 12-bit coefficient 0xFFF = 4095 >= 3329 in first 3 bytes
        bad_ek = b"\xff\xff\xff" + ek[3:]
        with self.assertRaises(ValueError):
            cp.MLKEM768.encaps(bad_ek)


class TestPairingAndSAS(unittest.TestCase):
    """Verify <=558B pairing bundle, HPKE-style encryption, and Commit-Reveal SAS."""

    def test_pairing_bundle_under_558_bytes_ipv4_and_ipv6(self) -> None:
        for ip_a, ip_b in (
            ("198.51.100.10", "203.0.113.42"),
            ("2001:db8:85a3::8a2e:370:7334", "2001:db8:1234::9999"),
        ):
            res = cp.run_pairing_handshake(init_ip=ip_a, resp_ip=ip_b)
            self.assertLessEqual(res["bundle_a_bytes"], 558)
            self.assertLessEqual(res["bundle_b_bytes"], 558)
            self.assertLessEqual(res["token_a_bytes"], 558)
            self.assertLessEqual(res["token_b_bytes"], 558)
            self.assertEqual(res["res_a"].psk_0, res["res_b"].psk_0)
            self.assertEqual(res["res_a"].chain_key_0, res["res_b"].chain_key_0)
            self.assertEqual(res["res_a"].safety_number, res["res_b"].safety_number)
            self.assertEqual(len(res["res_a"].safety_number.digits_6), 6)
            self.assertLessEqual(res["res_a"].safety_number.mitm_bound_20bit, 1e-6)
            self.assertLessEqual(res["res_a"].safety_number.mitm_bound_6digit, 1e-6)

    def test_tampered_bundle_aead_rejected(self) -> None:
        alice = cp.PairingPeer(0, "198.51.100.10", 51820, "10.66.0.1")
        bob = cp.PairingPeer(1, "203.0.113.42", 51820, "10.66.0.2")
        bundle_a = alice.create_pairing_bundle(bob.static_pk)
        raw = bytearray(bundle_a.serialize())
        raw[-1] ^= 0x01  # Flip bit in Poly1305 tag
        tampered = cp.EncryptedPairingBundle.deserialize(bytes(raw))
        with self.assertRaises(cp.PairingVerificationError):
            bob.open_pairing_bundle(tampered)

    def test_sas_commit_reveal_catches_equivocation(self) -> None:
        alice = cp.PairingPeer(0, "198.51.100.10", 51820, "10.66.0.1")
        bob = cp.PairingPeer(1, "203.0.113.42", 51820, "10.66.0.2")
        alice.create_pairing_bundle(bob.static_pk)
        bundle_b = bob.create_pairing_bundle(alice.static_pk)
        with self.assertRaises(cp.PairingVerificationError):
            alice.complete_pairing(bundle_b, os.urandom(32))

    def test_active_mitm_breaks_sas_match(self) -> None:
        # 20 independent active MITM runs must produce 0/20 accidental 6-digit collisions
        collisions = 0
        for _ in range(20):
            alice = cp.PairingPeer(0, "198.51.100.10", 51820, "10.66.0.1")
            bob = cp.PairingPeer(1, "203.0.113.42", 51820, "10.66.0.2")
            mitm_a = cp.PairingPeer(1, "203.0.113.99", 51820, "10.66.0.9")
            mitm_b = cp.PairingPeer(0, "198.51.100.99", 51820, "10.66.0.8")
            alice.create_pairing_bundle(mitm_a.static_pk)
            b_ma = mitm_a.create_pairing_bundle(alice.static_pk)
            b_mb = mitm_b.create_pairing_bundle(bob.static_pk)
            bob.create_pairing_bundle(mitm_b.static_pk)
            ra = alice.complete_pairing(b_ma, mitm_a.sas_nonce)
            rb = bob.complete_pairing(b_mb, mitm_b.sas_nonce)
            if ra.safety_number.digits_6 == rb.safety_number.digits_6:
                collisions += 1
        self.assertEqual(collisions, 0)


class TestHybridPqPskPump(unittest.TestCase):
    """Verify multi-epoch hybrid PQ-PSK rotation, dual-PRF, and fail-closed discipline."""

    def test_multi_epoch_rotation_and_distinct_keys(self) -> None:
        pair = cp.run_pairing_handshake()
        pump_a = cp.HybridPqPskPump(pair["res_a"].psk_0, pair["res_a"].chain_key_0, created_at=0.0)
        pump_b = cp.HybridPqPskPump(pair["res_b"].psk_0, pair["res_b"].chain_key_0, created_at=0.0)

        seen_psks = {pump_a.active_psk(0.0)}
        for ep in range(1, 5):
            now = ep * 120.0
            self.assertTrue(pump_a.needs_refresh(now))
            init_msg = pump_a.initiate_rekey(now)
            self.assertEqual(len(init_msg.mlkem_ek), 1184)
            resp_msg = pump_b.respond_rekey(init_msg, now)
            self.assertEqual(len(resp_msg.mlkem_ct), 1088)
            psk_a = pump_a.finalize_rekey(resp_msg, now)
            psk_b = pump_b.active_psk(now)
            self.assertEqual(psk_a, psk_b)
            self.assertNotIn(psk_a, seen_psks)
            seen_psks.add(psk_a)
            self.assertEqual(pump_a.epoch, ep)
            self.assertEqual(pump_b.epoch, ep)

    def test_fail_closed_30min_expiry(self) -> None:
        pair = cp.run_pairing_handshake()
        pump = cp.HybridPqPskPump(pair["res_a"].psk_0, pair["res_a"].chain_key_0, created_at=100.0)
        self.assertFalse(pump.needs_refresh(219.0))
        self.assertTrue(pump.needs_refresh(220.0))
        self.assertEqual(pump.active_psk(1900.0), pair["res_a"].psk_0)
        with self.assertRaises(cp.PskExpiredError):
            pump.active_psk(1900.1)
        # Once expired and wiped, remains closed
        with self.assertRaises(cp.PskExpiredError):
            pump.initiate_rekey(1901.0)


class TestNatSimulation(unittest.TestCase):
    """Verify §7.2 NAT poisoning reproduction and Adaptive TTL Prober across hops 4..12."""

    def test_reproduces_fixed_ttl7_failure_on_short_paths_and_success_on_8hop(self) -> None:
        sweep = nat_sim.sweep_hop_depths(hop_depths=tuple(range(4, 13)), local_nat_hops=2)
        self.assertEqual(sweep["full_ttl64_rate"], 0.0)
        self.assertEqual(sweep["fixed_ttl7_short_5_6_rate"], 0.0)
        self.assertEqual(sweep["fixed_ttl7_lab_8hop_rate"], 1.0)
        self.assertEqual(sweep["adaptive_overall_rate"], 1.0)

        # Verify every hop 4..12 had zero remote poisoning under Adaptive Prober
        for row in sweep["rows"]:
            self.assertTrue(row["adaptive_connected"], msg=f"Failed at hop {row['path_hops']}")
            self.assertFalse(row["adaptive_poisoned"])
            self.assertEqual(row["adaptive_estimated_hop"], row["path_hops"])

    def test_adaptive_prober_handles_icmp_blackhole_and_deeper_local_nat(self) -> None:
        # Single ICMP-filtered core hop across 4..12
        sweep_icmp = nat_sim.sweep_hop_depths(
            hop_depths=tuple(range(4, 13)),
            local_nat_hops=2,
            icmp_filtered_hops=(4,),
        )
        self.assertEqual(sweep_icmp["adaptive_overall_rate"], 1.0)

        # Multi-tier 3-hop local CGNAT across 5..12
        sweep_deep = nat_sim.sweep_hop_depths(
            hop_depths=tuple(range(5, 13)),
            local_nat_hops=3,
        )
        self.assertEqual(sweep_deep["adaptive_overall_rate"], 1.0)


class TestSecurityAuditAndProVerif(unittest.TestCase):
    """Verify formal security audit checks and ProVerif .pv specification."""

    def test_full_security_audit_all_pass(self) -> None:
        audit = security_audit.run_full_security_audit()
        self.assertTrue(audit["all_passed"], msg=json.dumps(audit, indent=2))
        self.assertEqual(audit["checks_passed"], 5)
        self.assertEqual(audit["checks_total"], 5)

    def test_proverif_file_exists_and_valid(self) -> None:
        pv_file = Path(__file__).resolve().parent / "pqp2p.pv"
        self.assertTrue(pv_file.is_file())
        res = security_audit.audit_proverif_spec(pv_file)
        self.assertTrue(res["passed"])
        self.assertTrue(res["balanced_parens"])
        self.assertTrue(res["has_dh_equation"])
        self.assertTrue(res["has_phase1_compromise"])
        self.assertGreaterEqual(res["num_queries"], 4)


class TestDemoContract(unittest.TestCase):
    """Verify `demo.run_demo()` returns JSON-serializable dict quickly (<5s)."""

    def test_run_demo_contract_and_speed(self) -> None:
        result = demo.run_demo()
        self.assertIsInstance(result, dict)
        # Must be strictly JSON-serializable
        encoded = json.dumps(result)
        self.assertGreater(len(encoded), 100)
        self.assertLess(result["runtime_s"], 5.0)
        self.assertTrue(result["pairing"]["within_558b_limit"])
        self.assertTrue(result["pq_psk_pump"]["mlkem768_roundtrip_ok"])
        self.assertEqual(result["nat_traversal"]["adaptive_overall_rate"], 1.0)
        self.assertEqual(result["nat_traversal"]["fixed_ttl7_short_5_6_rate"], 0.0)
        self.assertEqual(result["nat_traversal"]["fixed_ttl7_lab_8hop_rate"], 1.0)
        self.assertTrue(result["security_audit"]["all_passed"])
        self.assertTrue(result["udp_loopback"]["all_epoch_psks_matched"])
        self.assertTrue(result["udp_loopback"]["tamper_resp_ct_dropped_fail_closed"])


class TestUdpLoopbackHarness(unittest.TestCase):
    """Verify live two-peer UDP loopback harness: pairing, 3 PQ-PSK epochs, and tamper drops."""

    def test_wire_framing_roundtrip_and_rejection(self) -> None:
        ek, _ = cp.MLKEM768.keygen()
        ct, _ = cp.MLKEM768.encaps(ek)
        init_msg = cp.RekeyInitMessage(
            epoch=1,
            nonce=os.urandom(16),
            x25519_pk=os.urandom(32),
            mlkem_ek=ek,
            mac=os.urandom(32),
        )
        raw_init = udp_harness.encode_rekey_init(init_msg)
        self.assertEqual(len(raw_init), 1272)
        self.assertEqual(udp_harness.decode_rekey_init(raw_init), init_msg)

        resp_msg = cp.RekeyResponseMessage(
            epoch=1,
            init_nonce=init_msg.nonce,
            resp_nonce=os.urandom(16),
            x25519_pk=os.urandom(32),
            mlkem_ct=ct,
            confirm_mac=os.urandom(32),
        )
        raw_resp = udp_harness.encode_rekey_resp(resp_msg)
        self.assertEqual(len(raw_resp), 1192)
        self.assertEqual(udp_harness.decode_rekey_resp(raw_resp), resp_msg)

        frame = udp_harness.pack_frame(udp_harness.MSG_REKEY_INIT, raw_init)
        self.assertEqual(len(frame), 1279)
        mtype, payload = udp_harness.unpack_frame(frame)
        self.assertEqual(mtype, udp_harness.MSG_REKEY_INIT)
        self.assertEqual(payload, raw_init)

        with self.assertRaises(ValueError):
            udp_harness.unpack_frame(b"BAD!" + frame[4:])

    def test_live_loopback_3_epochs_and_tamper_rejection(self) -> None:
        res = udp_harness.run_loopback_session(epochs=3, test_tamper=True)
        self.assertIn(res["transport"], ("udp_loopback_127.0.0.1", "unix_dgram_sandbox_fallback"))
        self.assertTrue(res["within_558b_limit"])
        self.assertLessEqual(res["pairing_dgram_a_bytes"], 558)
        self.assertLessEqual(res["pairing_dgram_b_bytes"], 558)
        self.assertTrue(res["sas_matched"])
        self.assertTrue(res["psk0_matched"])
        self.assertEqual(res["epochs_completed"], 3)
        self.assertTrue(res["all_epoch_psks_matched"])
        self.assertTrue(res["all_epoch_psks_distinct"])
        self.assertEqual(res["data_frames_verified"], 3)
        self.assertEqual(res["rekey_init_dgram_bytes"], 1279)
        self.assertEqual(res["rekey_resp_dgram_bytes"], 1199)
        self.assertEqual(res["total_wire_bytes_sent"], res["total_wire_bytes_received"])
        self.assertEqual(res["total_datagrams_sent"], res["total_datagrams_received"])
        self.assertEqual(len(res["per_epoch_latency_ms"]), 3)
        self.assertTrue(res["tamper_init_dropped_fail_closed"])
        self.assertTrue(res["tamper_resp_ct_dropped_fail_closed"])
        self.assertTrue(res["epochs_preserved_after_tamper"])
        self.assertLess(res["runtime_s"], 3.0)

    def test_upstream_audit_packet_and_verify_script(self) -> None:
        lab_dir = Path(__file__).resolve().parent
        packet = lab_dir / "UPSTREAM_AUDIT_PACKET.md"
        script = lab_dir / "verify_proverif.sh"
        self.assertTrue(packet.is_file())
        self.assertTrue(script.is_file())

        text = packet.read_text(encoding="utf-8")
        for needle in ("pqp2p.pv", "AdaptiveTtlProber", "secret_ep1_payload", "PairedResp", "RekeyInitCompleted", "docker run"):
            self.assertIn(needle, text)

        # Verify shell syntax & executable symbolic-only run
        syntax = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
        self.assertEqual(syntax.returncode, 0, msg=syntax.stderr)
        sym_run = subprocess.run(
            ["bash", str(script), "--symbolic-only"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(sym_run.returncode, 0, msg=sym_run.stderr)
        self.assertIn('"all_passed": true', sym_run.stdout)


if __name__ == "__main__":
    unittest.main()
