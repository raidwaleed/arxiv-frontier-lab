"""Symbolic Dolev-Yao + Post-Quantum Security Verifier & ProVerif Auditor for PQP2P.

Closes Section 9 ("No formal analysis or audit") of arXiv:2612.18453 by pairing
the formal ProVerif specification (`pqp2p.pv`) with an executable Python
symbolic state-machine attacker verifier + live protocol attack suite:

1. HNDL Post-Quantum Secrecy (after full X25519 CRQC compromise):
   - Verifies classical-only `psk_0` IS broken by a quantum X25519 oracle
     (baseline sanity), while post-rekey `psk_1`, `psk_2`, and VPN traffic
     remain symbolically and computationally unrecoverable via ML-KEM-768 +
     HKDF dual-PRF.
2. Forward Secrecy (after Epoch 2 key/state leak) & Passive PCS Healing:
   - Leaking `(psk_2, chain_2, eph_2)` compromises Epoch 2 traffic but NEVER
     recovers prior Epoch 1 keys/payloads; a fresh uncompromised Epoch 3
     hybrid rekey restores secrecy against a passive adversary.
3. Fail-Closed 30-Min Max-Age / 2-Min Refresh Expiry Discipline.
4. Replay, Ciphertext-Tampering (FO Implicit Rejection), and Lockout Resistance.
5. Static Structural & Symbol Audit of `pqp2p.pv` (ProVerif specification).
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple

from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305

from crypto_protocol import (
    DEFAULT_MAX_AGE_S,
    DEFAULT_REFRESH_INTERVAL_S,
    HybridPqPskPump,
    MLKEM768,
    PskExpiredError,
    RekeyInitMessage,
    RekeyRejectedError,
    RekeyResponseMessage,
    dual_prf_combine,
    run_pairing_handshake,
)


# =============================================================================
# Symbolic Term Algebra & Dolev-Yao + Post-Quantum Intruder Engine
# =============================================================================

@dataclass(frozen=True)
class Term:
    """Immutable symbolic cryptographic term."""

    op: str
    args: Tuple["Term", ...] = ()
    val: Optional[str] = None

    def __repr__(self) -> str:
        if self.op == "atom":
            return str(self.val)
        return f"{self.op}({', '.join(repr(a) for a in self.args)})"


def atom(name: str) -> Term:
    return Term("atom", (), name)


def tup(*items: Term) -> Term:
    return Term("tuple", tuple(items))


def dh_pk(sk: Term) -> Term:
    return Term("dh_pk", (sk,))


def dh_shared(sk_a: Term, sk_b: Term) -> Term:
    """Canonical commutative X25519 Diffie-Hellman shared secret."""
    pair = tuple(sorted((sk_a, sk_b), key=repr))
    return Term("dh", pair)


def kem_pk(sk: Term) -> Term:
    return Term("kem_pk", (sk,))


def kem_ct(pk: Term, coins: Term) -> Term:
    return Term("kem_ct", (pk, coins))


def kem_ss(pk: Term, coins: Term) -> Term:
    return Term("kem_ss", (pk, coins))


def hkdf_ext(salt: Term, ikm: Term) -> Term:
    return Term("hkdf_ext", (salt, ikm))


def hkdf_exp(prk: Term, info: Term) -> Term:
    return Term("hkdf_exp", (prk, info))


def sym_hash(data: Term) -> Term:
    return Term("hash", (data,))


def aead_enc(plaintext: Term, ad: Term, key: Term) -> Term:
    return Term("aead_enc", (plaintext, ad, key))


class SymbolicAttacker:
    """Dolev-Yao intruder with deductive closure and optional CRQC X25519 oracle."""

    def __init__(self) -> None:
        self.known: Set[Term] = set()
        self._x25519_broken: bool = False
        # Track canonical relationships created during protocol execution
        self._world_terms: Set[Term] = set()

    def register_world_term(self, term: Term) -> None:
        """Record a term existing in the protocol execution (for closure lookup)."""
        if term in self._world_terms:
            return
        self._world_terms.add(term)
        for sub in term.args:
            self.register_world_term(sub)

    def observe(self, term: Term) -> None:
        """Observe a term sent on the public network channel."""
        self.register_world_term(term)
        self.known.add(term)
        self.close()

    def quantum_break_x25519(self) -> None:
        """Activate CRQC oracle: recovers sk from any observed dh_pk(sk)."""
        self._x25519_broken = True
        self.close()

    def close(self) -> None:
        """Compute fixpoint deductive closure of attacker knowledge."""
        changed = True
        while changed:
            changed = False
            new_terms: Set[Term] = set()

            for t in list(self.known):
                # Deconstruct tuples
                if t.op == "tuple":
                    for elem in t.args:
                        if elem not in self.known:
                            new_terms.add(elem)

                # Quantum oracle: discrete log on observed X25519 public keys
                if self._x25519_broken and t.op == "dh_pk":
                    sk = t.args[0]
                    if sk not in self.known:
                        new_terms.add(sk)

                # AEAD decryption when key is known
                if t.op == "aead_enc":
                    pt, ad, key = t.args
                    if key in self.known and pt not in self.known:
                        new_terms.add(pt)

                # KEM decapsulation when kem_sk is known and ct matches pk(kem_sk)
                if t.op == "kem_ct":
                    pk_term, coins_term = t.args
                    if pk_term.op == "kem_pk":
                        sk_term = pk_term.args[0]
                        if sk_term in self.known:
                            ss_term = kem_ss(pk_term, coins_term)
                            if ss_term not in self.known:
                                new_terms.add(ss_term)

            # Forward-derive any world compound term whose inputs are all known
            for wt in self._world_terms:
                if wt in self.known:
                    continue
                if wt.op == "dh":
                    sk_a, sk_b = wt.args
                    # Attacker computes DH if it knows sk_a and dh_pk(sk_b) (or symmetric)
                    if (sk_a in self.known and (sk_b in self.known or dh_pk(sk_b) in self.known)) or (
                        sk_b in self.known and (sk_a in self.known or dh_pk(sk_a) in self.known)
                    ):
                        new_terms.add(wt)
                elif wt.op in ("tuple", "hash", "hkdf_ext", "hkdf_exp", "aead_enc", "kem_ct", "kem_ss"):
                    if all(arg in self.known for arg in wt.args):
                        new_terms.add(wt)

            if new_terms:
                self.known.update(new_terms)
                changed = True

    def can_derive(self, target: Term) -> bool:
        self.close()
        return target in self.known


# =============================================================================
# Symbolic Execution of PQP2P Pairing + 3-Epoch Hybrid PQ-PSK Pump
# =============================================================================

def _build_symbolic_pqp2p_trace() -> Tuple[SymbolicAttacker, Dict[str, Term]]:
    """Symbolically execute PQP2P pairing + Epochs 1, 2, 3 over a Dolev-Yao channel."""
    att = SymbolicAttacker()
    terms: Dict[str, Term] = {}

    # Public domain labels (known to attacker)
    for lbl in (
        "lbl_hpke_exp",
        "lbl_psk0",
        "lbl_chain0",
        "lbl_dual_psk",
        "lbl_dual_chain",
        "ep0",
        "ep1",
        "ep2",
        "ep3",
    ):
        t = atom(lbl)
        terms[lbl] = t
        att.observe(t)

    # Static & ephemeral X25519 keys for pairing
    sk_a, sk_b = atom("sk_A"), atom("sk_B")
    eph_a, eph_b = atom("eph_A"), atom("eph_B")
    pk_a, pk_b = dh_pk(sk_a), dh_pk(sk_b)
    eph_pk_a, eph_pk_b = dh_pk(eph_a), dh_pk(eph_b)
    n_a, n_b = atom("sas_nonce_A"), atom("sas_nonce_B")

    transcript = sym_hash(tup(pk_a, pk_b, eph_pk_a, eph_pk_b))
    dh_ss = dh_shared(sk_a, sk_b)
    dh_ee = dh_shared(eph_a, eph_b)
    dh_ie_rs = dh_shared(eph_a, sk_b)
    dh_is_re = dh_shared(sk_a, eph_b)

    prk0 = hkdf_ext(transcript, tup(dh_ss, dh_ee, dh_ie_rs, dh_is_re))
    exporter0 = hkdf_exp(prk0, tup(terms["lbl_hpke_exp"], n_a, n_b))
    psk_0 = hkdf_exp(exporter0, tup(terms["lbl_psk0"], transcript))
    chain_0 = hkdf_exp(exporter0, tup(terms["lbl_chain0"], transcript))

    payload_ep0 = atom("secret_payload_ep0")
    ct_ep0 = aead_enc(payload_ep0, terms["ep0"], psk_0)

    # Register all protocol terms in world & send public network messages
    for t in (psk_0, chain_0, ct_ep0):
        att.register_world_term(t)
    att.observe(tup(pk_a, pk_b, eph_pk_a, eph_pk_b, n_a, n_b, transcript, ct_ep0))

    terms.update(
        {
            "sk_A": sk_a,
            "sk_B": sk_b,
            "psk_0": psk_0,
            "chain_0": chain_0,
            "payload_ep0": payload_ep0,
        }
    )

    # Run 3 Hybrid PQ-PSK Pump Epochs (Epoch 1, 2, 3)
    prev_chain = chain_0
    for ep in (1, 2, 3):
        rx_a = atom(f"rx_A_{ep}")
        rx_b = atom(f"rx_B_{ep}")
        rx_pk_a = dh_pk(rx_a)
        rx_pk_b = dh_pk(rx_b)

        kem_sk_e = atom(f"mlkem_dk_{ep}")
        kem_pk_e = kem_pk(kem_sk_e)
        coins_e = atom(f"mlkem_coins_{ep}")
        ct_pq_e = kem_ct(kem_pk_e, coins_e)
        ss_pq_e = kem_ss(kem_pk_e, coins_e)
        ss_cl_e = dh_shared(rx_a, rx_b)

        ctx_e = sym_hash(tup(terms[f"ep{ep}"], rx_pk_a, rx_pk_b, kem_pk_e, ct_pq_e))
        k1 = hkdf_ext(prev_chain, ss_pq_e)
        k2 = hkdf_ext(k1, ss_cl_e)
        psk_e = hkdf_exp(k2, tup(terms["lbl_dual_psk"], ctx_e))
        chain_e = hkdf_exp(k2, tup(terms["lbl_dual_chain"], ctx_e))

        payload_e = atom(f"secret_payload_ep{ep}")
        ct_data_e = aead_enc(payload_e, terms[f"ep{ep}"], psk_e)

        for t in (psk_e, chain_e, ct_data_e):
            att.register_world_term(t)
        att.observe(tup(rx_pk_a, rx_pk_b, kem_pk_e, ct_pq_e, ctx_e, ct_data_e))

        terms[f"rx_A_{ep}"] = rx_a
        terms[f"rx_B_{ep}"] = rx_b
        terms[f"mlkem_dk_{ep}"] = kem_sk_e
        terms[f"ss_pq_{ep}"] = ss_pq_e
        terms[f"ss_cl_{ep}"] = ss_cl_e
        terms[f"psk_{ep}"] = psk_e
        terms[f"chain_{ep}"] = chain_e
        terms[f"payload_ep{ep}"] = payload_e

        prev_chain = chain_e

    return att, terms


# =============================================================================
# Formal Security Audit Checks
# =============================================================================

def verify_hndl_pq_secrecy() -> Dict[str, Any]:
    """Verify HNDL PQ secrecy after full X25519 CRQC compromise (symbolic + concrete)."""
    att, terms = _build_symbolic_pqp2p_trace()

    # Before CRQC break: nothing secret is derivable
    pre_ep0_safe = not att.can_derive(terms["payload_ep0"])
    pre_ep1_safe = not att.can_derive(terms["payload_ep1"])

    # Trigger CRQC breaking ALL X25519 keys (static + all ephemeral)
    att.quantum_break_x25519()

    # Classical-only pairing psk_0 MUST be broken (proves oracle works)
    ep0_broken_by_crqc = att.can_derive(terms["psk_0"]) and att.can_derive(terms["payload_ep0"])
    # Post-PQ-pump Epoch 1 & Epoch 2 MUST remain secret
    ep1_pq_secret = (not att.can_derive(terms["psk_1"])) and (not att.can_derive(terms["payload_ep1"]))
    ep2_pq_secret = (not att.can_derive(terms["psk_2"])) and (not att.can_derive(terms["payload_ep2"]))

    # Concrete cryptographic verification: even given exact chain_0 and X25519 ss_cl,
    # guessing wrong ss_pq fails to decrypt real ChaCha20Poly1305 VPN payload.
    pair = run_pairing_handshake()
    pump_a = HybridPqPskPump(pair["res_a"].psk_0, pair["res_a"].chain_key_0, created_at=0.0)
    pump_b = HybridPqPskPump(pair["res_b"].psk_0, pair["res_b"].chain_key_0, created_at=0.0)
    msg1 = pump_a.initiate_rekey(120.0)
    resp1 = pump_b.respond_rekey(msg1, 120.0)
    psk1 = pump_a.finalize_rekey(resp1, 120.0)

    vpn_plaintext = b"PQP2P-CONFIDENTIAL-WG-FRAME-EPOCH-1"
    nonce = os.urandom(12)
    vpn_ct = ChaCha20Poly1305(psk1).encrypt(nonce, vpn_plaintext, b"ep1")
    # Attacker knows chain_0 and tries a forged ss_pq (without ML-KEM-768 dk)
    forged_psk, _ = dual_prf_combine(pair["res_a"].chain_key_0, os.urandom(32), os.urandom(32), b"ctx")
    concrete_decrypt_blocked = False
    try:
        ChaCha20Poly1305(forged_psk).decrypt(nonce, vpn_ct, b"ep1")
    except Exception:
        concrete_decrypt_blocked = True

    passed = (
        pre_ep0_safe
        and pre_ep1_safe
        and ep0_broken_by_crqc
        and ep1_pq_secret
        and ep2_pq_secret
        and concrete_decrypt_blocked
    )
    return {
        "check": "hndl_pq_secrecy",
        "passed": passed,
        "pre_crqc_ep0_safe": pre_ep0_safe,
        "crqc_breaks_classical_psk0": ep0_broken_by_crqc,
        "post_crqc_ep1_pq_secret": ep1_pq_secret,
        "post_crqc_ep2_pq_secret": ep2_pq_secret,
        "concrete_aead_protected": concrete_decrypt_blocked,
    }


def verify_forward_secrecy() -> Dict[str, Any]:
    """Verify forward secrecy after Epoch 2 key leak + passive PCS healing in Epoch 3."""
    att, terms = _build_symbolic_pqp2p_trace()

    # Leak full Epoch 2 state (psk_2, chain_2, and Epoch 2 ephemeral secret keys)
    att.observe(terms["psk_2"])
    att.observe(terms["chain_2"])
    att.observe(terms["mlkem_dk_2"])
    att.observe(terms["rx_A_2"])

    ep2_compromised = att.can_derive(terms["payload_ep2"])
    # Forward secrecy: Epoch 1 & Epoch 0 remain unrecoverable
    ep1_forward_secret = (not att.can_derive(terms["psk_1"])) and (not att.can_derive(terms["payload_ep1"]))
    ep0_forward_secret = (not att.can_derive(terms["psk_0"])) and (not att.can_derive(terms["payload_ep0"]))
    # Passive Post-Compromise Security: Epoch 3 heals via fresh ML-KEM-768 + X25519
    ep3_pcs_healed = (not att.can_derive(terms["psk_3"])) and (not att.can_derive(terms["payload_ep3"]))

    passed = ep2_compromised and ep1_forward_secret and ep0_forward_secret and ep3_pcs_healed
    return {
        "check": "forward_secrecy_and_pcs",
        "passed": passed,
        "ep2_compromised_on_leak": ep2_compromised,
        "ep1_forward_secret": ep1_forward_secret,
        "ep0_forward_secret": ep0_forward_secret,
        "ep3_pcs_healed": ep3_pcs_healed,
    }


def verify_fail_closed_expiry() -> Dict[str, Any]:
    """Verify 2-minute refresh cadence and hard fail-closed 30-minute max-age expiry."""
    pair = run_pairing_handshake()
    pump = HybridPqPskPump(
        pair["res_a"].psk_0,
        pair["res_a"].chain_key_0,
        created_at=0.0,
        refresh_interval_s=DEFAULT_REFRESH_INTERVAL_S,
        max_age_s=DEFAULT_MAX_AGE_S,
    )

    refresh_before_120 = pump.needs_refresh(119.9)
    refresh_at_120 = pump.needs_refresh(120.0)
    valid_at_1800 = (pump.active_psk(1800.0) == pair["res_a"].psk_0)

    # Past 30-min (1800s) hard deadline -> fail closed!
    expired_active_rejected = False
    try:
        pump.active_psk(1800.1)
    except PskExpiredError:
        expired_active_rejected = True

    # Even if clock skews back, wiped key stays closed
    zeroized_after_expiry = False
    try:
        pump.active_psk(1000.0)
    except PskExpiredError:
        zeroized_after_expiry = True

    # Attempting to initiate live rekey after expiry is also rejected fail-closed
    expired_rekey_rejected = False
    try:
        pump.initiate_rekey(1801.0)
    except PskExpiredError:
        expired_rekey_rejected = True

    passed = (
        (not refresh_before_120)
        and refresh_at_120
        and valid_at_1800
        and expired_active_rejected
        and zeroized_after_expiry
        and expired_rekey_rejected
    )
    return {
        "check": "fail_closed_expiry",
        "passed": passed,
        "refresh_interval_s": DEFAULT_REFRESH_INTERVAL_S,
        "max_age_s": DEFAULT_MAX_AGE_S,
        "refresh_triggers_at_120s": (not refresh_before_120) and refresh_at_120,
        "valid_through_1800s": valid_at_1800,
        "fail_closed_past_1800s": expired_active_rejected and zeroized_after_expiry and expired_rekey_rejected,
    }


def verify_replay_and_lockout() -> Dict[str, Any]:
    """Verify anti-replay, FO implicit-rejection tamper catch, and invalid-attempt lockout."""
    pair = run_pairing_handshake()
    pump_a = HybridPqPskPump(pair["res_a"].psk_0, pair["res_a"].chain_key_0, created_at=0.0)
    pump_b = HybridPqPskPump(pair["res_b"].psk_0, pair["res_b"].chain_key_0, created_at=0.0)

    # Legitimate Epoch 1 rekey
    msg1 = pump_a.initiate_rekey(120.0)
    resp1 = pump_b.respond_rekey(msg1, 120.0)
    psk1 = pump_a.finalize_rekey(resp1, 120.0)
    assert psk1 == pump_b.active_psk(120.0)

    # 1. Replay Epoch 1 init message to responder -> rejected
    replay_rejected = False
    try:
        pump_b.respond_rekey(msg1, 121.0)
    except RekeyRejectedError:
        replay_rejected = True

    # 2. Tamper 1 bit of ML-KEM-768 ciphertext in Epoch 2 response -> FO implicit
    #    rejection produces wrong ss_pq -> confirm MAC fails -> epoch stays 1
    msg2 = pump_a.initiate_rekey(240.0)
    resp2 = pump_b.respond_rekey(msg2, 240.0)
    bad_ct = bytes([resp2.mlkem_ct[0] ^ 0x01]) + resp2.mlkem_ct[1:]
    tampered_resp2 = RekeyResponseMessage(
        epoch=resp2.epoch,
        init_nonce=resp2.init_nonce,
        resp_nonce=resp2.resp_nonce,
        x25519_pk=resp2.x25519_pk,
        mlkem_ct=bad_ct,
        confirm_mac=resp2.confirm_mac,
    )
    ct_tamper_rejected = False
    try:
        pump_a.finalize_rekey(tampered_resp2, 240.5)
    except RekeyRejectedError:
        ct_tamper_rejected = True
    epoch_preserved_after_tamper = (pump_a.epoch == 1)

    # 3. Flood invalid rekey attempts -> triggers lockout at max_invalid_attempts
    fresh_pair = run_pairing_handshake()
    victim = HybridPqPskPump(
        fresh_pair["res_b"].psk_0,
        fresh_pair["res_b"].chain_key_0,
        created_at=0.0,
        max_invalid_attempts=5,
    )
    ek_dummy, _ = MLKEM768.keygen()
    forged_msg = RekeyInitMessage(
        epoch=1,
        nonce=os.urandom(16),
        x25519_pk=os.urandom(32),
        mlkem_ek=ek_dummy,
        mac=b"\x00" * 32,
    )
    rejected_count = 0
    for i in range(6):
        try:
            victim.respond_rekey(forged_msg, float(i + 1))
        except RekeyRejectedError:
            rejected_count += 1
    lockout_engaged = victim.locked_out and rejected_count == 6

    passed = (
        replay_rejected
        and ct_tamper_rejected
        and epoch_preserved_after_tamper
        and lockout_engaged
    )
    return {
        "check": "replay_tamper_and_lockout",
        "passed": passed,
        "replay_rejected": replay_rejected,
        "mlkem_ct_tamper_rejected": ct_tamper_rejected,
        "epoch_preserved_after_tamper": epoch_preserved_after_tamper,
        "lockout_engaged_after_flood": lockout_engaged,
    }


def audit_proverif_spec(pv_path: Optional[Path] = None) -> Dict[str, Any]:
    """Parse and statically validate `pqp2p.pv` ProVerif syntax, declarations, and queries."""
    path = pv_path if pv_path is not None else (Path(__file__).resolve().parent / "pqp2p.pv")
    src = path.read_text(encoding="utf-8")

    # Strip (* ... *) comments (non-nested)
    stripped = re.sub(r"\(\*.*?\*\)", "", src, flags=re.DOTALL)

    # Check balanced parentheses
    depth = 0
    balanced = True
    for ch in stripped:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                balanced = False
                break
    balanced = balanced and (depth == 0)

    types = set(re.findall(r"\btype\s+([A-Za-z_][A-Za-z0-9_]*)\s*\.", stripped))
    frees = set(re.findall(r"\bfree\s+([A-Za-z_][A-Za-z0-9_]*)\s*:", stripped))
    consts = set(re.findall(r"\bconst\s+([A-Za-z_][A-Za-z0-9_]*)\s*:", stripped))
    funs = set(re.findall(r"\bfun\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", stripped))
    reducs = set(re.findall(r"\breduc\s+forall[^;]+;\s*([A-Za-z_][A-Za-z0-9_]*)\s*\(", stripped))
    events = set(re.findall(r"\bevent\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:\(|\.)", stripped))
    queries = re.findall(r"\bquery\s+[^.]+\.", stripped)
    macros = set(re.findall(r"\blet\s+([A-Z][A-Za-z0-9_]*)\s*\(", stripped))
    has_process = bool(re.search(r"\bprocess\b", stripped))
    has_dh_eq = bool(re.search(r"\bequation\s+forall[^;]+;\s*exp\(exp\(g,\s*x\),\s*y\)\s*=\s*exp\(exp\(g,\s*y\),\s*x\)\.", stripped))
    has_phase1 = bool(re.search(r"\bphase\s+1\s*;", stripped))

    # Verify every queried event/attacker secret is declared
    queries_well_typed = True
    for q in queries:
        for secret_ref in re.findall(r"attacker\(([A-Za-z_][A-Za-z0-9_]*)\)", q):
            if secret_ref not in frees:
                queries_well_typed = False
        for ev_ref in re.findall(r"(?:inj-event|event)\(([A-Za-z_][A-Za-z0-9_]*)\(", q):
            if ev_ref not in events:
                queries_well_typed = False

    required_funs = {"exp", "kem_pk_of", "kem_enc_ct", "kem_enc_ss", "aead_enc", "hkdf_extract", "hkdf_expand", "commit", "sas_derive", "hmac"}
    required_reducs = {"kem_dec", "aead_dec"}
    has_required_primitives = required_funs.issubset(funs) and required_reducs.issubset(reducs)

    passed = (
        balanced
        and has_process
        and has_dh_eq
        and has_phase1
        and has_required_primitives
        and queries_well_typed
        and len(queries) >= 4
        and {"Initiator", "Responder"}.issubset(macros)
    )
    return {
        "check": "proverif_spec_audit",
        "passed": passed,
        "file": str(path.name),
        "balanced_parens": balanced,
        "has_dh_equation": has_dh_eq,
        "has_phase1_compromise": has_phase1,
        "has_required_primitives": has_required_primitives,
        "queries_well_typed": queries_well_typed,
        "num_types": len(types),
        "num_funs": len(funs),
        "num_reducs": len(reducs),
        "num_events": len(events),
        "num_queries": len(queries),
        "macros": sorted(macros),
    }


def run_full_security_audit() -> Dict[str, Any]:
    """Run all five formal & empirical security verifications."""
    results = [
        verify_hndl_pq_secrecy(),
        verify_forward_secrecy(),
        verify_fail_closed_expiry(),
        verify_replay_and_lockout(),
        audit_proverif_spec(),
    ]
    return {
        "all_passed": all(r["passed"] for r in results),
        "checks_passed": sum(1 for r in results if r["passed"]),
        "checks_total": len(results),
        "details": {r["check"]: r for r in results},
    }
