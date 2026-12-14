# Lab 05 — PQP2P: Self-Hosted Post-Quantum P2P VPN & NAT Traversal

Implementation, novel §7.2 NAT traversal extension, and §9 formal security audit for:

> **Removing the Last Trusted Server: Self-Hosted VPNs with Live Post-Quantum Rekeying Through NATs** (PQP2P, [arXiv:2612.18453](https://arxiv.org/abs/2612.18453))

## Architecture & Files

| File | Role |
|---|---|
| `crypto_protocol.py` | Compact `<=558B` HPKE-style encrypted pairing bundle (X25519 + HKDF-SHA256 + ChaCha20Poly1305), 6-digit / 20-bit Commit-Reveal SAS (`p_MITM <= 10^-6`), pure-Python/NumPy **FIPS 203 ML-KEM-768** (`1184B pk`, `1088B ct`, `32B ss`, `2400B dk`, vectorized NTT over `Z_3329[X]/(X^256+1)` + FO implicit rejection), and Hybrid Live PQ-PSK Pump with HKDF dual-PRF chaining and fail-closed `120s` refresh / `1800s` max-age expiry. |
| `nat_sim.py` | **Novel extension closing §7.2**: stateful Linux-netfilter-style `cgnat-eif` + unfiltered home-router NAT poisoning simulator across hop depths `4..12`. Reproduces fixed `TTL=7` working on 8-hop lab topologies yet failing on short operator paths (`hops 5–6`), and implements **`AdaptiveTtlProber`** (non-poisoning decoy-port binary search + safe ascending TTL stepping, tolerant of ICMP-filtered core hops). |
| `pqp2p.pv` | **Novel extension closing §9**: formal ProVerif specification modeling PQP2P pairing bundles, Commit-Reveal SAS, HPKE exporter (`psk_0`), dual-PRF X25519 + ML-KEM-768 PSK pump, and a two-phase post-quantum CRQC + Epoch 2 compromise model with secrecy & injective agreement queries. |
| `security_audit.py` | Executable Python symbolic Dolev-Yao + CRQC state-machine attacker verifier + `pqp2p.pv` static validator verifying: (1) HNDL PQ secrecy after full X25519 compromise, (2) Forward Secrecy after Epoch 2 leak + passive PCS healing, (3) fail-closed expiry, (4) replay / ciphertext-tamper / lockout resistance, and (5) ProVerif spec soundness. |
| `udp_harness.py` | **Phase 2 live loopback UDP harness**: two concurrent peers exchanging `<=558B` pairing bundles, Commit-Reveal SAS, 3 rotating `X25519 + ML-KEM-768` PSK epochs, encrypted ChaCha20Poly1305 tunnel frames, and fail-closed tamper-drop checks over real `127.0.0.1` `SOCK_DGRAM` sockets (with automatic kernel `AF_UNIX` `SOCK_DGRAM` fallback under zero-network sandboxes; pass `--require-inet` for strict `AF_INET`). |
| `verify_proverif.sh` | Executable runner invoking local `proverif`, Docker ProVerif, or companion Python symbolic audit (`--symbolic-only`) on `pqp2p.pv`. |
| `UPSTREAM_AUDIT_PACKET.md` | Ready-to-submit upstream contribution packet closing Section 9 (ProVerif formal model + 4 queries + Docker/local commands) and Section 7.2 (`AdaptiveTtlProber` design + empirical table). |
| `demo.py` | Runnable end-to-end benchmark (`<0.2s`) exposing `run_demo() -> dict`. |
| `test_lab.py` | 19 `unittest` tests covering FIPS 203 algebra/wire sizes, pairing/SAS tamper & MITM bounds, PSK pump lifecycle, §7.2 NAT topologies, formal security audit, live UDP loopback harness, upstream audit packet, and demo contract. |

## Verified Headline Metrics

- **Encrypted Pairing Bundle**: `158B` raw / `212B` base64url (IPv4) and `170B` raw / `228B` base64url (IPv6) — well within the `<=558B` limit; Commit-Reveal SAS bounds active MITM success to `2^-20 = 9.54e-7 <= 10^-6`.
- **Hybrid Live PQ-PSK Pump**: exact FIPS 203 ML-KEM-768 sizes (`1184B pk`, `1088B ct`, `32B ss`, `2400B dk`), `~0.5–0.6 ms` per keygen/encaps/decaps in pure NumPy, `120s` refresh cadence, hard fail-closed `1800s` expiry.
- **§7.2 NAT Traversal Sweep (`hops 4..12`)**:
  - Full `TTL=64`: **0.0%** (poisons remote `cgnat-eif` + unfiltered home router).
  - Fixed `TTL=7`: **100.0%** on 8-hop lab topology, **0.0%** on short operator paths (`hops 5–6`), **55.6%** overall.
  - **`AdaptiveTtlProber` (novel)**: **100.0%** across all hop depths `4..12` (including ICMP-filtered core hops and 3-tier local CGNAT), **0%** remote NAT poisoning, `8.89` avg packets.
- **Formal Security Audit (§9)**: **5/5** checks passing (HNDL PQ secrecy, forward secrecy + PCS, fail-closed expiry, replay/tamper/lockout resistance, `pqp2p.pv` audit).
- **Live Loopback UDP Harness (`udp_harness.py`)**: `162B` UDP pairing datagram (`<=558B`), `1279B` `RekeyInit` / `1199B` `RekeyResp` datagrams (zero MTU fragmentation), `11,844B` total across `22` datagrams, `3/3` PQ-PSK epochs synced + `3/3` encrypted tunnel frames verified in `~0.05–0.07s`, live tampered init MAC and 1-bit flipped ML-KEM-768 ciphertext both dropped fail-closed.

## Usage

```bash
python3 -m unittest discover -s /Users/a2251/.gemini/antigravity/scratch/arxiv-frontier-lab/05_pqp2p_vpn -v
python3 /Users/a2251/.gemini/antigravity/scratch/arxiv-frontier-lab/05_pqp2p_vpn/demo.py
python3 /Users/a2251/.gemini/antigravity/scratch/arxiv-frontier-lab/05_pqp2p_vpn/udp_harness.py --require-inet
/Users/a2251/.gemini/antigravity/scratch/arxiv-frontier-lab/05_pqp2p_vpn/verify_proverif.sh
```
