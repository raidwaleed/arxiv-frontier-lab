"""PQP2P Cryptographic Protocol Implementation (arXiv:2612.18453).

Implements the three core cryptographic pillars of PQP2P:
1. Compact Encrypted Pairing Bundle (<= 558 bytes):
   - Real X25519 + HKDF-SHA256 + ChaCha20Poly1305 HPKE-style single-shot
     encryption and transcript-bound initial `psk_0` + HPKE exporter derivation.
2. Commit-Reveal Safety Number (SAS):
   - 6-digit / 20-bit commit-reveal Short Authentication String bounding active
     MITM success to <= 10^-6, with cryptographic tamper/equivocation detection.
3. Hybrid Live PQ-PSK Pump:
   - Real classical X25519 + pure-Python/NumPy FIPS 203 ML-KEM-768
     (exact sizes: 1184B pk, 1088B ct, 32B ss, 2400B dk, real NTT over
     Z_3329[X]/(X^256+1), Module-LWE k=3, FO implicit rejection)
   - Combined via HKDF-SHA256 dual-PRF into rotating WireGuard epoch PSKs
     with 2-minute refresh cadence and fail-closed 30-minute max-age expiry.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import ipaddress
import os
import struct
from dataclasses import dataclass, field
from typing import Dict, Optional, Set, Tuple

import numpy as np
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import x25519
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

# =============================================================================
# Constants & Protocol Parameters
# =============================================================================

MAX_PAIRING_BUNDLE_BYTES: int = 558
PAIRING_MAGIC: bytes = b"PQP2"
PAIRING_VERSION: int = 1

# FIPS 203 ML-KEM-768 exact constants
MLKEM768_N: int = 256
MLKEM768_Q: int = 3329
MLKEM768_K: int = 3
MLKEM768_ETA1: int = 2
MLKEM768_ETA2: int = 2
MLKEM768_DU: int = 10
MLKEM768_DV: int = 4
MLKEM768_PK_BYTES: int = 1184
MLKEM768_DK_BYTES: int = 2400
MLKEM768_CT_BYTES: int = 1088
MLKEM768_SS_BYTES: int = 32

# Live PQ-PSK Pump timing discipline (seconds)
DEFAULT_REFRESH_INTERVAL_S: float = 120.0   # 2 minutes
DEFAULT_MAX_AGE_S: float = 1800.0           # 30 minutes (fail-closed)
DEFAULT_MAX_INVALID_ATTEMPTS: int = 5       # Lockout threshold


class ProtocolError(Exception):
    """Base error for PQP2P cryptographic protocol failures."""


class PairingVerificationError(ProtocolError):
    """Raised when pairing bundle decryption or commit-reveal SAS check fails."""


class PskExpiredError(ProtocolError):
    """Raised when the active PSK exceeds max-age (fail-closed discipline)."""


class RekeyRejectedError(ProtocolError):
    """Raised on replayed, malformed, unauthenticated, or locked-out rekeys."""


# =============================================================================
# HKDF Helpers (Real cryptography HKDF + HMAC-SHA256 Extract/Expand)
# =============================================================================

def hkdf_extract(salt: bytes, ikm: bytes) -> bytes:
    """RFC 5869 HKDF-Extract using HMAC-SHA256."""
    if not salt:
        salt = b"\x00" * 32
    return hmac.new(salt, ikm, hashlib.sha256).digest()


def hkdf_expand(prk: bytes, info: bytes, length: int = 32) -> bytes:
    """RFC 5869 HKDF-Expand using HMAC-SHA256."""
    if length <= 0 or length > 255 * 32:
        raise ValueError("Invalid HKDF-Expand output length")
    okm = bytearray()
    t = b""
    counter = 1
    while len(okm) < length:
        t = hmac.new(prk, t + info + bytes([counter]), hashlib.sha256).digest()
        okm.extend(t)
        counter += 1
    return bytes(okm[:length])


def hkdf_sha256(ikm: bytes, salt: bytes, info: bytes, length: int = 32) -> bytes:
    """One-shot HKDF-SHA256 backed by `cryptography`."""
    return HKDF(
        algorithm=hashes.SHA256(),
        length=length,
        salt=salt if salt else None,
        info=info,
    ).derive(ikm)


def dual_prf_combine(
    prev_chain_key: bytes,
    ss_pq: bytes,
    ss_cl: bytes,
    context: bytes,
) -> Tuple[bytes, bytes]:
    """Combine previous chain key + ML-KEM-768 ss + X25519 ss via dual-PRF HKDF.

    Security property:
    - If `ss_cl` is broken (HNDL quantum attacker), `k1 = Extract(prev, ss_pq)`
      remains pseudorandom via `ss_pq` and keys `k2 = HMAC(k1, ss_cl)`.
    - If `ss_pq` is broken (classical fallback), `k2 = Extract(k1, ss_cl)`
      remains pseudorandom via `ss_cl` as IKM.
    - If both ephemerals are compromised in a single epoch, `prev_chain_key`
      still chains prior entropy into `k1`.
    """
    k1 = hkdf_extract(prev_chain_key, ss_pq)
    k2 = hkdf_extract(k1, ss_cl)
    psk = hkdf_expand(k2, b"PQP2P-DUALPRF-PSK|" + context, 32)
    next_chain = hkdf_expand(k2, b"PQP2P-DUALPRF-CHAIN|" + context, 32)
    return psk, next_chain


# =============================================================================
# Pure-Python / NumPy FIPS 203 ML-KEM-768 Implementation
# =============================================================================

def _bitrev7(x: int) -> int:
    r = 0
    for _ in range(7):
        r = (r << 1) | (x & 1)
        x >>= 1
    return r


# Precompute FIPS 203 NTT twiddle tables over Z_3329 (zeta = 17)
_ZETA = 17
_NTT_ZETAS_BY_STAGE: Tuple[np.ndarray, ...] = ()
_INV_NTT_ZETAS_BY_STAGE: Tuple[np.ndarray, ...] = ()
_MUL_GAMMAS: np.ndarray = np.array(
    [pow(_ZETA, 2 * _bitrev7(i) + 1, MLKEM768_Q) for i in range(128)],
    dtype=np.int32,
)
_INV_N_MOD_Q: int = 3303  # 128^-1 mod 3329


def _build_ntt_tables() -> Tuple[Tuple[np.ndarray, ...], Tuple[np.ndarray, ...]]:
    fwd = []
    idx = 1
    for length in (128, 64, 32, 16, 8, 4, 2):
        num_blocks = 128 // length
        stage_z = np.array(
            [pow(_ZETA, _bitrev7(idx + b), MLKEM768_Q) for b in range(num_blocks)],
            dtype=np.int32,
        )
        fwd.append(stage_z)
        idx += num_blocks

    inv = []
    idx = 127
    for length in (2, 4, 8, 16, 32, 64, 128):
        num_blocks = 128 // length
        stage_z = np.array(
            [pow(_ZETA, _bitrev7(idx - b), MLKEM768_Q) for b in range(num_blocks)],
            dtype=np.int32,
        )
        inv.append(stage_z)
        idx -= num_blocks

    return tuple(fwd), tuple(inv)


_NTT_ZETAS_BY_STAGE, _INV_NTT_ZETAS_BY_STAGE = _build_ntt_tables()


def ntt(polys: np.ndarray) -> np.ndarray:
    """Vectorized FIPS 203 forward NTT over Z_3329[X]/(X^256 + 1).

    Accepts array of shape (..., 256) with int coefficients mod 3329.
    """
    a = np.array(polys, dtype=np.int32, copy=True) % MLKEM768_Q
    lead_shape = a.shape[:-1]
    for length, zetas in zip((128, 64, 32, 16, 8, 4, 2), _NTT_ZETAS_BY_STAGE):
        num_blocks = 128 // length
        view = a.reshape(lead_shape + (num_blocks, 2, length))
        u = view[..., 0, :].copy()
        v = view[..., 1, :]
        t = (v * zetas[:, None]) % MLKEM768_Q
        view[..., 0, :] = (u + t) % MLKEM768_Q
        view[..., 1, :] = (u - t) % MLKEM768_Q
    return a


def inv_ntt(polys_hat: np.ndarray) -> np.ndarray:
    """Vectorized FIPS 203 inverse NTT over Z_3329[X]/(X^256 + 1)."""
    a = np.array(polys_hat, dtype=np.int32, copy=True) % MLKEM768_Q
    lead_shape = a.shape[:-1]
    for length, zetas in zip((2, 4, 8, 16, 32, 64, 128), _INV_NTT_ZETAS_BY_STAGE):
        num_blocks = 128 // length
        view = a.reshape(lead_shape + (num_blocks, 2, length))
        u = view[..., 0, :].copy()
        v = view[..., 1, :]
        view[..., 0, :] = (u + v) % MLKEM768_Q
        view[..., 1, :] = ((v - u) * zetas[:, None]) % MLKEM768_Q
    return (a * _INV_N_MOD_Q) % MLKEM768_Q


def multiply_ntts(f_hat: np.ndarray, g_hat: np.ndarray) -> np.ndarray:
    """Vectorized FIPS 203 base-case multiplication in NTT domain."""
    a0 = f_hat[..., 0::2]
    a1 = f_hat[..., 1::2]
    b0 = g_hat[..., 0::2]
    b1 = g_hat[..., 1::2]
    c0 = (a0 * b0 + ((a1 * b1) % MLKEM768_Q) * _MUL_GAMMAS) % MLKEM768_Q
    c1 = (a0 * b1 + a1 * b0) % MLKEM768_Q
    out = np.empty_like(f_hat, dtype=np.int32)
    out[..., 0::2] = c0
    out[..., 1::2] = c1
    return out


def _compress(x: np.ndarray, d: int) -> np.ndarray:
    """FIPS 203 Compress_d(x) = round((2^d / q) * x) mod 2^d using exact ints."""
    x64 = x.astype(np.int64) % MLKEM768_Q
    return (((x64 << (d + 1)) + MLKEM768_Q) // (2 * MLKEM768_Q)) & ((1 << d) - 1)


def _decompress(y: np.ndarray, d: int) -> np.ndarray:
    """FIPS 203 Decompress_d(y) = round((q / 2^d) * y) using exact ints."""
    y64 = y.astype(np.int64)
    return (((y64 * MLKEM768_Q) + (1 << (d - 1))) >> d).astype(np.int32)


def _byte_encode(coeffs: np.ndarray, d: int) -> bytes:
    """FIPS 203 ByteEncode_d for a 1D/ND array of polynomials (..., 256)."""
    c = coeffs.reshape(-1).astype(np.uint32)
    if d == 1:
        bits = (c & 1).astype(np.uint8)
        return np.packbits(bits, bitorder="little").tobytes()
    if d == 4:
        c = c & 0xF
        packed = (c[0::2] | (c[1::2] << 4)).astype(np.uint8)
        return packed.tobytes()
    if d == 10:
        c = c & 0x3FF
        g0, g1, g2, g3 = c[0::4], c[1::4], c[2::4], c[3::4]
        out = np.empty((c.size // 4, 5), dtype=np.uint8)
        out[:, 0] = g0 & 0xFF
        out[:, 1] = ((g0 >> 8) | ((g1 & 0x3F) << 2)) & 0xFF
        out[:, 2] = ((g1 >> 6) | ((g2 & 0x0F) << 4)) & 0xFF
        out[:, 3] = ((g2 >> 4) | ((g3 & 0x03) << 6)) & 0xFF
        out[:, 4] = (g3 >> 2) & 0xFF
        return out.tobytes()
    if d == 12:
        c = c & 0xFFF
        g0, g1 = c[0::2], c[1::2]
        out = np.empty((c.size // 2, 3), dtype=np.uint8)
        out[:, 0] = g0 & 0xFF
        out[:, 1] = ((g0 >> 8) | ((g1 & 0x0F) << 4)) & 0xFF
        out[:, 2] = (g1 >> 4) & 0xFF
        return out.tobytes()
    raise ValueError(f"Unsupported bit width d={d}")


def _byte_decode(data: bytes, d: int, num_polys: int = 1) -> np.ndarray:
    """FIPS 203 ByteDecode_d returning shape (num_polys, 256) or (256,)."""
    b = np.frombuffer(data, dtype=np.uint8).astype(np.uint32)
    if d == 1:
        bits = np.unpackbits(b.astype(np.uint8), bitorder="little").astype(np.int32)
        out = bits.reshape(num_polys, MLKEM768_N)
    elif d == 4:
        out = np.empty(b.size * 2, dtype=np.int32)
        out[0::2] = (b & 0x0F).astype(np.int32)
        out[1::2] = (b >> 4).astype(np.int32)
        out = out.reshape(num_polys, MLKEM768_N)
    elif d == 10:
        g = b.reshape(-1, 5)
        out = np.empty(g.shape[0] * 4, dtype=np.int32)
        out[0::4] = (g[:, 0] | ((g[:, 1] & 0x03) << 8)).astype(np.int32)
        out[1::4] = ((g[:, 1] >> 2) | ((g[:, 2] & 0x0F) << 6)).astype(np.int32)
        out[2::4] = ((g[:, 2] >> 4) | ((g[:, 3] & 0x3F) << 4)).astype(np.int32)
        out[3::4] = ((g[:, 3] >> 6) | (g[:, 4] << 2)).astype(np.int32)
        out = out.reshape(num_polys, MLKEM768_N)
    elif d == 12:
        g = b.reshape(-1, 3)
        out = np.empty(g.shape[0] * 2, dtype=np.int32)
        out[0::2] = (g[:, 0] | ((g[:, 1] & 0x0F) << 8)).astype(np.int32)
        out[1::2] = ((g[:, 1] >> 4) | (g[:, 2] << 4)).astype(np.int32)
        out = out.reshape(num_polys, MLKEM768_N)
    else:
        raise ValueError(f"Unsupported bit width d={d}")
    return out[0] if num_polys == 1 else out


def _sample_ntt(rho: bytes, j: int, i: int) -> np.ndarray:
    """FIPS 203 Algorithm 7: SampleNTT from SHAKE-128 XOF."""
    xof = hashlib.shake_128(rho + bytes([j, i]))
    stream_len = 672  # 224 triplets -> 448 candidates (~364 < 3329 on average)
    while True:
        buf = np.frombuffer(xof.digest(stream_len), dtype=np.uint8).astype(np.int32)
        triplets = buf.reshape(-1, 3)
        d1 = triplets[:, 0] + ((triplets[:, 1] & 0x0F) << 8)
        d2 = (triplets[:, 1] >> 4) + (triplets[:, 2] << 4)
        interleaved = np.empty(triplets.shape[0] * 2, dtype=np.int32)
        interleaved[0::2] = d1
        interleaved[1::2] = d2
        valid = interleaved[interleaved < MLKEM768_Q]
        if valid.size >= MLKEM768_N:
            return valid[:MLKEM768_N].copy()
        stream_len += 336


def _sample_matrix_a(rho: bytes) -> np.ndarray:
    """Generate k x k public matrix A_hat in NTT domain from 32-byte seed rho."""
    a_hat = np.empty((MLKEM768_K, MLKEM768_K, MLKEM768_N), dtype=np.int32)
    for i in range(MLKEM768_K):
        for j in range(MLKEM768_K):
            a_hat[i, j] = _sample_ntt(rho, j, i)
    return a_hat


def _sample_poly_cbd2(sigma: bytes, nonce: int) -> np.ndarray:
    """FIPS 203 Algorithm 8: Centered Binomial Distribution (eta=2) via SHAKE-256."""
    buf = hashlib.shake_256(sigma + bytes([nonce])).digest(64 * MLKEM768_ETA1)
    bits = np.unpackbits(np.frombuffer(buf, dtype=np.uint8), bitorder="little")
    bits4 = bits.reshape(MLKEM768_N, 4).astype(np.int32)
    a = bits4[:, 0] + bits4[:, 1]
    b = bits4[:, 2] + bits4[:, 3]
    return (a - b) % MLKEM768_Q


def _hash_g(data: bytes) -> Tuple[bytes, bytes]:
    digest = hashlib.sha3_512(data).digest()
    return digest[:32], digest[32:]


def _hash_h(data: bytes) -> bytes:
    return hashlib.sha3_256(data).digest()


def _hash_j(data: bytes) -> bytes:
    return hashlib.shake_256(data).digest(32)


class MLKEM768:
    """FIPS 203 ML-KEM-768 (Module-LWE over Z_3329[X]/(X^256+1), k=3).

    Exact FIPS 203 wire sizes:
      - Encapsulation key (ek): 1184 bytes
      - Decapsulation key (dk): 2400 bytes
      - Ciphertext (ct):        1088 bytes
      - Shared secret (ss):     32 bytes
    """

    PK_BYTES = MLKEM768_PK_BYTES
    DK_BYTES = MLKEM768_DK_BYTES
    CT_BYTES = MLKEM768_CT_BYTES
    SS_BYTES = MLKEM768_SS_BYTES

    @staticmethod
    def _kpke_keygen(d: bytes) -> Tuple[bytes, bytes]:
        rho, sigma = _hash_g(d + bytes([MLKEM768_K]))
        a_hat = _sample_matrix_a(rho)
        s = np.stack([_sample_poly_cbd2(sigma, n) for n in range(MLKEM768_K)])
        e = np.stack(
            [_sample_poly_cbd2(sigma, MLKEM768_K + n) for n in range(MLKEM768_K)]
        )
        s_hat = ntt(s)
        e_hat = ntt(e)
        # t_hat[i] = sum_j A_hat[i, j] * s_hat[j] + e_hat[i]
        prod = multiply_ntts(a_hat, s_hat[None, :, :])
        t_hat = (np.sum(prod, axis=1) + e_hat) % MLKEM768_Q
        ek_pke = _byte_encode(t_hat, 12) + rho
        dk_pke = _byte_encode(s_hat, 12)
        return ek_pke, dk_pke

    @staticmethod
    def _kpke_encrypt(ek_pke: bytes, msg: bytes, coins: bytes) -> bytes:
        t_hat = _byte_decode(ek_pke[: 384 * MLKEM768_K], 12, MLKEM768_K)
        rho = ek_pke[384 * MLKEM768_K :]
        a_hat = _sample_matrix_a(rho)
        y = np.stack([_sample_poly_cbd2(coins, n) for n in range(MLKEM768_K)])
        e1 = np.stack(
            [_sample_poly_cbd2(coins, MLKEM768_K + n) for n in range(MLKEM768_K)]
        )
        e2 = _sample_poly_cbd2(coins, 2 * MLKEM768_K)
        y_hat = ntt(y)
        # u = NTT^-1(A_hat^T * y_hat) + e1
        at_hat = np.transpose(a_hat, (1, 0, 2))
        u_hat = np.sum(multiply_ntts(at_hat, y_hat[None, :, :]), axis=1) % MLKEM768_Q
        u = (inv_ntt(u_hat) + e1) % MLKEM768_Q
        # v = NTT^-1(t_hat^T * y_hat) + e2 + Decompress_1(ByteDecode_1(msg))
        mu = _decompress(_byte_decode(msg, 1, 1), 1)
        ty_hat = np.sum(multiply_ntts(t_hat, y_hat), axis=0) % MLKEM768_Q
        v = (inv_ntt(ty_hat) + e2 + mu) % MLKEM768_Q
        c1 = _byte_encode(_compress(u, MLKEM768_DU), MLKEM768_DU)
        c2 = _byte_encode(_compress(v, MLKEM768_DV), MLKEM768_DV)
        return c1 + c2

    @staticmethod
    def _kpke_decrypt(dk_pke: bytes, ct: bytes) -> bytes:
        c1_len = 32 * MLKEM768_DU * MLKEM768_K  # 960
        u = _decompress(_byte_decode(ct[:c1_len], MLKEM768_DU, MLKEM768_K), MLKEM768_DU)
        v = _decompress(_byte_decode(ct[c1_len:], MLKEM768_DV, 1), MLKEM768_DV)
        s_hat = _byte_decode(dk_pke, 12, MLKEM768_K)
        u_hat = ntt(u)
        su_hat = np.sum(multiply_ntts(s_hat, u_hat), axis=0) % MLKEM768_Q
        w = (v - inv_ntt(su_hat)) % MLKEM768_Q
        return _byte_encode(_compress(w, 1), 1)

    @classmethod
    def keygen(cls, seed_d: Optional[bytes] = None, seed_z: Optional[bytes] = None) -> Tuple[bytes, bytes]:
        """Generate (encapsulation_key: 1184B, decapsulation_key: 2400B)."""
        d = os.urandom(32) if seed_d is None else seed_d
        z = os.urandom(32) if seed_z is None else seed_z
        if len(d) != 32 or len(z) != 32:
            raise ValueError("ML-KEM-768 seeds must be 32 bytes")
        ek_pke, dk_pke = cls._kpke_keygen(d)
        dk = dk_pke + ek_pke + _hash_h(ek_pke) + z
        assert len(ek_pke) == cls.PK_BYTES
        assert len(dk) == cls.DK_BYTES
        return ek_pke, dk

    @classmethod
    def encaps(cls, ek: bytes, seed_m: Optional[bytes] = None) -> Tuple[bytes, bytes]:
        """Encapsulate against 1184B ek -> (ciphertext: 1088B, shared_secret: 32B)."""
        if len(ek) != cls.PK_BYTES:
            raise ValueError(f"Expected {cls.PK_BYTES}-byte ek, got {len(ek)}")
        # FIPS 203 encapsulation key modulus check
        t_hat = _byte_decode(ek[: 384 * MLKEM768_K], 12, MLKEM768_K)
        if np.any(t_hat >= MLKEM768_Q):
            raise ValueError("Invalid ML-KEM-768 encapsulation key: coefficient >= q")
        m = os.urandom(32) if seed_m is None else seed_m
        if len(m) != 32:
            raise ValueError("ML-KEM-768 message randomness must be 32 bytes")
        ss, coins = _hash_g(m + _hash_h(ek))
        ct = cls._kpke_encrypt(ek, m, coins)
        assert len(ct) == cls.CT_BYTES
        assert len(ss) == cls.SS_BYTES
        return ct, ss

    @classmethod
    def decaps(cls, dk: bytes, ct: bytes) -> bytes:
        """Decapsulate 1088B ct with 2400B dk -> 32B ss (with FO implicit rejection)."""
        if len(dk) != cls.DK_BYTES:
            raise ValueError(f"Expected {cls.DK_BYTES}-byte dk, got {len(dk)}")
        if len(ct) != cls.CT_BYTES:
            raise ValueError(f"Expected {cls.CT_BYTES}-byte ct, got {len(ct)}")
        pke_dk_len = 384 * MLKEM768_K  # 1152
        dk_pke = dk[:pke_dk_len]
        ek_pke = dk[pke_dk_len : pke_dk_len + cls.PK_BYTES]
        h = dk[pke_dk_len + cls.PK_BYTES : pke_dk_len + cls.PK_BYTES + 32]
        z = dk[pke_dk_len + cls.PK_BYTES + 32 :]

        m_prime = cls._kpke_decrypt(dk_pke, ct)
        k_prime, r_prime = _hash_g(m_prime + h)
        k_bar = _hash_j(z + ct)
        ct_prime = cls._kpke_encrypt(ek_pke, m_prime, r_prime)
        # Constant-time comparison for Fujisaki-Okamoto implicit rejection
        return k_prime if hmac.compare_digest(ct, ct_prime) else k_bar


# =============================================================================
# X25519 Helpers
# =============================================================================

def x25519_keygen() -> Tuple[x25519.X25519PrivateKey, bytes]:
    sk = x25519.X25519PrivateKey.generate()
    pk = sk.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    return sk, pk


def x25519_dh(sk: x25519.X25519PrivateKey, peer_pk_bytes: bytes) -> bytes:
    peer_pk = x25519.X25519PublicKey.from_public_bytes(peer_pk_bytes)
    return sk.exchange(peer_pk)


# =============================================================================
# 1. Compact <= 558-byte Encrypted Pairing Bundle + 2. Commit-Reveal SAS
# =============================================================================

@dataclass(frozen=True)
class PeerEndpointMeta:
    """Compact peer metadata carried inside the encrypted pairing bundle."""

    wg_pubkey: bytes            # 32 bytes WireGuard static public key
    external_ip: str            # IPv4 or IPv6 address
    external_port: int          # UDP port (0..65535)
    tunnel_ip: str              # Assigned WireGuard overlay IP (IPv4)
    nat_hint: int               # 0=open, 1=eim/eif, 2=cgnat-eif, 3=symmetric
    sas_commit: bytes           # 32-byte SHA-256 commit to peer's SAS nonce
    peer_label: str = ""        # Short UTF-8 peer name (<= 32 bytes)

    def serialize(self) -> bytes:
        if len(self.wg_pubkey) != 32:
            raise ValueError("wg_pubkey must be 32 bytes")
        if len(self.sas_commit) != 32:
            raise ValueError("sas_commit must be 32 bytes")
        ext_addr = ipaddress.ip_address(self.external_ip)
        is_v6 = 1 if ext_addr.version == 6 else 0
        ext_bytes = ext_addr.packed  # 4 or 16 bytes
        tun_bytes = ipaddress.IPv4Address(self.tunnel_ip).packed  # 4 bytes
        label_bytes = self.peer_label.encode("utf-8")[:32]
        header = struct.pack(
            "!BBHBB",
            is_v6,
            self.nat_hint & 0xFF,
            self.external_port & 0xFFFF,
            len(label_bytes),
            0,
        )
        return (
            header
            + self.wg_pubkey
            + self.sas_commit
            + ext_bytes
            + tun_bytes
            + label_bytes
        )

    @classmethod
    def deserialize(cls, data: bytes) -> "PeerEndpointMeta":
        if len(data) < 6 + 32 + 32 + 4 + 4:
            raise PairingVerificationError("Truncated pairing payload")
        is_v6, nat_hint, port, label_len, _ = struct.unpack("!BBHBB", data[:6])
        offset = 6
        wg_pubkey = data[offset : offset + 32]
        offset += 32
        sas_commit = data[offset : offset + 32]
        offset += 32
        ip_len = 16 if is_v6 else 4
        ext_ip = str(ipaddress.ip_address(data[offset : offset + ip_len]))
        offset += ip_len
        tun_ip = str(ipaddress.IPv4Address(data[offset : offset + 4]))
        offset += 4
        label = data[offset : offset + label_len].decode("utf-8")
        return cls(
            wg_pubkey=wg_pubkey,
            external_ip=ext_ip,
            external_port=port,
            tunnel_ip=tun_ip,
            nat_hint=nat_hint,
            sas_commit=sas_commit,
            peer_label=label,
        )


@dataclass(frozen=True)
class EncryptedPairingBundle:
    """HPKE-style encrypted pairing bundle guaranteed <= 558 bytes."""

    version: int
    role: int                   # 0 = initiator, 1 = responder
    ephemeral_pk: bytes         # 32 bytes X25519 ephemeral public key
    nonce: bytes                # 12 bytes ChaCha20Poly1305 nonce
    ciphertext: bytes           # AEAD ciphertext + 16-byte Poly1305 tag

    def serialize(self) -> bytes:
        header = PAIRING_MAGIC + struct.pack("!BBH", self.version, self.role, len(self.ciphertext))
        raw = header + self.ephemeral_pk + self.nonce + self.ciphertext
        if len(raw) > MAX_PAIRING_BUNDLE_BYTES:
            raise ProtocolError(
                f"Pairing bundle size {len(raw)} exceeds {MAX_PAIRING_BUNDLE_BYTES}-byte limit"
            )
        return raw

    def to_compact_token(self) -> str:
        """URL-safe base64 pairing token (also verified <= 558 bytes)."""
        token = base64.urlsafe_b64encode(self.serialize()).decode("ascii")
        if len(token.encode("ascii")) > MAX_PAIRING_BUNDLE_BYTES:
            raise ProtocolError(
                f"Encoded pairing token size {len(token)} exceeds {MAX_PAIRING_BUNDLE_BYTES} bytes"
            )
        return token

    @classmethod
    def deserialize(cls, raw: bytes) -> "EncryptedPairingBundle":
        if len(raw) > MAX_PAIRING_BUNDLE_BYTES:
            raise PairingVerificationError("Bundle exceeds 558-byte maximum")
        if len(raw) < 8 + 32 + 12 + 16:
            raise PairingVerificationError("Bundle too short")
        if raw[:4] != PAIRING_MAGIC:
            raise PairingVerificationError("Invalid pairing bundle magic")
        version, role, ct_len = struct.unpack("!BBH", raw[4:8])
        if version != PAIRING_VERSION:
            raise PairingVerificationError(f"Unsupported pairing version {version}")
        eph_pk = raw[8:40]
        nonce = raw[40:52]
        ct = raw[52:]
        if len(ct) != ct_len:
            raise PairingVerificationError("Ciphertext length mismatch")
        return cls(version=version, role=role, ephemeral_pk=eph_pk, nonce=nonce, ciphertext=ct)

    @classmethod
    def from_compact_token(cls, token: str) -> "EncryptedPairingBundle":
        return cls.deserialize(base64.urlsafe_b64decode(token.encode("ascii")))


def compute_sas_commit(role: int, wg_pubkey: bytes, sas_nonce: bytes) -> bytes:
    """Compute SHA-256 commitment to a peer's 256-bit SAS nonce."""
    return hashlib.sha256(
        b"PQP2P-SAS-COMMIT-v1|" + bytes([role]) + wg_pubkey + sas_nonce
    ).digest()


def verify_sas_commit(commit: bytes, role: int, wg_pubkey: bytes, sas_nonce: bytes) -> bool:
    expected = compute_sas_commit(role, wg_pubkey, sas_nonce)
    return hmac.compare_digest(commit, expected)


@dataclass(frozen=True)
class SafetyNumber:
    """Commit-reveal Short Authentication String (20-bit + 6-digit decimal)."""

    sas_20bit: int          # 0 .. 2^20 - 1 (p_MITM = 2^-20 ~= 9.54e-7 < 10^-6)
    digits_6: str           # "000000" .. "999999" (p_MITM = 10^-6)
    transcript_hash: bytes  # SHA-256 transcript digest bound into SAS

    @property
    def mitm_bound_20bit(self) -> float:
        return 1.0 / (1 << 20)

    @property
    def mitm_bound_6digit(self) -> float:
        return 1e-6


def derive_safety_number(
    init_nonce: bytes,
    resp_nonce: bytes,
    transcript_hash: bytes,
) -> SafetyNumber:
    """Derive 20-bit & 6-digit SAS from both revealed nonces + pairing transcript."""
    if len(init_nonce) != 32 or len(resp_nonce) != 32:
        raise PairingVerificationError("SAS nonces must be 32 bytes")
    digest = hkdf_sha256(
        ikm=init_nonce + resp_nonce,
        salt=transcript_hash,
        info=b"PQP2P-SAS-DERIVE-v1",
        length=8,
    )
    val_20 = int.from_bytes(digest[:4], "big") & 0xFFFFF
    val_6 = int.from_bytes(digest[4:8], "big") % 1_000_000
    return SafetyNumber(
        sas_20bit=val_20,
        digits_6=f"{val_6:06d}",
        transcript_hash=transcript_hash,
    )


@dataclass(frozen=True)
class PairingResult:
    """Verified output of PQP2P pairing: initial psk_0, HPKE exporter, and SAS."""

    psk_0: bytes
    chain_key_0: bytes
    exporter_secret: bytes
    safety_number: SafetyNumber
    peer_meta: PeerEndpointMeta
    transcript_hash: bytes


class PairingPeer:
    """Stateful PQP2P pairing peer supporting <=558B bundles & commit-reveal SAS."""

    def __init__(
        self,
        role: int,
        external_ip: str,
        external_port: int,
        tunnel_ip: str,
        nat_hint: int = 2,
        peer_label: str = "",
    ) -> None:
        self.role = role  # 0=initiator, 1=responder
        self.static_sk, self.static_pk = x25519_keygen()
        self.external_ip = external_ip
        self.external_port = external_port
        self.tunnel_ip = tunnel_ip
        self.nat_hint = nat_hint
        self.peer_label = peer_label
        self.sas_nonce: bytes = os.urandom(32)
        self.sas_commit: bytes = compute_sas_commit(role, self.static_pk, self.sas_nonce)
        self._eph_sk: Optional[x25519.X25519PrivateKey] = None
        self._eph_pk: Optional[bytes] = None
        self._own_bundle_raw: Optional[bytes] = None

    def create_pairing_bundle(self, peer_static_pk: bytes) -> EncryptedPairingBundle:
        """Create an HPKE-style encrypted <=558-byte pairing bundle for `peer_static_pk`."""
        eph_sk, eph_pk = x25519_keygen()
        self._eph_sk = eph_sk
        self._eph_pk = eph_pk

        shared = x25519_dh(eph_sk, peer_static_pk)
        aead_key = hkdf_sha256(
            ikm=shared,
            salt=eph_pk + peer_static_pk,
            info=b"PQP2P-HPKE-PAIR-AEAD-v1|" + bytes([self.role]),
            length=32,
        )
        nonce = hkdf_sha256(
            ikm=shared,
            salt=eph_pk + peer_static_pk,
            info=b"PQP2P-HPKE-PAIR-NONCE-v1|" + bytes([self.role]),
            length=12,
        )
        meta = PeerEndpointMeta(
            wg_pubkey=self.static_pk,
            external_ip=self.external_ip,
            external_port=self.external_port,
            tunnel_ip=self.tunnel_ip,
            nat_hint=self.nat_hint,
            sas_commit=self.sas_commit,
            peer_label=self.peer_label,
        )
        aad = PAIRING_MAGIC + bytes([PAIRING_VERSION, self.role]) + eph_pk + peer_static_pk
        ct = ChaCha20Poly1305(aead_key).encrypt(nonce, meta.serialize(), aad)
        bundle = EncryptedPairingBundle(
            version=PAIRING_VERSION,
            role=self.role,
            ephemeral_pk=eph_pk,
            nonce=nonce,
            ciphertext=ct,
        )
        self._own_bundle_raw = bundle.serialize()
        return bundle

    def open_pairing_bundle(self, bundle: EncryptedPairingBundle) -> PeerEndpointMeta:
        """Decrypt and authenticate a received pairing bundle."""
        shared = x25519_dh(self.static_sk, bundle.ephemeral_pk)
        aead_key = hkdf_sha256(
            ikm=shared,
            salt=bundle.ephemeral_pk + self.static_pk,
            info=b"PQP2P-HPKE-PAIR-AEAD-v1|" + bytes([bundle.role]),
            length=32,
        )
        aad = (
            PAIRING_MAGIC
            + bytes([bundle.version, bundle.role])
            + bundle.ephemeral_pk
            + self.static_pk
        )
        try:
            plaintext = ChaCha20Poly1305(aead_key).decrypt(bundle.nonce, bundle.ciphertext, aad)
        except InvalidTag as exc:
            raise PairingVerificationError("Pairing bundle AEAD authentication failed") from exc
        return PeerEndpointMeta.deserialize(plaintext)

    def complete_pairing(
        self,
        peer_bundle: EncryptedPairingBundle,
        peer_sas_nonce: bytes,
    ) -> PairingResult:
        """Verify peer bundle + commit-reveal SAS and derive transcript-bound psk_0."""
        if self._own_bundle_raw is None or self._eph_sk is None or self._eph_pk is None:
            raise PairingVerificationError("Must create own pairing bundle before completing pairing")

        peer_meta = self.open_pairing_bundle(peer_bundle)
        # Verify commit-reveal binding BEFORE deriving safety number
        if not verify_sas_commit(peer_meta.sas_commit, peer_bundle.role, peer_meta.wg_pubkey, peer_sas_nonce):
            raise PairingVerificationError(
                "SAS commit-reveal verification failed (possible active MITM / equivocation)"
            )

        peer_bundle_raw = peer_bundle.serialize()

        # Canonical ordering: (initiator, responder)
        if self.role == 0:
            init_pub, resp_pub = self.static_pk, peer_meta.wg_pubkey
            init_eph, resp_eph = self._eph_pk, peer_bundle.ephemeral_pk
            init_bundle_raw, resp_bundle_raw = self._own_bundle_raw, peer_bundle_raw
            init_nonce, resp_nonce = self.sas_nonce, peer_sas_nonce
        else:
            init_pub, resp_pub = peer_meta.wg_pubkey, self.static_pk
            init_eph, resp_eph = peer_bundle.ephemeral_pk, self._eph_pk
            init_bundle_raw, resp_bundle_raw = peer_bundle_raw, self._own_bundle_raw
            init_nonce, resp_nonce = peer_sas_nonce, self.sas_nonce

        # Canonical DH transcript: static-static + both static-ephemeral + ephemeral-ephemeral
        dh_ss = x25519_dh(self.static_sk, peer_meta.wg_pubkey)
        dh_ee = x25519_dh(self._eph_sk, peer_bundle.ephemeral_pk)
        if self.role == 0:
            dh_ie_rs = x25519_dh(self._eph_sk, peer_meta.wg_pubkey)
            dh_is_re = x25519_dh(self.static_sk, peer_bundle.ephemeral_pk)
        else:
            dh_ie_rs = x25519_dh(self.static_sk, peer_bundle.ephemeral_pk)
            dh_is_re = x25519_dh(self._eph_sk, peer_meta.wg_pubkey)

        transcript_hash = hashlib.sha256(
            b"PQP2P-PAIR-TRANSCRIPT-v1|"
            + init_pub
            + resp_pub
            + init_eph
            + resp_eph
            + init_bundle_raw
            + resp_bundle_raw
        ).digest()

        safety_number = derive_safety_number(init_nonce, resp_nonce, transcript_hash)

        ikm = dh_ss + dh_ee + dh_ie_rs + dh_is_re
        prk = hkdf_extract(transcript_hash, ikm)
        exporter_secret = hkdf_expand(prk, b"PQP2P-HPKE-EXPORTER-v1|" + init_nonce + resp_nonce, 32)
        psk_0 = hkdf_expand(exporter_secret, b"PQP2P-PSK-EPOCH-0|" + transcript_hash, 32)
        chain_key_0 = hkdf_expand(exporter_secret, b"PQP2P-CHAIN-EPOCH-0|" + transcript_hash, 32)

        return PairingResult(
            psk_0=psk_0,
            chain_key_0=chain_key_0,
            exporter_secret=exporter_secret,
            safety_number=safety_number,
            peer_meta=peer_meta,
            transcript_hash=transcript_hash,
        )


# =============================================================================
# 3. Hybrid Live PQ-PSK Pump (X25519 + ML-KEM-768 + Fail-Closed Timing)
# =============================================================================

@dataclass(frozen=True)
class RekeyInitMessage:
    """Initiator -> Responder hybrid PQ rekey offer."""

    epoch: int
    nonce: bytes        # 16-byte anti-replay nonce
    x25519_pk: bytes    # 32-byte fresh ephemeral X25519 public key
    mlkem_ek: bytes     # 1184-byte fresh ML-KEM-768 encapsulation key
    mac: bytes          # 32-byte HMAC-SHA256 authenticated under current chain_key


@dataclass(frozen=True)
class RekeyResponseMessage:
    """Responder -> Initiator hybrid PQ rekey encapsulation + key confirmation."""

    epoch: int
    init_nonce: bytes   # Echoes initiator nonce
    resp_nonce: bytes   # 16-byte responder nonce
    x25519_pk: bytes    # 32-byte fresh ephemeral X25519 public key
    mlkem_ct: bytes     # 1088-byte ML-KEM-768 ciphertext
    confirm_mac: bytes  # 32-byte HMAC-SHA256 confirming derived next_chain_key


class HybridPqPskPump:
    """Live hybrid X25519 + ML-KEM-768 PSK Pump with fail-closed expiry.

    Enforces:
      - Monotonic epoch progression (0 -> 1 -> 2 -> ...)
      - Dual-PRF HKDF combining prev_chain_key, ML-KEM-768 ss, and X25519 ss
      - 2-minute refresh cadence (`refresh_interval_s = 120.0`)
      - 30-minute hard fail-closed expiry (`max_age_s = 1800.0`)
      - Replay rejection (epoch + nonce tracking) and invalid-attempt lockout
    """

    def __init__(
        self,
        psk_0: bytes,
        chain_key_0: bytes,
        created_at: float = 0.0,
        refresh_interval_s: float = DEFAULT_REFRESH_INTERVAL_S,
        max_age_s: float = DEFAULT_MAX_AGE_S,
        max_invalid_attempts: int = DEFAULT_MAX_INVALID_ATTEMPTS,
    ) -> None:
        if len(psk_0) != 32 or len(chain_key_0) != 32:
            raise ValueError("Initial psk_0 and chain_key_0 must be 32 bytes")
        self.epoch: int = 0
        self._active_psk: Optional[bytes] = psk_0
        self._chain_key: bytes = chain_key_0
        self.last_rekey_time: float = created_at
        self.refresh_interval_s: float = refresh_interval_s
        self.max_age_s: float = max_age_s
        self.max_invalid_attempts: int = max_invalid_attempts

        self._invalid_attempts: int = 0
        self._locked_out: bool = False
        self._seen_nonces: Set[bytes] = set()

        # Pending initiator ephemeral state (deleted immediately upon completion)
        self._pending_epoch: Optional[int] = None
        self._pending_nonce: Optional[bytes] = None
        self._pending_x25519_sk: Optional[x25519.X25519PrivateKey] = None
        self._pending_x25519_pk: Optional[bytes] = None
        self._pending_mlkem_ek: Optional[bytes] = None
        self._pending_mlkem_dk: Optional[bytes] = None

    @property
    def locked_out(self) -> bool:
        return self._locked_out

    @property
    def invalid_attempts(self) -> int:
        return self._invalid_attempts

    def _record_invalid(self, reason: str) -> None:
        self._invalid_attempts += 1
        if self._invalid_attempts >= self.max_invalid_attempts:
            self._locked_out = True
        raise RekeyRejectedError(reason)

    def _check_not_locked(self) -> None:
        if self._locked_out:
            raise RekeyRejectedError("Rekey pump is locked out after repeated invalid attempts")

    def is_expired(self, now: float) -> bool:
        return (now - self.last_rekey_time) > self.max_age_s

    def needs_refresh(self, now: float) -> bool:
        return (now - self.last_rekey_time) >= self.refresh_interval_s

    def active_psk(self, now: float) -> bytes:
        """Return the current WireGuard PSK, failing closed if max-age exceeded."""
        if self.is_expired(now):
            self._active_psk = None  # Fail-closed zeroization
            raise PskExpiredError(
                f"Active PSK expired (age={now - self.last_rekey_time:.1f}s > {self.max_age_s:.1f}s); "
                "tunnel closed fail-safe"
            )
        if self._active_psk is None:
            raise PskExpiredError("Active PSK was cleared after expiry")
        return self._active_psk

    def _init_mac(self, epoch: int, nonce: bytes, x_pk: bytes, kem_ek: bytes) -> bytes:
        return hmac.new(
            self._chain_key,
            b"PQP2P-REKEY-INIT-v1|"
            + struct.pack("!Q", epoch)
            + nonce
            + x_pk
            + kem_ek,
            hashlib.sha256,
        ).digest()

    @staticmethod
    def _confirm_mac(
        next_chain_key: bytes,
        epoch: int,
        init_nonce: bytes,
        resp_nonce: bytes,
        init_x_pk: bytes,
        resp_x_pk: bytes,
        kem_ek: bytes,
        kem_ct: bytes,
    ) -> bytes:
        return hmac.new(
            next_chain_key,
            b"PQP2P-REKEY-CONFIRM-v1|"
            + struct.pack("!Q", epoch)
            + init_nonce
            + resp_nonce
            + init_x_pk
            + resp_x_pk
            + kem_ek
            + kem_ct,
            hashlib.sha256,
        ).digest()

    def initiate_rekey(self, now: float) -> RekeyInitMessage:
        """Start a new hybrid X25519 + ML-KEM-768 rekey for `epoch + 1`."""
        self._check_not_locked()
        if self.is_expired(now):
            self._active_psk = None
            raise PskExpiredError("Cannot initiate live rekey after fail-closed expiry; re-pair required")
        next_epoch = self.epoch + 1
        nonce = os.urandom(16)
        x_sk, x_pk = x25519_keygen()
        ek, dk = MLKEM768.keygen()
        mac = self._init_mac(next_epoch, nonce, x_pk, ek)

        self._pending_epoch = next_epoch
        self._pending_nonce = nonce
        self._pending_x25519_sk = x_sk
        self._pending_x25519_pk = x_pk
        self._pending_mlkem_ek = ek
        self._pending_mlkem_dk = dk
        return RekeyInitMessage(
            epoch=next_epoch,
            nonce=nonce,
            x25519_pk=x_pk,
            mlkem_ek=ek,
            mac=mac,
        )

    def respond_rekey(self, msg: RekeyInitMessage, now: float) -> RekeyResponseMessage:
        """Process initiator's rekey offer, encapsulate ML-KEM-768 + X25519, advance epoch."""
        self._check_not_locked()
        if self.is_expired(now):
            self._active_psk = None
            raise PskExpiredError("Cannot respond to rekey after fail-closed expiry; re-pair required")
        if msg.epoch != self.epoch + 1:
            self._record_invalid(f"Stale or non-monotonic epoch {msg.epoch} (expected {self.epoch + 1})")
        if msg.nonce in self._seen_nonces or len(msg.nonce) != 16:
            self._record_invalid("Replayed or invalid initiator nonce")
        expected_mac = self._init_mac(msg.epoch, msg.nonce, msg.x25519_pk, msg.mlkem_ek)
        if not hmac.compare_digest(msg.mac, expected_mac):
            self._record_invalid("Invalid rekey init MAC")

        resp_nonce = os.urandom(16)
        resp_x_sk, resp_x_pk = x25519_keygen()
        try:
            ss_cl = x25519_dh(resp_x_sk, msg.x25519_pk)
            ct_pq, ss_pq = MLKEM768.encaps(msg.mlkem_ek)
        except Exception as exc:
            self._record_invalid(f"Hybrid encapsulation failed: {exc}")
            raise  # unreachable

        ctx = hashlib.sha256(
            struct.pack("!Q", msg.epoch)
            + msg.nonce
            + resp_nonce
            + msg.x25519_pk
            + resp_x_pk
            + msg.mlkem_ek
            + ct_pq
        ).digest()
        next_psk, next_chain = dual_prf_combine(self._chain_key, ss_pq, ss_cl, ctx)
        confirm = self._confirm_mac(
            next_chain,
            msg.epoch,
            msg.nonce,
            resp_nonce,
            msg.x25519_pk,
            resp_x_pk,
            msg.mlkem_ek,
            ct_pq,
        )

        # Commit new epoch and erase old ephemeral keys
        self._seen_nonces.add(msg.nonce)
        self.epoch = msg.epoch
        self._active_psk = next_psk
        self._chain_key = next_chain
        self.last_rekey_time = now
        self._invalid_attempts = 0
        return RekeyResponseMessage(
            epoch=msg.epoch,
            init_nonce=msg.nonce,
            resp_nonce=resp_nonce,
            x25519_pk=resp_x_pk,
            mlkem_ct=ct_pq,
            confirm_mac=confirm,
        )

    def finalize_rekey(self, resp: RekeyResponseMessage, now: float) -> bytes:
        """Decapsulate ML-KEM-768 + X25519, verify key confirmation, and commit new epoch PSK."""
        self._check_not_locked()
        if self.is_expired(now):
            self._active_psk = None
            raise PskExpiredError("Cannot finalize rekey after fail-closed expiry")
        if (
            self._pending_epoch is None
            or self._pending_nonce is None
            or self._pending_x25519_sk is None
            or self._pending_x25519_pk is None
            or self._pending_mlkem_ek is None
            or self._pending_mlkem_dk is None
        ):
            self._record_invalid("No pending rekey to finalize")
        if resp.epoch != self._pending_epoch:
            self._record_invalid(f"Unexpected response epoch {resp.epoch}")
        if not hmac.compare_digest(resp.init_nonce, self._pending_nonce):
            self._record_invalid("Response nonce does not match pending rekey")
        if resp.resp_nonce in self._seen_nonces or len(resp.resp_nonce) != 16:
            self._record_invalid("Replayed or invalid responder nonce")

        try:
            ss_cl = x25519_dh(self._pending_x25519_sk, resp.x25519_pk)
            ss_pq = MLKEM768.decaps(self._pending_mlkem_dk, resp.mlkem_ct)
        except Exception as exc:
            self._record_invalid(f"Hybrid decapsulation failed: {exc}")
            raise  # unreachable

        ctx = hashlib.sha256(
            struct.pack("!Q", resp.epoch)
            + resp.init_nonce
            + resp.resp_nonce
            + self._pending_x25519_pk
            + resp.x25519_pk
            + self._pending_mlkem_ek
            + resp.mlkem_ct
        ).digest()
        next_psk, next_chain = dual_prf_combine(self._chain_key, ss_pq, ss_cl, ctx)
        expected_confirm = self._confirm_mac(
            next_chain,
            resp.epoch,
            resp.init_nonce,
            resp.resp_nonce,
            self._pending_x25519_pk,
            resp.x25519_pk,
            self._pending_mlkem_ek,
            resp.mlkem_ct,
        )
        if not hmac.compare_digest(resp.confirm_mac, expected_confirm):
            self._record_invalid("Key confirmation MAC mismatch (possible ciphertext tampering)")

        # Commit new epoch and wipe ephemeral secret keys for forward secrecy
        self._seen_nonces.add(resp.resp_nonce)
        self.epoch = resp.epoch
        self._active_psk = next_psk
        self._chain_key = next_chain
        self.last_rekey_time = now
        self._invalid_attempts = 0

        self._pending_epoch = None
        self._pending_nonce = None
        self._pending_x25519_sk = None
        self._pending_x25519_pk = None
        self._pending_mlkem_ek = None
        self._pending_mlkem_dk = None
        return next_psk


def run_pairing_handshake(
    init_ip: str = "198.51.100.10",
    init_port: int = 51820,
    resp_ip: str = "203.0.113.42",
    resp_port: int = 51820,
) -> Dict[str, object]:
    """Execute an end-to-end PQP2P pairing handshake and return metrics & results."""
    alice = PairingPeer(0, init_ip, init_port, "10.66.0.1", nat_hint=2, peer_label="alice-laptop")
    bob = PairingPeer(1, resp_ip, resp_port, "10.66.0.2", nat_hint=2, peer_label="bob-home")

    bundle_a = alice.create_pairing_bundle(bob.static_pk)
    bundle_b = bob.create_pairing_bundle(alice.static_pk)

    raw_a = bundle_a.serialize()
    raw_b = bundle_b.serialize()
    tok_a = bundle_a.to_compact_token()
    tok_b = bundle_b.to_compact_token()

    # Round-trip deserialize via compact token
    res_a = alice.complete_pairing(EncryptedPairingBundle.from_compact_token(tok_b), bob.sas_nonce)
    res_b = bob.complete_pairing(EncryptedPairingBundle.from_compact_token(tok_a), alice.sas_nonce)

    assert res_a.psk_0 == res_b.psk_0
    assert res_a.chain_key_0 == res_b.chain_key_0
    assert res_a.safety_number == res_b.safety_number

    return {
        "alice": alice,
        "bob": bob,
        "bundle_a_bytes": len(raw_a),
        "bundle_b_bytes": len(raw_b),
        "token_a_bytes": len(tok_a.encode("ascii")),
        "token_b_bytes": len(tok_b.encode("ascii")),
        "res_a": res_a,
        "res_b": res_b,
    }
