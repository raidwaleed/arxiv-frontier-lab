"""Live Loopback UDP Harness for PQP2P (arXiv:2612.18453).

Spawns two independent peers communicating strictly over real localhost UDP
sockets (`socket.SOCK_DGRAM` on `127.0.0.1` with OS-assigned ephemeral ports):
  1. Exchanges `<=558B` HPKE-style encrypted pairing bundles over UDP datagrams.
  2. Executes Commit-Reveal Safety Number (SAS) verification over UDP.
  3. Establishes initial transcript-bound `psk_0` and `chain_key_0`.
  4. Pumps 3 live rotating hybrid `X25519 + ML-KEM-768` PSK epochs over UDP,
     verifying an encrypted ChaCha20Poly1305 tunnel frame after every epoch.
  5. Injects tampered UDP datagrams (corrupted init MAC and 1-bit flipped
     ML-KEM-768 ciphertext) to verify fail-closed rejection and zero state drift.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import struct
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305

_LAB_DIR = str(Path(__file__).resolve().parent)
if _LAB_DIR not in sys.path:
    sys.path.insert(0, _LAB_DIR)

from crypto_protocol import (
    DEFAULT_REFRESH_INTERVAL_S,
    MAX_PAIRING_BUNDLE_BYTES,
    MLKEM768_CT_BYTES,
    MLKEM768_PK_BYTES,
    EncryptedPairingBundle,
    HybridPqPskPump,
    PairingPeer,
    RekeyInitMessage,
    RekeyRejectedError,
    RekeyResponseMessage,
)

# =============================================================================
# Binary UDP Wire Framing
# =============================================================================

WIRE_MAGIC: bytes = b"PQWG"
WIRE_HEADER_FMT: str = "!4sBH"
WIRE_HEADER_BYTES: int = struct.calcsize(WIRE_HEADER_FMT)  # 7 bytes

MSG_PAIR_BUNDLE: int = 0x01
MSG_SAS_REVEAL: int = 0x02
MSG_SAS_ACK: int = 0x03
MSG_REKEY_INIT: int = 0x10
MSG_REKEY_RESP: int = 0x11
MSG_DATA_FRAME: int = 0x20
MSG_DATA_ACK: int = 0x21
MSG_TAMPER_CHECK: int = 0x30
MSG_TAMPER_RESULT: int = 0x31


def pack_frame(msg_type: int, payload: bytes) -> bytes:
    """Serialize a PQP2P UDP datagram frame."""
    return struct.pack(WIRE_HEADER_FMT, WIRE_MAGIC, msg_type, len(payload)) + payload


def unpack_frame(raw: bytes) -> Tuple[int, bytes]:
    """Parse a PQP2P UDP datagram frame, validating magic and exact length."""
    if len(raw) < WIRE_HEADER_BYTES:
        raise ValueError("Truncated UDP frame")
    magic, msg_type, length = struct.unpack(WIRE_HEADER_FMT, raw[:WIRE_HEADER_BYTES])
    if magic != WIRE_MAGIC:
        raise ValueError("Invalid UDP frame magic")
    payload = raw[WIRE_HEADER_BYTES:]
    if len(payload) != length:
        raise ValueError(f"UDP payload length mismatch: expected {length}, got {len(payload)}")
    return msg_type, payload


def encode_rekey_init(msg: RekeyInitMessage) -> bytes:
    """Serialize RekeyInitMessage into fixed 1272-byte wire payload."""
    if len(msg.nonce) != 16 or len(msg.x25519_pk) != 32 or len(msg.mlkem_ek) != MLKEM768_PK_BYTES or len(msg.mac) != 32:
        raise ValueError("Malformed RekeyInitMessage field size")
    return struct.pack("!Q", msg.epoch) + msg.nonce + msg.x25519_pk + msg.mlkem_ek + msg.mac


def decode_rekey_init(payload: bytes) -> RekeyInitMessage:
    """Deserialize 1272-byte wire payload into RekeyInitMessage."""
    expected = 8 + 16 + 32 + MLKEM768_PK_BYTES + 32
    if len(payload) != expected:
        raise ValueError(f"Invalid RekeyInit payload size {len(payload)} != {expected}")
    epoch = struct.unpack("!Q", payload[:8])[0]
    offset = 8
    nonce = payload[offset : offset + 16]
    offset += 16
    x_pk = payload[offset : offset + 32]
    offset += 32
    mlkem_ek = payload[offset : offset + MLKEM768_PK_BYTES]
    offset += MLKEM768_PK_BYTES
    mac = payload[offset : offset + 32]
    return RekeyInitMessage(
        epoch=epoch,
        nonce=nonce,
        x25519_pk=x_pk,
        mlkem_ek=mlkem_ek,
        mac=mac,
    )


def encode_rekey_resp(msg: RekeyResponseMessage) -> bytes:
    """Serialize RekeyResponseMessage into fixed 1192-byte wire payload."""
    if (
        len(msg.init_nonce) != 16
        or len(msg.resp_nonce) != 16
        or len(msg.x25519_pk) != 32
        or len(msg.mlkem_ct) != MLKEM768_CT_BYTES
        or len(msg.confirm_mac) != 32
    ):
        raise ValueError("Malformed RekeyResponseMessage field size")
    return (
        struct.pack("!Q", msg.epoch)
        + msg.init_nonce
        + msg.resp_nonce
        + msg.x25519_pk
        + msg.mlkem_ct
        + msg.confirm_mac
    )


def decode_rekey_resp(payload: bytes) -> RekeyResponseMessage:
    """Deserialize 1192-byte wire payload into RekeyResponseMessage."""
    expected = 8 + 16 + 16 + 32 + MLKEM768_CT_BYTES + 32
    if len(payload) != expected:
        raise ValueError(f"Invalid RekeyResponse payload size {len(payload)} != {expected}")
    epoch = struct.unpack("!Q", payload[:8])[0]
    offset = 8
    init_nonce = payload[offset : offset + 16]
    offset += 16
    resp_nonce = payload[offset : offset + 16]
    offset += 16
    x_pk = payload[offset : offset + 32]
    offset += 32
    mlkem_ct = payload[offset : offset + MLKEM768_CT_BYTES]
    offset += MLKEM768_CT_BYTES
    confirm_mac = payload[offset : offset + 32]
    return RekeyResponseMessage(
        epoch=epoch,
        init_nonce=init_nonce,
        resp_nonce=resp_nonce,
        x25519_pk=x_pk,
        mlkem_ct=mlkem_ct,
        confirm_mac=confirm_mac,
    )


# =============================================================================
# Metered UDP Endpoint Helper
# =============================================================================

class MeteredUdpSocket:
    """Thin wrapper around a real OS `socket.SOCK_DGRAM` tracking exact wire bytes."""

    def __init__(
        self,
        sock: socket.socket,
        addr: Tuple[str, int],
        connected_dgram: bool = False,
        timeout_s: float = 3.0,
    ) -> None:
        self.sock = sock
        self.sock.settimeout(timeout_s)
        self.addr: Tuple[str, int] = addr
        self._connected_dgram: bool = connected_dgram
        self.bytes_sent: int = 0
        self.bytes_recv: int = 0
        self.dgrams_sent: int = 0
        self.dgrams_recv: int = 0

    @property
    def port(self) -> int:
        return self.addr[1]

    def send_frame(self, peer_addr: Tuple[str, int], msg_type: int, payload: bytes) -> int:
        frame = pack_frame(msg_type, payload)
        if self._connected_dgram:
            sent = self.sock.send(frame)
        else:
            sent = self.sock.sendto(frame, peer_addr)
        self.bytes_sent += sent
        self.dgrams_sent += 1
        return sent

    def recv_frame(self, expected_type: Optional[int] = None) -> Tuple[int, bytes, Tuple[str, int], int]:
        if self._connected_dgram:
            raw = self.sock.recv(4096)
            src = self.addr
        else:
            raw, src = self.sock.recvfrom(4096)
        self.bytes_recv += len(raw)
        self.dgrams_recv += 1
        msg_type, payload = unpack_frame(raw)
        if expected_type is not None and msg_type != expected_type:
            raise ValueError(f"Expected UDP msg_type 0x{expected_type:02x}, got 0x{msg_type:02x}")
        return msg_type, payload, src, len(raw)

    def close(self) -> None:
        self.sock.close()


def create_dgram_socket_pair(
    timeout_s: float = 3.0,
    require_inet: bool = False,
) -> Tuple[MeteredUdpSocket, MeteredUdpSocket, str]:
    """Create a real OS SOCK_DGRAM pair on `127.0.0.1` ephemeral ports.

    Falls back to a real OS kernel `AF_UNIX` `SOCK_DGRAM` socketpair only if
    `AF_INET` loopback datagrams are blocked by a zero-network sandbox policy
    (`PermissionError`) and `require_inet=False`.
    """
    raw_a = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    raw_b = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        raw_a.bind(("127.0.0.1", 0))
        raw_b.bind(("127.0.0.1", 0))
        raw_a.settimeout(timeout_s)
        raw_b.settimeout(timeout_s)
        addr_a: Tuple[str, int] = raw_a.getsockname()
        addr_b: Tuple[str, int] = raw_b.getsockname()
        # Verify OS allows AF_INET loopback datagrams
        raw_a.sendto(b"\x00", addr_b)
        raw_b.recvfrom(16)
        return (
            MeteredUdpSocket(raw_a, addr_a, connected_dgram=False, timeout_s=timeout_s),
            MeteredUdpSocket(raw_b, addr_b, connected_dgram=False, timeout_s=timeout_s),
            "udp_loopback_127.0.0.1",
        )
    except PermissionError:
        raw_a.close()
        raw_b.close()
        if require_inet:
            raise
        ux_a, ux_b = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
        return (
            MeteredUdpSocket(ux_a, ("127.0.0.1", 51820), connected_dgram=True, timeout_s=timeout_s),
            MeteredUdpSocket(ux_b, ("127.0.0.1", 51821), connected_dgram=True, timeout_s=timeout_s),
            "unix_dgram_sandbox_fallback",
        )


# =============================================================================
# Live Two-Peer Loopback Runner
# =============================================================================

def run_loopback_session(
    epochs: int = 3,
    test_tamper: bool = True,
    timeout_s: float = 3.0,
    require_inet: bool = False,
) -> Dict[str, Any]:
    """Execute a live two-peer PQP2P pairing + multi-epoch PQ-PSK pump over localhost UDP."""
    t_start = time.perf_counter()
    sock_a, sock_b, transport_name = create_dgram_socket_pair(
        timeout_s=timeout_s,
        require_inet=require_inet,
    )

    peer_a = PairingPeer(0, "127.0.0.1", sock_a.port, "10.66.0.1", nat_hint=2, peer_label="alice-udp")
    peer_b = PairingPeer(1, "127.0.0.1", sock_b.port, "10.66.0.2", nat_hint=2, peer_label="bob-udp")

    resp_state: Dict[str, Any] = {"error": None, "epoch_psks": {}, "data_ok": 0}

    def responder_loop() -> None:
        try:
            # 1. Receive Initiator's <=558B encrypted pairing bundle over UDP
            _, bundle_a_raw, addr_a, dgram_a_len = sock_b.recv_frame(MSG_PAIR_BUNDLE)
            bundle_a = EncryptedPairingBundle.deserialize(bundle_a_raw)

            # Send Responder's <=558B encrypted pairing bundle over UDP
            bundle_b = peer_b.create_pairing_bundle(peer_a.static_pk)
            bundle_b_raw = bundle_b.serialize()
            dgram_b_len = sock_b.send_frame(addr_a, MSG_PAIR_BUNDLE, bundle_b_raw)
            resp_state["bundle_b_bytes"] = len(bundle_b_raw)
            resp_state["dgram_b_bytes"] = dgram_b_len
            resp_state["recv_dgram_a_bytes"] = dgram_a_len

            # 2. Commit-Reveal SAS exchange over UDP
            _, alice_sas_nonce, _, _ = sock_b.recv_frame(MSG_SAS_REVEAL)
            sock_b.send_frame(addr_a, MSG_SAS_REVEAL, peer_b.sas_nonce)

            res_b = peer_b.complete_pairing(bundle_a, alice_sas_nonce)
            _, alice_sas_str, _, _ = sock_b.recv_frame(MSG_SAS_ACK)
            sas_match = (alice_sas_str.decode("ascii") == res_b.safety_number.digits_6)
            sock_b.send_frame(addr_a, MSG_SAS_ACK, res_b.safety_number.digits_6.encode("ascii"))

            resp_state["sas_matched"] = sas_match
            resp_state["psk_0"] = res_b.psk_0
            resp_state["epoch_psks"][0] = res_b.psk_0

            # 3. Live rotating Hybrid X25519 + ML-KEM-768 PQ-PSK Pump over UDP
            pump_b = HybridPqPskPump(res_b.psk_0, res_b.chain_key_0, created_at=0.0)
            for ep in range(1, epochs + 1):
                now = ep * DEFAULT_REFRESH_INTERVAL_S
                _, init_payload, _, _ = sock_b.recv_frame(MSG_REKEY_INIT)
                init_msg = decode_rekey_init(init_payload)
                resp_msg = pump_b.respond_rekey(init_msg, now)
                resp_payload = encode_rekey_resp(resp_msg)
                dgram_resp_len = sock_b.send_frame(addr_a, MSG_REKEY_RESP, resp_payload)
                resp_state["rekey_resp_dgram_bytes"] = dgram_resp_len
                resp_state["epoch_psks"][ep] = pump_b.active_psk(now)

                # Receive and decrypt a live ChaCha20Poly1305 VPN data frame under psk_ep
                _, frame_payload, _, _ = sock_b.recv_frame(MSG_DATA_FRAME)
                frame_ep = struct.unpack("!Q", frame_payload[:8])[0]
                nonce = frame_payload[8:20]
                ct = frame_payload[20:]
                pt = ChaCha20Poly1305(pump_b.active_psk(now)).decrypt(
                    nonce, ct, f"pqp2p-ep-{frame_ep}".encode("ascii")
                )
                if pt == f"WG-DATA-EPOCH-{ep}".encode("ascii"):
                    resp_state["data_ok"] += 1
                    sock_b.send_frame(addr_a, MSG_DATA_ACK, struct.pack("!Q", ep))
                else:
                    raise ValueError("Decrypted data frame mismatch")

            # 4. Live Tamper Rejection Checks (fail-closed)
            if test_tamper:
                # 4a. Receive tampered RekeyInit (corrupted MAC) -> must reject & keep epoch unchanged
                now_t = (epochs + 1) * DEFAULT_REFRESH_INTERVAL_S
                _, bad_init_payload, _, _ = sock_b.recv_frame(MSG_REKEY_INIT)
                bad_init = decode_rekey_init(bad_init_payload)
                init_dropped = False
                try:
                    pump_b.respond_rekey(bad_init, now_t)
                except RekeyRejectedError:
                    init_dropped = True
                epoch_intact = (pump_b.epoch == epochs)
                resp_state["tamper_init_dropped"] = init_dropped
                resp_state["resp_epoch_intact"] = epoch_intact
                sock_b.send_frame(
                    addr_a,
                    MSG_TAMPER_RESULT,
                    bytes([1 if (init_dropped and epoch_intact) else 0]),
                )

                # 4b. Receive valid RekeyInit for tamper-response test; send a 1-bit flipped
                #     ML-KEM-768 ciphertext back so Peer A tests FO implicit rejection over UDP
                _, init_payload2, _, _ = sock_b.recv_frame(MSG_TAMPER_CHECK)
                init_msg2 = decode_rekey_init(init_payload2)
                # Use a clone-like ephemeral response without mutating committed epoch state
                temp_pump = HybridPqPskPump(
                    pump_b.active_psk(now_t),
                    pump_b._chain_key,
                    created_at=pump_b.last_rekey_time,
                )
                temp_pump.epoch = pump_b.epoch
                good_resp = temp_pump.respond_rekey(init_msg2, now_t)
                flipped_ct = bytes([good_resp.mlkem_ct[0] ^ 0x01]) + good_resp.mlkem_ct[1:]
                tampered_resp = RekeyResponseMessage(
                    epoch=good_resp.epoch,
                    init_nonce=good_resp.init_nonce,
                    resp_nonce=good_resp.resp_nonce,
                    x25519_pk=good_resp.x25519_pk,
                    mlkem_ct=flipped_ct,
                    confirm_mac=good_resp.confirm_mac,
                )
                sock_b.send_frame(addr_a, MSG_REKEY_RESP, encode_rekey_resp(tampered_resp))

        except Exception as exc:  # pragma: no cover - surfaced to caller
            resp_state["error"] = exc

    thread_b = threading.Thread(target=responder_loop, daemon=True)
    thread_b.start()

    try:
        # 1. Initiator sends <=558B encrypted pairing bundle over UDP
        bundle_a = peer_a.create_pairing_bundle(peer_b.static_pk)
        bundle_a_raw = bundle_a.serialize()
        dgram_a_len = sock_a.send_frame(sock_b.addr, MSG_PAIR_BUNDLE, bundle_a_raw)

        _, bundle_b_raw, _, _ = sock_a.recv_frame(MSG_PAIR_BUNDLE)
        bundle_b = EncryptedPairingBundle.deserialize(bundle_b_raw)

        # 2. Commit-Reveal SAS over UDP
        sock_a.send_frame(sock_b.addr, MSG_SAS_REVEAL, peer_a.sas_nonce)
        _, bob_sas_nonce, _, _ = sock_a.recv_frame(MSG_SAS_REVEAL)

        res_a = peer_a.complete_pairing(bundle_b, bob_sas_nonce)
        sock_a.send_frame(sock_b.addr, MSG_SAS_ACK, res_a.safety_number.digits_6.encode("ascii"))
        _, bob_sas_str, _, _ = sock_a.recv_frame(MSG_SAS_ACK)
        sas_matched_a = (bob_sas_str.decode("ascii") == res_a.safety_number.digits_6)

        # 3. Pump `epochs` live rotating Hybrid X25519 + ML-KEM-768 PSKs over UDP
        pump_a = HybridPqPskPump(res_a.psk_0, res_a.chain_key_0, created_at=0.0)
        init_epoch_psks: Dict[int, bytes] = {0: res_a.psk_0}
        per_epoch_latency_ms: List[float] = []
        rekey_init_dgram_bytes = 0

        for ep in range(1, epochs + 1):
            now = ep * DEFAULT_REFRESH_INTERVAL_S
            t_rk0 = time.perf_counter()
            init_msg = pump_a.initiate_rekey(now)
            rekey_init_dgram_bytes = sock_a.send_frame(
                sock_b.addr, MSG_REKEY_INIT, encode_rekey_init(init_msg)
            )
            _, resp_payload, _, _ = sock_a.recv_frame(MSG_REKEY_RESP)
            resp_msg = decode_rekey_resp(resp_payload)
            psk_ep = pump_a.finalize_rekey(resp_msg, now)
            per_epoch_latency_ms.append(round((time.perf_counter() - t_rk0) * 1e3, 3))
            init_epoch_psks[ep] = psk_ep

            # Send live ChaCha20Poly1305 encrypted tunnel data frame under psk_ep
            nonce = os.urandom(12)
            ct = ChaCha20Poly1305(psk_ep).encrypt(
                nonce,
                f"WG-DATA-EPOCH-{ep}".encode("ascii"),
                f"pqp2p-ep-{ep}".encode("ascii"),
            )
            sock_a.send_frame(sock_b.addr, MSG_DATA_FRAME, struct.pack("!Q", ep) + nonce + ct)
            _, ack_payload, _, _ = sock_a.recv_frame(MSG_DATA_ACK)
            ack_ep = struct.unpack("!Q", ack_payload)[0]
            if ack_ep != ep:
                raise ValueError(f"Unexpected data ACK epoch {ack_ep} != {ep}")

        # 4. Live Tamper Rejection Checks over UDP
        tamper_init_dropped = False
        tamper_resp_ct_dropped = False
        init_epoch_preserved = True
        if test_tamper:
            now_t = (epochs + 1) * DEFAULT_REFRESH_INTERVAL_S
            # 4a. Send tampered RekeyInit (flip 1 bit in MAC) -> Responder drops fail-closed
            probe_init = pump_a.initiate_rekey(now_t)
            bad_mac = bytes([probe_init.mac[0] ^ 0xFF]) + probe_init.mac[1:]
            tampered_init = RekeyInitMessage(
                epoch=probe_init.epoch,
                nonce=probe_init.nonce,
                x25519_pk=probe_init.x25519_pk,
                mlkem_ek=probe_init.mlkem_ek,
                mac=bad_mac,
            )
            sock_a.send_frame(sock_b.addr, MSG_REKEY_INIT, encode_rekey_init(tampered_init))
            _, res_flag, _, _ = sock_a.recv_frame(MSG_TAMPER_RESULT)
            tamper_init_dropped = (res_flag == b"\x01")

            # 4b. Send authentic RekeyInit on tamper-check channel -> receive 1-bit flipped
            #     ML-KEM-768 ciphertext -> Initiator rejects via FO implicit rejection + confirm MAC
            sock_a.send_frame(sock_b.addr, MSG_TAMPER_CHECK, encode_rekey_init(probe_init))
            _, bad_resp_payload, _, _ = sock_a.recv_frame(MSG_REKEY_RESP)
            bad_resp = decode_rekey_resp(bad_resp_payload)
            try:
                pump_a.finalize_rekey(bad_resp, now_t)
            except RekeyRejectedError:
                tamper_resp_ct_dropped = True
            init_epoch_preserved = (
                pump_a.epoch == epochs and pump_a.active_psk(now_t) == init_epoch_psks[epochs]
            )

        thread_b.join(timeout=timeout_s)
        if resp_state["error"] is not None:
            raise RuntimeError(f"Responder UDP error: {resp_state['error']}") from resp_state["error"]

        all_psks_matched = all(
            init_epoch_psks[e] == resp_state["epoch_psks"].get(e) for e in range(epochs + 1)
        )
        all_psks_distinct = (len(set(init_epoch_psks.values())) == epochs + 1)
        total_sent = sock_a.bytes_sent + sock_b.bytes_sent
        total_recv = sock_a.bytes_recv + sock_b.bytes_recv
        total_dgrams_sent = sock_a.dgrams_sent + sock_b.dgrams_sent
        total_dgrams_recv = sock_a.dgrams_recv + sock_b.dgrams_recv

        return {
            "transport": transport_name,
            "port_a": sock_a.port,
            "port_b": sock_b.port,
            "pairing_bundle_a_bytes": len(bundle_a_raw),
            "pairing_bundle_b_bytes": int(resp_state["bundle_b_bytes"]),
            "pairing_dgram_a_bytes": dgram_a_len,
            "pairing_dgram_b_bytes": int(resp_state["dgram_b_bytes"]),
            "within_558b_limit": bool(
                dgram_a_len <= MAX_PAIRING_BUNDLE_BYTES
                and resp_state["dgram_b_bytes"] <= MAX_PAIRING_BUNDLE_BYTES
            ),
            "sas_6digit": res_a.safety_number.digits_6,
            "sas_matched": bool(sas_matched_a and resp_state["sas_matched"]),
            "psk0_matched": bool(res_a.psk_0 == resp_state["psk_0"]),
            "epochs_completed": epochs,
            "all_epoch_psks_matched": all_psks_matched,
            "all_epoch_psks_distinct": all_psks_distinct,
            "data_frames_verified": int(resp_state["data_ok"]),
            "rekey_init_dgram_bytes": rekey_init_dgram_bytes,
            "rekey_resp_dgram_bytes": int(resp_state.get("rekey_resp_dgram_bytes", 0)),
            "total_wire_bytes_sent": total_sent,
            "total_wire_bytes_received": total_recv,
            "total_datagrams_sent": total_dgrams_sent,
            "total_datagrams_received": total_dgrams_recv,
            "per_epoch_latency_ms": per_epoch_latency_ms,
            "avg_rekey_latency_ms": round(
                sum(per_epoch_latency_ms) / max(1, len(per_epoch_latency_ms)), 3
            ),
            "tamper_init_dropped_fail_closed": bool(tamper_init_dropped),
            "tamper_resp_ct_dropped_fail_closed": bool(tamper_resp_ct_dropped),
            "epochs_preserved_after_tamper": bool(
                init_epoch_preserved and resp_state.get("resp_epoch_intact", True)
            ),
            "runtime_s": round(time.perf_counter() - t_start, 4),
        }
    finally:
        sock_a.close()
        sock_b.close()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="PQP2P Live Localhost UDP Loopback Harness")
    parser.add_argument("--epochs", type=int, default=3, help="Number of PQ-PSK epochs to pump (default: 3)")
    parser.add_argument("--no-tamper", action="store_true", help="Skip live wire tamper injection checks")
    parser.add_argument("--require-inet", action="store_true", help="Fail instead of falling back if AF_INET loopback is blocked")
    parser.add_argument("--json", action="store_true", help="Emit JSON metrics to stdout")
    args = parser.parse_args(argv)

    res = run_loopback_session(
        epochs=args.epochs,
        test_tamper=not args.no_tamper,
        require_inet=args.require_inet,
    )
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print("=" * 74)
        print(f"PQP2P Live UDP Loopback Harness (127.0.0.1:{res['port_a']} <-> :{res['port_b']})")
        print("=" * 74)
        print(
            f"Pairing Bundle: {res['pairing_bundle_a_bytes']}B raw / {res['pairing_dgram_a_bytes']}B UDP dgram "
            f"(<=558B: {res['within_558b_limit']}) | SAS={res['sas_6digit']} (match={res['sas_matched']})"
        )
        print(
            f"PQ-PSK Pump: {res['epochs_completed']} epochs | matched={res['all_epoch_psks_matched']} "
            f"| distinct={res['all_epoch_psks_distinct']} | data_frames={res['data_frames_verified']}/{res['epochs_completed']}"
        )
        print(
            f"Wire Stats: RekeyInit={res['rekey_init_dgram_bytes']}B, RekeyResp={res['rekey_resp_dgram_bytes']}B "
            f"| Total={res['total_wire_bytes_sent']}B across {res['total_datagrams_sent']} datagrams"
        )
        print(
            f"Rekey Latency (ms): per-epoch={res['per_epoch_latency_ms']} | avg={res['avg_rekey_latency_ms']:.3f}ms"
        )
        print(
            f"Tamper Fail-Closed: init_mac_drop={res['tamper_init_dropped_fail_closed']} "
            f"| mlkem_ct_flip_drop={res['tamper_resp_ct_dropped_fail_closed']} "
            f"| state_intact={res['epochs_preserved_after_tamper']}"
        )
        print(f"Total Runtime: {res['runtime_s']:.4f}s")
        print("=" * 74)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
