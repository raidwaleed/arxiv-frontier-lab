#!/usr/bin/env python3
from __future__ import annotations

"""
Turnkey RunPod REST v2 (+ GraphQL fallback) API Orchestrator for ArXiv Frontier Lab.

Zero external dependencies (pure Python 3.9+ stdlib: urllib.request, ssl, subprocess,
tarfile, tempfile, signal). Never prints, logs, or passes the RunPod API key in argv.

Lifecycle:
  1. Resolves RUNPOD_API_KEY from env, ~/.runpod/config.toml, or ~/.runpod/api_key.
  2. Uses RunPod live REST v2 API (`https://api.runpod.io/v2/pods`) with
     `Authorization: Bearer <key>` (plus GraphQL `https://api.runpod.io/graphql`
     for optional `gpuTypes` pricing lookup & GraphQL fallback).
     On macOS Xcode Python 3.9 LibreSSL SSLCertVerificationError, automatically
     falls back to system `curl -fsSL -X <METHOD> <url> -K -` passing the Bearer
     header via stdin so the API key never appears in process arguments!
  3. Generates an ephemeral ed25519 SSH keypair in a private temp dir and creates
     a Pod (`ports=["22/tcp"]`, `containerDiskInGb=40`, `minCudaVersion="12.8"`,
     `env={"PUBLIC_KEY": pubkey}`, `supportPublicIp=True`).
  4. Polls `GET /v2/pods/{podId}` (or GraphQL `pod(input:{podId})`) until public IP
     + mapped 22/tcp SSH port are live and accepting SSH connections.
  5. Packs & `scp`s `runpod/`, `03_visual_kv_evictor/`, `04_treecode_attention/`,
     and `06_bol_optimizer/` to the Pod, executes `bash runpod/run_all_on_runpod.sh`,
     and `scp`s back `runpod_results.tar.gz`.
  6. ALWAYS deletes/terminates the Pod (`DELETE /v2/pods/{podId}` + GraphQL
     `podTerminate` fallback) inside a `finally:` block AND on `SIGINT`/`SIGTERM`
     so no billed GPU Pod is ever left running.

Supports `--dry-run` for 100% offline payload & lifecycle validation.
"""

import argparse
import json
import os
import re
import shutil
import signal
import ssl
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


RUNPOD_REST_V2_PODS_URL = "https://api.runpod.io/v2/pods"
RUNPOD_GRAPHQL_URL = "https://api.runpod.io/graphql"
DEFAULT_IMAGE_NAME = "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"
DEFAULT_MIN_CUDA_VERSION = "12.8"
DEFAULT_GPU_PREFERENCE: Tuple[str, ...] = (
    "NVIDIA GeForce RTX 4090",
    "NVIDIA L40S",
    "NVIDIA RTX A6000",
    "NVIDIA A100 80GB PCIe",
)
UPLOAD_DIRS: Tuple[str, ...] = (
    "runpod",
    "03_visual_kv_evictor",
    "04_treecode_attention",
    "06_bol_optimizer",
)
EXCLUDE_DIR_NAMES = {
    "__pycache__",
    ".git",
    ".pytest_cache",
    "dist",
    "build",
    "runpod_results",
    "upstream_clones",
}
EXCLUDE_SUFFIXES = (".pyc", ".pyo", ".egg-info")


QUERY_GPU_TYPES = """
query GpuTypes {
  gpuTypes {
    id
    displayName
    memoryInGb
    secureCloud
    communityCloud
    lowestPrice(input: {gpuCount: 1}) {
      minimumBidPrice
      uninterruptablePrice
    }
  }
}
""".strip()

MUTATION_DEPLOY_POD = """
mutation DeployPod($input: PodFindAndDeployOnDemandInput!) {
  podFindAndDeployOnDemand(input: $input) {
    id
    name
    desiredStatus
    imageName
    machine {
      gpuDisplayName
    }
  }
}
""".strip()

QUERY_GET_POD = """
query GetPod($input: PodFilter!) {
  pod(input: $input) {
    id
    desiredStatus
    runtime {
      uptimeInSeconds
      ports {
        ip
        isIpPublic
        privatePort
        publicPort
        type
      }
    }
  }
}
""".strip()

MUTATION_TERMINATE_POD = """
mutation TerminatePod($input: PodTerminateInput!) {
  podTerminate(input: $input)
}
""".strip()


def create_ssl_context() -> ssl.SSLContext:
    """Use macOS system CA bundle (/etc/ssl/cert.pem) when present (Xcode Python 3.9 fix)."""
    ca_file = Path("/etc/ssl/cert.pem")
    if ca_file.is_file():
        return ssl.create_default_context(cafile=str(ca_file))
    return ssl.create_default_context()


def _parse_toml_api_key(text: str) -> Optional[str]:
    """Minimal stdlib parser for `api_key = "..."` or `apikey = "..."` in config.toml."""
    pat = re.compile(r'^\s*api_?key\s*=\s*["\']([^"\']+)["\']\s*(?:#.*)?$', re.IGNORECASE)
    for line in text.splitlines():
        m = pat.match(line)
        if m:
            val = m.group(1).strip()
            if val:
                return val
    return None


def load_runpod_api_key(
    env: Optional[Dict[str, str]] = None,
    home_dir: Optional[Path] = None,
) -> Optional[str]:
    """
    Resolve RunPod API key from (in priority order):
      1. RUNPOD_API_KEY environment variable
      2. ~/.runpod/config.toml (`api_key = "..."`)
      3. ~/.runpod/api_key
    Never prints or exposes the key.
    """
    env_map = os.environ if env is None else env
    key_env = (env_map.get("RUNPOD_API_KEY") or "").strip()
    if key_env:
        return key_env

    home = Path.home() if home_dir is None else Path(home_dir)
    toml_path = home / ".runpod" / "config.toml"
    if toml_path.is_file():
        try:
            parsed = _parse_toml_api_key(toml_path.read_text(encoding="utf-8", errors="ignore"))
            if parsed:
                return parsed
        except OSError:
            pass

    key_file = home / ".runpod" / "api_key"
    if key_file.is_file():
        try:
            for line in key_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                val = line.strip()
                if val and not val.startswith("#"):
                    return val
        except OSError:
            pass

    return None


class RunPodAPIError(RuntimeError):
    """Raised on RunPod API transport or response errors (never contains API key)."""


class RunPodClient:
    """
    Zero-dependency RunPod REST v2 (`https://api.runpod.io/v2/pods`) + GraphQL client.
    Always authenticates via `Authorization: Bearer <key>` and falls back to macOS
    system `curl -K -` (key via stdin only) when Python's LibreSSL hits cert errors.
    """

    def __init__(
        self,
        api_key: str,
        rest_pods_url: str = RUNPOD_REST_V2_PODS_URL,
        graphql_url: str = RUNPOD_GRAPHQL_URL,
        api_mode: str = "rest_v2",
        timeout_s: float = 30.0,
        http_transport: Optional[
            Callable[[str, str, Optional[Dict[str, Any]], Dict[str, str]], Dict[str, Any]]
        ] = None,
    ) -> None:
        if not api_key or not api_key.strip():
            raise ValueError("RunPod API key must be non-empty.")
        if api_mode not in ("rest_v2", "graphql"):
            raise ValueError(f"api_mode must be 'rest_v2' or 'graphql', got {api_mode!r}")
        self._api_key = api_key.strip()
        self.rest_pods_url = rest_pods_url.rstrip("/")
        self.graphql_url = graphql_url
        self.api_mode = api_mode
        self.timeout_s = float(timeout_s)
        self._http_transport = http_transport
        self._ssl_ctx = create_ssl_context()

    def _scrub(self, text: str) -> str:
        return text.replace(self._api_key, "[REDACTED]")

    def _request_via_curl(
        self,
        method: str,
        url: str,
        body_str: Optional[str],
        headers: Dict[str, str],
    ) -> Dict[str, Any]:
        """Fallback to system curl (macOS Keychain TLS) passing Authorization via stdin `-K -`."""
        cfg_lines: List[str] = []
        for k, v in headers.items():
            safe_v = v.replace("\\", "\\\\").replace('"', '\\"').replace("\r", "").replace("\n", "")
            cfg_lines.append(f'header = "{k}: {safe_v}"')
        curl_cfg = "\n".join(cfg_lines) + "\n"
        cmd = [
            "curl",
            "-fsSL",
            "--max-time",
            str(int(max(1, round(self.timeout_s)))),
            "-X",
            method.upper(),
            url,
            "-K",
            "-",
        ]
        if body_str is not None:
            cmd.extend(["--data-raw", body_str])
        proc = subprocess.run(
            cmd,
            input=curl_cfg,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            err = self._scrub((proc.stderr or proc.stdout or f"exit {proc.returncode}")[:300])
            raise RunPodAPIError(f"RunPod curl fallback failed ({method} {url}): {err}")
        out = proc.stdout.strip()
        return json.loads(out) if out else {}

    def request_json(
        self,
        method: str,
        url: str,
        payload: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "User-Agent": "arxiv-frontier-lab-runpod/2.0",
        }
        if self._http_transport is not None:
            return self._http_transport(method.upper(), url, payload, headers)

        body_str = json.dumps(payload) if payload is not None else None
        body_bytes = body_str.encode("utf-8") if body_str is not None else None
        req = urllib.request.Request(
            url, data=body_bytes, headers=headers, method=method.upper()
        )
        try:
            with urllib.request.urlopen(
                req, timeout=self.timeout_s, context=self._ssl_ctx
            ) as resp:
                raw = resp.read().decode("utf-8", errors="replace").strip()
            return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                pass
            raise RunPodAPIError(
                f"RunPod HTTP {exc.code} ({method} {url}): {self._scrub(err_body)}"
            ) from None
        except (ssl.SSLError, urllib.error.URLError) as exc:
            reason = getattr(exc, "reason", exc)
            is_ssl = (
                isinstance(exc, ssl.SSLError)
                or isinstance(reason, ssl.SSLError)
                or "CERTIFICATE_VERIFY_FAILED" in str(exc)
                or "SSL" in str(exc).upper()
            )
            if is_ssl:
                return self._request_via_curl(method, url, body_str, headers)
            raise RunPodAPIError(
                f"RunPod request failed ({method} {url}): {self._scrub(str(exc))}"
            ) from None
        except Exception as exc:
            raise RunPodAPIError(
                f"RunPod request failed ({method} {url}): {self._scrub(str(exc))}"
            ) from None

    def execute_graphql(
        self, query: str, variables: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"query": query}
        if variables is not None:
            payload["variables"] = variables
        resp_json = self.request_json("POST", self.graphql_url, payload)
        if isinstance(resp_json, dict) and resp_json.get("errors"):
            err_msg = self._scrub(json.dumps(resp_json["errors"]))
            raise RunPodAPIError(f"RunPod GraphQL error: {err_msg}")
        return resp_json.get("data", {}) if isinstance(resp_json, dict) else {}

    def query_gpu_types(self) -> List[Dict[str, Any]]:
        data = self.execute_graphql(QUERY_GPU_TYPES)
        return list(data.get("gpuTypes") or [])

    def deploy_pod(
        self,
        gpu_type_ids: Sequence[str],
        public_key: str,
        pod_name: str = "arxiv-frontier-lab-val",
        image_name: str = DEFAULT_IMAGE_NAME,
        container_disk_gb: int = 40,
        min_cuda_version: str = DEFAULT_MIN_CUDA_VERSION,
        cloud_type: str = "SECURE",
    ) -> Dict[str, Any]:
        if not gpu_type_ids:
            raise ValueError("gpu_type_ids must be non-empty.")

        if self.api_mode == "rest_v2":
            rest_payload: Dict[str, Any] = {
                "name": pod_name,
                "imageName": image_name,
                "gpuTypeIds": list(gpu_type_ids),
                "gpuCount": 1,
                "computeType": "GPU",
                "cloudType": cloud_type,
                "containerDiskInGb": int(container_disk_gb),
                "volumeInGb": 0,
                "ports": ["22/tcp"],
                "supportPublicIp": True,
                "minCudaVersion": str(min_cuda_version),
                "env": {"PUBLIC_KEY": public_key.strip()},
            }
            pod = self.request_json("POST", self.rest_pods_url, rest_payload)
            if not isinstance(pod, dict) or not pod.get("id"):
                raise RunPodAPIError(f"REST v2 pod creation did not return a pod id: {pod}")
            return pod

        variables = {
            "input": {
                "cloudType": cloud_type,
                "gpuCount": 1,
                "volumeInGb": 0,
                "containerDiskInGb": int(container_disk_gb),
                "minVcpuCount": 4,
                "minMemoryInGb": 24,
                "gpuTypeId": gpu_type_ids[0],
                "name": pod_name,
                "imageName": image_name,
                "ports": "22/tcp",
                "startSsh": True,
                "env": [{"key": "PUBLIC_KEY", "value": public_key.strip()}],
            }
        }
        data = self.execute_graphql(MUTATION_DEPLOY_POD, variables=variables)
        pod = data.get("podFindAndDeployOnDemand")
        if not isinstance(pod, dict) or not pod.get("id"):
            raise RunPodAPIError(f"GraphQL pod deployment did not return a pod id: {data}")
        return pod

    def get_pod(self, pod_id: str) -> Dict[str, Any]:
        if self.api_mode == "rest_v2":
            return dict(self.request_json("GET", f"{self.rest_pods_url}/{pod_id}") or {})
        data = self.execute_graphql(QUERY_GET_POD, variables={"input": {"podId": pod_id}})
        return dict(data.get("pod") or {})

    def terminate_pod(self, pod_id: str) -> Any:
        if self.api_mode == "rest_v2":
            try:
                return self.request_json("DELETE", f"{self.rest_pods_url}/{pod_id}")
            except RunPodAPIError:
                # Fallback to GraphQL podTerminate so termination never strands a GPU
                data = self.execute_graphql(
                    MUTATION_TERMINATE_POD, variables={"input": {"podId": pod_id}}
                )
                return data.get("podTerminate")
        data = self.execute_graphql(
            MUTATION_TERMINATE_POD, variables={"input": {"podId": pod_id}}
        )
        return data.get("podTerminate")


# Backward-compatible alias
RunPodGraphQLClient = RunPodClient


def select_best_gpu(
    gpu_types: Sequence[Dict[str, Any]],
    preference: Sequence[str] = DEFAULT_GPU_PREFERENCE,
    override_gpu: Optional[str] = None,
) -> Dict[str, Any]:
    """Select the highest-priority available GPU type with active cloud availability."""
    by_id: Dict[str, Dict[str, Any]] = {}
    by_name: Dict[str, Dict[str, Any]] = {}
    for g in gpu_types:
        if not isinstance(g, dict):
            continue
        gid = str(g.get("id") or "")
        gname = str(g.get("displayName") or "")
        if gid:
            by_id[gid] = g
        if gname:
            by_name[gname] = g

    candidates = [override_gpu] if override_gpu else list(preference)
    for target in candidates:
        g = by_id.get(target) or by_name.get(target)
        if g is None:
            continue
        avail = bool(g.get("secureCloud")) or bool(g.get("communityCloud"))
        lp = g.get("lowestPrice") or {}
        price = lp.get("uninterruptablePrice")
        if avail and (price is None or float(price) > 0.0):
            return {
                "id": str(g.get("id") or target),
                "displayName": str(g.get("displayName") or target),
                "memoryInGb": int(g.get("memoryInGb") or 0),
                "uninterruptablePrice": None if price is None else float(price),
                "cloudType": "SECURE" if g.get("secureCloud") else "COMMUNITY",
            }
    raise RunPodAPIError(
        f"No preferred GPU currently available among: {list(candidates)}"
    )


def extract_ssh_endpoint(pod_data: Dict[str, Any]) -> Optional[Tuple[str, int]]:
    """
    Extract (public_ip, public_ssh_port) from either:
      - RunPod REST v2 (`publicIp` + `portMappings["22"]`), OR
      - RunPod GraphQL (`runtime.ports` entry with `isIpPublic` and `privatePort == 22`).
    """
    # 1. REST v2 top-level format
    pub_ip = pod_data.get("publicIp")
    port_map = pod_data.get("portMappings")
    if pub_ip and isinstance(port_map, dict):
        ssh_port = port_map.get("22") or port_map.get(22)
        if ssh_port:
            return str(pub_ip), int(ssh_port)

    # 2. GraphQL / nested runtime.ports format
    runtime = pod_data.get("runtime")
    if isinstance(runtime, dict):
        ports = runtime.get("ports") or []
        for p in ports:
            if not isinstance(p, dict):
                continue
            if (
                p.get("isIpPublic")
                and int(p.get("privatePort") or 0) == 22
                and p.get("ip")
                and p.get("publicPort")
            ):
                return str(p["ip"]), int(p["publicPort"])
    return None


def generate_ephemeral_ssh_key(tmp_dir: Path) -> Tuple[Path, str]:
    """Generate a fresh passwordless ed25519 keypair inside `tmp_dir`."""
    key_path = tmp_dir / "id_ed25519"
    pub_path = tmp_dir / "id_ed25519.pub"
    subprocess.run(
        [
            "ssh-keygen",
            "-t",
            "ed25519",
            "-N",
            "",
            "-C",
            "arxiv-frontier-lab-ephemeral",
            "-f",
            str(key_path),
            "-q",
        ],
        check=True,
    )
    os.chmod(key_path, 0o600)
    pub_key = pub_path.read_text(encoding="utf-8").strip()
    return key_path, pub_key


def create_upload_bundle(
    repo_root: Path,
    bundle_path: Path,
    dirs: Sequence[str] = UPLOAD_DIRS,
) -> Dict[str, Any]:
    """Pack only the required lab/runpod directories into a compact upload tarball."""
    added_files = 0
    missing_dirs: List[str] = []

    def _tar_filter(ti: tarfile.TarInfo) -> Optional[tarfile.TarInfo]:
        parts = Path(ti.name).parts
        for part in parts:
            if part in EXCLUDE_DIR_NAMES or any(part.endswith(s) for s in EXCLUDE_SUFFIXES):
                return None
        return ti

    with tarfile.open(bundle_path, "w:gz") as tf:
        for d_name in dirs:
            d_path = repo_root / d_name
            if not d_path.exists():
                missing_dirs.append(d_name)
                continue
            for root_s, subdirs, files in os.walk(d_path):
                subdirs[:] = [
                    s
                    for s in subdirs
                    if s not in EXCLUDE_DIR_NAMES
                    and not any(s.endswith(suf) for suf in EXCLUDE_SUFFIXES)
                ]
                for fname in files:
                    if any(fname.endswith(suf) for suf in EXCLUDE_SUFFIXES):
                        continue
                    fpath = Path(root_s) / fname
                    rel = fpath.relative_to(repo_root)
                    tf.add(fpath, arcname=str(rel), filter=_tar_filter)
                    added_files += 1

    return {
        "bundle_path": str(bundle_path),
        "file_count": added_files,
        "size_bytes": int(bundle_path.stat().st_size),
        "included_dirs": [d for d in dirs if d not in missing_dirs],
        "missing_dirs": missing_dirs,
    }


def _ssh_base_opts(key_path: Path) -> List[str]:
    return [
        "-i",
        str(key_path),
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "UserKnownHostsFile=/dev/null",
        "-o",
        "ConnectTimeout=15",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "BatchMode=yes",
    ]


def wait_for_pod_ssh(
    client: RunPodClient,
    pod_id: str,
    key_path: Path,
    timeout_s: float = 360.0,
    poll_interval_s: float = 5.0,
    probe_ssh: bool = True,
) -> Tuple[str, int]:
    """Poll RunPod until public SSH endpoint is exposed and accepting connections."""
    deadline = time.monotonic() + timeout_s
    endpoint: Optional[Tuple[str, int]] = None

    while time.monotonic() < deadline:
        pod_data = client.get_pod(pod_id)
        endpoint = extract_ssh_endpoint(pod_data)
        if endpoint is not None:
            ip, port = endpoint
            if not probe_ssh:
                return ip, port
            probe = subprocess.run(
                [
                    "ssh",
                    *_ssh_base_opts(key_path),
                    "-p",
                    str(port),
                    f"root@{ip}",
                    "echo READY",
                ],
                capture_output=True,
                text=True,
            )
            if probe.returncode == 0 and "READY" in probe.stdout:
                return ip, port
        time.sleep(poll_interval_s)

    raise TimeoutError(
        f"Timed out after {timeout_s:.0f}s waiting for SSH on RunPod pod {pod_id}"
    )


def _safe_terminate_pod(client: RunPodClient, pod_id: str, retries: int = 3) -> bool:
    """Best-effort guaranteed termination with retries so no GPU is ever left running."""
    for attempt in range(1, retries + 1):
        try:
            client.terminate_pod(pod_id)
            print(f"[runpod-api] Terminated pod {pod_id} cleanly.", flush=True)
            return True
        except Exception as exc:
            print(
                f"[runpod-api] WARNING: pod termination attempt {attempt}/{retries} failed: {exc}",
                file=sys.stderr,
                flush=True,
            )
            if attempt < retries:
                time.sleep(2.0)
    return False


def run_pod_workflow(
    client: RunPodClient,
    repo_root: Path,
    output_tar: Path,
    gpu_override: Optional[str] = None,
    image_name: str = DEFAULT_IMAGE_NAME,
    container_disk_gb: int = 40,
    min_cuda_version: str = DEFAULT_MIN_CUDA_VERSION,
    quick: bool = False,
    ssh_timeout_s: float = 360.0,
    remote_runner: Optional[Callable[[str, int, Path, Path, Path], None]] = None,
) -> Dict[str, Any]:
    """
    Execute the complete RunPod validation lifecycle with ironclad `finally:` +
    SIGINT/SIGTERM pod termination cleanup.
    """
    tmp_dir = Path(tempfile.mkdtemp(prefix="runpod_key_"))
    os.chmod(tmp_dir, 0o700)
    pod_id: Optional[str] = None
    terminated = False
    old_sigint = signal.getsignal(signal.SIGINT)
    old_sigterm = signal.getsignal(signal.SIGTERM)

    def _terminate_once() -> None:
        nonlocal terminated
        if pod_id is not None and not terminated:
            terminated = True
            _safe_terminate_pod(client, pod_id)

    def _signal_handler(signum: int, _frame: Any) -> None:
        print(f"\n[runpod-api] Caught signal {signum}; terminating pod before exit...", flush=True)
        _terminate_once()
        raise KeyboardInterrupt(f"Interrupted by signal {signum}")

    try:
        signal.signal(signal.SIGINT, _signal_handler)
        signal.signal(signal.SIGTERM, _signal_handler)

        # Resolve GPU candidate list: query GraphQL availability/pricing when available,
        # falling back to DEFAULT_GPU_PREFERENCE directly for REST v2!
        chosen_gpu: Dict[str, Any]
        try:
            gpu_types = client.query_gpu_types()
            chosen_gpu = select_best_gpu(gpu_types, override_gpu=gpu_override)
            gpu_ids = [chosen_gpu["id"]] + [
                g for g in DEFAULT_GPU_PREFERENCE if g != chosen_gpu["id"]
            ]
            if gpu_override:
                gpu_ids = [chosen_gpu["id"]]
        except RunPodAPIError:
            gpu_ids = [gpu_override] if gpu_override else list(DEFAULT_GPU_PREFERENCE)
            chosen_gpu = {
                "id": gpu_ids[0],
                "displayName": gpu_ids[0],
                "memoryInGb": 0,
                "uninterruptablePrice": None,
                "cloudType": "SECURE",
            }

        print(
            f"[runpod-api] Selected GPU: {chosen_gpu['displayName']} "
            f"({chosen_gpu['memoryInGb']} GB, ${chosen_gpu['uninterruptablePrice']}/hr, "
            f"{chosen_gpu['cloudType']}, api_mode={client.api_mode})",
            flush=True,
        )

        key_path, pub_key = generate_ephemeral_ssh_key(tmp_dir)
        bundle_path = tmp_dir / "arxiv_frontier_lab_upload.tar.gz"
        bundle_info = create_upload_bundle(repo_root, bundle_path)
        print(
            f"[runpod-api] Packed upload bundle: {bundle_info['file_count']} files "
            f"({bundle_info['size_bytes'] / 1024.0:.1f} KB)",
            flush=True,
        )

        pod = client.deploy_pod(
            gpu_type_ids=gpu_ids,
            public_key=pub_key,
            image_name=image_name,
            container_disk_gb=container_disk_gb,
            min_cuda_version=min_cuda_version,
            cloud_type=chosen_gpu["cloudType"],
        )
        pod_id = str(pod["id"])
        print(f"[runpod-api] Deployed pod {pod_id}; waiting for public SSH...", flush=True)

        if remote_runner is not None:
            ip, port = wait_for_pod_ssh(
                client,
                pod_id,
                key_path,
                timeout_s=ssh_timeout_s,
                poll_interval_s=0.05,
                probe_ssh=False,
            )
            remote_runner(ip, port, key_path, bundle_path, output_tar)
        else:
            ip, port = wait_for_pod_ssh(
                client,
                pod_id,
                key_path,
                timeout_s=ssh_timeout_s,
                poll_interval_s=5.0,
                probe_ssh=True,
            )
            print(f"[runpod-api] SSH ready at root@{ip}:{port}", flush=True)
            opts = _ssh_base_opts(key_path)

            subprocess.run(
                [
                    "scp",
                    *opts,
                    "-P",
                    str(port),
                    str(bundle_path),
                    f"root@{ip}:/tmp/arxiv_frontier_lab_upload.tar.gz",
                ],
                check=True,
            )

            quick_flag = " --quick" if quick else ""
            remote_cmd = (
                "set -euo pipefail && "
                "rm -rf /workspace/arxiv-frontier-lab && "
                "mkdir -p /workspace/arxiv-frontier-lab && "
                "tar -xzf /tmp/arxiv_frontier_lab_upload.tar.gz -C /workspace/arxiv-frontier-lab && "
                "cd /workspace/arxiv-frontier-lab && "
                f"bash runpod/run_all_on_runpod.sh{quick_flag}"
            )
            subprocess.run(
                ["ssh", *opts, "-p", str(port), f"root@{ip}", remote_cmd],
                check=True,
            )

            output_tar.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [
                    "scp",
                    *opts,
                    "-P",
                    str(port),
                    f"root@{ip}:/workspace/arxiv-frontier-lab/runpod_results.tar.gz",
                    str(output_tar),
                ],
                check=True,
            )
            print(f"[runpod-api] Downloaded results archive to {output_tar}", flush=True)

        return {
            "status": "completed",
            "api_mode": client.api_mode,
            "pod_id": pod_id,
            "gpu": chosen_gpu,
            "ssh_endpoint": f"{ip}:{port}",
            "output_tar": str(output_tar),
            "bundle": bundle_info,
        }
    finally:
        _terminate_once()
        signal.signal(signal.SIGINT, old_sigint)
        signal.signal(signal.SIGTERM, old_sigterm)
        shutil.rmtree(tmp_dir, ignore_errors=True)


def run_dry_mode(args: argparse.Namespace, repo_root: Path) -> Dict[str, Any]:
    """Validate REST v2 & GraphQL payloads, SSL context, upload bundle, and guaranteed podTerminate offline."""
    recorded_ops: List[Dict[str, Any]] = []

    def _mock_http(
        method: str,
        url: str,
        payload: Optional[Dict[str, Any]],
        headers: Dict[str, str],
    ) -> Dict[str, Any]:
        assert headers.get("Authorization", "").startswith("Bearer "), "Missing Bearer auth header"
        assert "api_key=" not in url, "API key must NEVER be in URL query string"

        if url == RUNPOD_GRAPHQL_URL:
            q = (payload or {}).get("query", "")
            if "gpuTypes" in q:
                recorded_ops.append({"method": method, "url": url, "op": "graphql:gpuTypes"})
                return {
                    "data": {
                        "gpuTypes": [
                            {
                                "id": "NVIDIA GeForce RTX 4090",
                                "displayName": "RTX 4090",
                                "memoryInGb": 24,
                                "secureCloud": True,
                                "communityCloud": True,
                                "lowestPrice": {
                                    "minimumBidPrice": 0.29,
                                    "uninterruptablePrice": 0.44,
                                },
                            },
                            {
                                "id": "NVIDIA A100 80GB PCIe",
                                "displayName": "A100 PCIe",
                                "memoryInGb": 80,
                                "secureCloud": True,
                                "communityCloud": False,
                                "lowestPrice": {
                                    "minimumBidPrice": 0.99,
                                    "uninterruptablePrice": 1.39,
                                },
                            },
                        ]
                    }
                }
            if "podFindAndDeployOnDemand" in q:
                recorded_ops.append({"method": method, "url": url, "op": "graphql:deployPod"})
                return {
                    "data": {
                        "podFindAndDeployOnDemand": {
                            "id": "dryrun-pod-0001",
                            "name": "arxiv-frontier-lab-val",
                            "desiredStatus": "RUNNING",
                            "imageName": args.image,
                        }
                    }
                }
            if "query GetPod" in q:
                recorded_ops.append({"method": method, "url": url, "op": "graphql:getPod"})
                return {
                    "data": {
                        "pod": {
                            "id": "dryrun-pod-0001",
                            "desiredStatus": "RUNNING",
                            "runtime": {
                                "uptimeInSeconds": 12,
                                "ports": [
                                    {
                                        "ip": "203.0.113.42",
                                        "isIpPublic": True,
                                        "privatePort": 22,
                                        "publicPort": 31222,
                                        "type": "tcp",
                                    }
                                ],
                            },
                        }
                    }
                }
            if "podTerminate" in q:
                recorded_ops.append({"method": method, "url": url, "op": "graphql:podTerminate"})
                return {"data": {"podTerminate": None}}

        if method == "POST" and url == RUNPOD_REST_V2_PODS_URL:
            assert payload is not None
            assert payload.get("ports") == ["22/tcp"]
            assert payload.get("minCudaVersion") == args.min_cuda
            assert "PUBLIC_KEY" in (payload.get("env") or {})
            recorded_ops.append({"method": method, "url": url, "op": "rest_v2:createPod"})
            return {
                "id": "dryrun-v2-pod-0001",
                "name": payload["name"],
                "desiredStatus": "RUNNING",
                "imageName": payload["imageName"],
            }
        if method == "GET" and url.startswith(RUNPOD_REST_V2_PODS_URL + "/"):
            recorded_ops.append({"method": method, "url": url, "op": "rest_v2:getPod"})
            return {
                "id": "dryrun-v2-pod-0001",
                "desiredStatus": "RUNNING",
                "publicIp": "203.0.113.42",
                "portMappings": {"22": 31222},
            }
        if method == "DELETE" and url.startswith(RUNPOD_REST_V2_PODS_URL + "/"):
            recorded_ops.append({"method": method, "url": url, "op": "rest_v2:deletePod"})
            return {}

        raise AssertionError(f"Unexpected HTTP call: {method} {url}")

    client = RunPodClient(
        api_key="dry-run-placeholder-key",
        api_mode=args.api_mode,
        http_transport=_mock_http,
    )

    def _mock_remote(ip: str, port: int, key_path: Path, bundle_path: Path, out_tar: Path) -> None:
        assert key_path.is_file(), "Ephemeral SSH key missing"
        assert bundle_path.is_file(), "Upload bundle missing"
        assert ip == "203.0.113.42" and port == 31222

    res = run_pod_workflow(
        client=client,
        repo_root=repo_root,
        output_tar=Path(args.output_tar),
        gpu_override=args.gpu_type or None,
        image_name=args.image,
        container_disk_gb=args.disk_gb,
        min_cuda_version=args.min_cuda,
        quick=args.quick,
        ssh_timeout_s=5.0,
        remote_runner=_mock_remote,
    )
    ops_order = [o["op"] for o in recorded_ops]
    return {
        "mode": "dry_run",
        "api_mode": args.api_mode,
        "ssl_cafile_present": Path("/etc/ssl/cert.pem").is_file(),
        "api_key_detected": load_runpod_api_key() is not None,
        "api_operations_executed": ops_order,
        "pod_terminated_in_finally": any(
            op in ("rest_v2:deletePod", "graphql:podTerminate") for op in ops_order
        ),
        "workflow_result": res,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Deploy a RunPod GPU Pod via REST v2 API, run all validations, retrieve results, and auto-terminate."
    )
    ap.add_argument(
        "--api-mode",
        default="rest_v2",
        choices=("rest_v2", "graphql"),
        help="RunPod API backend (default: live REST v2 https://api.runpod.io/v2/pods).",
    )
    ap.add_argument("--gpu-type", default="", help="Optional RunPod GPU type id override.")
    ap.add_argument("--image", default=DEFAULT_IMAGE_NAME)
    ap.add_argument("--disk-gb", type=int, default=40)
    ap.add_argument("--min-cuda", default=DEFAULT_MIN_CUDA_VERSION)
    ap.add_argument("--quick", action="store_true", help="Pass --quick to run_all_on_runpod.sh (~5 min).")
    ap.add_argument("--output-tar", default="runpod_results.tar.gz")
    ap.add_argument("--ssh-timeout", type=float, default=360.0)
    ap.add_argument("--dry-run", action="store_true", help="Validate API payloads & flow offline.")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    repo_root = Path(__file__).resolve().parent.parent

    if args.dry_run:
        summary = run_dry_mode(args, repo_root)
        print(json.dumps(summary, indent=2))
        return 0

    api_key = load_runpod_api_key()
    if not api_key:
        print(
            "ERROR: RunPod API key not found. Set RUNPOD_API_KEY, ~/.runpod/config.toml "
            "(api_key = \"...\"), or ~/.runpod/api_key.",
            file=sys.stderr,
        )
        return 2

    client = RunPodClient(api_key=api_key, api_mode=args.api_mode)
    result = run_pod_workflow(
        client=client,
        repo_root=repo_root,
        output_tar=Path(args.output_tar),
        gpu_override=args.gpu_type or None,
        image_name=args.image,
        container_disk_gb=args.disk_gb,
        min_cuda_version=args.min_cuda,
        quick=args.quick,
        ssh_timeout_s=args.ssh_timeout,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
