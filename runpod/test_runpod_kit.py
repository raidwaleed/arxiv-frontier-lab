from __future__ import annotations

import ast
import json
import os
import re
import ssl
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest import mock

RUNPOD_DIR = Path(__file__).resolve().parent
REPO_ROOT = RUNPOD_DIR.parent
PATCHES_DIR = RUNPOD_DIR / "patches"

if str(RUNPOD_DIR) not in sys.path:
    sys.path.insert(0, str(RUNPOD_DIR))

import launch_runpod_api as launcher  # noqa: E402

FORBIDDEN_TOP_LEVEL_IMPORTS = {
    "torch",
    "transformers",
    "triton",
    "datasets",
    "bitsandbytes",
    "sklearn",
}

UPSTREAM_REPOS: Dict[str, Path] = {
    "treecode_outlier_guard.patch": Path(
        os.environ.get(
            "TREECODE_UPSTREAM_DIR",
            "/Users/a2251/.gemini/antigravity/brain/ffbf0419-456f-423a-afb8-e4430fd25578/scratch/upstream/treecode-attention",
        )
    ),
    "looking_without_seeing_question_first.patch": Path(
        os.environ.get(
            "LWS_UPSTREAM_DIR",
            "/Users/a2251/.gemini/antigravity/brain/ffbf0419-456f-423a-afb8-e4430fd25578/scratch/upstream/looking-without-seeing",
        )
    ),
}


def _top_level_imported_roots(tree: ast.Module) -> List[str]:
    roots: List[str] = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.append(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.append(node.module.split(".")[0])
    return roots


def _has_future_annotations(tree: ast.Module) -> bool:
    for node in tree.body:
        if (
            isinstance(node, ast.ImportFrom)
            and node.module == "__future__"
            and any(a.name == "annotations" for a in node.names)
        ):
            return True
    return False


def _verify_unified_diff_hunks(patch_path: Path) -> int:
    """Strictly verify unified diff hunk headers, line counts, and cumulative offsets."""
    lines = patch_path.read_text(encoding="utf-8").splitlines()
    i = 0
    hunks = 0
    cum_delta = 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("+++ "):
            cum_delta = 0
            i += 1
            continue
        if ln.startswith("@@ "):
            hunks += 1
            m = re.match(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", ln)
            if not m:
                raise AssertionError(f"{patch_path.name}: malformed hunk header: {ln!r}")
            old_s = int(m.group(1))
            old_c = int(m.group(2)) if m.group(2) is not None else 1
            new_s = int(m.group(3))
            new_c = int(m.group(4)) if m.group(4) is not None else 1
            if old_s > 0 and new_s != old_s + cum_delta:
                raise AssertionError(
                    f"{patch_path.name}: hunk @{old_s} expected +{old_s + cum_delta}, got +{new_s}"
                )
            i += 1
            a_cnt = 0
            b_cnt = 0
            while i < len(lines) and not lines[i].startswith(
                ("@@ ", "diff --git ", "--- ", "+++ ")
            ):
                prefix = lines[i][:1]
                if prefix == " ":
                    a_cnt += 1
                    b_cnt += 1
                elif prefix == "-":
                    a_cnt += 1
                elif prefix == "+":
                    b_cnt += 1
                elif lines[i] == "\\ No newline at end of file":
                    pass
                else:
                    raise AssertionError(
                        f"{patch_path.name}: unexpected line prefix at line {i + 1}: {lines[i]!r}"
                    )
                i += 1
            if a_cnt != old_c or b_cnt != new_c:
                raise AssertionError(
                    f"{patch_path.name}: hunk @{old_s} header (-{old_c},+{new_c}) "
                    f"!= actual (-{a_cnt},+{b_cnt})"
                )
            cum_delta += b_cnt - a_cnt
            continue
        i += 1
    return hunks


class TestRunPodKitStatic(unittest.TestCase):
    """Static syntax, Python 3.9 compatibility, shell syntax, and patch integrity checks."""

    def test_all_python_scripts_ast_and_zero_heavy_top_level_imports(self) -> None:
        py_files = sorted(RUNPOD_DIR.glob("*.py"))
        expected = {
            "01_validate_treecode_gpu.py",
            "02_validate_question_first_vlm.py",
            "03_validate_bol_real_datasets.py",
            "launch_runpod_api.py",
            "test_runpod_kit.py",
        }
        self.assertTrue(expected.issubset({p.name for p in py_files}))

        for py_path in py_files:
            src = py_path.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(py_path))
            self.assertTrue(
                _has_future_annotations(tree),
                f"{py_path.name} missing `from __future__ import annotations`",
            )
            top_imports = set(_top_level_imported_roots(tree))
            bad = top_imports & FORBIDDEN_TOP_LEVEL_IMPORTS
            self.assertFalse(
                bad, f"{py_path.name} has forbidden top-level GPU/ML imports: {bad}"
            )

    def test_run_all_on_runpod_sh_syntax_and_executable(self) -> None:
        sh_path = RUNPOD_DIR / "run_all_on_runpod.sh"
        self.assertTrue(sh_path.is_file(), "run_all_on_runpod.sh missing")
        self.assertTrue(os.access(sh_path, os.X_OK), "run_all_on_runpod.sh not executable")
        sh_txt = sh_path.read_text(encoding="utf-8")
        self.assertIn("PIP_BREAK_SYSTEM_PACKAGES=1", sh_txt)
        proc = subprocess.run(["bash", "-n", str(sh_path)], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, f"bash -n failed: {proc.stderr}")

    def test_readme_exists_and_documents_key_commands(self) -> None:
        readme = (RUNPOD_DIR / "README.md").read_text(encoding="utf-8")
        for token in (
            "RTX 4090",
            "A100",
            "run_all_on_runpod.sh",
            "launch_runpod_api.py",
            "runpod_results.tar.gz",
            "scp",
        ):
            self.assertIn(token, readme)

    def test_patches_unified_diff_integrity_and_git_apply_check(self) -> None:
        for patch_name, repo_dir in UPSTREAM_REPOS.items():
            patch_path = PATCHES_DIR / patch_name
            self.assertTrue(patch_path.is_file(), f"Missing patch {patch_name}")

            # 1. Verify unified diff hunk counts & cumulative offsets
            n_hunks = _verify_unified_diff_hunks(patch_path)
            self.assertGreaterEqual(n_hunks, 1)

            # 2. Verify git apply --stat parses cleanly
            stat = subprocess.run(
                ["git", "apply", "--stat", str(patch_path)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(stat.returncode, 0, f"git apply --stat failed: {stat.stderr}")

            # 3. For the additive LWS patch, verify the added Python script parses cleanly via AST
            if patch_name == "looking_without_seeing_question_first.patch":
                added_py = "\n".join(
                    ln[1:]
                    for ln in patch_path.read_text(encoding="utf-8").splitlines()
                    if ln.startswith("+") and not ln.startswith("+++ ")
                )
                ast.parse(added_py, filename="experiments/question_first_knockout.py")

            # 4. If upstream clone exists and is readable in this environment, verify git apply --check
            can_read_repo = False
            try:
                can_read_repo = repo_dir.is_dir() and (repo_dir / ".git").exists()
            except PermissionError:
                can_read_repo = False

            if can_read_repo:
                chk = subprocess.run(
                    ["git", "-C", str(repo_dir), "apply", "--check", str(patch_path)],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(
                    chk.returncode,
                    0,
                    f"git apply --check failed for {patch_name}: {chk.stderr}",
                )


    def test_upstream_drafts_exist_hygiene_and_word_budget(self) -> None:
        issue_path = RUNPOD_DIR / "upstream" / "treecode_ucb_cap_issue.md"
        note_path = RUNPOD_DIR / "upstream" / "looking_without_seeing_note.md"
        self.assertTrue(issue_path.is_file(), "Missing treecode_ucb_cap_issue.md")
        self.assertTrue(note_path.is_file(), "Missing looking_without_seeing_note.md")

        issue_txt = issue_path.read_text(encoding="utf-8")
        note_txt = note_path.read_text(encoding="utf-8")
        self.assertLess(len(issue_txt.split()), 400, "treecode_ucb_cap_issue.md must be under 400 words")
        self.assertIn("ucb_cap", issue_txt)
        self.assertIn("Qwen/Qwen2.5-7B-Instruct", issue_txt)
        self.assertIn("0.8569", issue_txt)
        self.assertIn("Raidh Shaaz Waleed", issue_txt)

        self.assertIn("arXiv:2612.18988", note_txt)
        self.assertIn("Qwen/Qwen2.5-VL-3B-Instruct", note_txt)
        self.assertIn("n = 30", note_txt)
        self.assertIn("96.67%", note_txt)
        self.assertIn("30.00%", note_txt)
        self.assertIn("Raidh Shaaz Waleed", note_txt)

        for txt in (issue_txt, note_txt):
            self.assertNotIn("@", txt, "No email addresses in upstream drafts")
            self.assertNotRegex(txt, r"rpa_[A-Za-z0-9]{10,}|pypi-[A-Za-z0-9_-]{10,}")


class TestRunPodDryRuns(unittest.TestCase):
    """End-to-end zero-GPU `--dry-run` tests for all 3 validation scripts."""

    def test_01_validate_treecode_gpu_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "treecode_gpu_results.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(RUNPOD_DIR / "01_validate_treecode_gpu.py"),
                    "--dry-run",
                    "--output",
                    str(out_json),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(data["mode"], "dry_run")
            b = data["benchmarks"]

            # Diffuse prose: 0% P2P overhead on normal leaves + >1.8x 4-bit VRAM compression
            prose = b["real_diffuse_prose"]
            self.assertEqual(prose["outlier_guard_1float"]["p2p_overhead_vs_vanilla_pct"], 0.0)
            self.assertGreater(
                prose["outlier_guard_4bit_p2p"]["vram_compression_vs_fp16"], 1.8
            )

            # Decoy needle: MUST land in multi-token leaf (never singleton!), Vanilla misses (0.0), 1-Float Guard catches (1.0)
            decoy = b["real_kv_decoy_needle"]
            self.assertGreaterEqual(decoy["diagnostics"]["decoy_leaf_size"], 32)
            self.assertEqual(decoy["vanilla_birch_tc"]["needle_p2p_recall"], 0.0)
            self.assertEqual(decoy["outlier_guard_1float"]["needle_p2p_recall"], 1.0)
            self.assertLess(decoy["outlier_guard_1float"]["rel_l2"], 0.05)

            # 5th-PC orthogonal needle: BOTH Vanilla AND Samuelson miss (0.0), 1-Float Guard catches (1.0)!
            pc5 = b["real_kv_5th_pc_orthogonal_needle"]
            self.assertGreaterEqual(pc5["diagnostics"]["leaf_size"], 32)
            self.assertAlmostEqual(pc5["diagnostics"]["rank4_sigma_hat"], 0.0, places=6)
            self.assertEqual(pc5["vanilla_birch_tc"]["needle_p2p_recall"], 0.0)
            self.assertEqual(pc5["samuelson_beta"]["needle_p2p_recall"], 0.0)
            self.assertEqual(pc5["outlier_guard_1float"]["needle_p2p_recall"], 1.0)

    def test_02_validate_question_first_vlm_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "vlm_question_first_results.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(RUNPOD_DIR / "02_validate_question_first_vlm.py"),
                    "--dry-run",
                    "--output",
                    str(out_json),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(data["mode"], "dry_run")

            # Verify built-in 30-item PIL benchmark rendered cleanly with balanced A/B/C/D
            pil_chk = data["pil_benchmark_check"]
            self.assertEqual(pil_chk["n_rendered_items"], 30)
            self.assertEqual(pil_chk["image_size"], [384, 384])
            self.assertEqual(set(pil_chk["answer_distribution"].keys()), {"A", "B", "C", "D"})

            # Verify Image-First vs Question-First causal contrast
            img_f = data["summary"]["image_first"]
            q_f = data["summary"]["question_first"]
            self.assertGreater(img_f["mean_mid_depth_v2q_attn"], 0.9)
            self.assertEqual(q_f["mean_mid_depth_v2q_attn"], 0.0)
            self.assertEqual(img_f["static_evict"]["accuracy"], 1.0)
            self.assertLessEqual(q_f["static_evict"]["accuracy"], 0.35)
            self.assertEqual(q_f["guard_evict"]["accuracy"], 1.0)
            self.assertEqual(q_f["adaptive"]["accuracy"], 1.0)

    def test_03_validate_bol_real_datasets_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "bol_real_results.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(RUNPOD_DIR / "03_validate_bol_real_datasets.py"),
                    "--dry-run",
                    "--output",
                    str(out_json),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(data["mode"], "dry_run")
            for ds_name in ("esol", "concrete", "airfoil"):
                self.assertIn(ds_name, data["datasets"])
                methods = data["datasets"][ds_name]["methods"]
                for m_name in (
                    "Vanilla BOL",
                    "BOL-Adapt",
                    "BOL-Div",
                    "BOL-AdaptDiv",
                    "BOL-AdaptDiv (c_max=2.0)",
                    "GP-BO (Kriging Believer)",
                    "Random Search",
                ):
                    self.assertIn(m_name, methods)
                    self.assertGreaterEqual(methods[m_name]["final_regret_mean"], 0.0)
                self.assertLessEqual(
                    methods["BOL-AdaptDiv (c_max=2.0)"]["mean_c_t"], 2.0001
                )

    def test_02_vlm_kv_byte_measurement_with_mock_dynamic_cache(self) -> None:
        """Regression test for RTX 4090 Run #1 AttributeError on DynamicCache byte accounting."""
        import importlib.util
        import types
        import numpy as np

        spec = importlib.util.spec_from_file_location(
            "vlm_val_mod", RUNPOD_DIR / "02_validate_question_first_vlm.py"
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        # Ensure broken method name is never referenced in script
        src_txt = (RUNPOD_DIR / "02_validate_question_first_vlm.py").read_text(encoding="utf-8")
        self.assertNotIn("measure_kv_bytes", src_txt)

        # 1. MockDynamicCache (transformers v4.4x key_cache/value_cache layout)
        ks = [np.zeros((1, 2, 16, 8), dtype=np.float16) for _ in range(3)]
        vs = [np.zeros((1, 2, 16, 8), dtype=np.float16) for _ in range(3)]
        expected_bytes = 3 * 2 * (1 * 2 * 16 * 8 * 2)
        mock_v44 = mod.MockDynamicCache(ks, vs)
        self.assertEqual(mod._measure_kv_cache_bytes(mock_v44), expected_bytes)

        # 2. transformers v4.5x+ DynamicCache `.layers` layout
        mock_v45 = types.SimpleNamespace(
            layers=[types.SimpleNamespace(keys=k, values=v) for k, v in zip(ks, vs)]
        )
        self.assertEqual(mod._measure_kv_cache_bytes(mock_v45), expected_bytes)

        # 3. Legacy tuple-of-tuples layout & None
        legacy = tuple((k, v) for k, v in zip(ks, vs))
        self.assertEqual(mod._measure_kv_cache_bytes(legacy), expected_bytes)
        self.assertEqual(mod._measure_kv_cache_bytes(None), 0)


class TestRunPodAPILauncher(unittest.TestCase):
    """Unit tests for `launch_runpod_api.py` (REST v2, GraphQL, key loading, TLS fallback, guaranteed cleanup)."""

    def test_api_key_resolution_priority_and_never_printed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            rp_dir = home / ".runpod"
            rp_dir.mkdir()
            (rp_dir / "api_key").write_text("file_key_123\n", encoding="utf-8")
            self.assertEqual(
                launcher.load_runpod_api_key(env={}, home_dir=home), "file_key_123"
            )

            (rp_dir / "config.toml").write_text(
                '[default]\napi_key = "toml_key_456"\n', encoding="utf-8"
            )
            self.assertEqual(
                launcher.load_runpod_api_key(env={}, home_dir=home), "toml_key_456"
            )

            self.assertEqual(
                launcher.load_runpod_api_key(
                    env={"RUNPOD_API_KEY": "env_key_789"}, home_dir=home
                ),
                "env_key_789",
            )

    def test_dry_run_cli_rest_v2_and_graphql(self) -> None:
        for mode in ("rest_v2", "graphql"):
            proc = subprocess.run(
                [
                    sys.executable,
                    str(RUNPOD_DIR / "launch_runpod_api.py"),
                    "--dry-run",
                    "--api-mode",
                    mode,
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            # Extract trailing JSON object from stdout
            json_start = proc.stdout.index("{")
            summary = json.loads(proc.stdout[json_start:])
            self.assertEqual(summary["api_mode"], mode)
            self.assertTrue(summary["pod_terminated_in_finally"])
            self.assertNotIn("dry-run-placeholder-key", proc.stdout)

    def test_pod_always_terminated_when_mid_run_exception_occurs(self) -> None:
        """Verify Pod deletion / podTerminate ALWAYS runs inside `finally:` on mid-run crash."""
        for api_mode in ("rest_v2", "graphql"):
            calls: List[str] = []
            terminated_ids: List[str] = []
            seen_key_dir: List[Path] = []

            def _mock_http(
                method: str,
                url: str,
                payload: Optional[Dict[str, Any]],
                headers: Dict[str, str],
            ) -> Dict[str, Any]:
                self.assertEqual(headers.get("Authorization"), "Bearer secret_test_key")
                self.assertNotIn("secret_test_key", url)
                if url == launcher.RUNPOD_GRAPHQL_URL:
                    q = (payload or {}).get("query", "")
                    if "gpuTypes" in q:
                        calls.append("gpuTypes")
                        return {
                            "data": {
                                "gpuTypes": [
                                    {
                                        "id": "NVIDIA GeForce RTX 4090",
                                        "displayName": "RTX 4090",
                                        "memoryInGb": 24,
                                        "secureCloud": True,
                                        "communityCloud": True,
                                        "lowestPrice": {"uninterruptablePrice": 0.44},
                                    }
                                ]
                            }
                        }
                    if "podFindAndDeployOnDemand" in q:
                        calls.append("graphql:deploy")
                        return {"data": {"podFindAndDeployOnDemand": {"id": "pod-crash-gql"}}}
                    if "query GetPod" in q:
                        calls.append("graphql:get")
                        return {
                            "data": {
                                "pod": {
                                    "id": "pod-crash-gql",
                                    "runtime": {
                                        "ports": [
                                            {
                                                "ip": "198.51.100.7",
                                                "isIpPublic": True,
                                                "privatePort": 22,
                                                "publicPort": 22222,
                                            }
                                        ]
                                    },
                                }
                            }
                        }
                    if "podTerminate" in q:
                        pid = (payload or {})["variables"]["input"]["podId"]
                        calls.append("graphql:terminate")
                        terminated_ids.append(pid)
                        return {"data": {"podTerminate": None}}
                if method == "POST" and url == launcher.RUNPOD_REST_V2_PODS_URL:
                    calls.append("rest_v2:create")
                    return {"id": "pod-crash-v2"}
                if method == "GET" and url.endswith("/pod-crash-v2"):
                    calls.append("rest_v2:get")
                    return {"id": "pod-crash-v2", "publicIp": "198.51.100.7", "portMappings": {"22": 22222}}
                if method == "DELETE" and url.endswith("/pod-crash-v2"):
                    calls.append("rest_v2:delete")
                    terminated_ids.append("pod-crash-v2")
                    return {}
                raise AssertionError(f"Unexpected call: {method} {url}")

            client = launcher.RunPodClient(
                api_key="secret_test_key",
                api_mode=api_mode,
                http_transport=_mock_http,
            )

            def _crashing_remote(ip: str, port: int, key_path: Path, bundle: Path, out: Path) -> None:
                seen_key_dir.append(key_path.parent)
                raise RuntimeError("Simulated SSH drop mid-benchmark!")

            with tempfile.TemporaryDirectory() as td:
                with self.assertRaisesRegex(RuntimeError, "Simulated SSH drop"):
                    launcher.run_pod_workflow(
                        client=client,
                        repo_root=REPO_ROOT,
                        output_tar=Path(td) / "out.tar.gz",
                        ssh_timeout_s=5.0,
                        remote_runner=_crashing_remote,
                    )

            expected_id = "pod-crash-v2" if api_mode == "rest_v2" else "pod-crash-gql"
            self.assertEqual(terminated_ids, [expected_id])
            # Ephemeral SSH key directory must also be cleaned up in finally
            self.assertTrue(seen_key_dir)
            self.assertFalse(seen_key_dir[0].exists())

    def test_macos_tls_curl_fallback_keeps_key_out_of_argv(self) -> None:
        """Verify SSLCertVerificationError falls back to `curl -K -` with Bearer header ONLY in stdin."""
        client = launcher.RunPodClient(api_key="super_secret_token_999", api_mode="rest_v2")
        captured: Dict[str, Any] = {}

        def _fake_urlopen(*args: Any, **kwargs: Any) -> Any:
            raise ssl.SSLCertVerificationError("CERTIFICATE_VERIFY_FAILED")

        def _fake_run(cmd: List[str], **kwargs: Any) -> Any:
            captured["cmd"] = cmd
            captured["input"] = kwargs.get("input", "")
            proc = mock.Mock()
            proc.returncode = 0
            proc.stdout = '{"id": "curl-fallback-pod"}'
            proc.stderr = ""
            return proc

        with mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen), mock.patch(
            "subprocess.run", side_effect=_fake_run
        ):
            resp = client.request_json("POST", launcher.RUNPOD_REST_V2_PODS_URL, {"name": "test"})

        self.assertEqual(resp["id"], "curl-fallback-pod")
        self.assertEqual(captured["cmd"][0], "curl")
        self.assertIn("-K", captured["cmd"])
        # API key must NEVER appear in command-line args (ps visibility)
        self.assertNotIn("super_secret_token_999", " ".join(captured["cmd"]))
        # API key MUST be passed via stdin config header
        self.assertIn('header = "Authorization: Bearer super_secret_token_999"', captured["input"])

    def test_rest_v2_delete_error_falls_back_to_graphql_terminate(self) -> None:
        seen_ops: List[str] = []

        def _mock_http(
            method: str,
            url: str,
            payload: Optional[Dict[str, Any]],
            headers: Dict[str, str],
        ) -> Dict[str, Any]:
            if method == "DELETE":
                seen_ops.append("rest_v2:delete_fail")
                raise launcher.RunPodAPIError("temporary 500")
            if url == launcher.RUNPOD_GRAPHQL_URL and "podTerminate" in (payload or {}).get("query", ""):
                seen_ops.append("graphql:podTerminate_ok")
                return {"data": {"podTerminate": None}}
            raise AssertionError(f"Unexpected: {method} {url}")

        client = launcher.RunPodClient(
            api_key="k_test", api_mode="rest_v2", http_transport=_mock_http
        )
        client.terminate_pod("pod-fallback-1")
        self.assertEqual(seen_ops, ["rest_v2:delete_fail", "graphql:podTerminate_ok"])


if __name__ == "__main__":
    unittest.main()
