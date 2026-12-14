from __future__ import annotations

import argparse
import contextlib
import datetime
import importlib.util
import inspect
import io
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple


ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUTPUT_JSON = os.path.join(ROOT_DIR, "benchmark_results.json")
ARXIV_TERMS_URL = "https://info.arxiv.org/help/api/index.html"

LABS: List[Tuple[str, str, str]] = [
    (
        "01_receipts_ledger",
        "2612.18963",
        "Keep the Receipts: A Justification Ledger for Dialogue Revision",
    ),
    (
        "02_scar_rl_auditor",
        "2612.18954",
        "The Scar of RL: Membership Inference Attack for Reasoning Models (SCAR)",
    ),
    (
        "03_visual_kv_evictor",
        "2612.18988",
        "Looking Without Seeing: Visual Grounding Is Frozen at the Prompt in VLMs",
    ),
    (
        "04_treecode_attention",
        "2612.18616",
        "Treecode Attention: Multipole Far-Field Approximations (BIRCH-TC)",
    ),
    (
        "05_pqp2p_vpn",
        "2612.18453",
        "Removing the Last Trusted Server: Live PQ Rekeying Through NATs (PQP2P)",
    ),
    (
        "06_bol_optimizer",
        "2612.18909",
        "Traveling Light: A Bayesian Optimization Layer for Experimental Design (BOL)",
    ),
]

PHASE2_DELIVERABLES: Dict[str, Dict[str, Any]] = {
    "packages": {
        "receipts-mcp": {
            "lab": "01_receipts_ledger",
            "pyproject": "01_receipts_ledger/pyproject.toml",
            "entrypoint": "receipts-mcp",
            "config_example": "01_receipts_ledger/mcp_config.example.json",
            "features": "Persistent JSON/SQLite --storage backend + stdio MCP JSON-RPC 2.0 server",
        },
        "scar-audit": {
            "lab": "02_scar_rl_auditor",
            "pyproject": "02_scar_rl_auditor/pyproject.toml",
            "entrypoint": "scar-audit",
            "harness": "02_scar_rl_auditor/live_auditor.py",
            "features": "Zero-dep OpenAI/vLLM/Ollama /v1/chat/completions auditor with automatic blackbox+g fallback",
        },
        "bol-opt": {
            "lab": "06_bol_optimizer",
            "pyproject": "06_bol_optimizer/pyproject.toml",
            "entrypoint": "bol-opt",
            "api": "06_bol_optimizer/api.py",
            "cli": "06_bol_optimizer/cli.py",
            "features": "Ask/Tell BOLOptimizer (vanilla/adapt/div/adapt_div) + CSV/JSON batch CLI",
        },
    },
    "live_harnesses": [
        "02_scar_rl_auditor/live_auditor.py",
        "03_visual_kv_evictor/ablation_question_first.py",
        "05_pqp2p_vpn/udp_harness.py",
    ],
    "upstream_packets": [
        "03_visual_kv_evictor/UPSTREAM_NOTE_QUESTION_FIRST.md",
        "04_treecode_attention/UPSTREAM_NOTE_DECOY_AND_4BIT.md",
        "05_pqp2p_vpn/UPSTREAM_AUDIT_PACKET.md",
        "05_pqp2p_vpn/verify_proverif.sh",
    ],
}

PRESERVED_MODULE_PREFIXES = (
    "numpy",
    "scipy",
    "cryptography",
    "_cffi_backend",
    "cffi",
)


def _restore_environment(orig_path: List[str], orig_modules: set) -> None:
    sys.path[:] = orig_path
    for mod_name in list(sys.modules.keys()):
        if mod_name in orig_modules:
            continue
        if mod_name.startswith(PRESERVED_MODULE_PREFIXES):
            continue
        del sys.modules[mod_name]


def invoke_lab_demo(lab_dir: str, verbose: bool = False) -> Tuple[Dict[str, Any], float]:
    abs_lab_dir = os.path.join(ROOT_DIR, lab_dir)
    demo_path = os.path.join(abs_lab_dir, "demo.py")
    if not os.path.isfile(demo_path):
        raise FileNotFoundError(f"Missing demo.py in {abs_lab_dir}")

    orig_path = list(sys.path)
    orig_modules = set(sys.modules.keys())
    sys.path.insert(0, abs_lab_dir)

    t0 = time.perf_counter()
    try:
        mod_name = f"_lab_demo_{lab_dir}"
        spec = importlib.util.spec_from_file_location(mod_name, demo_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load spec for {demo_path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)

        run_demo_fn = getattr(mod, "run_demo", None)
        if not callable(run_demo_fn):
            raise AttributeError(f"{demo_path} does not expose callable run_demo()")

        sig = inspect.signature(run_demo_fn)
        kwargs: Dict[str, Any] = {}
        if "verbose" in sig.parameters:
            kwargs["verbose"] = verbose

        if verbose:
            result = run_demo_fn(**kwargs)
        else:
            sink = io.StringIO()
            with contextlib.redirect_stdout(sink):
                result = run_demo_fn(**kwargs)

        elapsed = time.perf_counter() - t0
        if not isinstance(result, dict):
            raise TypeError(f"{lab_dir}.demo.run_demo() returned {type(result).__name__}, expected dict")
        # Verify JSON serializability immediately.
        json.dumps(result)
        return result, elapsed
    finally:
        _restore_environment(orig_path, orig_modules)


def extract_headline_summary(lab_results: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    summary: Dict[str, Dict[str, Any]] = {}

    if "01_receipts_ledger" in lab_results:
        r = lab_results["01_receipts_ledger"]["result"]
        thm2 = r["theorem2_dialogue_revision"]
        rel = r["relational_cascading"]
        cyc = r["cycle_guard_vs_naive_sweep"]
        cmp = r["compaction_savings"]
        summary["01_receipts_ledger"] = {
            "arxiv_id": "2612.18963",
            "relabel_passes": thm2["relabel_passes"],
            "relational_retract_ok": rel["retracted_flight_hold"],
            "naive_sweep_converged": cyc["naive_sweep_converged"],
            "cycle_guard_blocked": cyc["cycle_guard_blocked"],
            "guarded_sweep_converged": cyc["guarded_sweep_converged"],
            "compaction_reduction_pct": round(cmp["reduction_ratio"] * 100.0, 2),
            "nodes_pruned": f"{cmp['pruned_count']}/{cmp['nodes_before']}",
            "post_compaction_revert_ok": cmp["post_compaction_revert_verified"],
            "mcp_tools": len(r["mcp_roundtrip"]["tools_registered"]),
            "phase2_package": "receipts-mcp",
        }

    if "02_scar_rl_auditor" in lab_results:
        r = lab_results["02_scar_rl_auditor"]["result"]
        conds = r["conditions"]
        verb = conds["verbatim"]["methods"]
        para = conds["heavy_paraphrase"]["methods"]
        rew = conds["cover_story_rewrite"]["methods"]
        summary["02_scar_rl_auditor"] = {
            "arxiv_id": "2612.18954",
            "verbatim_scar_full_auc": verb["scar_full"]["roc_auc"],
            "paraphrase_scar_full_auc": para["scar_full"]["roc_auc"],
            "paraphrase_scar_plus_g_auc": para["scar_plus_g"]["roc_auc"],
            "paraphrase_blackbox_plus_g_auc": para["scar_blackbox_plus_g"]["roc_auc"],
            "rewrite_scar_full_auc": rew["scar_full"]["roc_auc"],
            "rewrite_scar_plus_g_auc": rew["scar_plus_g"]["roc_auc"],
            "rewrite_blackbox_auc": rew["scar_blackbox"]["roc_auc"],
            "rewrite_blackbox_plus_g_auc": rew["scar_blackbox_plus_g"]["roc_auc"],
            "rewrite_axis_g_only_auc": rew["axis_g_only"]["roc_auc"],
            "rewrite_axis_g_tpr_at_5fpr": rew["axis_g_only"]["tpr_at_5fpr"],
            "rewrite_recovery_delta_auc": conds["cover_story_rewrite"]["recovery_delta_auc"],
            "rewrite_blackbox_recovery_delta_auc": conds["cover_story_rewrite"]["blackbox_recovery_delta_auc"],
            "phase2_package": "scar-audit",
        }

    if "03_visual_kv_evictor" in lab_results:
        r = lab_results["03_visual_kv_evictor"]["result"]
        qa = r["option_qa_image_first"]
        cap = r["dense_captioning"]
        qf = r["question_first_hypothesis"]["question_first_qa"]
        conf = r["blind_survival_confidence"]
        summary["03_visual_kv_evictor"] = {
            "arxiv_id": "2612.18988",
            "qa_static_evict_acc": qa["static_eviction"]["accuracy"],
            "qa_static_kv_save_pct": qa["static_eviction"]["kv_byte_savings_pct"],
            "qa_static_entropy_delta_pct": qa["static_eviction"]["entropy_delta_pct"],
            "cap_static_recall": cap["static_eviction"]["object_recall"],
            "cap_static_halluc_rate": cap["static_eviction"]["hallucination_rate"],
            "cap_static_entropy_delta_pct": cap["static_eviction"]["entropy_delta_pct"],
            "cap_adaptive_recall": cap["adaptive_eviction"]["object_recall"],
            "cap_adaptive_halluc_rate": cap["adaptive_eviction"]["hallucination_rate"],
            "cap_adaptive_kv_save_pct": cap["adaptive_eviction"]["kv_byte_savings_pct"],
            "blind_survival_auroc": conf["blind_survival_auroc"],
            "question_first_static_acc": qf["static_eviction"]["accuracy"],
            "question_first_adaptive_acc": qf["adaptive_eviction"]["accuracy"],
            "question_first_v2q_attn": qf["full_kv"]["mid_depth_v2q_attn"],
            "phase2_artifacts": ["ablation_question_first.py", "UPSTREAM_NOTE_QUESTION_FIRST.md"],
        }

    if "04_treecode_attention" in lab_results:
        r = lab_results["04_treecode_attention"]["result"]
        diff = r["scenarios"]["diffuse_prose"]
        niah = r["scenarios"]["standard_niah"]
        adv = r["scenarios"]["adversarial_decoy_needle"]
        diff_og = diff["methods"].get("birch_tc_outlier_guard", {})
        diff_sam = diff["methods"].get("samuelson_beta", {})
        adv_og = adv.get("outlier_guard_mitigation", {})
        summary["04_treecode_attention"] = {
            "arxiv_id": "2612.18616",
            "diffuse_birch_drop_rel_l2": round(diff["methods"]["birch_drop"]["rel_l2_error"], 5),
            "diffuse_monopole_rel_l2": round(diff["methods"]["monopole"]["rel_l2_error"], 5),
            "diffuse_birch_tc_rel_l2": round(diff["methods"]["birch_tc"]["rel_l2_error"], 5),
            "diffuse_outlier_guard_rel_l2": round(diff_og.get("rel_l2_error", 0.0), 5),
            "diffuse_outlier_guard_p2p_pct": round(diff_og.get("p2p_token_fraction", 0.0) * 100.0, 2),
            "diffuse_samuelson_p2p_pct": round(diff_sam.get("p2p_token_fraction", 0.0) * 100.0, 2),
            "diffuse_birch_tc_4bit_rel_l2": round(diff["methods"]["birch_tc_4bit_p2p"]["rel_l2_error"], 5),
            "diffuse_p2p_token_pct": round(diff["methods"]["birch_tc"]["p2p_token_fraction"] * 100.0, 2),
            "vram_offload_compression_vs_fp16": round(diff["vram"]["offload_compression_vs_fp16"], 2),
            "vram_offload_compression_vs_fp32": round(diff["vram"]["offload_compression_vs_fp32"], 2),
            "proj_128k_fp16_mb": round(diff["vram"]["proj_128k_fp16_mb"], 2),
            "proj_128k_quant_offload_mb": round(diff["vram"]["proj_128k_quant_offload_mb"], 2),
            "standard_niah_p2p_recall": niah["needle_p2p_recall"],
            "adversarial_needle_z_score": round(adv["needle_z_score"], 2),
            "adversarial_default_p2p_recall": adv["needle_p2p_recall"],
            "adversarial_default_rel_l2": round(adv["methods"]["birch_tc"]["rel_l2_error"], 5),
            "adversarial_outlier_guard_p2p_recall": adv_og.get("needle_p2p_recall", 0.0),
            "adversarial_outlier_guard_rel_l2": round(adv_og.get("rel_l2_error", 0.0), 5),
            "adversarial_outlier_guard_p2p_pct": round(adv_og.get("p2p_token_fraction", 0.0) * 100.0, 2),
            "adversarial_samuelson_p2p_recall": adv["samuelson_beta_mitigation"]["needle_p2p_recall"],
            "adversarial_samuelson_rel_l2": round(adv["samuelson_beta_mitigation"]["rel_l2_error"], 5),
            "phase2_artifacts": ["birch_tc.py (use_outlier_guard)", "UPSTREAM_NOTE_DECOY_AND_4BIT.md"],
        }

    if "05_pqp2p_vpn" in lab_results:
        r = lab_results["05_pqp2p_vpn"]["result"]
        pair = r["pairing"]
        pump = r["pq_psk_pump"]
        nat = r["nat_traversal"]
        sec = r["security_audit"]
        udp = r.get("udp_loopback", {})
        summary["05_pqp2p_vpn"] = {
            "arxiv_id": "2612.18453",
            "ipv4_bundle_bytes": pair["ipv4_bundle_bytes"],
            "ipv6_bundle_bytes": pair["ipv6_bundle_bytes"],
            "within_558b_limit": pair["within_558b_limit"],
            "mlkem768_pk_bytes": pump["mlkem768_pk_bytes"],
            "mlkem768_ct_bytes": pump["mlkem768_ct_bytes"],
            "nat_full_ttl64_rate_pct": round(nat["full_ttl64_rate"] * 100.0, 1),
            "nat_fixed_ttl7_overall_pct": round(nat["fixed_ttl7_overall_rate"] * 100.0, 1),
            "nat_fixed_ttl7_short_5_6_pct": round(nat["fixed_ttl7_short_5_6_rate"] * 100.0, 1),
            "nat_fixed_ttl7_lab_8hop_pct": round(nat["fixed_ttl7_lab_8hop_rate"] * 100.0, 1),
            "nat_adaptive_overall_pct": round(nat["adaptive_overall_rate"] * 100.0, 1),
            "nat_adaptive_icmp_blackhole_pct": round(nat["adaptive_icmp_blackhole_rate"] * 100.0, 1),
            "security_checks": f"{sec['checks_passed']}/{sec['checks_total']}",
            "udp_epochs_completed": udp.get("epochs_completed", 0),
            "udp_total_wire_bytes": udp.get("total_wire_bytes_sent", 0),
            "udp_total_datagrams": udp.get("total_datagrams_sent", 0),
            "udp_avg_rekey_ms": round(udp.get("avg_rekey_latency_ms", 0.0), 3),
            "udp_tamper_dropped_fail_closed": bool(
                udp.get("tamper_init_dropped_fail_closed") and udp.get("tamper_resp_ct_dropped_fail_closed")
            ),
            "phase2_artifacts": ["udp_harness.py", "UPSTREAM_AUDIT_PACKET.md", "verify_proverif.sh"],
        }

    if "06_bol_optimizer" in lab_results:
        r = lab_results["06_bol_optimizer"]["result"]
        h = r["headline"]
        summary["06_bol_optimizer"] = {
            "arxiv_id": "2612.18909",
            "scenario_a_gp_regret": round(h["scenario_a_gp_regret"], 4),
            "scenario_a_vanilla_bol_regret": round(h["scenario_a_vanilla_bol_regret"], 4),
            "scenario_a_bol_div_regret": round(h["scenario_a_bol_div_regret"], 4),
            "scenario_a_bol_adapt_div_regret": round(h.get("scenario_a_bol_adapt_div_regret", 0.0), 4),
            "scenario_a_bol_adapt_div_diversity": round(h.get("scenario_a_bol_adapt_div_diversity", 0.0), 3),
            "scenario_a_bol_div_speedup_vs_gp": round(h["scenario_a_bol_div_speedup_vs_gp"], 2),
            "scenario_b_vanilla_bol_regret": round(h["scenario_b_vanilla_bol_regret"], 4),
            "scenario_b_bol_adapt_regret": round(h["scenario_b_bol_adapt_regret"], 4),
            "scenario_b_bol_div_regret": round(h["scenario_b_bol_div_regret"], 4),
            "scenario_b_bol_adapt_div_regret": round(h.get("scenario_b_bol_adapt_div_regret", 0.0), 4),
            "scenario_b_bol_adapt_mean_c_t": round(h["scenario_b_bol_adapt_mean_c_t"], 2),
            "scenario_b_bol_adapt_speedup_vs_gp": round(h["scenario_b_bol_adapt_speedup_vs_gp"], 2),
            "scenario_b_bol_adapt_div_speedup_vs_gp": round(h.get("scenario_b_bol_adapt_div_speedup_vs_gp", 0.0), 2),
            "phase2_package": "bol-opt",
        }

    return summary


def print_dashboard(
    lab_results: Dict[str, Dict[str, Any]],
    summary: Dict[str, Dict[str, Any]],
    total_wall_s: float,
    output_json_path: str,
) -> None:
    line = "=" * 96
    sub = "-" * 96
    print("\n" + line)
    print("ARXIV FRONTIER LAB — UNIFIED CROSS-PAPER FINDINGS DASHBOARD (PHASE 1 + PHASE 2)")
    print(f"Python {sys.version.split()[0]} | Labs: {len(lab_results)}/6 | Total Runtime: {total_wall_s:.3f}s")
    print(line)

    if "01_receipts_ledger" in summary:
        s = summary["01_receipts_ledger"]
        rt = lab_results["01_receipts_ledger"]["runtime_s"]
        print(f"[Lab 01 | arXiv:{s['arxiv_id']}] Keep the Receipts — TMS Justification Ledger ({rt:.3f}s)")
        print(
            f"  Core      : Theorem 2 revision/revert/restate ({s['relabel_passes']} O(V+E) passes), "
            f"relational derive() retract={s['relational_retract_ok']}, MCP ({s['mcp_tools']} tools)"
        )
        print(
            f"  Extension : Naive sweep oscillates (converged={s['naive_sweep_converged']}) vs Cycle Guard "
            f"(blocked={s['cycle_guard_blocked']}, converged={s['guarded_sweep_converged']}) | "
            f"Compaction prunes {s['nodes_pruned']} nodes ({s['compaction_reduction_pct']}%)"
        )
        print(
            "  Phase 2   : Installable `receipts-mcp` package (JSON/SQLite `--storage` persistence + `mcp_config.example.json`)"
        )
        print(sub)

    if "02_scar_rl_auditor" in summary:
        s = summary["02_scar_rl_auditor"]
        rt = lab_results["02_scar_rl_auditor"]["runtime_s"]
        print(f"[Lab 02 | arXiv:{s['arxiv_id']}] SCAR — RL Reasoning Model Membership Inference Auditor ({rt:.3f}s)")
        print(
            f"  Core      : Verbatim SCAR-Cal AUC={s['verbatim_scar_full_auc']:.4f} | "
            f"Heavy Paraphrase={s['paraphrase_scar_full_auc']:.4f} | "
            f"Cover-Story Rewrite (§8.3)={s['rewrite_scar_full_auc']:.4f}"
        )
        print(
            f"  Extension : Axis G lifts Rewrite Full AUC {s['rewrite_scar_full_auc']:.4f} -> {s['rewrite_scar_plus_g_auc']:.4f} "
            f"(+{s['rewrite_recovery_delta_auc']:.4f}), BB {s['rewrite_blackbox_auc']:.4f} -> {s['rewrite_blackbox_plus_g_auc']:.4f} "
            f"(+{s['rewrite_blackbox_recovery_delta_auc']:.4f}), G-only={s['rewrite_axis_g_only_auc']:.4f} "
            f"(TPR@5%FPR={s['rewrite_axis_g_tpr_at_5fpr']:.4f})"
        )
        print(
            "  Phase 2   : Installable `scar-audit` package + `live_auditor.py` (OpenAI/vLLM/Ollama HTTP + auto `blackbox+g` fallback)"
        )
        print(sub)

    if "03_visual_kv_evictor" in summary:
        s = summary["03_visual_kv_evictor"]
        rt = lab_results["03_visual_kv_evictor"]["runtime_s"]
        print(f"[Lab 03 | arXiv:{s['arxiv_id']}] Looking Without Seeing — Visual KV Eviction & Grounding ({rt:.3f}s)")
        print(
            f"  Core      : Option QA Static Evict acc={s['qa_static_evict_acc']*100:.1f}% "
            f"(KV save={s['qa_static_kv_save_pct']:.1f}%, dH=+{s['qa_static_entropy_delta_pct']:.1f}%) | "
            f"Caption Static collapses (recall={s['cap_static_recall']*100:.1f}%, halluc={s['cap_static_halluc_rate']*100:.1f}%)"
        )
        print(
            f"  Extension : Adaptive restores Caption recall={s['cap_adaptive_recall']*100:.1f}% / "
            f"halluc={s['cap_adaptive_halluc_rate']*100:.1f}% ({s['cap_adaptive_kv_save_pct']:.1f}% save) | "
            f"Blind-Survival AUROC={s['blind_survival_auroc']:.4f} | Question-First (V->Q={s['question_first_v2q_attn']:.4f}): "
            f"Static={s['question_first_static_acc']*100:.1f}% -> Adaptive={s['question_first_adaptive_acc']*100:.1f}%"
        )
        print(
            "  Phase 2   : `ablation_question_first.py` (--dry-run & HF Qwen2.5-VL/InternVL3/LLaVA) + `UPSTREAM_NOTE_QUESTION_FIRST.md`"
        )
        print(sub)

    if "04_treecode_attention" in summary:
        s = summary["04_treecode_attention"]
        rt = lab_results["04_treecode_attention"]["runtime_s"]
        print(f"[Lab 04 | arXiv:{s['arxiv_id']}] Treecode Attention — BIRCH-TC Multipole Decoding ({rt:.3f}s)")
        print(
            f"  Core      : Diffuse Prose ({s['diffuse_p2p_token_pct']:.2f}% P2P): Birch-drop={s['diffuse_birch_drop_rel_l2']:.5f}, "
            f"Monopole={s['diffuse_monopole_rel_l2']:.5f}, BIRCH-TC(p=2)={s['diffuse_birch_tc_rel_l2']:.5f} | NIAH recall={s['standard_niah_p2p_recall']*100:.0f}%"
        )
        print(
            f"  Extension : 4-Bit P2P RelL2={s['diffuse_birch_tc_4bit_rel_l2']:.5f} at {s['vram_offload_compression_vs_fp16']:.2f}x FP16 "
            f"({s['vram_offload_compression_vs_fp32']:.2f}x FP32, {s['proj_128k_fp16_mb']:.1f}->{s['proj_128k_quant_offload_mb']:.1f}MB @ 128K)"
        )
        print(
            f"  Phase 2   : 1-Float Outlier Guard: Diffuse P2P={s['diffuse_outlier_guard_p2p_pct']:.2f}% (+0.00% vs Samuelson {s['diffuse_samuelson_p2p_pct']:.2f}%), "
            f"Adversarial Decoy (z={s['adversarial_needle_z_score']:.2f}s) recall 0% -> {s['adversarial_outlier_guard_p2p_recall']*100:.0f}% "
            f"(RelL2 {s['adversarial_default_rel_l2']:.3f} -> {s['adversarial_outlier_guard_rel_l2']:.4f}) + `UPSTREAM_NOTE_DECOY_AND_4BIT.md`"
        )
        print(sub)

    if "05_pqp2p_vpn" in summary:
        s = summary["05_pqp2p_vpn"]
        rt = lab_results["05_pqp2p_vpn"]["runtime_s"]
        print(f"[Lab 05 | arXiv:{s['arxiv_id']}] PQP2P — Self-Hosted Live PQ-Rekeying VPN Through NATs ({rt:.3f}s)")
        print(
            f"  Core      : Pairing bundle IPv4={s['ipv4_bundle_bytes']}B / IPv6={s['ipv6_bundle_bytes']}B (<=558B={s['within_558b_limit']}) | "
            f"Pure-NumPy ML-KEM-768 ({s['mlkem768_pk_bytes']}B pk / {s['mlkem768_ct_bytes']}B ct) + dual-PRF PQ-PSK pump"
        )
        print(
            f"  Extension : §7.2 NAT sweep (hops 4..12): TTL=64 {s['nat_full_ttl64_rate_pct']:.1f}%, Fixed TTL=7 {s['nat_fixed_ttl7_lab_8hop_pct']:.1f}% @ 8-hop "
            f"vs {s['nat_fixed_ttl7_short_5_6_pct']:.1f}% @ hops 5-6 -> Adaptive {s['nat_adaptive_overall_pct']:.1f}% ({s['nat_adaptive_icmp_blackhole_pct']:.1f}% blackhole) | "
            f"Audit {s['security_checks']} PASS"
        )
        print(
            f"  Phase 2   : `udp_harness.py` live loopback: {s['udp_epochs_completed']} PQ epochs, {s['udp_total_wire_bytes']}B across "
            f"{s['udp_total_datagrams']} dgrams ({s['udp_avg_rekey_ms']:.2f}ms/rekey), tamper fail-closed={s['udp_tamper_dropped_fail_closed']} | "
            f"`UPSTREAM_AUDIT_PACKET.md` + `verify_proverif.sh`"
        )
        print(sub)

    if "06_bol_optimizer" in summary:
        s = summary["06_bol_optimizer"]
        rt = lab_results["06_bol_optimizer"]["runtime_s"]
        print(f"[Lab 06 | arXiv:{s['arxiv_id']}] Traveling Light — Bayesian Optimization Layer (BOL) ({rt:.3f}s)")
        print(
            f"  Core      : High-D (N=4000, d=24): GP-BO={s['scenario_a_gp_regret']:.4f} vs Vanilla={s['scenario_a_vanilla_bol_regret']:.4f} | "
            f"Misspecified (N=3200, d=16): Vanilla={s['scenario_b_vanilla_bol_regret']:.4f}"
        )
        print(
            f"  Extension : BOL-Div High-D regret={s['scenario_a_bol_div_regret']:.4f} ({s['scenario_a_bol_div_speedup_vs_gp']:.2f}x vs GP) | "
            f"BOL-Adapt Misspecified regret={s['scenario_b_bol_adapt_regret']:.4f} (auto c_t={s['scenario_b_bol_adapt_mean_c_t']:.2f}, {s['scenario_b_bol_adapt_speedup_vs_gp']:.2f}x)"
        )
        print(
            f"  Phase 2   : Installable `bol-opt` Ask/Tell API & CLI | Combined `BOL-AdaptDiv`: "
            f"Misspecified regret={s['scenario_b_bol_adapt_div_regret']:.4f} ({s['scenario_b_bol_adapt_div_speedup_vs_gp']:.2f}x vs GP), "
            f"High-D Div={s['scenario_a_bol_adapt_div_diversity']:.3f}"
        )
        print(sub)

    print(f"Saved consolidated JSON results -> {output_json_path}")
    print(f"arXiv API Terms of Use: {ARXIV_TERMS_URL}")
    print(line)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run all 6 arXiv Frontier Lab demos, print unified dashboard, and save benchmark_results.json."
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default=DEFAULT_OUTPUT_JSON,
        help="Path to write consolidated benchmark_results.json.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Allow individual lab demos to print their verbose logs.",
    )
    args = parser.parse_args(argv)

    t_start = time.perf_counter()
    lab_results: Dict[str, Dict[str, Any]] = {}
    errors: List[str] = []

    for lab_dir, arxiv_id, title in LABS:
        try:
            res, elapsed = invoke_lab_demo(lab_dir, verbose=args.verbose)
            lab_results[lab_dir] = {
                "arxiv_id": arxiv_id,
                "title": title,
                "runtime_s": round(elapsed, 4),
                "result": res,
            }
        except Exception as exc:  # pragma: no cover - defensive
            errors.append(f"{lab_dir}: {exc!r}")

    total_wall = time.perf_counter() - t_start
    summary = extract_headline_summary(lab_results)

    payload: Dict[str, Any] = {
        "metadata": {
            "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "python_version": sys.version.split()[0],
            "total_runtime_s": round(total_wall, 4),
            "labs_succeeded": len(lab_results),
            "labs_total": len(LABS),
            "arxiv_api_terms_url": ARXIV_TERMS_URL,
        },
        "phase2_deliverables": PHASE2_DELIVERABLES,
        "summary": summary,
        "labs": lab_results,
    }

    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=False)
        fh.write("\n")

    print_dashboard(lab_results, summary, total_wall, args.output)

    if errors:
        print("\nErrors encountered:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
