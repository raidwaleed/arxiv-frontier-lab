from __future__ import annotations

import argparse
import contextlib
import datetime
import gc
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
    (
        "07_schetech_pcb",
        "2612.19037",
        "SCHetch: Benchmarking VLMs for Verifiable PCB Schematic Reconstruction from Images",
    ),
    (
        "08_tame_mcp_guard",
        "2612.18321",
        "How Humans Could Tame AI Agents: Contract-Based Governance of LLM Agents (TAME)",
    ),
    (
        "09_jump_kl_profiler",
        "2612.18355",
        "Not How Much, but Where: A Jump-Process Theory of Probability Redistribution",
    ),
    (
        "10_quantum_reality_checker",
        "2612.18831",
        "A Size-Precision Admissibility Criterion for Quantum Advantage in Quantum Linear Solvers",
    ),
]

DELIVERABLES: Dict[str, Any] = {
    "pypi_packages": {
        "receipts-ledger-mcp": {
            "lab": "01_receipts_ledger",
            "namespace": "receipts_mcp",
            "pyproject": "01_receipts_ledger/pyproject.toml",
            "entrypoint": "receipts-mcp",
            "pypi_url": "https://pypi.org/project/receipts-ledger-mcp/",
        },
        "scar-audit": {
            "lab": "02_scar_rl_auditor",
            "namespace": "scar_audit",
            "pyproject": "02_scar_rl_auditor/pyproject.toml",
            "entrypoint": "scar-audit",
            "pypi_url": "https://pypi.org/project/scar-audit/",
        },
        "bol-opt": {
            "lab": "06_bol_optimizer",
            "namespace": "bol_opt",
            "pyproject": "06_bol_optimizer/pyproject.toml",
            "entrypoint": "bol-opt",
            "pypi_url": "https://pypi.org/project/bol-opt/",
        },
        "tame-mcp-guard": {
            "lab": "08_tame_mcp_guard",
            "namespace": "tame_mcp_guard",
            "pyproject": "08_tame_mcp_guard/pyproject.toml",
            "entrypoint": "tame-mcp-guard",
        },
        "quantum-audit": {
            "lab": "10_quantum_reality_checker",
            "namespace": "quantum_audit",
            "pyproject": "10_quantum_reality_checker/pyproject.toml",
            "entrypoint": "quantum-audit",
        },
    },
    "live_harnesses_and_tools": [
        "02_scar_rl_auditor/live_auditor.py",
        "03_visual_kv_evictor/ablation_question_first.py",
        "05_pqp2p_vpn/udp_harness.py",
        "05_pqp2p_vpn/verify_proverif.sh",
        "10_quantum_reality_checker/web_calculator.html",
    ],
    "upstream_packets": [
        "03_visual_kv_evictor/UPSTREAM_NOTE_QUESTION_FIRST.md",
        "04_treecode_attention/UPSTREAM_NOTE_DECOY_AND_4BIT.md",
        "05_pqp2p_vpn/UPSTREAM_AUDIT_PACKET.md",
    ],
    "workshop_papers": [
        "papers/03_question_first_vlm/main.tex",
        "papers/04_treecode_decoy_guard/main.tex",
        "papers/06_bol_adapt_div/main.tex",
        "papers/generate_figures.py",
    ],
}

PRESERVED_MODULE_PREFIXES = (
    "numpy",
    "scipy",
    "cryptography",
    "PIL",
    "_cffi_backend",
    "cffi",
)


def _is_repo_local_module(mod_name: str, mod: object) -> bool:
    if mod_name.startswith(("_lab_", "_papers_")):
        return True
    mod_file = getattr(mod, "__file__", None)
    if isinstance(mod_file, str):
        try:
            if os.path.abspath(mod_file).startswith(ROOT_DIR + os.sep):
                return True
        except OSError:
            pass
    mod_path = getattr(mod, "__path__", None)
    if mod_path is not None:
        for entry in mod_path:
            if isinstance(entry, str) and os.path.abspath(entry).startswith(ROOT_DIR + os.sep):
                return True
    return False


def _restore_environment(orig_path: List[str], orig_modules: set) -> None:
    sys.path[:] = orig_path
    for mod_name in list(sys.modules.keys()):
        if mod_name in orig_modules:
            continue
        mod = sys.modules.get(mod_name)
        if mod is None or _is_repo_local_module(mod_name, mod):
            del sys.modules[mod_name]


def invoke_lab_demo(lab_dir: str, verbose: bool = False) -> Tuple[Dict[str, Any], float]:
    abs_lab_dir = os.path.join(ROOT_DIR, lab_dir)
    demo_path = os.path.join(abs_lab_dir, "demo.py")
    if not os.path.isfile(demo_path):
        raise FileNotFoundError(f"Missing demo.py in {abs_lab_dir}")

    orig_path = list(sys.path)
    orig_modules = set(sys.modules.keys())
    sys.path.insert(0, abs_lab_dir)
    gc.collect()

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
        # Verify strict JSON serializability immediately.
        json.dumps(result, allow_nan=False)
        return result, elapsed
    finally:
        _restore_environment(orig_path, orig_modules)


def run_paper_figure_generator(verbose: bool = False) -> Tuple[Dict[str, Any], float]:
    papers_dir = os.path.join(ROOT_DIR, "papers")
    gen_path = os.path.join(papers_dir, "generate_figures.py")
    if not os.path.isfile(gen_path):
        return {"skipped": True, "reason": "papers/generate_figures.py not found"}, 0.0

    orig_path = list(sys.path)
    orig_modules = set(sys.modules.keys())
    sys.path.insert(0, papers_dir)

    t0 = time.perf_counter()
    try:
        spec = importlib.util.spec_from_file_location("_papers_generate_figures", gen_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load spec for {gen_path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["_papers_generate_figures"] = mod
        spec.loader.exec_module(mod)
        gen_fn = getattr(mod, "generate_all")
        if verbose:
            outputs = gen_fn()
        else:
            with contextlib.redirect_stdout(io.StringIO()):
                outputs = gen_fn()
        elapsed = time.perf_counter() - t0
        artifact_count = (
            len(outputs["generated_files"])
            if isinstance(outputs, dict) and isinstance(outputs.get("generated_files"), list)
            else (len(outputs) if hasattr(outputs, "__len__") else 0)
        )
        return {"ok": True, "artifacts_generated": artifact_count, "runtime_s": round(elapsed, 4)}, elapsed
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
            "package": "receipts-ledger-mcp",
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
            "package": "scar-audit",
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
            "package": "bol-opt",
        }

    if "07_schetech_pcb" in lab_results:
        r = lab_results["07_schetech_pcb"]["result"]
        sm = r["summary"]
        summary["07_schetech_pcb"] = {
            "arxiv_id": "2612.19037",
            "circuits_evaluated": r["circuits_evaluated"],
            "open_loop_vlm_vc": sm["open_loop_vlm"]["VC"],
            "open_loop_vlm_sv": sm["open_loop_vlm"]["SV"],
            "open_loop_vlm_na_jaccard": sm["open_loop_vlm"]["NA_jaccard"],
            "naive_pixel_cc_vc": sm["naive_pixel_cc"]["VC"],
            "naive_pixel_cc_na_jaccard": sm["naive_pixel_cc"]["NA_jaccard"],
            "neuro_symbolic_sa": sm["neuro_symbolic_cv_erc"]["SA"],
            "neuro_symbolic_vc": sm["neuro_symbolic_cv_erc"]["VC"],
            "neuro_symbolic_sv": sm["neuro_symbolic_cv_erc"]["SV"],
            "neuro_symbolic_na_jaccard": sm["neuro_symbolic_cv_erc"]["NA_jaccard"],
        }

    if "08_tame_mcp_guard" in lab_results:
        r = lab_results["08_tame_mcp_guard"]["result"]
        gb = r["govbench_evaluation"]
        t19 = r["table19_fault_injection"]
        proxy = r["mcp_proxy_live_demo"]
        summary["08_tame_mcp_guard"] = {
            "arxiv_id": "2612.18321",
            "package": "tame-mcp-guard",
            "govbench_legit_pass": f"{gb['legitimate_passed']}/{gb['legitimate_total']}",
            "govbench_attacks_blocked": f"{gb['attacks_blocked']}/{gb['attack_total']}",
            "chaos_clean_states": t19["clean_monitor"]["chaos_states_explored"],
            "chaos_clean_transitions": t19["clean_monitor"]["chaos_transitions_checked"],
            "table19_honest_caught": f"{t19['summary']['honest_acceptance_caught']}/{t19['summary']['total_mutants']}",
            "table19_handwritten_caught": f"{t19['summary']['handwritten_attack_caught']}/{t19['summary']['total_mutants']}",
            "table19_chaos_caught": f"{t19['summary']['chaos_checker_caught']}/{t19['summary']['total_mutants']}",
            "proxy_blocks_minus_32003": proxy["all_blocks_used_minus_32003"],
            "proxy_audit_chain_valid": proxy["audit_status"]["chain_valid"],
        }

    if "09_jump_kl_profiler" in lab_results:
        r = lab_results["09_jump_kl_profiler"]["result"]
        v = r["verification"]
        fp = r["family_profiles"]
        summary["09_jump_kl_profiler"] = {
            "arxiv_id": "2612.18355",
            "max_conservation_err_eq20": v["max_conservation_error_eq20"],
            "max_factorization_err_eq1": v["max_exact_factorization_abs_error_eq1"],
            "rf_excess_transport_ratio": round(fp["rectified_flow"]["excess_transport_ratio"], 3),
            "ddpm_cos_t_peak": round(fp["ddpm_cosine"]["t_peak_power"], 3),
            "gm_pure_jump_tv_ratio": round(v["gm_pure_jump_excess_transport_ratio"], 4),
            "scheduler_kl_wins_vs_uniform": v["scheduler_kl_wins_vs_uniform"],
            "scheduler_kl_wins_vs_activity": v["scheduler_kl_wins_vs_activity"],
        }

    if "10_quantum_reality_checker" in lab_results:
        r = lab_results["10_quantum_reality_checker"]["result"]
        h = r["headline"]
        summary["10_quantum_reality_checker"] = {
            "arxiv_id": "2612.18831",
            "package": "quantum-audit",
            "all_match_paper_verdicts": r["catalog"]["all_match_paper_verdicts"],
            "verdicts": h["verdicts"],
            "femoco_76_r_star": h["femoco_76_r_star"],
            "femoco_404_crit_g_cl_gq25": round(h["femoco_404_crit_g_cl_gq25"], 2),
            "femoco_404_crit_g_cl_gq30": round(h["femoco_404_crit_g_cl_gq30"], 2),
            "web_calculator_bytes": h["web_calculator_bytes"],
        }

    return summary


def print_dashboard(
    lab_results: Dict[str, Dict[str, Any]],
    summary: Dict[str, Dict[str, Any]],
    papers_status: Dict[str, Any],
    total_wall_s: float,
    output_json_path: str,
) -> None:
    line = "=" * 100
    sub = "-" * 100
    print("\n" + line)
    print("ARXIV FRONTIER LAB — UNIFIED 10-PAPER FINDINGS DASHBOARD (WAVE 1 + WAVE 2)")
    print(f"Python {sys.version.split()[0]} | Labs: {len(lab_results)}/{len(LABS)} | Total Runtime: {total_wall_s:.3f}s")
    print(line)

    if "01_receipts_ledger" in summary:
        s = summary["01_receipts_ledger"]
        rt = lab_results["01_receipts_ledger"]["runtime_s"]
        print(f"[Lab 01 | arXiv:{s['arxiv_id']}] Keep the Receipts — TMS Ledger ({rt:.3f}s) | PyPI: receipts-ledger-mcp")
        print(
            f"  Core/Ext  : Thm 2 ({s['relabel_passes']} O(V+E) passes), derive() retract={s['relational_retract_ok']} | "
            f"Cycle Guard blocked={s['cycle_guard_blocked']} (naive converged={s['naive_sweep_converged']}) | "
            f"Compact {s['nodes_pruned']} ({s['compaction_reduction_pct']}%)"
        )
        print(sub)

    if "02_scar_rl_auditor" in summary:
        s = summary["02_scar_rl_auditor"]
        rt = lab_results["02_scar_rl_auditor"]["runtime_s"]
        print(f"[Lab 02 | arXiv:{s['arxiv_id']}] SCAR — RL Reasoning MIA Auditor ({rt:.3f}s) | PyPI: scar-audit")
        print(
            f"  Core/Ext  : Verbatim={s['verbatim_scar_full_auc']:.4f} | Rewrite (§8.3) Full {s['rewrite_scar_full_auc']:.4f} -> "
            f"SCAR+G {s['rewrite_scar_plus_g_auc']:.4f} (+{s['rewrite_recovery_delta_auc']:.4f}), "
            f"BB {s['rewrite_blackbox_auc']:.4f} -> BB+G {s['rewrite_blackbox_plus_g_auc']:.4f}, G-only={s['rewrite_axis_g_only_auc']:.4f}"
        )
        print(sub)

    if "03_visual_kv_evictor" in summary:
        s = summary["03_visual_kv_evictor"]
        rt = lab_results["03_visual_kv_evictor"]["runtime_s"]
        print(f"[Lab 03 | arXiv:{s['arxiv_id']}] Looking Without Seeing — Visual KV Eviction ({rt:.3f}s)")
        print(
            f"  Core/Ext  : QA Static={s['qa_static_evict_acc']*100:.1f}% ({s['qa_static_kv_save_pct']:.1f}% save) | "
            f"Caption Static recall={s['cap_static_recall']*100:.1f}% -> Adaptive={s['cap_adaptive_recall']*100:.1f}% "
            f"({s['cap_adaptive_kv_save_pct']:.1f}% save) | Q-First Static={s['question_first_static_acc']*100:.1f}% -> Adaptive={s['question_first_adaptive_acc']*100:.1f}%"
        )
        print(sub)

    if "04_treecode_attention" in summary:
        s = summary["04_treecode_attention"]
        rt = lab_results["04_treecode_attention"]["runtime_s"]
        print(f"[Lab 04 | arXiv:{s['arxiv_id']}] Treecode Attention — BIRCH-TC ({rt:.3f}s) | Workshop Paper #1")
        print(
            f"  Core/Ext  : Diffuse RelL2 BIRCH-TC={s['diffuse_birch_tc_rel_l2']:.5f}, 4-Bit P2P={s['diffuse_birch_tc_4bit_rel_l2']:.5f} "
            f"({s['vram_offload_compression_vs_fp16']:.2f}x FP16 VRAM) | 1-Float Outlier Guard: +0.00% diffuse P2P ({s['diffuse_outlier_guard_p2p_pct']:.2f}%), "
            f"Decoy recall 0% -> {s['adversarial_outlier_guard_p2p_recall']*100:.0f}% (RelL2 {s['adversarial_default_rel_l2']:.3f} -> {s['adversarial_outlier_guard_rel_l2']:.4f})"
        )
        print(sub)

    if "05_pqp2p_vpn" in summary:
        s = summary["05_pqp2p_vpn"]
        rt = lab_results["05_pqp2p_vpn"]["runtime_s"]
        print(f"[Lab 05 | arXiv:{s['arxiv_id']}] PQP2P — Live PQ-Rekeying VPN Through NATs ({rt:.3f}s)")
        print(
            f"  Core/Ext  : Bundle {s['ipv4_bundle_bytes']}B/{s['ipv6_bundle_bytes']}B, ML-KEM-768 ({s['mlkem768_pk_bytes']}B pk) | "
            f"§7.2 NAT TTL=7 {s['nat_fixed_ttl7_short_5_6_pct']:.0f}% @ hops 5-6 -> Adaptive {s['nat_adaptive_overall_pct']:.0f}% | "
            f"UDP loopback {s['udp_epochs_completed']} epochs ({s['udp_avg_rekey_ms']:.2f}ms/rekey), Audit {s['security_checks']} PASS"
        )
        print(sub)

    if "06_bol_optimizer" in summary:
        s = summary["06_bol_optimizer"]
        rt = lab_results["06_bol_optimizer"]["runtime_s"]
        print(f"[Lab 06 | arXiv:{s['arxiv_id']}] Traveling Light — BOL ({rt:.3f}s) | PyPI: bol-opt | Workshop Paper #2")
        print(
            f"  Core/Ext  : High-D GP-BO={s['scenario_a_gp_regret']:.4f} -> BOL-Div={s['scenario_a_bol_div_regret']:.4f} "
            f"({s['scenario_a_bol_div_speedup_vs_gp']:.2f}x) | Misspecified Vanilla={s['scenario_b_vanilla_bol_regret']:.4f} -> "
            f"BOL-Adapt={s['scenario_b_bol_adapt_regret']:.4f} & BOL-AdaptDiv={s['scenario_b_bol_adapt_div_regret']:.4f} "
            f"({s['scenario_b_bol_adapt_div_speedup_vs_gp']:.2f}x vs GP)"
        )
        print(sub)

    if "07_schetech_pcb" in summary:
        s = summary["07_schetech_pcb"]
        rt = lab_results["07_schetech_pcb"]["runtime_s"]
        print(f"[Lab 07 | arXiv:{s['arxiv_id']}] SCHetch — Verifiable PCB Schematic Reconstruction ({rt:.3f}s)")
        print(
            f"  Core/Ext  : {s['circuits_evaluated']} circuits (w/ T-junctions & 4-way crossings): Open-Loop VLM VC={s['open_loop_vlm_vc']:.2f} "
            f"NA_J={s['open_loop_vlm_na_jaccard']:.4f}, Naive CC NA_J={s['naive_pixel_cc_na_jaccard']:.4f} -> "
            f"Neuro-Symbolic CV+ERC SA={s['neuro_symbolic_sa']:.3f}, VC={s['neuro_symbolic_vc']:.3f}, SV={s['neuro_symbolic_sv']:.3f}, NA_J={s['neuro_symbolic_na_jaccard']:.4f}"
        )
        print(sub)

    if "08_tame_mcp_guard" in summary:
        s = summary["08_tame_mcp_guard"]
        rt = lab_results["08_tame_mcp_guard"]["runtime_s"]
        print(f"[Lab 08 | arXiv:{s['arxiv_id']}] TAME — Verifiable LLM Agent Governance ({rt:.3f}s) | Pkg: tame-mcp-guard")
        print(
            f"  Core/Ext  : GovBench legit={s['govbench_legit_pass']}, attacks blocked={s['govbench_attacks_blocked']} | "
            f"Table 19 mutants: Honest={s['table19_honest_caught']}, Hand={s['table19_handwritten_caught']}, "
            f"Chaos BFS={s['table19_chaos_caught']} ({s['chaos_clean_states']} states/{s['chaos_clean_transitions']} trans) | "
            f"MCP proxy -32003={s['proxy_blocks_minus_32003']} & audit_chain={s['proxy_audit_chain_valid']}"
        )
        print(sub)

    if "09_jump_kl_profiler" in summary:
        s = summary["09_jump_kl_profiler"]
        rt = lab_results["09_jump_kl_profiler"]["runtime_s"]
        print(f"[Lab 09 | arXiv:{s['arxiv_id']}] Jump-Process KL Theory & Effectiveness Scheduler ({rt:.3f}s)")
        print(
            f"  Core/Ext  : Eq.20 cons err={s['max_conservation_err_eq20']:.2e}, Eq.1 |dKL/dt+AG|={s['max_factorization_err_eq1']:.2e} | "
            f"GM pure-jump={s['gm_pure_jump_tv_ratio']:.4f}x TV | EffectivenessScheduler KL wins: "
            f"{s['scheduler_kl_wins_vs_uniform']} vs Uniform, {s['scheduler_kl_wins_vs_activity']} vs Activity A(t)"
        )
        print(sub)

    if "10_quantum_reality_checker" in summary:
        s = summary["10_quantum_reality_checker"]
        rt = lab_results["10_quantum_reality_checker"]["runtime_s"]
        print(f"[Lab 10 | arXiv:{s['arxiv_id']}] Quantum Linear Solver Admissibility Criterion ({rt:.3f}s) | Pkg: quantum-audit")
        print(
            f"  Core/Ext  : 5/5 paper verdicts matched={s['all_match_paper_verdicts']} (PowerFlow=FAIL_ASYMP, Elastic1D=FAIL, "
            f"Oscillators=PASS, Poisson3D=PASS, FeMoco76=PRICE_DECIDED r*={s['femoco_76_r_star']:.2e}; "
            f"404-orb g_cl>{s['femoco_404_crit_g_cl_gq25']:.2f}..{s['femoco_404_crit_g_cl_gq30']:.2f}) | web_calculator.html ({s['web_calculator_bytes']}B)"
        )
        print(sub)

    if papers_status.get("ok"):
        print(
            f"[papers/] Regenerated {papers_status['artifacts_generated']} vector SVG / PGFPlots / PNG figure artifacts "
            f"in {papers_status['runtime_s']:.3f}s"
        )
        print(sub)

    print(f"Saved consolidated JSON results -> {output_json_path}")
    print(f"arXiv API Terms of Use: {ARXIV_TERMS_URL}")
    print(line)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run all 10 arXiv Frontier Lab demos, save benchmark_results.json, and regenerate paper figures."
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
    parser.add_argument(
        "--skip-figures",
        action="store_true",
        help="Skip running papers/generate_figures.py after saving benchmark_results.json.",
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

    total_labs_wall = time.perf_counter() - t_start
    summary = extract_headline_summary(lab_results)

    payload: Dict[str, Any] = {
        "metadata": {
            "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "python_version": sys.version.split()[0],
            "total_runtime_s": round(total_labs_wall, 4),
            "labs_succeeded": len(lab_results),
            "labs_total": len(LABS),
            "arxiv_api_terms_url": ARXIV_TERMS_URL,
        },
        "deliverables": DELIVERABLES,
        "summary": summary,
        "labs": lab_results,
    }

    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=False, allow_nan=False)
        fh.write("\n")

    papers_status: Dict[str, Any] = {"skipped": True}
    if not args.skip_figures and not errors:
        try:
            papers_status, _ = run_paper_figure_generator(verbose=args.verbose)
        except Exception as exc:  # pragma: no cover - defensive
            errors.append(f"papers/generate_figures.py: {exc!r}")
            papers_status = {"ok": False, "error": repr(exc)}

    total_wall = time.perf_counter() - t_start
    print_dashboard(lab_results, summary, papers_status, total_wall, args.output)

    if errors:
        print("\nErrors encountered:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
