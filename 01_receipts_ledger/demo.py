from __future__ import annotations

import json
import time
from typing import Any, Dict

try:
    from .ledger import CycleDetectedError, Label, ReceiptsLedger
    from .mcp_server import ReceiptsMCPServer
except ImportError:
    from ledger import CycleDetectedError, Label, ReceiptsLedger
    from mcp_server import ReceiptsMCPServer


def _demo_theorem2_revision_revert() -> Dict[str, Any]:
    """Demonstrate Theorem 2: Revision, Revert, and Restate-then-Revert with dependent restoration."""
    ledger = ReceiptsLedger()

    # 1. Initial assertion + dependent belief
    n_hilton = ledger.Assert("hotel", "Hilton", note="user initial choice")
    d_shuttle = ledger.Assert(
        "shuttle",
        "Hilton-Express",
        in_nodes=[n_hilton.node_id],
        note="depends on Hilton booking",
    )
    assert ledger.get_active_state() == {"hotel": "Hilton", "shuttle": "Hilton-Express"}

    # 2. Revision: switch hotel to Marriott -> Hilton & Hilton-Express become OUT
    n_marriott = ledger.Assert("hotel", "Marriott", note="user revises hotel")
    d_lounge = ledger.Assert(
        "lounge_pass",
        "Marriott-Gold",
        in_nodes=[n_marriott.node_id],
        note="depends on Marriott booking",
    )
    state_after_revision = ledger.get_active_state()
    assert state_after_revision == {"hotel": "Marriott", "lounge_pass": "Marriott-Gold"}
    assert n_hilton.label == Label.OUT and d_shuttle.label == Label.OUT

    # 3. Revert: Reinstate Hilton -> Marriott & lounge_pass become OUT; Hilton & shuttle restored to IN
    ledger.Reinstate("hotel", "Hilton")
    state_after_revert = ledger.get_active_state()
    assert state_after_revert == {"hotel": "Hilton", "shuttle": "Hilton-Express"}
    assert n_marriott.label == Label.OUT and d_lounge.label == Label.OUT

    # 4. Restate-then-Revert: Assert Marriott -> Restate Hilton -> Reinstate Marriott
    n_marriott_2 = ledger.Assert("hotel", "Marriott", note="switch back to Marriott")
    d_breakfast = ledger.Assert(
        "breakfast",
        "Marriott-Buffet",
        in_nodes=[n_marriott_2.node_id],
        note="depends on Marriott turn-4 booking",
    )
    n_hilton_restate = ledger.Assert("hotel", "Hilton", note="restate Hilton")
    assert ledger.get_active_state() == {"hotel": "Hilton"}
    assert n_hilton_restate.label == Label.IN and n_marriott_2.label == Label.OUT

    ledger.Reinstate("hotel", "Marriott")
    state_after_restate_revert = ledger.get_active_state()
    assert state_after_restate_revert == {"hotel": "Marriott", "breakfast": "Marriott-Buffet"}
    assert n_hilton.label == Label.OUT and n_hilton_restate.label == Label.OUT
    assert d_breakfast.label == Label.IN

    return {
        "state_after_revision": state_after_revision,
        "state_after_revert": state_after_revert,
        "state_after_restate_revert": state_after_restate_revert,
        "relabel_passes": ledger.relabel_count,
        "total_nodes": len(ledger.nodes),
    }


def _demo_relational_cascading() -> Dict[str, Any]:
    """Demonstrate Novel Extension (a): Relational derivations (recompute & retract) + clean revert."""
    ledger = ReceiptsLedger()

    # Travel itinerary & API client URL rules
    ledger.Assert("check_in", 10, note="Oct 10")
    ledger.Assert("stay_nights", 3, note="3 nights")
    ledger.Assert("nightly_rate", 200, note="$200/night")
    ledger.Assert("base_url", "https://api.example.com/", note="API base")
    ledger.Assert("api_version", "v1", note="API v1")

    ledger.derive(
        "check_out",
        ["check_in", "stay_nights"],
        lambda check_in, stay_nights: check_in + stay_nights,
        policy="recompute",
        description="check_out = check_in + stay_nights",
    )
    ledger.derive(
        "total_cost",
        ["stay_nights", "nightly_rate"],
        lambda stay_nights, nightly_rate: stay_nights * nightly_rate,
        policy="recompute",
        description="total_cost = stay_nights * nightly_rate",
    )
    ledger.derive(
        "itinerary_summary",
        ["check_in", "check_out", "total_cost"],
        lambda check_in, check_out, total_cost: f"Oct {check_in}-{check_out} (${total_cost})",
        policy="recompute",
        description="multi-hop summary from check_in, check_out, total_cost",
    )
    ledger.derive(
        "client_url",
        ["base_url", "api_version"],
        lambda base_url, api_version: base_url + api_version,
        policy="recompute",
        description="client_url = base_url + api_version",
    )
    ledger.derive(
        "flight_hold",
        ["check_in"],
        lambda check_in: f"HOLD-OCT{check_in}-14A",
        policy="retract",
        description="retract stale flight hold if check_in moves",
    )

    initial_state = ledger.get_active_state()
    assert initial_state["check_out"] == 13
    assert initial_state["total_cost"] == 600
    assert initial_state["itinerary_summary"] == "Oct 10-13 ($600)"
    assert initial_state["client_url"] == "https://api.example.com/v1"
    assert initial_state["flight_hold"] == "HOLD-OCT10-14A"

    # Revise stay_nights (3 -> 5) and api_version (v1 -> v2): recompute cascades across multi-hop graph
    ledger.Assert("stay_nights", 5)
    ledger.Assert("api_version", "v2")
    revised_state = ledger.get_active_state()
    assert revised_state["check_out"] == 15
    assert revised_state["total_cost"] == 1000
    assert revised_state["itinerary_summary"] == "Oct 10-15 ($1000)"
    assert revised_state["client_url"] == "https://api.example.com/v2"
    assert revised_state["flight_hold"] == "HOLD-OCT10-14A"

    # Revise check_in (10 -> 12): check_out recomputes to 17, while flight_hold retracts!
    ledger.Assert("check_in", 12)
    retracted_state = ledger.get_active_state()
    assert retracted_state["check_out"] == 17
    assert "flight_hold" not in retracted_state

    # Revert check_in -> 10 and stay_nights -> 3: restores check_out=13, total_cost=600, AND flight_hold!
    ledger.Reinstate("check_in", 10)
    ledger.Reinstate("stay_nights", 3)
    reverted_state = ledger.get_active_state()
    assert reverted_state["check_out"] == 13
    assert reverted_state["total_cost"] == 600
    assert reverted_state["itinerary_summary"] == "Oct 10-13 ($600)"
    assert reverted_state["flight_hold"] == "HOLD-OCT10-14A"

    receipt = ledger.explain_receipt("itinerary_summary")
    return {
        "initial_state": initial_state,
        "revised_state": revised_state,
        "retracted_flight_hold": "flight_hold" not in retracted_state,
        "reverted_state": reverted_state,
        "provenance_depth": 1 + (1 if receipt["provenance"] else 0),
        "receipt_parents": [p["node"]["key"] for p in receipt["provenance"]],
    }


def _demo_cycle_guard_vs_naive_sweep() -> Dict[str, Any]:
    """Demonstrate Novel Extension (b): Naive sweep oscillation on cyclic edges vs Cycle Guard stability."""
    # Part 1: Unguarded ledger with cyclic LLM-inferred negative (out) edges -> odd loop oscillates!
    unguarded = ReceiptsLedger(cycle_guard=False)
    na = unguarded.Assert("plan_a", "Budget")
    nb = unguarded.Assert("plan_b", "Midrange")
    nc = unguarded.Assert("plan_c", "Luxury")

    # LLM hallucinates cyclic mutual-exclusion out-edges: plan_c -> plan_a -> plan_b -> plan_c
    unguarded.add_inferred_edge(nc.node_id, na.node_id, edge_type="out", raise_on_cycle=False)
    unguarded.add_inferred_edge(na.node_id, nb.node_id, edge_type="out", raise_on_cycle=False)
    unguarded.add_inferred_edge(nb.node_id, nc.node_id, edge_type="out", raise_on_cycle=False)

    sweep_seq = unguarded.relabel_naive_sweep(max_iterations=20, mode="sequential")
    assert not sweep_seq.converged
    assert len(sweep_seq.oscillating_nodes) == 3

    # Part 2: Guarded ledger blocks the cycle-closing edge and guarantees O(V+E) stability!
    guarded = ReceiptsLedger(cycle_guard=True)
    ga = guarded.Assert("plan_a", "Budget")
    gb = guarded.Assert("plan_b", "Midrange")
    gc = guarded.Assert("plan_c", "Luxury")

    guarded.add_inferred_edge(gc.node_id, ga.node_id, edge_type="out")
    guarded.add_inferred_edge(ga.node_id, gb.node_id, edge_type="out")

    blocked_cycle = []
    try:
        guarded.add_inferred_edge(gb.node_id, gc.node_id, edge_type="out", raise_on_cycle=True)
        raise AssertionError("Cycle Guard failed to block cycle-closing edge!")
    except CycleDetectedError as exc:
        blocked_cycle = exc.cycle

    guarded_labels = guarded.Relabel()
    guarded_sweep = guarded.relabel_naive_sweep(max_iterations=20, mode="sequential")
    assert guarded_sweep.converged
    assert guarded_sweep.final_labels == guarded_labels

    return {
        "naive_sweep_converged": sweep_seq.converged,
        "naive_sweep_iterations": sweep_seq.iterations,
        "oscillating_nodes": sweep_seq.oscillating_nodes,
        "cycle_guard_blocked": bool(blocked_cycle),
        "blocked_cycle_path": blocked_cycle,
        "cycle_guard_events": len(guarded.cycle_guard_events),
        "guarded_sweep_converged": guarded_sweep.converged,
        "guarded_sweep_iterations": guarded_sweep.iterations,
        "guarded_active_state": guarded.get_active_state(),
    }


def _demo_compaction_savings() -> Dict[str, Any]:
    """Demonstrate Novel Extension (c): Safe history compaction pruning superseded nodes while preserving checkpoints."""
    ledger = ReceiptsLedger()

    # Create 10 revisions across 3 keys + a relational derivation -> 40 nodes total
    ledger.Assert("budget", 1000, pinned=True)
    ledger.Assert("region", "us-east", pinned=True)
    ledger.Assert("replicas", 2, pinned=True)
    ledger.derive(
        "cluster_spec",
        ["region", "replicas"],
        lambda region, replicas: f"{region}x{replicas}",
        policy="recompute",
    )

    for step in range(1, 10):
        ledger.Assert("budget", 1000 + step * 100)
        ledger.Assert("replicas", 2 + step)
    for region in ["us-west", "eu-west", "eu-central", "ap-south", "ap-northeast"]:
        ledger.Assert("region", region)

    active_before = ledger.get_active_state()
    report = ledger.compact(keep_last_per_key=1, preserve_initial=True)
    active_after = ledger.get_active_state()
    assert active_before == active_after
    assert report.pruned_count > 0

    # Verify immediate revert checkpoint works post-compaction
    ledger.Reinstate("replicas", 10)
    assert ledger.get_active_state()["replicas"] == 10
    assert ledger.get_active_state()["cluster_spec"] == "ap-northeastx10"

    # Verify pinned initial checkpoint revert works post-compaction
    ledger.Reinstate("replicas", 2)
    ledger.Reinstate("region", "us-east")
    assert ledger.get_active_state()["cluster_spec"] == "us-eastx2"

    return {
        "nodes_before": report.nodes_before,
        "nodes_after": report.nodes_after,
        "pruned_count": report.pruned_count,
        "reduction_ratio": report.reduction_ratio,
        "preserved_checkpoints": len(report.preserved_checkpoints),
        "active_state_invariant": active_before == active_after,
        "post_compaction_revert_verified": True,
    }


def _demo_mcp_roundtrip() -> Dict[str, Any]:
    """Verify zero-dependency JSON-RPC 2.0 / MCP tool router end-to-end."""
    server = ReceiptsMCPServer()

    init_resp = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    list_resp = server.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    tools = [t["name"] for t in list_resp["result"]["tools"]]  # type: ignore[index]

    server.handle_request(
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "assert_belief", "arguments": {"key": "check_in", "value": 5}}}
    )
    server.handle_request(
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "assert_belief", "arguments": {"key": "stay_nights", "value": 4}}}
    )
    server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "add_relational_rule",
                "arguments": {"key": "check_out", "parents": ["check_in", "stay_nights"], "expression": "check_in + stay_nights"},
            },
        }
    )
    server.handle_request(
        {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "assert_belief", "arguments": {"key": "stay_nights", "value": 6}}}
    )
    revert_resp = server.handle_request(
        {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "reinstate_belief", "arguments": {"key": "stay_nights", "value": 4}}}
    )
    receipt_resp = server.handle_request(
        {"jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": {"name": "explain_receipt", "arguments": {"target": "check_out"}}}
    )
    compact_resp = server.handle_request(
        {"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "compact_history", "arguments": {"keep_last_per_key": 1}}}
    )

    final_state = revert_resp["result"]["structuredContent"]["active_state"]  # type: ignore[index]
    assert final_state == {"check_in": 5, "stay_nights": 4, "check_out": 9}
    assert receipt_resp["result"]["isError"] is False  # type: ignore[index]
    assert compact_resp["result"]["isError"] is False  # type: ignore[index]

    return {
        "protocol_version": init_resp["result"]["protocolVersion"],  # type: ignore[index]
        "tools_registered": tools,
        "final_active_state": final_state,
    }


def run_demo() -> Dict[str, Any]:
    """Run all Receipts Ledger demonstrations and return a structured summary dictionary."""
    t0 = time.perf_counter()
    results: Dict[str, Any] = {
        "theorem2_dialogue_revision": _demo_theorem2_revision_revert(),
        "relational_cascading": _demo_relational_cascading(),
        "cycle_guard_vs_naive_sweep": _demo_cycle_guard_vs_naive_sweep(),
        "compaction_savings": _demo_compaction_savings(),
        "mcp_roundtrip": _demo_mcp_roundtrip(),
    }
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    results["elapsed_ms"] = elapsed_ms
    return results


if __name__ == "__main__":
    summary = run_demo()
    print("=== Keep the Receipts: Justification Ledger Demo ===")
    print(json.dumps(summary, indent=2, sort_keys=True))
