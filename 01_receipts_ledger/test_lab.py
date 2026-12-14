from __future__ import annotations

import io
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest

try:
    from .demo import run_demo
    from .ledger import (
        BeliefNode,
        BeliefNotFoundError,
        CompactionReport,
        CycleDetectedError,
        CycleGuardEvent,
        Justification,
        Label,
        ReceiptsLedger,
        RelationalRule,
        SweepResult,
    )
    from .mcp_server import ReceiptsMCPServer, compile_safe_expression
except ImportError:
    from demo import run_demo
    from ledger import (
        BeliefNode,
        BeliefNotFoundError,
        CompactionReport,
        CycleDetectedError,
        CycleGuardEvent,
        Justification,
        Label,
        ReceiptsLedger,
        RelationalRule,
        SweepResult,
    )
    from mcp_server import ReceiptsMCPServer, compile_safe_expression


class TestCoreTMSAndTheorem2(unittest.TestCase):
    """Tests for Doyle (1979) TMS Eq. 1, Algorithm 1 Relabel, Assert, and Theorem 2 Reinstate."""

    def test_justification_eq1_truth_table(self) -> None:
        j = Justification(in_list=["a"], out_list=["b"])
        self.assertTrue(j.is_valid({"a": Label.IN, "b": Label.OUT}))
        self.assertFalse(j.is_valid({"a": Label.OUT, "b": Label.OUT}))
        self.assertFalse(j.is_valid({"a": Label.IN, "b": Label.IN}))
        self.assertFalse(j.is_valid({"a": Label.OUT, "b": Label.IN}))
        # Empty premise justification is always valid
        self.assertTrue(Justification().is_valid({}))

    def test_assert_supersession_and_receipts(self) -> None:
        ledger = ReceiptsLedger()
        n1 = ledger.Assert("city", "Paris")
        n2 = ledger.Assert("city", "Tokyo")
        n3 = ledger.Assert("city", "Seoul")

        self.assertEqual(n1.label, Label.OUT)
        self.assertEqual(n2.label, Label.OUT)
        self.assertEqual(n3.label, Label.IN)
        self.assertEqual(ledger.get_active_state(), {"city": "Seoul"})

        # Older nodes must carry superseding node IDs in out_list
        self.assertIn(n2.node_id, n1.justifications[0].out_list)
        self.assertIn(n3.node_id, n1.justifications[0].out_list)
        self.assertIn(n3.node_id, n2.justifications[0].out_list)

        receipt = ledger.explain_receipt("city")
        self.assertEqual(receipt["node"]["value"], "Seoul")
        self.assertEqual(len(receipt["key_history"]), 3)

    def test_theorem2_revert_restores_dependents(self) -> None:
        ledger = ReceiptsLedger()
        n1 = ledger.Assert("hotel", "Hilton")
        dep1 = ledger.Assert("perks", "Free-Breakfast", in_nodes=[n1.node_id])
        n2 = ledger.Assert("hotel", "Marriott")
        dep2 = ledger.Assert("wifi", "Marriott-VIP", in_nodes=[n2.node_id])

        self.assertEqual(ledger.get_active_state(), {"hotel": "Marriott", "wifi": "Marriott-VIP"})
        self.assertEqual(dep1.label, Label.OUT)

        # Revert to Hilton -> dep1 restored, n2 & dep2 transition to OUT
        reinstated = ledger.Reinstate("hotel", "Hilton")
        self.assertEqual(reinstated.node_id, n1.node_id)
        self.assertEqual(n1.label, Label.IN)
        self.assertEqual(dep1.label, Label.IN)
        self.assertEqual(n2.label, Label.OUT)
        self.assertEqual(dep2.label, Label.OUT)
        self.assertEqual(ledger.get_active_state(), {"hotel": "Hilton", "perks": "Free-Breakfast"})

    def test_theorem2_restate_then_revert(self) -> None:
        ledger = ReceiptsLedger()
        n1 = ledger.Assert("mode", "train")
        n2 = ledger.Assert("mode", "flight")
        dep_flight = ledger.Assert("luggage", "checked-bag", in_nodes=[n2.node_id])
        n3 = ledger.Assert("mode", "train")  # Restate train

        self.assertEqual(ledger.get_active_state(), {"mode": "train"})
        self.assertEqual(n3.label, Label.IN)
        self.assertEqual(n2.label, Label.OUT)
        self.assertEqual(n1.label, Label.OUT)

        # Revert back to flight after restating train
        reinstated = ledger.Reinstate("mode", "flight")
        self.assertEqual(reinstated.node_id, n2.node_id)
        self.assertEqual(n2.label, Label.IN)
        self.assertEqual(dep_flight.label, Label.IN)
        self.assertEqual(n3.label, Label.OUT)
        self.assertEqual(n1.label, Label.OUT)
        self.assertEqual(ledger.get_active_state(), {"mode": "flight", "luggage": "checked-bag"})

    def test_double_revert_restores_previously_cleared_node(self) -> None:
        ledger = ReceiptsLedger()
        n1 = ledger.Assert("tier", "basic")
        n2 = ledger.Assert("tier", "pro")
        ledger.Reinstate("tier", "basic")
        self.assertEqual(ledger.get_active_state(), {"tier": "basic"})
        self.assertEqual(n2.justifications, [])

        # Re-reinstate pro (which was cleared by the first revert)
        ledger.Reinstate("tier", "pro")
        self.assertEqual(ledger.get_active_state(), {"tier": "pro"})
        self.assertEqual(n2.label, Label.IN)
        self.assertEqual(n1.label, Label.OUT)

    def test_reinstate_missing_raises_belief_not_found(self) -> None:
        ledger = ReceiptsLedger()
        ledger.Assert("color", "blue")
        with self.assertRaises(BeliefNotFoundError):
            ledger.Reinstate("color", "green")
        with self.assertRaises(BeliefNotFoundError):
            ledger.Reinstate("nonexistent", "x")

    def test_topological_relabel_scales_linearly_on_200_node_dag(self) -> None:
        ledger = ReceiptsLedger()
        prev = ledger.Assert("k0", 0)
        for i in range(1, 200):
            prev = ledger.Assert(f"k{i}", i, in_nodes=[prev.node_id])
        t0 = time.perf_counter()
        labels = ledger.Relabel()
        elapsed = time.perf_counter() - t0
        self.assertEqual(len(labels), 200)
        self.assertTrue(all(lbl == Label.IN for lbl in labels.values()))
        self.assertLess(elapsed, 0.5)


class TestRelationalDerivations(unittest.TestCase):
    """Tests for Novel Extension (a): Relational / Derived Justifications."""

    def test_recompute_policy_and_clean_revert(self) -> None:
        ledger = ReceiptsLedger()
        ledger.Assert("check_in", 10)
        ledger.Assert("stay_nights", 3)
        rule = ledger.derive(
            "check_out",
            ["check_in", "stay_nights"],
            lambda check_in, stay_nights: check_in + stay_nights,
            policy="recompute",
        )
        self.assertIsInstance(rule, RelationalRule)
        self.assertEqual(ledger.get_active_state()["check_out"], 13)
        d1 = ledger.get_active_node("check_out")
        self.assertIsNotNone(d1)

        # Revise parent -> recomputes check_out
        ledger.Assert("stay_nights", 5)
        self.assertEqual(ledger.get_active_state()["check_out"], 15)
        d2 = ledger.get_active_node("check_out")
        self.assertIsNotNone(d2)
        self.assertEqual(d1.label, Label.OUT)  # type: ignore[union-attr]
        self.assertEqual(d2.label, Label.IN)  # type: ignore[union-attr]

        # Revert parent -> cleanly restores d1 (check_out = 13) and transitions d2 to OUT
        ledger.Reinstate("stay_nights", 3)
        self.assertEqual(ledger.get_active_state()["check_out"], 13)
        self.assertEqual(d1.label, Label.IN)  # type: ignore[union-attr]
        self.assertEqual(d2.label, Label.OUT)  # type: ignore[union-attr]

    def test_string_concatenation_client_url_and_dict_signature(self) -> None:
        ledger = ReceiptsLedger()
        ledger.Assert("base", "https://svc.local/")
        ledger.Assert("version", "v1")
        ledger.derive(
            "client_url",
            ["base", "version"],
            lambda values: values["base"] + values["version"],
            policy="recompute",
        )
        self.assertEqual(ledger.get_active_state()["client_url"], "https://svc.local/v1")

        ledger.Assert("version", "v2")
        self.assertEqual(ledger.get_active_state()["client_url"], "https://svc.local/v2")

        ledger.Reinstate("version", "v1")
        self.assertEqual(ledger.get_active_state()["client_url"], "https://svc.local/v1")

    def test_multi_hop_cascading_and_provenance_receipt(self) -> None:
        ledger = ReceiptsLedger()
        ledger.Assert("price", 50)
        ledger.Assert("qty", 2)
        ledger.Assert("tax_rate", 0.1)

        ledger.derive("subtotal", ["price", "qty"], lambda price, qty: price * qty)
        ledger.derive("total", ["subtotal", "tax_rate"], lambda subtotal, tax_rate: round(subtotal * (1 + tax_rate), 2))

        self.assertEqual(ledger.get_active_state()["subtotal"], 100)
        self.assertEqual(ledger.get_active_state()["total"], 110.0)

        ledger.Assert("qty", 4)
        self.assertEqual(ledger.get_active_state()["subtotal"], 200)
        self.assertEqual(ledger.get_active_state()["total"], 220.0)

        receipt = ledger.explain_receipt("total")
        self.assertEqual(receipt["node"]["value"], 220.0)
        self.assertTrue(receipt["node"]["is_derived"])
        parent_keys = {p["node"]["key"] for p in receipt["provenance"]}
        self.assertEqual(parent_keys, {"subtotal", "tax_rate"})

        # Revert qty -> cascades back through subtotal to total
        ledger.Reinstate("qty", 2)
        self.assertEqual(ledger.get_active_state()["total"], 110.0)

    def test_retract_policy_retracts_on_change_and_restores_on_revert(self) -> None:
        ledger = ReceiptsLedger()
        ledger.Assert("departure_date", "2026-05-01")
        ledger.derive(
            "seat_assignment",
            ["departure_date"],
            lambda departure_date: f"SEAT-12A-{departure_date}",
            policy="retract",
        )
        self.assertEqual(ledger.get_active_state()["seat_assignment"], "SEAT-12A-2026-05-01")

        # Parent changes -> derived node retracted (no stale or auto-invented seat!)
        ledger.Assert("departure_date", "2026-05-05")
        self.assertNotIn("seat_assignment", ledger.get_active_state())

        # Parent reverts -> original seat assignment cleanly restored!
        ledger.Reinstate("departure_date", "2026-05-01")
        self.assertEqual(ledger.get_active_state()["seat_assignment"], "SEAT-12A-2026-05-01")


class TestCycleGuardAndNaiveSweep(unittest.TestCase):
    """Tests for Novel Extension (b): Cycle Guard / Acyclicity Enforcer & naive sweep oscillation."""

    def test_naive_sweep_oscillates_on_3_cycle_odd_negative_loop(self) -> None:
        ledger = ReceiptsLedger(cycle_guard=False)
        na = ledger.Assert("a", 1)
        nb = ledger.Assert("b", 2)
        nc = ledger.Assert("c", 3)

        ledger.add_inferred_edge(nc.node_id, na.node_id, edge_type="out", raise_on_cycle=False)
        ledger.add_inferred_edge(na.node_id, nb.node_id, edge_type="out", raise_on_cycle=False)
        ledger.add_inferred_edge(nb.node_id, nc.node_id, edge_type="out", raise_on_cycle=False)

        for mode in ("sequential", "synchronous"):
            result = ledger.relabel_naive_sweep(max_iterations=20, mode=mode)
            self.assertIsInstance(result, SweepResult)
            self.assertFalse(result.converged)
            self.assertEqual(set(result.oscillating_nodes), {na.node_id, nb.node_id, nc.node_id})

        # Algorithm 1 Relabel detects the cycle and refuses to silently oscillate
        with self.assertRaises(CycleDetectedError) as ctx:
            ledger.Relabel()
        self.assertGreaterEqual(len(ctx.exception.cycle), 3)

    def test_naive_sweep_synchronous_oscillates_on_2_cycle(self) -> None:
        ledger = ReceiptsLedger(cycle_guard=False)
        na = ledger.Assert("x", True)
        nb = ledger.Assert("y", True)
        ledger.add_inferred_edge(nb.node_id, na.node_id, edge_type="out", raise_on_cycle=False)
        ledger.add_inferred_edge(na.node_id, nb.node_id, edge_type="out", raise_on_cycle=False)

        result = ledger.relabel_naive_sweep(max_iterations=16, mode="synchronous")
        self.assertFalse(result.converged)
        self.assertEqual(set(result.oscillating_nodes), {na.node_id, nb.node_id})

    def test_cycle_guard_blocks_self_loop_and_indirect_cycles(self) -> None:
        ledger = ReceiptsLedger(cycle_guard=True)
        ledger.Assert("a", 1)
        ledger.Assert("b", 2)
        ledger.Assert("c", 3)

        # Self-loop in derive
        with self.assertRaises(CycleDetectedError):
            ledger.derive("a", ["a"], lambda a: a + 1)

        # Indirect 3-cycle in derive: a -> b -> c -> a
        ledger.derive("b_der", ["a"], lambda a: a * 2)
        ledger.derive("c_der", ["b_der"], lambda b_der: b_der + 1)
        with self.assertRaises(CycleDetectedError) as ctx:
            ledger.derive("a", ["c_der"], lambda c_der: c_der)
        self.assertIn("a", ctx.exception.cycle)
        self.assertGreaterEqual(len(ledger.cycle_guard_events), 2)
        self.assertIsInstance(ledger.cycle_guard_events[-1], CycleGuardEvent)

    def test_cycle_guard_non_raising_drop_keeps_graph_convergent(self) -> None:
        ledger = ReceiptsLedger(cycle_guard=True)
        na = ledger.Assert("p1", "opt1")
        nb = ledger.Assert("p2", "opt2")
        nc = ledger.Assert("p3", "opt3")

        self.assertTrue(ledger.add_inferred_edge(nc.node_id, na.node_id, edge_type="out", raise_on_cycle=False))
        self.assertTrue(ledger.add_inferred_edge(na.node_id, nb.node_id, edge_type="out", raise_on_cycle=False))
        # Cycle-closing edge is safely rejected
        self.assertFalse(ledger.add_inferred_edge(nb.node_id, nc.node_id, edge_type="out", raise_on_cycle=False))

        labels = ledger.Relabel()
        sweep = ledger.relabel_naive_sweep(max_iterations=20, mode="sequential")
        self.assertTrue(sweep.converged)
        self.assertEqual(sweep.final_labels, labels)


class TestSafeHistoryCompaction(unittest.TestCase):
    """Tests for Novel Extension (c): Safe History Compaction."""

    def test_compact_prunes_unreachable_nodes_and_preserves_checkpoints(self) -> None:
        ledger = ReceiptsLedger()
        n_init = ledger.Assert("price", 100)
        for p in (110, 120, 130, 140, 150, 160, 170, 180, 190, 200):
            ledger.Assert("price", p)

        active_before = ledger.get_active_state()
        report = ledger.compact(keep_last_per_key=1, preserve_initial=True)
        self.assertIsInstance(report, CompactionReport)
        self.assertEqual(report.nodes_before, 11)
        self.assertEqual(report.nodes_after, 3)  # 200 (IN), 190 (last OUT), 100 (initial)
        self.assertEqual(report.pruned_count, 8)
        self.assertGreater(report.reduction_ratio, 0.7)
        self.assertEqual(ledger.get_active_state(), active_before)

        # Remaining nodes must not reference pruned IDs in out_list
        remaining_ids = set(ledger.nodes.keys())
        for node in ledger.nodes.values():
            for j in node.justifications:
                self.assertTrue(all(oid in remaining_ids for oid in j.out_list))

        # Immediate revert checkpoint works
        ledger.Reinstate("price", 190)
        self.assertEqual(ledger.get_active_state(), {"price": 190})

        # Initial checkpoint works
        ledger.Reinstate("price", 100)
        self.assertEqual(ledger.get_active_state(), {"price": 100})
        self.assertEqual(ledger.get_active_node("price").node_id, n_init.node_id)  # type: ignore[union-attr]

        # Pruned intermediate value raises BeliefNotFoundError
        with self.assertRaises(BeliefNotFoundError):
            ledger.Reinstate("price", 150)

    def test_compact_preserves_derived_retract_node_for_checkpoint(self) -> None:
        ledger = ReceiptsLedger()
        n1 = ledger.Assert("date", "May-1", pinned=True)
        ledger.derive("booking", ["date"], lambda date: f"BK-{date}", policy="retract")
        ledger.Assert("date", "May-2")
        ledger.Assert("date", "May-3")
        ledger.Assert("date", "May-4")

        report = ledger.compact(keep_last_per_key=1)
        self.assertEqual(report.pruned_count, 1)  # May-2 pruned; May-1 (pinned), May-3 (last OUT), May-4 (IN), booking kept
        self.assertNotIn("booking", ledger.get_active_state())

        # Reverting to pinned May-1 still restores the retracted booking!
        ledger.Reinstate("date", "May-1")
        self.assertEqual(ledger.get_active_state(), {"date": "May-1", "booking": "BK-May-1"})
        self.assertIn(n1.node_id, ledger.nodes)


class TestMCPServer(unittest.TestCase):
    """Tests for zero-dependency JSON-RPC 2.0 / MCP-compatible tool router."""

    def test_mcp_protocol_and_all_six_tools(self) -> None:
        server = ReceiptsMCPServer()

        init = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        self.assertIsNotNone(init)
        self.assertEqual(init["result"]["serverInfo"]["name"], "receipts-ledger-mcp")  # type: ignore[index]

        # Notification returns None
        self.assertIsNone(server.handle_request({"jsonrpc": "2.0", "method": "notifications/initialized"}))

        tools_resp = server.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        tool_names = [t["name"] for t in tools_resp["result"]["tools"]]  # type: ignore[index]
        self.assertEqual(
            set(tool_names),
            {
                "assert_belief",
                "reinstate_belief",
                "add_relational_rule",
                "get_active_state",
                "explain_receipt",
                "compact_history",
            },
        )

        # assert_belief + add_relational_rule (expression & operation)
        server.handle_request(
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "assert_belief", "arguments": {"key": "base", "value": "https://api.io/"}}}
        )
        server.handle_request(
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "assert_belief", "arguments": {"key": "ver", "value": "v1"}}}
        )
        rule_resp = server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "add_relational_rule",
                    "arguments": {"key": "url", "parents": ["base", "ver"], "expression": "base + ver"},
                },
            }
        )
        self.assertFalse(rule_resp["result"]["isError"])  # type: ignore[index]
        self.assertEqual(rule_resp["result"]["structuredContent"]["active_state"]["url"], "https://api.io/v1")  # type: ignore[index]

        # Revise and reinstate
        server.handle_request(
            {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "assert_belief", "arguments": {"key": "ver", "value": "v2"}}}
        )
        state_resp = server.handle_request(
            {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "get_active_state", "arguments": {"include_metadata": True}}}
        )
        self.assertEqual(state_resp["result"]["structuredContent"]["active_state"]["url"], "https://api.io/v2")  # type: ignore[index]

        rev_resp = server.handle_request(
            {"jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": {"name": "reinstate_belief", "arguments": {"key": "ver", "value": "v1"}}}
        )
        self.assertEqual(rev_resp["result"]["structuredContent"]["active_state"]["url"], "https://api.io/v1")  # type: ignore[index]

        # explain_receipt
        rec_resp = server.handle_request(
            {"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "explain_receipt", "arguments": {"target": "url"}}}
        )
        self.assertEqual(rec_resp["result"]["structuredContent"]["node"]["value"], "https://api.io/v1")  # type: ignore[index]

        # compact_history
        for i in range(3, 8):
            server.handle_request(
                {"jsonrpc": "2.0", "id": 10 + i, "method": "tools/call", "params": {"name": "assert_belief", "arguments": {"key": "ver", "value": f"v{i}"}}}
            )
        comp_resp = server.handle_request(
            {"jsonrpc": "2.0", "id": 20, "method": "tools/call", "params": {"name": "compact_history", "arguments": {"keep_last_per_key": 1}}}
        )
        self.assertGreater(comp_resp["result"]["structuredContent"]["report"]["pruned_count"], 0)  # type: ignore[index]

    def test_mcp_error_handling_and_expression_sandbox(self) -> None:
        server = ReceiptsMCPServer()

        # Malformed JSON -> -32700 Parse error
        parse_err = server.handle_request("{bad json")
        self.assertEqual(parse_err["error"]["code"], -32700)  # type: ignore[index]

        # Unknown method -> -32601 Method not found
        meth_err = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "unknown/method"})
        self.assertEqual(meth_err["error"]["code"], -32601)  # type: ignore[index]

        # Domain error: cycle blocked returns isError=True
        server.handle_request(
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "assert_belief", "arguments": {"key": "a", "value": 1}}}
        )
        cyc_resp = server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "add_relational_rule", "arguments": {"key": "a", "parents": ["a"], "expression": "a + 1"}},
            }
        )
        self.assertTrue(cyc_resp["result"]["isError"])  # type: ignore[index]
        self.assertEqual(cyc_resp["result"]["structuredContent"]["error_type"], "CycleDetectedError")  # type: ignore[index]

        # Expression sandbox blocks unsafe attribute/import access
        with self.assertRaises(ValueError):
            compile_safe_expression("__import__('os').system('echo hi')", ["a"])
        with self.assertRaises(ValueError):
            compile_safe_expression("a.__class__.__mro__", ["a"])

    def test_mcp_serve_stdio(self) -> None:
        server = ReceiptsMCPServer()
        in_buf = io.StringIO(
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}) + "\n"
            + json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n"
            + json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "get_active_state", "arguments": {}}}) + "\n"
        )
        out_buf = io.StringIO()
        server.serve_stdio(stdin=in_buf, stdout=out_buf)
        lines = [json.loads(line) for line in out_buf.getvalue().strip().splitlines()]
        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[0]["id"], 1)
        self.assertEqual(lines[1]["result"]["structuredContent"]["active_state"], {})


class TestDemoIntegration(unittest.TestCase):
    """End-to-end verification of demo.run_demo()."""

    def test_run_demo_completes_fast_and_reports_all_metrics(self) -> None:
        t0 = time.perf_counter()
        result = run_demo()
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 5.0)
        self.assertIn("theorem2_dialogue_revision", result)
        self.assertIn("relational_cascading", result)
        self.assertIn("cycle_guard_vs_naive_sweep", result)
        self.assertIn("compaction_savings", result)
        self.assertIn("mcp_roundtrip", result)
        self.assertFalse(result["cycle_guard_vs_naive_sweep"]["naive_sweep_converged"])
        self.assertTrue(result["cycle_guard_vs_naive_sweep"]["cycle_guard_blocked"])
        self.assertTrue(result["cycle_guard_vs_naive_sweep"]["guarded_sweep_converged"])
        self.assertGreater(result["compaction_savings"]["pruned_count"], 0)
        self.assertTrue(result["compaction_savings"]["active_state_invariant"])


class TestMCPPersistenceAndSubprocess(unittest.TestCase):
    """Phase 2 tests: JSON/SQLite persistence, subprocess stdio restarts, and packaging artifacts."""

    def _run_stdio_session(
        self,
        cmd: list,
        messages: list,
        *,
        env: dict,
    ) -> list:
        stdin_payload = "".join(json.dumps(m) + "\n" for m in messages)
        proc = subprocess.run(
            cmd,
            input=stdin_payload,
            text=True,
            capture_output=True,
            env=env,
            timeout=10,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stderr: {proc.stderr}")
        lines = [line for line in proc.stdout.splitlines() if line.strip()]
        return [json.loads(line) for line in lines]

    def test_persistence_json_backend_across_restarts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            storage_file = Path(tmpdir) / "ledger.json"

            # Session 1: assert beliefs, add relational rule, revise parent
            s1 = ReceiptsMCPServer(storage_path=storage_file)
            s1.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "assert_belief", "arguments": {"key": "check_in", "value": 10}}})
            s1.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "assert_belief", "arguments": {"key": "stay_nights", "value": 3}}})
            s1.handle_request({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "add_relational_rule",
                    "arguments": {"key": "check_out", "parents": ["check_in", "stay_nights"], "expression": "check_in + stay_nights"},
                },
            })
            s1.handle_request({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "assert_belief", "arguments": {"key": "stay_nights", "value": 5}}})
            self.assertTrue(storage_file.exists())

            # Session 2: fresh server instance reloads full state, rules, history, and Cycle Guard DAG
            s2 = ReceiptsMCPServer(storage_path=storage_file)
            self.assertEqual(s2.ledger.get_active_state(), {"check_in": 10, "stay_nights": 5, "check_out": 15})

            # Relational rule still fires after restart
            s2.handle_request({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "assert_belief", "arguments": {"key": "stay_nights", "value": 7}}})
            self.assertEqual(s2.ledger.get_active_state()["check_out"], 17)

            # Cycle Guard still blocks cycle across restart
            cyc = s2.handle_request({
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "add_relational_rule",
                    "arguments": {"key": "check_in", "parents": ["check_out"], "expression": "check_out - 1"},
                },
            })
            self.assertTrue(cyc["result"]["isError"])  # type: ignore[index]
            self.assertEqual(cyc["result"]["structuredContent"]["error_type"], "CycleDetectedError")  # type: ignore[index]

            # Revert to original value restores original derived belief
            rev = s2.handle_request({"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "reinstate_belief", "arguments": {"key": "stay_nights", "value": 3}}})
            self.assertEqual(rev["result"]["structuredContent"]["active_state"], {"check_in": 10, "stay_nights": 3, "check_out": 13})  # type: ignore[index]

    def test_persistence_sqlite_backend_and_tables(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "ledger.sqlite"

            s1 = ReceiptsMCPServer(storage_path=db_file)
            self.assertEqual(s1.storage.backend, "sqlite")  # type: ignore[union-attr]
            s1.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "assert_belief", "arguments": {"key": "base", "value": "https://api.example.com/"}}})
            s1.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "assert_belief", "arguments": {"key": "ver", "value": "v1"}}})
            s1.handle_request({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "add_relational_rule",
                    "arguments": {"key": "client_url", "parents": ["base", "ver"], "operation": "concat"},
                },
            })
            s1.handle_request({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "assert_belief", "arguments": {"key": "ver", "value": "v2"}}})

            # Verify normalized SQLite tables directly
            conn = sqlite3.connect(str(db_file))
            try:
                node_count = conn.execute("SELECT COUNT(*) FROM belief_nodes").fetchone()[0]
                rule_count = conn.execute("SELECT COUNT(*) FROM relational_rules").fetchone()[0]
            finally:
                conn.close()
            self.assertEqual(node_count, 5)
            self.assertEqual(rule_count, 1)

            # Session 2 reloads SQLite DB and reverts cleanly
            s2 = ReceiptsMCPServer(storage_path=db_file)
            self.assertEqual(s2.ledger.get_active_state()["client_url"], "https://api.example.com/v2")
            s2.handle_request({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "reinstate_belief", "arguments": {"key": "ver", "value": "v1"}}})
            self.assertEqual(s2.ledger.get_active_state()["client_url"], "https://api.example.com/v1")

    def test_subprocess_stdio_persistence_and_revert_json(self) -> None:
        lab_dir = Path(__file__).resolve().parent
        script_path = lab_dir / "mcp_server.py"
        env = dict(os.environ)
        env["PYTHONPATH"] = str(lab_dir)

        with tempfile.TemporaryDirectory() as tmpdir:
            storage_path = str(Path(tmpdir) / "session.json")

            # Process 1: spawn mcp_server.py directly, assert beliefs + relational rule + revise
            out1 = self._run_stdio_session(
                [sys.executable, str(script_path), "--storage", storage_path],
                [
                    {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
                    {"jsonrpc": "2.0", "method": "notifications/initialized"},
                    {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "assert_belief", "arguments": {"key": "check_in", "value": 10}}},
                    {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "assert_belief", "arguments": {"key": "stay_nights", "value": 3}}},
                    {
                        "jsonrpc": "2.0",
                        "id": 4,
                        "method": "tools/call",
                        "params": {
                            "name": "add_relational_rule",
                            "arguments": {"key": "check_out", "parents": ["check_in", "stay_nights"], "expression": "check_in + stay_nights"},
                        },
                    },
                    {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "assert_belief", "arguments": {"key": "stay_nights", "value": 6}}},
                ],
                env=env,
            )
            self.assertEqual(len(out1), 5)
            self.assertEqual(out1[-1]["result"]["structuredContent"]["active_state"], {"check_in": 10, "stay_nights": 6, "check_out": 16})

            # Process 2: restart via `python3 -m mcp_server --storage ...`, verify state, fire rule, and reinstate revert!
            out2 = self._run_stdio_session(
                [sys.executable, "-m", "mcp_server", "--storage", storage_path],
                [
                    {"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": "get_active_state", "arguments": {"include_metadata": True}}},
                    {"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": "assert_belief", "arguments": {"key": "stay_nights", "value": 8}}},
                    {"jsonrpc": "2.0", "id": 12, "method": "tools/call", "params": {"name": "reinstate_belief", "arguments": {"key": "stay_nights", "value": 3}}},
                    {"jsonrpc": "2.0", "id": 13, "method": "tools/call", "params": {"name": "explain_receipt", "arguments": {"target": "check_out"}}},
                    {"jsonrpc": "2.0", "id": 14, "method": "tools/call", "params": {"name": "compact_history", "arguments": {"keep_last_per_key": 1}}},
                ],
                env=env,
            )
            self.assertEqual(len(out2), 5)
            # Active state survived process restart
            self.assertEqual(out2[0]["result"]["structuredContent"]["active_state"], {"check_in": 10, "stay_nights": 6, "check_out": 16})
            # Persisted relational rule fired on new revision
            self.assertEqual(out2[1]["result"]["structuredContent"]["active_state"]["check_out"], 18)
            # Reinstate cleanly reverted to original value & derived node across restart
            self.assertEqual(out2[2]["result"]["structuredContent"]["active_state"], {"check_in": 10, "stay_nights": 3, "check_out": 13})
            # Provenance receipt intact
            self.assertEqual(out2[3]["result"]["structuredContent"]["node"]["value"], 13)
            self.assertEqual(len(out2[3]["result"]["structuredContent"]["provenance"]), 2)
            # Compaction succeeded and persisted
            self.assertGreaterEqual(out2[4]["result"]["structuredContent"]["report"]["pruned_count"], 1)

    def test_subprocess_stdio_persistence_sqlite_retract_restore(self) -> None:
        lab_dir = Path(__file__).resolve().parent
        script_path = lab_dir / "mcp_server.py"
        env = dict(os.environ)

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(Path(tmpdir) / "session.sqlite")

            # Process 1: assert date + retract rule + revise date (retracting derived seat)
            out1 = self._run_stdio_session(
                [sys.executable, str(script_path), "--storage", db_path],
                [
                    {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "assert_belief", "arguments": {"key": "date", "value": "Oct-10", "pinned": True}}},
                    {
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "tools/call",
                        "params": {
                            "name": "add_relational_rule",
                            "arguments": {"key": "flight_hold", "parents": ["date"], "expression": "f'HOLD-{date}'", "policy": "retract"},
                        },
                    },
                    {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "assert_belief", "arguments": {"key": "date", "value": "Oct-14"}}},
                ],
                env=env,
            )
            self.assertEqual(out1[1]["result"]["structuredContent"]["active_state"]["flight_hold"], "HOLD-Oct-10")
            self.assertNotIn("flight_hold", out1[2]["result"]["structuredContent"]["active_state"])

            # Process 2: restart against SQLite DB and reinstate Oct-10 -> restores retracted flight_hold!
            out2 = self._run_stdio_session(
                [sys.executable, str(script_path), "--storage", db_path],
                [
                    {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "reinstate_belief", "arguments": {"key": "date", "value": "Oct-10"}}},
                ],
                env=env,
            )
            self.assertEqual(out2[0]["result"]["structuredContent"]["active_state"], {"date": "Oct-10", "flight_hold": "HOLD-Oct-10"})

    def test_pyproject_and_mcp_config_example_valid(self) -> None:
        lab_dir = Path(__file__).resolve().parent
        pyproject_text = (lab_dir / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn('name = "receipts-ledger-mcp"', pyproject_text)
        self.assertIn('license = "MIT"', pyproject_text)
        self.assertNotIn("license = {", pyproject_text)
        self.assertIn('packages = ["receipts_mcp"]', pyproject_text)
        self.assertNotIn("py-modules", pyproject_text)
        self.assertIn('receipts-mcp = "receipts_mcp.mcp_server:main"', pyproject_text)

        cfg = json.loads((lab_dir / "mcp_config.example.json").read_text(encoding="utf-8"))
        self.assertIn("mcpServers", cfg)
        entry = cfg["mcpServers"]["receipts-ledger"]
        self.assertEqual(entry["command"], "receipts-mcp")
        self.assertIn("--storage", entry["args"])

    def test_receipts_mcp_namespace_and_shims_identical(self) -> None:
        import receipts_mcp
        import receipts_mcp.ledger as pkg_ledger
        import receipts_mcp.mcp_server as pkg_mcp

        self.assertIs(ReceiptsLedger, receipts_mcp.ReceiptsLedger)
        self.assertIs(ReceiptsLedger, pkg_ledger.ReceiptsLedger)
        self.assertIs(ReceiptsMCPServer, receipts_mcp.ReceiptsMCPServer)
        self.assertIs(ReceiptsMCPServer, pkg_mcp.ReceiptsMCPServer)
        self.assertIs(CycleDetectedError, receipts_mcp.CycleDetectedError)
        self.assertIs(BeliefNotFoundError, receipts_mcp.BeliefNotFoundError)
        self.assertEqual(receipts_mcp.__version__, ReceiptsMCPServer.SERVER_VERSION)


if __name__ == "__main__":
    unittest.main()
