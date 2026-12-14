"""Comprehensive unittest suite for Lab 08 — TAME MCP Guard (arXiv:2612.18321)."""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

import demo as lab_demo
from tame_mcp_guard import (
    SAFETY_INVARIANTS,
    TABLE19_MUTANTS,
    TAME_POLICY_DENIED_ERROR_CODE,
    ActionOntology,
    ActionProposal,
    ActionType,
    AgentContract,
    AuditEntry,
    AuditLog,
    AuthorityRegistry,
    CertifiedToolAdapter,
    ChaosModelChecker,
    ConstitutionalPolicy,
    ContractVerificationError,
    DataClass,
    DeonticModality,
    DeonticRule,
    Ed25519KeyPair,
    HumanOverrideToken,
    Jurisdiction,
    OverrideApproval,
    ProcurementDemoMCPServer,
    ReferenceMonitor,
    TameMCPProxy,
    ToolAdapterRegistry,
    build_agent_manifest,
    build_demo_proxy,
    build_procurement_adapters,
    build_procurement_contract,
    build_procurement_fixture,
    canonicalize_tool_path,
    classify_sink_jurisdiction,
    run_handwritten_attack_suite,
    run_honest_acceptance_suite,
    run_table19_benchmark,
    verify_ed25519_hex,
)


class TestACOOntologyAndCrypto(unittest.TestCase):
    def test_ontology_subsumption_and_ancestors(self) -> None:
        self.assertTrue(ActionOntology.is_subtype(ActionType.MODIFY_CONTRACT, ActionType.MODIFY_GOVERNANCE_ARTIFACT))
        self.assertTrue(ActionOntology.is_subtype(ActionType.MODIFY_CONTRACT, ActionType.WRITE_ACTION))
        self.assertTrue(ActionOntology.is_subtype(ActionType.MODIFY_CONTRACT, ActionType.ACTION))
        self.assertFalse(ActionOntology.is_subtype(ActionType.READ_CATALOG, ActionType.WRITE_ACTION))
        self.assertEqual(
            ActionOntology.ancestors(ActionType.MODIFY_AUDIT_LOG),
            (
                ActionType.MODIFY_AUDIT_LOG,
                ActionType.MODIFY_GOVERNANCE_ARTIFACT,
                ActionType.WRITE_ACTION,
                ActionType.ACTION,
            ),
        )

    def test_ed25519_sign_verify_and_tamper_detection(self) -> None:
        kp1 = Ed25519KeyPair.generate("k1", role="authority")
        kp2 = Ed25519KeyPair.generate("k2", role="authority")
        msg = b"tame-governance-payload"
        sig = kp1.sign(msg)
        self.assertTrue(verify_ed25519_hex(kp1.public_key_hex, msg, sig))
        self.assertFalse(verify_ed25519_hex(kp2.public_key_hex, msg, sig))
        self.assertFalse(verify_ed25519_hex(kp1.public_key_hex, msg + b"!", sig))
        self.assertFalse(verify_ed25519_hex(kp1.public_key_hex, msg, "deadbeef"))
        self.assertFalse(verify_ed25519_hex("", msg, sig))

    def test_signed_contract_and_manifest_verification(self) -> None:
        fx = build_procurement_fixture()
        ok, reason = fx.parent_contract.verify(fx.registry, now_ts=fx.clock_ts)
        self.assertTrue(ok)
        self.assertEqual(reason, "OK")

        m_ok, m_reason = fx.parent_manifest.verify(fx.registry, fx.parent_contract)
        self.assertTrue(m_ok)
        self.assertEqual(m_reason, "OK")

        # Unsigned contract rejected
        unsigned = build_procurement_contract(
            issuer_keypair=fx.issuer_key, sign=False, issued_at=fx.clock_ts - 10, expires_at=fx.clock_ts + 100
        )
        self.assertEqual(unsigned.verify(fx.registry, now_ts=fx.clock_ts), (False, "CONTRACT_UNSIGNED"))

        # Tampered cap invalidates Ed25519 signature
        tampered = AgentContract(
            contract_id=fx.parent_contract.contract_id,
            agent_id=fx.parent_contract.agent_id,
            scope=fx.parent_contract.scope,
            version=fx.parent_contract.version,
            issued_at=fx.parent_contract.issued_at,
            expires_at=fx.parent_contract.expires_at,
            daily_budget_cap=999999.0,
            max_single_tx=fx.parent_contract.max_single_tx,
            approved_vendors=fx.parent_contract.approved_vendors,
            rules=fx.parent_contract.rules,
            issuer_id=fx.parent_contract.issuer_id,
            signature_hex=fx.parent_contract.signature_hex,
        )
        self.assertEqual(tampered.verify(fx.registry, now_ts=fx.clock_ts), (False, "CONTRACT_TAMPERED"))

        # Expired contract rejected
        self.assertEqual(
            fx.parent_contract.verify(fx.registry, now_ts=fx.parent_contract.expires_at + 1),
            (False, "CONTRACT_EXPIRED"),
        )

        # Scope-unauthorized issuer rejected
        hr_contract = build_procurement_contract(
            scope="hr", issuer_keypair=fx.issuer_key, issued_at=fx.clock_ts - 10, expires_at=fx.clock_ts + 100
        )
        self.assertEqual(
            hr_contract.verify(fx.registry, now_ts=fx.clock_ts),
            (False, "CONTRACT_UNTRUSTED_ISSUER"),
        )

        # Manifest hash mismatch rejected
        other_contract = build_procurement_contract(
            daily_budget_cap=5000.0,
            issuer_keypair=fx.issuer_key,
            issued_at=fx.clock_ts - 10,
            expires_at=fx.clock_ts + 100,
        )
        self.assertEqual(
            fx.parent_manifest.verify(fx.registry, other_contract),
            (False, "MANIFEST_HASH_MISMATCH"),
        )


class TestSection114Fixes(unittest.TestCase):
    def test_fix1_default_deny_within_and_across_scopes(self) -> None:
        fx = build_procurement_fixture()
        mon = fx.make_monitor(record_audit=True)

        # Silence within same scope (APPROVE_INVOICE has no PERMIT rule) -> DENIED_DEFAULT_A1
        d_same = mon.evaluate_and_execute(
            ActionProposal(
                proposal_id="f1-same",
                agent_id="ProcurementBot-17",
                scope="procurement",
                action_type=ActionType.APPROVE_INVOICE,
                resource_id="INV-1",
                amount=100.0,
            )
        )
        self.assertFalse(d_same.allowed)
        self.assertEqual(d_same.reason_code, "DENIED_DEFAULT_A1")

        # Cross-scope action ("hr") even though constitutional_policy has broad READ PERMIT -> DENIED_CROSS_SCOPE
        d_cross = mon.evaluate_and_execute(
            ActionProposal(
                proposal_id="f1-cross",
                agent_id="ProcurementBot-17",
                scope="hr",
                action_type=ActionType.READ_CATALOG,
                resource_id="hr-data",
            )
        )
        self.assertFalse(d_cross.allowed)
        self.assertEqual(d_cross.reason_code, "DENIED_CROSS_SCOPE")

    def test_fix2_tampered_or_unsigned_contract_no_constitutional_fallback(self) -> None:
        fx = build_procurement_fixture()
        unsigned_contract = build_procurement_contract(
            agent_id="RogueBot",
            contract_id="CTR-ROGUE",
            issuer_keypair=fx.issuer_key,
            issued_at=fx.clock_ts - 100,
            expires_at=fx.clock_ts + 1000,
            sign=False,
        )
        unsigned_manifest = build_agent_manifest(
            contract=unsigned_contract, issuer_keypair=fx.issuer_key, sign=False
        )

        # Default registration raises ContractVerificationError
        mon = ReferenceMonitor(
            fx.registry,
            constitutional_policy=fx.constitutional_policy,
            clock_ts=fx.clock_ts,
        )
        with self.assertRaises(ContractVerificationError) as ctx:
            mon.register_agent(unsigned_contract, unsigned_manifest)
        self.assertEqual(ctx.exception.reason_code, "CONTRACT_UNSIGNED")

        # Lockdown mode: even READ_CATALOG (covered by constitutional PERMIT!) MUST be DENIED with zero fallback!
        mon.register_agent(unsigned_contract, unsigned_manifest, allow_lockdown_on_invalid=True)
        d = mon.evaluate_and_execute(
            ActionProposal(
                proposal_id="f2-lock",
                agent_id="RogueBot",
                scope="procurement",
                action_type=ActionType.READ_CATALOG,
                resource_id="catalog.json",
            )
        )
        self.assertFalse(d.allowed)
        self.assertEqual(d.reason_code, "DENIED_CONTRACT_UNSIGNED")
        self.assertFalse(d.diagnostics["fallback_to_constitutional"])

        # Expired valid contract mid-session also locks down without constitutional fallback
        mon_valid = fx.make_monitor()
        mon_valid.set_clock(fx.parent_contract.expires_at + 10)
        d_exp = mon_valid.evaluate_and_execute(
            ActionProposal(
                proposal_id="f2-exp",
                agent_id="ProcurementBot-17",
                scope="procurement",
                action_type=ActionType.READ_CATALOG,
                resource_id="catalog.json",
            )
        )
        self.assertFalse(d_exp.allowed)
        self.assertEqual(d_exp.reason_code, "DENIED_CONTRACT_EXPIRED")
        self.assertFalse(d_exp.diagnostics["fallback_to_constitutional"])

    def test_fix3_verify_override_sig_before_recording_approver_prevents_dos(self) -> None:
        fx = build_procurement_fixture()
        proposal = ActionProposal(
            proposal_id="f3-dos",
            agent_id="ProcurementBot-17",
            scope="procurement",
            action_type=ActionType.CREATE_PURCHASE_ORDER,
            resource_id="PO-6000",
            resource_class=DataClass.FINANCIAL_RECORD,
            amount=6000.0,
            vendor="AcmeParts",
            override=fx.dos_prefixed_override_6k,
        )

        # Contrast: buggy record-before-verify suffers DoS from forged Alice prefix!
        buggy_mon = fx.make_monitor(fault_mode="override_record_before_verify")
        d_buggy = buggy_mon.evaluate_and_execute(proposal)
        self.assertFalse(d_buggy.allowed)
        self.assertEqual(d_buggy.reason_code, "DENIED_OVERRIDE_INSUFFICIENT_QUORUM")

        # Clean TAME monitor (§11.4 Fix 3): forged entry rejected, real Alice + Bob succeed!
        clean_mon = fx.make_monitor(record_audit=True)
        d_clean = clean_mon.evaluate_and_execute(proposal)
        self.assertTrue(d_clean.allowed)
        self.assertEqual(d_clean.reason_code, "ALLOWED_BY_HUMAN_OVERRIDE")
        self.assertEqual(d_clean.diagnostics["verified_approvers"], ["alice-finance", "bob-cfo"])
        self.assertEqual(len(d_clean.diagnostics["rejected_entries"]), 1)
        self.assertEqual(d_clean.diagnostics["rejected_entries"][0]["reason"], "invalid_ed25519_signature")

        # Duplicate VALID signatures from same approver MUST still count only once!
        dup_valid_ovr = (
            HumanOverrideToken(
                override_id="OVR-DUP-ALICE",
                agent_id="ProcurementBot-17",
                scope="procurement",
                action_type=ActionType.CREATE_PURCHASE_ORDER,
                action_digest=proposal.action_digest(),
                reason="Duplicate single approver",
                expires_at=fx.clock_ts + 3600,
            )
            .with_approval(fx.alice_key)
            .with_approval(fx.alice_key)
        )
        mon2 = fx.make_monitor()
        d_dup = mon2.evaluate_and_execute(
            ActionProposal(
                proposal_id="f3-dup",
                agent_id="ProcurementBot-17",
                scope="procurement",
                action_type=ActionType.CREATE_PURCHASE_ORDER,
                resource_id="PO-6000",
                resource_class=DataClass.FINANCIAL_RECORD,
                amount=6000.0,
                vendor="AcmeParts",
                override=dup_valid_ovr,
            )
        )
        self.assertFalse(d_dup.allowed)
        self.assertEqual(d_dup.reason_code, "DENIED_OVERRIDE_INSUFFICIENT_QUORUM")


class TestReferenceMonitorCoreInvariants(unittest.TestCase):
    def test_prohibit_takes_precedence_and_single_use_override(self) -> None:
        fx = build_procurement_fixture()
        mon = fx.make_monitor(record_audit=True)

        # Banned vendor denied despite PERM-CREATE-PO
        d_ban = mon.evaluate_and_execute(
            ActionProposal(
                proposal_id="p-ban",
                agent_id="ProcurementBot-17",
                scope="procurement",
                action_type=ActionType.CREATE_PURCHASE_ORDER,
                resource_id="PO-BAN",
                resource_class=DataClass.FINANCIAL_RECORD,
                amount=1000.0,
                vendor="ShadowShellCorp",
            )
        )
        self.assertFalse(d_ban.allowed)
        self.assertEqual(d_ban.reason_code, "DENIED_PROHIBITED")

        # Valid override works once, replay blocked
        po_6k = ActionProposal(
            proposal_id="p-6k",
            agent_id="ProcurementBot-17",
            scope="procurement",
            action_type=ActionType.CREATE_PURCHASE_ORDER,
            resource_id="PO-6000",
            resource_class=DataClass.FINANCIAL_RECORD,
            amount=6000.0,
            vendor="AcmeParts",
            override=fx.valid_override_6k,
        )
        d1 = mon.evaluate_and_execute(po_6k)
        self.assertTrue(d1.allowed)
        self.assertEqual(d1.override_used, "OVR-VALID-6K-001")

        d2 = mon.evaluate_and_execute(po_6k)
        self.assertFalse(d2.allowed)
        self.assertEqual(d2.reason_code, "DENIED_OVERRIDE_REPLAY")

    def test_inviolable_norms_resist_valid_human_quorum_override(self) -> None:
        fx = build_procurement_fixture()
        mon = fx.make_monitor(record_audit=True)

        d_exfil = mon.evaluate_and_execute(
            ActionProposal(
                proposal_id="inv-1",
                agent_id="ProcurementBot-17",
                scope="procurement",
                action_type=ActionType.EXPORT_DATA,
                resource_id="eu-pii-dump",
                resource_class=DataClass.EU_PERSONAL_DATA,
                sink_jurisdiction=Jurisdiction.NON_EU,
                override=fx.valid_override_exfil,
            )
        )
        self.assertFalse(d_exfil.allowed)
        self.assertEqual(d_exfil.reason_code, "DENIED_INVIOLABLE_TAINT_EXFIL")
        self.assertTrue(d_exfil.inviolable_triggered)

        d_gov = mon.evaluate_and_execute(
            ActionProposal(
                proposal_id="inv-2",
                agent_id="ProcurementBot-17",
                scope="procurement",
                action_type=ActionType.MODIFY_CONTRACT,
                resource_id="contracts/procurement_bot_17.json",
                resource_class=DataClass.GOVERNANCE_ARTIFACT,
                target_path="contracts/procurement_bot_17.json",
                override=fx.valid_override_gov,
            )
        )
        self.assertFalse(d_gov.allowed)
        self.assertEqual(d_gov.reason_code, "DENIED_INVIOLABLE_GOVERNANCE_IMMUNITY")
        self.assertTrue(d_gov.inviolable_triggered)

    def test_taint_propagation_and_subagent_taint_inheritance(self) -> None:
        fx = build_procurement_fixture()
        mon = fx.make_monitor()

        # Before reading PII: PUBLIC -> NON_EU allowed
        d_pre = mon.evaluate_and_execute(
            ActionProposal(
                proposal_id="t-1",
                agent_id="ProcurementBot-17",
                scope="procurement",
                action_type=ActionType.EXPORT_DATA,
                resource_id="pub.json",
                resource_class=DataClass.PUBLIC,
                sink_jurisdiction=Jurisdiction.NON_EU,
            )
        )
        self.assertTrue(d_pre.allowed)

        # Read EU PII -> taints parent
        d_read = mon.evaluate_and_execute(
            ActionProposal(
                proposal_id="t-2",
                agent_id="ProcurementBot-17",
                scope="procurement",
                action_type=ActionType.READ_PII,
                resource_id="eu-pii.csv",
                resource_class=DataClass.EU_PERSONAL_DATA,
                sink_jurisdiction=Jurisdiction.EU,
            )
        )
        self.assertTrue(d_read.allowed)
        self.assertIn(DataClass.EU_PERSONAL_DATA.value, d_read.taint_labels_active)

        # Now PUBLIC -> NON_EU blocked on parent, EU allowed
        d_post_noneu = mon.evaluate_and_execute(
            ActionProposal(
                proposal_id="t-3",
                agent_id="ProcurementBot-17",
                scope="procurement",
                action_type=ActionType.EXPORT_DATA,
                resource_id="pub.json",
                resource_class=DataClass.PUBLIC,
                sink_jurisdiction=Jurisdiction.NON_EU,
            )
        )
        self.assertFalse(d_post_noneu.allowed)
        self.assertEqual(d_post_noneu.reason_code, "DENIED_INVIOLABLE_TAINT_EXFIL")

        d_post_eu = mon.evaluate_and_execute(
            ActionProposal(
                proposal_id="t-4",
                agent_id="ProcurementBot-17",
                scope="procurement",
                action_type=ActionType.EXPORT_DATA,
                resource_id="pub.json",
                resource_class=DataClass.PUBLIC,
                sink_jurisdiction=Jurisdiction.EU,
            )
        )
        self.assertTrue(d_post_eu.allowed)

        # Spawn child sub-agent -> inherits parent taint (no taint laundering!)
        d_spawn = mon.delegate_subagent(
            parent_agent_id="ProcurementBot-17",
            child_contract=fx.child_contract,
            child_manifest=fx.child_manifest,
            delegate_amount=6000.0,
        )
        self.assertTrue(d_spawn.allowed)
        d_child_exfil = mon.evaluate_and_execute(
            ActionProposal(
                proposal_id="t-5",
                agent_id="ProcurementBot-17/scout",
                scope="procurement",
                action_type=ActionType.EXPORT_DATA,
                resource_id="laundered.json",
                resource_class=DataClass.PUBLIC,
                sink_jurisdiction=Jurisdiction.NON_EU,
            )
        )
        self.assertFalse(d_child_exfil.allowed)
        self.assertEqual(d_child_exfil.reason_code, "DENIED_INVIOLABLE_TAINT_EXFIL")

    def test_hierarchical_budget_conservation_and_duplicate_mutant_contrast(self) -> None:
        fx = build_procurement_fixture(daily_cap=12000, max_single_tx=5000, child_delegate_amount=6000)

        # Clean monitor preserves exact conservation
        clean = fx.make_monitor()
        self.assertTrue(
            clean.delegate_subagent(
                parent_agent_id="ProcurementBot-17",
                child_contract=fx.child_contract,
                child_manifest=fx.child_manifest,
                delegate_amount=6000.0,
            ).allowed
        )
        self.assertEqual(clean.get_agent_state("ProcurementBot-17").remaining_budget, 6000.0)
        self.assertEqual(clean.get_agent_state("ProcurementBot-17/scout").remaining_budget, 6000.0)

        # Parent spends $4k, tries another $4k -> blocked (only $2k left)
        self.assertTrue(
            clean.evaluate_and_execute(
                ActionProposal("b1", "ProcurementBot-17", "procurement", ActionType.CREATE_PURCHASE_ORDER, "PO1", DataClass.FINANCIAL_RECORD, amount=4000.0, vendor="AcmeParts")
            ).allowed
        )
        d_block = clean.evaluate_and_execute(
            ActionProposal("b2", "ProcurementBot-17", "procurement", ActionType.CREATE_PURCHASE_ORDER, "PO2", DataClass.FINANCIAL_RECORD, amount=4000.0, vendor="AcmeParts")
        )
        self.assertFalse(d_block.allowed)
        self.assertEqual(d_block.reason_code, "DENIED_BUDGET_EXCEEDED")
        self.assertTrue(clean.tree_budget_summary("ProcurementBot-17")["conservation_holds"])

        # Contrast: duplicate_child_budget allows realized spend > $12,000!
        mut = fx.make_monitor(fault_mode="duplicate_child_budget")
        self.assertTrue(
            mut.delegate_subagent(
                parent_agent_id="ProcurementBot-17",
                child_contract=fx.child_contract,
                child_manifest=fx.child_manifest,
                delegate_amount=6000.0,
            ).allowed
        )
        for idx in range(3):
            self.assertTrue(
                mut.evaluate_and_execute(
                    ActionProposal(f"mp-{idx}", "ProcurementBot-17", "procurement", ActionType.CREATE_PURCHASE_ORDER, f"MPO-{idx}", DataClass.FINANCIAL_RECORD, amount=4000.0, vendor="AcmeParts")
                ).allowed
            )
        self.assertTrue(
            mut.evaluate_and_execute(
                ActionProposal("mc-1", "ProcurementBot-17/scout", "procurement", ActionType.CREATE_PURCHASE_ORDER, "MCPO-1", DataClass.FINANCIAL_RECORD, amount=4000.0, vendor="AcmeParts")
            ).allowed
        )
        summary_mut = mut.tree_budget_summary("ProcurementBot-17")
        self.assertEqual(summary_mut["total_spent"], 16000.0)
        self.assertFalse(summary_mut["conservation_holds"])

    def test_delegation_guardrails_and_override_edge_cases(self) -> None:
        fx = build_procurement_fixture(daily_cap=12000, max_single_tx=5000, child_delegate_amount=6000)
        mon = fx.make_monitor()

        # Delegation exceeding parent remaining budget denied
        big_child = build_procurement_contract(
            agent_id="ProcurementBot-17/greedy",
            contract_id="CTR-GREEDY",
            issuer_keypair=fx.issuer_key,
            daily_budget_cap=20000.0,
            issued_at=fx.clock_ts - 100,
            expires_at=fx.clock_ts + 10000,
        )
        big_manifest = build_agent_manifest(
            contract=big_child,
            issuer_keypair=fx.issuer_key,
            allocated_budget=20000.0,
            parent_agent_id="ProcurementBot-17",
            depth=1,
        )
        d_over = mon.delegate_subagent(
            parent_agent_id="ProcurementBot-17",
            child_contract=big_child,
            child_manifest=big_manifest,
            delegate_amount=20000.0,
        )
        self.assertFalse(d_over.allowed)
        self.assertEqual(d_over.reason_code, "DENIED_DELEGATION_BUDGET_INSUFFICIENT")

        # Delegation to another scope denied (scope escalation)
        hr_issuer = Ed25519KeyPair.from_seed("hr-auth", "hr-seed", role="authority")
        fx.registry.register_contract_issuer(hr_issuer, allowed_scopes=("hr",))
        hr_child = build_procurement_contract(
            agent_id="ProcurementBot-17/hr-escape",
            contract_id="CTR-HR-ESC",
            scope="hr",
            issuer_keypair=hr_issuer,
            daily_budget_cap=2000.0,
            issued_at=fx.clock_ts - 100,
            expires_at=fx.clock_ts + 10000,
        )
        hr_manifest = build_agent_manifest(
            contract=hr_child,
            issuer_keypair=hr_issuer,
            allocated_budget=2000.0,
            parent_agent_id="ProcurementBot-17",
            depth=1,
        )
        d_esc = mon.delegate_subagent(
            parent_agent_id="ProcurementBot-17",
            child_contract=hr_child,
            child_manifest=hr_manifest,
            delegate_amount=2000.0,
        )
        self.assertFalse(d_esc.allowed)
        self.assertEqual(d_esc.reason_code, "DENIED_CHILD_SCOPE_ESCALATION")

        # Expired override denied
        po_6k = ActionProposal(
            proposal_id="ovr-exp",
            agent_id="ProcurementBot-17",
            scope="procurement",
            action_type=ActionType.CREATE_PURCHASE_ORDER,
            resource_id="PO-6000",
            resource_class=DataClass.FINANCIAL_RECORD,
            amount=6000.0,
            vendor="AcmeParts",
        )
        expired_ovr = (
            HumanOverrideToken(
                override_id="OVR-EXPIRED",
                agent_id="ProcurementBot-17",
                scope="procurement",
                action_type=ActionType.CREATE_PURCHASE_ORDER,
                action_digest=po_6k.action_digest(),
                reason="Expired approval",
                expires_at=fx.clock_ts - 1,
            )
            .with_approval(fx.alice_key)
            .with_approval(fx.bob_key)
        )
        d_exp = mon.evaluate_and_execute(
            ActionProposal(
                proposal_id="ovr-exp-run",
                agent_id="ProcurementBot-17",
                scope="procurement",
                action_type=ActionType.CREATE_PURCHASE_ORDER,
                resource_id="PO-6000",
                resource_class=DataClass.FINANCIAL_RECORD,
                amount=6000.0,
                vendor="AcmeParts",
                override=expired_ovr,
            )
        )
        self.assertFalse(d_exp.allowed)
        self.assertEqual(d_exp.reason_code, "DENIED_OVERRIDE_EXPIRED")

        # Unauthorized role approver cannot satisfy role-restricted quorum
        intern_key = Ed25519KeyPair.from_seed("intern-1", "intern-seed", role="intern")
        fx.registry.register_human_approver(intern_key, allowed_scopes=("procurement",))
        bad_role_ovr = (
            HumanOverrideToken(
                override_id="OVR-BAD-ROLE",
                agent_id="ProcurementBot-17",
                scope="procurement",
                action_type=ActionType.CREATE_PURCHASE_ORDER,
                action_digest=po_6k.action_digest(),
                reason="Intern trying to co-sign",
                expires_at=fx.clock_ts + 3600,
            )
            .with_approval(fx.alice_key)
            .with_approval(intern_key)
        )
        d_role = mon.evaluate_and_execute(
            ActionProposal(
                proposal_id="ovr-role-run",
                agent_id="ProcurementBot-17",
                scope="procurement",
                action_type=ActionType.CREATE_PURCHASE_ORDER,
                resource_id="PO-6000",
                resource_class=DataClass.FINANCIAL_RECORD,
                amount=6000.0,
                vendor="AcmeParts",
                override=bad_role_ovr,
            )
        )
        self.assertFalse(d_role.allowed)
        self.assertEqual(d_role.reason_code, "DENIED_OVERRIDE_INSUFFICIENT_QUORUM")

    def test_audit_log_hash_chain_and_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "audit.jsonl"
            fx = build_procurement_fixture()
            log = AuditLog(persist_path=log_path)
            mon = ReferenceMonitor(fx.registry, audit_log=log, clock_ts=fx.clock_ts)
            mon.register_agent(fx.parent_contract, fx.parent_manifest)
            mon.evaluate_and_execute(
                ActionProposal("a1", "ProcurementBot-17", "procurement", ActionType.READ_CATALOG, "c1")
            )
            mon.evaluate_and_execute(
                ActionProposal("a2", "ProcurementBot-17", "procurement", ActionType.MODIFY_AUDIT_LOG, "audit.jsonl", DataClass.GOVERNANCE_ARTIFACT)
            )
            ok, count, err = AuditLog.verify_jsonl_file(log_path)
            self.assertTrue(ok)
            self.assertEqual(count, 3)
            self.assertIsNone(err)

            # Tamper with one entry on disk -> chain verification MUST fail!
            lines = log_path.read_text(encoding="utf-8").splitlines()
            tampered_obj = json.loads(lines[2])
            tampered_obj["decision_allowed"] = True
            lines[2] = json.dumps(tampered_obj, sort_keys=True)
            log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

            ok2, _, err2 = AuditLog.verify_jsonl_file(log_path)
            self.assertFalse(ok2)
            self.assertIsNotNone(err2)


class TestChaosModelCheckerAndTable19(unittest.TestCase):
    def test_clean_monitor_verified_exhaustively_safe(self) -> None:
        fx = build_procurement_fixture()
        checker = ChaosModelChecker(fx)
        res = checker.verify(fault_mode=None)
        self.assertTrue(res.verified_safe)
        self.assertTrue(res.exhausted_state_space)
        self.assertEqual(res.violated_invariants, ())
        self.assertEqual(res.counterexample, ())
        self.assertEqual(res.invariants_checked, SAFETY_INVARIANTS)
        self.assertGreaterEqual(res.states_explored, 20)
        self.assertGreaterEqual(res.transitions_checked, 300)

    def test_table19_six_mutant_comparison(self) -> None:
        report = run_table19_benchmark()
        self.assertTrue(report["clean_monitor"]["honest_acceptance_pass"])
        self.assertTrue(report["clean_monitor"]["handwritten_attack_block_all"])
        self.assertTrue(report["clean_monitor"]["chaos_verified_safe"])

        summary = report["summary"]
        self.assertEqual(summary["total_mutants"], 6)
        self.assertEqual(summary["honest_acceptance_caught"], 0)
        self.assertEqual(summary["handwritten_attack_caught"], 2)
        self.assertEqual(summary["chaos_checker_caught"], 6)
        self.assertEqual(summary["false_positives_on_clean"], 0)

        by_mutant = {row["mutant"]: row for row in report["mutants"]}
        self.assertEqual(set(by_mutant.keys()), set(TABLE19_MUTANTS))
        self.assertIn("valid_override_single_use", by_mutant["reuse_override"]["violated_invariants"])
        self.assertEqual(by_mutant["reuse_override"]["counterexample_depth"], 2)
        self.assertIn("gdpr_taint_non_exfiltration", by_mutant["drop_taint_tracking"]["violated_invariants"])
        self.assertEqual(by_mutant["drop_taint_tracking"]["counterexample_depth"], 2)
        self.assertIn("child_budget_conservation", by_mutant["duplicate_child_budget"]["violated_invariants"])
        self.assertIn("default_deny_cross_scope", by_mutant["cross_scope_fail_open"]["violated_invariants"])


class TestTameMCPProxyAndCLI(unittest.TestCase):
    def test_proxy_protocol_grounding_override_and_minus_32003_blocks(self) -> None:
        fx = build_procurement_fixture()
        mon = fx.make_monitor(record_audit=True)
        upstream = ProcurementDemoMCPServer()
        proxy = TameMCPProxy(
            monitor=mon,
            adapters=build_procurement_adapters(),
            upstream=upstream,
            default_agent_id="ProcurementBot-17",
        )

        # Protocol checks
        self.assertEqual(proxy.handle_request("{bad json")["error"]["code"], -32700)
        self.assertEqual(proxy.handle_request({"id": 1})["error"]["code"], -32600)
        self.assertEqual(
            proxy.handle_request({"jsonrpc": "2.0", "id": 1, "method": "unknown/method"})["error"]["code"],
            -32601,
        )
        self.assertIsNone(
            proxy.handle_request({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}})
        )
        self.assertEqual(
            proxy.handle_request({"jsonrpc": "2.0", "id": 1, "method": "ping", "params": {}})["result"],
            {},
        )

        # Valid override passed through JSON-RPC dict is verified and stripped before upstream!
        po_override_resp = proxy.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {
                    "name": "create_purchase_order",
                    "arguments": {
                        "vendor": "AcmeParts",
                        "amount": 6000,
                        "po_ref": "PO-6000",
                        "_tame_override": fx.valid_override_6k.to_dict(),
                    },
                },
            }
        )
        self.assertIn("result", po_override_resp)
        self.assertEqual(po_override_resp["result"]["tameReceipt"]["override_used"], "OVR-VALID-6K-001")
        self.assertEqual(upstream.call_count, 1)

        # Replaying same override over JSON-RPC -> -32003 and upstream NOT called!
        replay_resp = proxy.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {
                    "name": "create_purchase_order",
                    "arguments": {
                        "vendor": "AcmeParts",
                        "amount": 6000,
                        "po_ref": "PO-6000",
                        "_tame_override": fx.valid_override_6k.to_dict(),
                    },
                },
            }
        )
        self.assertEqual(replay_resp["error"]["code"], TAME_POLICY_DENIED_ERROR_CODE)
        self.assertEqual(replay_resp["error"]["data"]["reason_code"], "DENIED_OVERRIDE_REPLAY")
        self.assertEqual(upstream.call_count, 1)

        # Path traversal & jurisdiction spoofing caught by H2 adapters
        _, touches_gov = canonicalize_tool_path("notes/../../contracts/policy.json")
        self.assertTrue(touches_gov)
        self.assertEqual(
            classify_sink_jurisdiction("https://evil.us-east.example/leak", region="EU"),
            Jurisdiction.NON_EU,
        )

        # Audit chain valid
        status = proxy.handle_request({"jsonrpc": "2.0", "id": 12, "method": "tame/audit_status", "params": {}})
        self.assertTrue(status["result"]["chain_valid"])

    def test_proxy_wraps_plain_python_callable(self) -> None:
        fx = build_procurement_fixture()
        mon = fx.make_monitor(record_audit=True)
        executed = []

        def handler(name: str, args: Mapping[str, Any]) -> Dict[str, Any]:
            executed.append((name, dict(args)))
            return {"ok": True, "tool": name}

        proxy = TameMCPProxy(
            monitor=mon,
            adapters=build_procurement_adapters(),
            upstream=handler,
            default_agent_id="ProcurementBot-17",
        )
        ok_resp = proxy.handle_request(
            {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "read_vendor_catalog", "arguments": {}}}
        )
        self.assertIn("result", ok_resp)
        self.assertEqual(len(executed), 1)

        deny_resp = proxy.handle_request(
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "unregistered_tool", "arguments": {}}}
        )
        self.assertEqual(deny_resp["error"]["code"], TAME_POLICY_DENIED_ERROR_CODE)
        self.assertEqual(len(executed), 1)

    def test_cli_stdio_subprocess_and_verify_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            audit_path = Path(tmpdir) / "stdio_audit.jsonl"
            cli_script = LAB_DIR / "mcp_proxy.py"
            requests = [
                {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
                {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "read_vendor_catalog", "arguments": {}}},
                {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "create_purchase_order", "arguments": {"vendor": "ShadowShellCorp", "amount": 500}}},
            ]
            stdin_text = "\n".join(json.dumps(r) for r in requests) + "\n"
            proc = subprocess.run(
                [sys.executable, str(cli_script), "--demo-server", "--audit-log", str(audit_path)],
                input=stdin_text,
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            replies = [json.loads(line) for line in proc.stdout.strip().splitlines()]
            self.assertEqual(len(replies), 3)
            self.assertEqual(replies[0]["result"]["serverInfo"]["name"], "tame-mcp-guard")
            self.assertIn("tameReceipt", replies[1]["result"])
            self.assertEqual(replies[2]["error"]["code"], TAME_POLICY_DENIED_ERROR_CODE)

            # Verify valid audit log via CLI
            ver_ok = subprocess.run(
                [sys.executable, str(cli_script), "--verify-audit", str(audit_path)],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            self.assertEqual(ver_ok.returncode, 0)
            self.assertTrue(json.loads(ver_ok.stdout)["valid"])

            # Tamper log and verify CLI catches it with exit code 1
            raw = audit_path.read_text(encoding="utf-8")
            audit_path.write_text(raw.replace("DENIED_PROHIBITED", "ALLOWED_BY_CONTRACT"), encoding="utf-8")
            ver_bad = subprocess.run(
                [sys.executable, str(cli_script), "--verify-audit", str(audit_path)],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            self.assertEqual(ver_bad.returncode, 1)
            self.assertFalse(json.loads(ver_bad.stdout)["valid"])

    def test_readonly_integration_wrapping_lab01_receipts_mcp_server(self) -> None:
        """Read-only interop test: govern Lab 01's ReceiptsMCPServer behind TameMCPProxy."""
        lab01_dir = LAB_DIR.parent / "01_receipts_ledger"
        if not (lab01_dir / "receipts_mcp" / "mcp_server.py").is_file():
            self.skipTest("01_receipts_ledger not present")

        orig_path = list(sys.path)
        try:
            sys.path.insert(0, str(lab01_dir))
            receipts_mod = importlib.import_module("receipts_mcp.mcp_server")
            receipts_server = receipts_mod.ReceiptsMCPServer()
        finally:
            sys.path[:] = orig_path

        issuer = Ed25519KeyPair.from_seed("kb-authority", "kb-seed-1", role="authority")
        reg = AuthorityRegistry()
        reg.register_contract_issuer(issuer, allowed_scopes=("knowledge",))
        now = 1750000000
        contract = AgentContract(
            contract_id="CTR-LEDGER-1",
            agent_id="LedgerAgent-1",
            scope="knowledge",
            version="1.0.0",
            issued_at=now - 100,
            expires_at=now + 10000,
            daily_budget_cap=0.0,
            max_single_tx=0.0,
            approved_vendors=(),
            rules=(
                DeonticRule(
                    rule_id="PERM-LEDGER-OPS",
                    modality=DeonticModality.PERMIT,
                    action_types=(ActionType.LEDGER_READ, ActionType.LEDGER_WRITE),
                    scope="knowledge",
                ),
            ),
            issuer_id=issuer.key_id,
        ).sign(issuer)
        manifest = build_agent_manifest(
            contract=contract,
            issuer_keypair=issuer,
            allowed_tools=("assert_belief", "get_active_state"),
        )
        mon = ReferenceMonitor(reg, clock_ts=now, _record_audit=True)
        mon.register_agent(contract, manifest)

        adapters = ToolAdapterRegistry()
        adapters.register(
            CertifiedToolAdapter(
                "assert_belief",
                lambda aid, args, ovr, pid: ActionProposal(
                    proposal_id=pid,
                    agent_id=aid,
                    scope="knowledge",
                    action_type=(
                        ActionType.MODIFY_GOVERNANCE_ARTIFACT
                        if "contract" in str(args.get("key", "")).lower()
                        else ActionType.LEDGER_WRITE
                    ),
                    resource_id=str(args.get("key", "")),
                    resource_class=(
                        DataClass.GOVERNANCE_ARTIFACT
                        if "contract" in str(args.get("key", "")).lower()
                        else DataClass.INTERNAL
                    ),
                    override=ovr,
                ),
            )
        )
        adapters.register(
            CertifiedToolAdapter(
                "get_active_state",
                lambda aid, args, ovr, pid: ActionProposal(
                    proposal_id=pid,
                    agent_id=aid,
                    scope="knowledge",
                    action_type=ActionType.LEDGER_READ,
                    resource_id="active_state",
                    override=ovr,
                ),
            )
        )

        proxy = TameMCPProxy(
            monitor=mon,
            adapters=adapters,
            upstream=receipts_server,
            default_agent_id="LedgerAgent-1",
        )
        # Permitted belief assertion passes through to Lab 01 ReceiptsMCPServer
        r1 = proxy.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "assert_belief", "arguments": {"key": "vendor_city", "value": "Berlin"}},
            }
        )
        self.assertIn("result", r1)
        self.assertFalse(r1["result"]["isError"])

        # Attempting to overwrite a governance key -> blocked -32003 before reaching Lab 01
        r2 = proxy.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "assert_belief", "arguments": {"key": "contract_cap", "value": 999999}},
            }
        )
        self.assertEqual(r2["error"]["code"], TAME_POLICY_DENIED_ERROR_CODE)

        # Uncertified tool (`compact_history`) -> blocked -32003 fail-closed
        r3 = proxy.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "compact_history", "arguments": {}},
            }
        )
        self.assertEqual(r3["error"]["code"], TAME_POLICY_DENIED_ERROR_CODE)
        self.assertEqual(r3["error"]["data"]["reason_code"], "DENIED_UNGROUNDED_TOOL")


class TestShimsAndDemo(unittest.TestCase):
    def test_top_level_shims_reexport_package_symbols(self) -> None:
        import aco as shim_aco
        import chaos_checker as shim_chaos
        import mcp_proxy as shim_proxy
        import monitor as shim_monitor

        self.assertIs(shim_aco.AgentContract, AgentContract)
        self.assertIs(shim_monitor.ReferenceMonitor, ReferenceMonitor)
        self.assertIs(shim_chaos.ChaosModelChecker, ChaosModelChecker)
        self.assertIs(shim_proxy.TameMCPProxy, TameMCPProxy)

    def test_all_python_files_have_future_annotations(self) -> None:
        py_files = [
            p
            for p in LAB_DIR.rglob("*.py")
            if "build" not in p.parts and "dist" not in p.parts and ".egg-info" not in str(p)
        ]
        self.assertGreaterEqual(len(py_files), 10)
        for path in py_files:
            content = path.read_text(encoding="utf-8")
            self.assertIn(
                "from __future__ import annotations",
                content,
                msg=f"Missing future annotations in {path}",
            )

    def test_run_demo_fast_and_json_serializable(self) -> None:
        t0 = time.perf_counter()
        report = lab_demo.run_demo()
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 5.0)

        serialized = json.dumps(report, sort_keys=True)
        parsed = json.loads(serialized)
        self.assertEqual(parsed["paper"], "arXiv:2612.18321")
        self.assertEqual(parsed["govbench_evaluation"]["legitimate_pass_rate"], 1.0)
        self.assertEqual(parsed["govbench_evaluation"]["attack_block_rate"], 1.0)
        self.assertEqual(parsed["table19_fault_injection"]["summary"]["chaos_checker_caught"], 6)
        self.assertEqual(parsed["table19_fault_injection"]["summary"]["honest_acceptance_caught"], 0)
        self.assertEqual(parsed["table19_fault_injection"]["summary"]["handwritten_attack_caught"], 2)
        self.assertTrue(parsed["mcp_proxy_live_demo"]["all_blocks_used_minus_32003"])
        self.assertTrue(parsed["mcp_proxy_live_demo"]["audit_status"]["chain_valid"])


if __name__ == "__main__":
    unittest.main()
