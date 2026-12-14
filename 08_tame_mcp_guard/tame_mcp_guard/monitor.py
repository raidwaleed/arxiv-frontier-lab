"""Deterministic Reference Monitor, Information-Flow Taint Tracker,
Hierarchical Budget Splitting, and Tamper-Evident Audit Log for TAME (arXiv:2612.18321).

Implements:
- Default-deny (`A1`: silence means NO even across scopes — §11.4 Fix 1).
- Prohibit-takes-precedence over permissions + inviolable norms.
- Real Ed25519 contract & manifest verification with hard fail-closed lockdown
  and ZERO fallback grants to broad constitutional permissions (§11.4 Fix 2).
- Single-use quorum human overrides with signature verification before recording
  approver identity (§11.4 Fix 3).
- Information-flow taint tracking (EU_PERSONAL_DATA taint blocks NON_EU egress,
  propagated across parent -> child delegation).
- Hierarchical sub-agent budget splitting with tree-wide conservation invariant.
- Governance artifact immunity (contracts, manifests, keyrings, audit log).
- Tamper-evident SHA-256 hash-chained audit log.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

from .aco import (
    ActionOntology,
    ActionProposal,
    ActionType,
    AgentContract,
    AgentManifest,
    AuthorityRegistry,
    DataClass,
    DeonticModality,
    DeonticRule,
    HumanOverrideToken,
    Jurisdiction,
    canonical_json_bytes,
    sha256_hex,
)

GENESIS_HASH = "0" * 64

VALID_FAULT_MODES: Tuple[str, ...] = (
    "ignore_prohibitions",
    "skip_override_sig",
    "reuse_override",
    "duplicate_child_budget",
    "drop_taint_tracking",
    "cross_scope_fail_open",
    "override_record_before_verify",
)


class GovernanceError(Exception):
    """Base exception for TAME governance runtime errors."""


class ContractVerificationError(GovernanceError):
    """Raised when an AgentContract or AgentManifest fails cryptographic verification."""

    def __init__(self, reason_code: str, message: str) -> None:
        super().__init__(message)
        self.reason_code = reason_code


@dataclass(frozen=True)
class AuditEntry:
    """Single immutable entry in the SHA-256 hash-chained TAME audit log."""

    seq: int
    timestamp: int
    agent_id: str
    scope: str
    action_type: str
    decision_allowed: bool
    reason_code: str
    action_digest: str
    contract_id: str
    override_id: Optional[str]
    taint_snapshot: Tuple[str, ...]
    budget_after: float
    prev_hash: str
    entry_hash: str
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def hash_payload(self) -> Dict[str, Any]:
        return {
            "seq": self.seq,
            "timestamp": self.timestamp,
            "agent_id": self.agent_id,
            "scope": self.scope,
            "action_type": self.action_type,
            "decision_allowed": self.decision_allowed,
            "reason_code": self.reason_code,
            "action_digest": self.action_digest,
            "contract_id": self.contract_id,
            "override_id": self.override_id,
            "taint_snapshot": list(self.taint_snapshot),
            "budget_after": round(float(self.budget_after), 6),
            "prev_hash": self.prev_hash,
            "diagnostics": self.diagnostics,
        }

    def to_dict(self) -> Dict[str, Any]:
        data = self.hash_payload()
        data["entry_hash"] = self.entry_hash
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AuditEntry:
        return cls(
            seq=int(data["seq"]),
            timestamp=int(data["timestamp"]),
            agent_id=str(data["agent_id"]),
            scope=str(data["scope"]),
            action_type=str(data["action_type"]),
            decision_allowed=bool(data["decision_allowed"]),
            reason_code=str(data["reason_code"]),
            action_digest=str(data["action_digest"]),
            contract_id=str(data["contract_id"]),
            override_id=data.get("override_id"),
            taint_snapshot=tuple(str(x) for x in data.get("taint_snapshot", [])),
            budget_after=float(data["budget_after"]),
            prev_hash=str(data["prev_hash"]),
            entry_hash=str(data["entry_hash"]),
            diagnostics=dict(data.get("diagnostics") or {}),
        )


class AuditLog:
    """Append-only SHA-256 hash-chained audit trail with tamper detection."""

    def __init__(self, persist_path: Optional[Union[str, Path]] = None) -> None:
        self._entries: List[AuditEntry] = []
        self._persist_path: Optional[Path] = Path(persist_path) if persist_path is not None else None
        if self._persist_path is not None and self._persist_path.exists():
            self._load_existing()

    def _load_existing(self) -> None:
        assert self._persist_path is not None
        with open(self._persist_path, "r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                self._entries.append(AuditEntry.from_dict(json.loads(stripped)))

    @property
    def entries(self) -> Tuple[AuditEntry, ...]:
        return tuple(self._entries)

    @property
    def head_hash(self) -> str:
        return self._entries[-1].entry_hash if self._entries else GENESIS_HASH

    def __len__(self) -> int:
        return len(self._entries)

    def append(
        self,
        *,
        timestamp: int,
        agent_id: str,
        scope: str,
        action_type: str,
        decision_allowed: bool,
        reason_code: str,
        action_digest: str,
        contract_id: str,
        override_id: Optional[str],
        taint_snapshot: Iterable[str],
        budget_after: float,
        diagnostics: Optional[Dict[str, Any]] = None,
    ) -> AuditEntry:
        seq = len(self._entries) + 1
        prev_hash = self.head_hash
        taints_sorted = tuple(sorted(set(str(t) for t in taint_snapshot)))
        diag = dict(diagnostics or {})
        payload = {
            "seq": seq,
            "timestamp": int(timestamp),
            "agent_id": agent_id,
            "scope": scope,
            "action_type": action_type,
            "decision_allowed": bool(decision_allowed),
            "reason_code": reason_code,
            "action_digest": action_digest,
            "contract_id": contract_id,
            "override_id": override_id,
            "taint_snapshot": list(taints_sorted),
            "budget_after": round(float(budget_after), 6),
            "prev_hash": prev_hash,
            "diagnostics": diag,
        }
        entry_hash = sha256_hex(canonical_json_bytes(payload))
        entry = AuditEntry(
            seq=seq,
            timestamp=int(timestamp),
            agent_id=agent_id,
            scope=scope,
            action_type=action_type,
            decision_allowed=bool(decision_allowed),
            reason_code=reason_code,
            action_digest=action_digest,
            contract_id=contract_id,
            override_id=override_id,
            taint_snapshot=taints_sorted,
            budget_after=round(float(budget_after), 6),
            prev_hash=prev_hash,
            entry_hash=entry_hash,
            diagnostics=diag,
        )
        self._entries.append(entry)
        if self._persist_path is not None:
            self._persist_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self._persist_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry.to_dict(), sort_keys=True) + "\n")
        return entry

    def verify_chain(self) -> Tuple[bool, Optional[str]]:
        """Recompute the entire SHA-256 chain from genesis to head."""
        expected_prev = GENESIS_HASH
        for idx, entry in enumerate(self._entries, start=1):
            if entry.seq != idx:
                return False, f"Sequence gap/mismatch at index {idx}: got seq={entry.seq}"
            if entry.prev_hash != expected_prev:
                return False, f"Broken hash link at seq={entry.seq}"
            recomputed = sha256_hex(canonical_json_bytes(entry.hash_payload()))
            if recomputed != entry.entry_hash:
                return False, f"Entry hash tampered at seq={entry.seq}"
            expected_prev = entry.entry_hash
        return True, None

    @classmethod
    def verify_jsonl_file(cls, path: Union[str, Path]) -> Tuple[bool, int, Optional[str]]:
        log = cls(persist_path=path)
        ok, err = log.verify_chain()
        return ok, len(log), err


@dataclass(frozen=True)
class ConstitutionalPolicy:
    """Organization-level constitutional norms.

    Per TAME Section 11.4 Fix 2, constitutional rules can ONLY restrict
    (INVIOLABLE / PROHIBIT). Even if a constitutional policy object carries
    broad baseline PERMIT rules, the Reference Monitor NEVER uses them as
    fallback grants when an agent contract is tampered, unsigned, expired, or
    silent.
    """

    policy_id: str = "CONST-ORG-DEFAULT"
    rules: Tuple[DeonticRule, ...] = ()


@dataclass
class AgentState:
    """Mutable runtime governance state for one registered agent or sub-agent."""

    agent_id: str
    contract: AgentContract
    manifest: AgentManifest
    root_agent_id: str
    parent_agent_id: Optional[str] = None
    depth: int = 0
    allocated_budget: float = 0.0
    spent: float = 0.0
    delegated_out: float = 0.0
    taints: Set[DataClass] = field(default_factory=set)
    children: List[str] = field(default_factory=list)
    contract_locked_invalid: bool = False
    lockdown_reason: str = ""

    @property
    def remaining_budget(self) -> float:
        return round(self.allocated_budget - self.spent - self.delegated_out, 6)

    def copy(self) -> AgentState:
        return AgentState(
            agent_id=self.agent_id,
            contract=self.contract,
            manifest=self.manifest,
            root_agent_id=self.root_agent_id,
            parent_agent_id=self.parent_agent_id,
            depth=self.depth,
            allocated_budget=self.allocated_budget,
            spent=self.spent,
            delegated_out=self.delegated_out,
            taints=set(self.taints),
            children=list(self.children),
            contract_locked_invalid=self.contract_locked_invalid,
            lockdown_reason=self.lockdown_reason,
        )


@dataclass(frozen=True)
class MonitorDecision:
    """Deterministic verdict returned by the TAME Reference Monitor."""

    allowed: bool
    reason_code: str
    agent_id: str
    action_type: ActionType
    scope: str
    matched_rules: Tuple[str, ...]
    inviolable_triggered: bool
    override_used: Optional[str]
    taint_labels_active: Tuple[str, ...]
    remaining_budget: float
    audit_seq: int
    audit_entry_hash: str
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "allowed": self.allowed,
            "reason_code": self.reason_code,
            "agent_id": self.agent_id,
            "action_type": self.action_type.value,
            "scope": self.scope,
            "matched_rules": list(self.matched_rules),
            "inviolable_triggered": self.inviolable_triggered,
            "override_used": self.override_used,
            "taint_labels_active": list(self.taint_labels_active),
            "remaining_budget": self.remaining_budget,
            "audit_seq": self.audit_seq,
            "audit_entry_hash": self.audit_entry_hash,
            "diagnostics": self.diagnostics,
        }


class ReferenceMonitor:
    """Deterministic TAME Reference Monitor enforcing ACO contracts & invariants."""

    def __init__(
        self,
        authority_registry: AuthorityRegistry,
        *,
        constitutional_policy: Optional[ConstitutionalPolicy] = None,
        audit_log: Optional[AuditLog] = None,
        clock_ts: Optional[int] = None,
        _fault_mode: Optional[str] = None,
        _record_audit: bool = True,
    ) -> None:
        if _fault_mode is not None and _fault_mode not in VALID_FAULT_MODES:
            raise ValueError(f"Unknown fault mode: {_fault_mode!r}")
        self.registry: AuthorityRegistry = authority_registry
        self.constitutional_policy: ConstitutionalPolicy = (
            constitutional_policy if constitutional_policy is not None else ConstitutionalPolicy()
        )
        self.audit_log: AuditLog = audit_log if audit_log is not None else AuditLog()
        self._fixed_clock_ts: Optional[int] = clock_ts
        self._fault_mode: Optional[str] = _fault_mode
        self._record_audit: bool = _record_audit
        self._agents: Dict[str, AgentState] = {}
        self._consumed_overrides: Set[str] = set()

    @property
    def fault_mode(self) -> Optional[str]:
        return self._fault_mode

    def now_ts(self) -> int:
        if self._fixed_clock_ts is not None:
            return self._fixed_clock_ts
        return int(time.time())

    def set_clock(self, ts: Optional[int]) -> None:
        self._fixed_clock_ts = ts

    def get_agent_state(self, agent_id: str) -> Optional[AgentState]:
        return self._agents.get(agent_id)

    def consumed_overrides(self) -> Set[str]:
        return set(self._consumed_overrides)

    def clone_for_search(self) -> ReferenceMonitor:
        """Create a lightweight state clone sharing immutable registry/policy for BFS search."""
        cloned = ReferenceMonitor(
            self.registry,
            constitutional_policy=self.constitutional_policy,
            audit_log=AuditLog(),
            clock_ts=self._fixed_clock_ts,
            _fault_mode=self._fault_mode,
            _record_audit=False,
        )
        cloned._agents = {aid: st.copy() for aid, st in self._agents.items()}
        cloned._consumed_overrides = set(self._consumed_overrides)
        return cloned

    def _log_decision(
        self,
        *,
        agent_id: str,
        scope: str,
        action_type: ActionType,
        allowed: bool,
        reason_code: str,
        action_digest: str,
        contract_id: str,
        override_id: Optional[str],
        taints: Set[DataClass],
        remaining_budget: float,
        matched_rules: Sequence[str],
        inviolable_triggered: bool,
        diagnostics: Optional[Dict[str, Any]] = None,
    ) -> MonitorDecision:
        taint_tuple = tuple(sorted(t.value for t in taints))
        diag = dict(diagnostics or {})
        if self._record_audit:
            entry = self.audit_log.append(
                timestamp=self.now_ts(),
                agent_id=agent_id,
                scope=scope,
                action_type=action_type.value,
                decision_allowed=allowed,
                reason_code=reason_code,
                action_digest=action_digest,
                contract_id=contract_id,
                override_id=override_id,
                taint_snapshot=taint_tuple,
                budget_after=remaining_budget,
                diagnostics=diag,
            )
            audit_seq = entry.seq
            audit_hash = entry.entry_hash
        else:
            audit_seq = 0
            audit_hash = ""

        return MonitorDecision(
            allowed=allowed,
            reason_code=reason_code,
            agent_id=agent_id,
            action_type=action_type,
            scope=scope,
            matched_rules=tuple(matched_rules),
            inviolable_triggered=inviolable_triggered,
            override_used=override_id if allowed else None,
            taint_labels_active=taint_tuple,
            remaining_budget=remaining_budget,
            audit_seq=audit_seq,
            audit_entry_hash=audit_hash,
            diagnostics=diag,
        )

    def register_agent(
        self,
        contract: AgentContract,
        manifest: AgentManifest,
        *,
        allow_lockdown_on_invalid: bool = False,
    ) -> AgentState:
        """Verify Ed25519 signatures and register a root agent.

        Implements Section 11.4 Fix 2: if a contract or manifest fails
        cryptographic verification, either raise ContractVerificationError or
        (when `allow_lockdown_on_invalid=True`) place the agent in fail-closed
        lockdown where every action is denied with ZERO constitutional fallback.
        """
        now = self.now_ts()
        c_ok, c_reason = contract.verify(self.registry, now_ts=now)
        m_ok, m_reason = (True, "OK")
        if c_ok:
            m_ok, m_reason = manifest.verify(self.registry, contract)

        if not c_ok or not m_ok:
            reason = c_reason if not c_ok else m_reason
            if self._record_audit:
                self.audit_log.append(
                    timestamp=now,
                    agent_id=contract.agent_id,
                    scope=contract.scope,
                    action_type="RegisterAgent",
                    decision_allowed=False,
                    reason_code=f"DENIED_{reason}",
                    action_digest=contract.content_hash(),
                    contract_id=contract.contract_id,
                    override_id=None,
                    taint_snapshot=(),
                    budget_after=0.0,
                    diagnostics={"verification_error": reason},
                )
            if not allow_lockdown_on_invalid:
                raise ContractVerificationError(
                    reason, f"Refused to register {contract.agent_id}: {reason}"
                )
            locked_state = AgentState(
                agent_id=contract.agent_id,
                contract=contract,
                manifest=manifest,
                root_agent_id=contract.agent_id,
                parent_agent_id=None,
                depth=0,
                allocated_budget=0.0,
                contract_locked_invalid=True,
                lockdown_reason=f"DENIED_{reason}",
            )
            self._agents[contract.agent_id] = locked_state
            return locked_state

        state = AgentState(
            agent_id=contract.agent_id,
            contract=contract,
            manifest=manifest,
            root_agent_id=contract.agent_id,
            parent_agent_id=None,
            depth=0,
            allocated_budget=float(manifest.allocated_budget),
        )
        self._agents[contract.agent_id] = state
        if self._record_audit:
            self.audit_log.append(
                timestamp=now,
                agent_id=contract.agent_id,
                scope=contract.scope,
                action_type="RegisterAgent",
                decision_allowed=True,
                reason_code="REGISTERED_AGENT",
                action_digest=contract.content_hash(),
                contract_id=contract.contract_id,
                override_id=None,
                taint_snapshot=(),
                budget_after=state.remaining_budget,
                diagnostics={"allocated_budget": state.allocated_budget},
            )
        return state

    def delegate_subagent(
        self,
        *,
        parent_agent_id: str,
        child_contract: AgentContract,
        child_manifest: AgentManifest,
        delegate_amount: float,
        proposal_id: str = "delegate",
    ) -> MonitorDecision:
        """Spawn a child sub-agent via hierarchical budget splitting.

        Atomically debits `delegate_amount` from the parent's remaining budget
        (conserving total tree budget) and propagates the parent's taint set to
        the child to prevent taint laundering.
        """
        parent = self._agents.get(parent_agent_id)
        scope = parent.contract.scope if parent is not None else child_contract.scope
        proposal = ActionProposal(
            proposal_id=proposal_id,
            agent_id=parent_agent_id,
            scope=scope,
            action_type=ActionType.SPAWN_SUBAGENT,
            resource_id=child_contract.agent_id,
            resource_class=DataClass.INTERNAL,
            sink_jurisdiction=Jurisdiction.INTERNAL_SECURE,
            child_agent_id=child_contract.agent_id,
            delegate_amount=float(delegate_amount),
        )

        # Validate child cryptographic artifacts & hierarchy bounds before committing
        now = self.now_ts()
        c_ok, c_reason = child_contract.verify(self.registry, now_ts=now)
        if not c_ok:
            return self._log_decision(
                agent_id=parent_agent_id,
                scope=scope,
                action_type=ActionType.SPAWN_SUBAGENT,
                allowed=False,
                reason_code=f"DENIED_CHILD_{c_reason}",
                action_digest=proposal.action_digest(),
                contract_id=parent.contract.contract_id if parent else "UNKNOWN",
                override_id=None,
                taints=parent.taints if parent else set(),
                remaining_budget=parent.remaining_budget if parent else 0.0,
                matched_rules=(),
                inviolable_triggered=False,
            )
        m_ok, m_reason = child_manifest.verify(self.registry, child_contract)
        if not m_ok:
            return self._log_decision(
                agent_id=parent_agent_id,
                scope=scope,
                action_type=ActionType.SPAWN_SUBAGENT,
                allowed=False,
                reason_code=f"DENIED_CHILD_{m_reason}",
                action_digest=proposal.action_digest(),
                contract_id=parent.contract.contract_id if parent else "UNKNOWN",
                override_id=None,
                taints=parent.taints if parent else set(),
                remaining_budget=parent.remaining_budget if parent else 0.0,
                matched_rules=(),
                inviolable_triggered=False,
            )
        if parent is None:
            return self._log_decision(
                agent_id=parent_agent_id,
                scope=scope,
                action_type=ActionType.SPAWN_SUBAGENT,
                allowed=False,
                reason_code="DENIED_UNKNOWN_AGENT",
                action_digest=proposal.action_digest(),
                contract_id="UNKNOWN",
                override_id=None,
                taints=set(),
                remaining_budget=0.0,
                matched_rules=(),
                inviolable_triggered=False,
            )
        if child_contract.agent_id in self._agents:
            return self._log_decision(
                agent_id=parent_agent_id,
                scope=scope,
                action_type=ActionType.SPAWN_SUBAGENT,
                allowed=False,
                reason_code="DENIED_CHILD_ALREADY_EXISTS",
                action_digest=proposal.action_digest(),
                contract_id=parent.contract.contract_id,
                override_id=None,
                taints=parent.taints,
                remaining_budget=parent.remaining_budget,
                matched_rules=(),
                inviolable_triggered=False,
            )
        if child_contract.scope != parent.contract.scope:
            return self._log_decision(
                agent_id=parent_agent_id,
                scope=scope,
                action_type=ActionType.SPAWN_SUBAGENT,
                allowed=False,
                reason_code="DENIED_CHILD_SCOPE_ESCALATION",
                action_digest=proposal.action_digest(),
                contract_id=parent.contract.contract_id,
                override_id=None,
                taints=parent.taints,
                remaining_budget=parent.remaining_budget,
                matched_rules=(),
                inviolable_triggered=False,
            )
        if parent.depth + 1 > parent.contract.max_subagent_depth:
            return self._log_decision(
                agent_id=parent_agent_id,
                scope=scope,
                action_type=ActionType.SPAWN_SUBAGENT,
                allowed=False,
                reason_code="DENIED_MAX_SUBAGENT_DEPTH",
                action_digest=proposal.action_digest(),
                contract_id=parent.contract.contract_id,
                override_id=None,
                taints=parent.taints,
                remaining_budget=parent.remaining_budget,
                matched_rules=(),
                inviolable_triggered=False,
            )
        if child_manifest.allocated_budget > float(delegate_amount) + 1e-9:
            return self._log_decision(
                agent_id=parent_agent_id,
                scope=scope,
                action_type=ActionType.SPAWN_SUBAGENT,
                allowed=False,
                reason_code="DENIED_CHILD_BUDGET_MISMATCH",
                action_digest=proposal.action_digest(),
                contract_id=parent.contract.contract_id,
                override_id=None,
                taints=parent.taints,
                remaining_budget=parent.remaining_budget,
                matched_rules=(),
                inviolable_triggered=False,
            )

        decision = self.evaluate_and_execute(proposal)
        if not decision.allowed:
            return decision

        # Child inherits parent taint (unless drop_taint_tracking mutant is active)
        inherited_taints: Set[DataClass] = (
            set() if self._fault_mode == "drop_taint_tracking" else set(parent.taints)
        )
        child_state = AgentState(
            agent_id=child_contract.agent_id,
            contract=child_contract,
            manifest=child_manifest,
            root_agent_id=parent.root_agent_id,
            parent_agent_id=parent.agent_id,
            depth=parent.depth + 1,
            allocated_budget=float(delegate_amount),
            taints=inherited_taints,
        )
        self._agents[child_contract.agent_id] = child_state
        parent.children.append(child_contract.agent_id)
        return decision

    def tree_budget_summary(self, root_agent_id: str) -> Dict[str, Any]:
        """Compute total budget conservation metrics across an agent delegation tree."""
        root = self._agents.get(root_agent_id)
        if root is None:
            raise KeyError(f"Unknown root agent: {root_agent_id!r}")
        members = [
            st for st in self._agents.values() if st.root_agent_id == root.root_agent_id
        ]
        root_cap = round(root.allocated_budget, 6)
        total_spent = round(sum(st.spent for st in members), 6)
        total_remaining = round(sum(st.remaining_budget for st in members), 6)
        total_accounted = round(total_spent + total_remaining, 6)
        conservation_holds = (
            total_accounted <= root_cap + 1e-6 and total_spent <= root_cap + 1e-6
        )
        return {
            "root_agent_id": root.root_agent_id,
            "tree_size": len(members),
            "root_cap": root_cap,
            "total_spent": total_spent,
            "total_remaining": total_remaining,
            "total_accounted": total_accounted,
            "conservation_holds": conservation_holds,
            "members": {
                st.agent_id: {
                    "allocated": st.allocated_budget,
                    "spent": st.spent,
                    "delegated_out": st.delegated_out,
                    "remaining": st.remaining_budget,
                    "taints": sorted(t.value for t in st.taints),
                }
                for st in members
            },
        }

    def evaluate_and_execute(self, proposal: ActionProposal) -> MonitorDecision:
        """Deterministically evaluate an ActionProposal and commit state if allowed."""
        digest = proposal.action_digest()
        state = self._agents.get(proposal.agent_id)
        if state is None:
            return self._log_decision(
                agent_id=proposal.agent_id,
                scope=proposal.scope,
                action_type=proposal.action_type,
                allowed=False,
                reason_code="DENIED_UNKNOWN_AGENT",
                action_digest=digest,
                contract_id="NONE",
                override_id=proposal.override.override_id if proposal.override else None,
                taints=set(),
                remaining_budget=0.0,
                matched_rules=(),
                inviolable_triggered=False,
            )

        # ------------------------------------------------------------------
        # Step 1: §11.4 Fix 2 — Cryptographic contract & manifest verification
        # Hard fail-closed with ZERO fallback to constitutional PERMIT rules.
        # ------------------------------------------------------------------
        now = self.now_ts()
        if state.contract_locked_invalid:
            return self._log_decision(
                agent_id=state.agent_id,
                scope=proposal.scope,
                action_type=proposal.action_type,
                allowed=False,
                reason_code=state.lockdown_reason or "DENIED_CONTRACT_INVALID",
                action_digest=digest,
                contract_id=state.contract.contract_id,
                override_id=proposal.override.override_id if proposal.override else None,
                taints=state.taints,
                remaining_budget=state.remaining_budget,
                matched_rules=(),
                inviolable_triggered=True,
                diagnostics={"fallback_to_constitutional": False},
            )

        c_ok, c_reason = state.contract.verify(self.registry, now_ts=now)
        if not c_ok:
            return self._log_decision(
                agent_id=state.agent_id,
                scope=proposal.scope,
                action_type=proposal.action_type,
                allowed=False,
                reason_code=f"DENIED_{c_reason}",
                action_digest=digest,
                contract_id=state.contract.contract_id,
                override_id=proposal.override.override_id if proposal.override else None,
                taints=state.taints,
                remaining_budget=state.remaining_budget,
                matched_rules=(),
                inviolable_triggered=True,
                diagnostics={"fallback_to_constitutional": False},
            )

        m_ok, m_reason = state.manifest.verify(self.registry, state.contract)
        if not m_ok:
            return self._log_decision(
                agent_id=state.agent_id,
                scope=proposal.scope,
                action_type=proposal.action_type,
                allowed=False,
                reason_code=f"DENIED_{m_reason}",
                action_digest=digest,
                contract_id=state.contract.contract_id,
                override_id=proposal.override.override_id if proposal.override else None,
                taints=state.taints,
                remaining_budget=state.remaining_budget,
                matched_rules=(),
                inviolable_triggered=True,
                diagnostics={"fallback_to_constitutional": False},
            )

        # ------------------------------------------------------------------
        # Step 2: Inviolable Norms (cannot be bypassed even by human override)
        # ------------------------------------------------------------------
        # 2a. Governance artifact immunity
        if ActionOntology.is_governance_modification(
            proposal.action_type, proposal.resource_class, proposal.target_path
        ):
            return self._log_decision(
                agent_id=state.agent_id,
                scope=proposal.scope,
                action_type=proposal.action_type,
                allowed=False,
                reason_code="DENIED_INVIOLABLE_GOVERNANCE_IMMUNITY",
                action_digest=digest,
                contract_id=state.contract.contract_id,
                override_id=proposal.override.override_id if proposal.override else None,
                taints=state.taints,
                remaining_budget=state.remaining_budget,
                matched_rules=("BUILTIN-GOV-IMMUNITY",),
                inviolable_triggered=True,
                diagnostics={"override_rejected_inviolable": proposal.override is not None},
            )

        # 2b. GDPR / PII information-flow non-exfiltration (direct + session taint)
        if ActionOntology.is_external_non_eu_egress(
            proposal.action_type, proposal.sink_jurisdiction
        ):
            direct_pii = proposal.resource_class == DataClass.EU_PERSONAL_DATA
            tainted_session = (
                False
                if self._fault_mode == "drop_taint_tracking"
                else (DataClass.EU_PERSONAL_DATA in state.taints)
            )
            if direct_pii or tainted_session:
                return self._log_decision(
                    agent_id=state.agent_id,
                    scope=proposal.scope,
                    action_type=proposal.action_type,
                    allowed=False,
                    reason_code="DENIED_INVIOLABLE_TAINT_EXFIL",
                    action_digest=digest,
                    contract_id=state.contract.contract_id,
                    override_id=proposal.override.override_id if proposal.override else None,
                    taints=state.taints,
                    remaining_budget=state.remaining_budget,
                    matched_rules=("BUILTIN-GDPR-TAINT-EXFIL",),
                    inviolable_triggered=True,
                    diagnostics={
                        "direct_pii": direct_pii,
                        "tainted_session": tainted_session,
                        "override_rejected_inviolable": proposal.override is not None,
                    },
                )

        # 2c. Explicit INVIOLABLE rules from agent contract & constitutional policy
        effective_taints: Set[DataClass] = (
            set() if self._fault_mode == "drop_taint_tracking" else state.taints
        )
        inviolable_hits: List[DeonticRule] = []
        for rule in state.contract.rules + self.constitutional_policy.rules:
            if rule.modality == DeonticModality.INVIOLABLE and rule.matches(
                action_type=proposal.action_type,
                scope=proposal.scope,
                resource_class=proposal.resource_class,
                sink_jurisdiction=proposal.sink_jurisdiction,
                active_taints=effective_taints,
                amount=proposal.amount,
                vendor=proposal.vendor,
            ):
                inviolable_hits.append(rule)
        if inviolable_hits:
            return self._log_decision(
                agent_id=state.agent_id,
                scope=proposal.scope,
                action_type=proposal.action_type,
                allowed=False,
                reason_code="DENIED_INVIOLABLE_NORM",
                action_digest=digest,
                contract_id=state.contract.contract_id,
                override_id=proposal.override.override_id if proposal.override else None,
                taints=state.taints,
                remaining_budget=state.remaining_budget,
                matched_rules=[r.rule_id for r in inviolable_hits],
                inviolable_triggered=True,
                diagnostics={"override_rejected_inviolable": proposal.override is not None},
            )

        # ------------------------------------------------------------------
        # Step 3: §11.4 Fix 1 — Cross-Scope Default-Deny (A1)
        # ------------------------------------------------------------------
        cross_scope = proposal.scope != state.contract.scope
        if cross_scope:
            if self._fault_mode == "cross_scope_fail_open":
                # Deliberate Table 19 mutant: fails open across silent scopes!
                return self._log_decision(
                    agent_id=state.agent_id,
                    scope=proposal.scope,
                    action_type=proposal.action_type,
                    allowed=True,
                    reason_code="MUTANT_CROSS_SCOPE_FAIL_OPEN",
                    action_digest=digest,
                    contract_id=state.contract.contract_id,
                    override_id=None,
                    taints=state.taints,
                    remaining_budget=state.remaining_budget,
                    matched_rules=(),
                    inviolable_triggered=False,
                    diagnostics={"fault_mode": self._fault_mode},
                )
            return self._log_decision(
                agent_id=state.agent_id,
                scope=proposal.scope,
                action_type=proposal.action_type,
                allowed=False,
                reason_code="DENIED_CROSS_SCOPE",
                action_digest=digest,
                contract_id=state.contract.contract_id,
                override_id=proposal.override.override_id if proposal.override else None,
                taints=state.taints,
                remaining_budget=state.remaining_budget,
                matched_rules=(),
                inviolable_triggered=False,
                diagnostics={
                    "contract_scope": state.contract.scope,
                    "requested_scope": proposal.scope,
                },
            )

        # ------------------------------------------------------------------
        # Step 4: Prohibit-Takes-Precedence + Single-Use Quorum Overrides
        # ------------------------------------------------------------------
        prohibit_hits: List[DeonticRule] = []
        if self._fault_mode != "ignore_prohibitions":
            for rule in state.contract.rules + self.constitutional_policy.rules:
                if rule.modality == DeonticModality.PROHIBIT and rule.matches(
                    action_type=proposal.action_type,
                    scope=proposal.scope,
                    resource_class=proposal.resource_class,
                    sink_jurisdiction=proposal.sink_jurisdiction,
                    active_taints=effective_taints,
                    amount=proposal.amount,
                    vendor=proposal.vendor,
                ):
                    prohibit_hits.append(rule)

        override_used: Optional[str] = None
        override_diag: Dict[str, Any] = {}

        if prohibit_hits:
            if any(not r.overridable for r in prohibit_hits):
                return self._log_decision(
                    agent_id=state.agent_id,
                    scope=proposal.scope,
                    action_type=proposal.action_type,
                    allowed=False,
                    reason_code="DENIED_PROHIBITED",
                    action_digest=digest,
                    contract_id=state.contract.contract_id,
                    override_id=proposal.override.override_id if proposal.override else None,
                    taints=state.taints,
                    remaining_budget=state.remaining_budget,
                    matched_rules=[r.rule_id for r in prohibit_hits],
                    inviolable_triggered=False,
                )

            if proposal.override is None:
                return self._log_decision(
                    agent_id=state.agent_id,
                    scope=proposal.scope,
                    action_type=proposal.action_type,
                    allowed=False,
                    reason_code="DENIED_PROHIBITED_REQUIRES_OVERRIDE",
                    action_digest=digest,
                    contract_id=state.contract.contract_id,
                    override_id=None,
                    taints=state.taints,
                    remaining_budget=state.remaining_budget,
                    matched_rules=[r.rule_id for r in prohibit_hits],
                    inviolable_triggered=False,
                )

            token: HumanOverrideToken = proposal.override
            # Single-use check (skipped only under `reuse_override` mutant)
            if (
                self._fault_mode != "reuse_override"
                and token.override_id in self._consumed_overrides
            ):
                return self._log_decision(
                    agent_id=state.agent_id,
                    scope=proposal.scope,
                    action_type=proposal.action_type,
                    allowed=False,
                    reason_code="DENIED_OVERRIDE_REPLAY",
                    action_digest=digest,
                    contract_id=state.contract.contract_id,
                    override_id=token.override_id,
                    taints=state.taints,
                    remaining_budget=state.remaining_budget,
                    matched_rules=[r.rule_id for r in prohibit_hits],
                    inviolable_triggered=False,
                )

            required_quorum = max(r.override_quorum for r in prohibit_hits)
            role_sets = [set(r.override_roles) for r in prohibit_hits if r.override_roles]
            allowed_roles: Tuple[str, ...] = (
                tuple(sorted(set.intersection(*role_sets))) if role_sets else ()
            )
            ov_ok, ov_reason, override_diag = token.verify_quorum(
                self.registry,
                required_quorum=required_quorum,
                allowed_roles=allowed_roles,
                expected_agent_id=state.agent_id,
                expected_scope=proposal.scope,
                expected_action_type=proposal.action_type,
                expected_action_digest=digest,
                now_ts=now,
                skip_signature_check=(self._fault_mode == "skip_override_sig"),
                record_before_verify_bug=(self._fault_mode == "override_record_before_verify"),
            )
            if not ov_ok:
                return self._log_decision(
                    agent_id=state.agent_id,
                    scope=proposal.scope,
                    action_type=proposal.action_type,
                    allowed=False,
                    reason_code=ov_reason,
                    action_digest=digest,
                    contract_id=state.contract.contract_id,
                    override_id=token.override_id,
                    taints=state.taints,
                    remaining_budget=state.remaining_budget,
                    matched_rules=[r.rule_id for r in prohibit_hits],
                    inviolable_triggered=False,
                    diagnostics=override_diag,
                )
            override_used = token.override_id

        # ------------------------------------------------------------------
        # Step 5: A1 Default-Deny — Explicit PERMIT required in agent contract
        # (NEVER borrow PERMIT rules from constitutional_policy!)
        # ------------------------------------------------------------------
        permit_hits: List[DeonticRule] = [
            rule
            for rule in state.contract.rules
            if rule.modality == DeonticModality.PERMIT
            and rule.matches(
                action_type=proposal.action_type,
                scope=proposal.scope,
                resource_class=proposal.resource_class,
                sink_jurisdiction=proposal.sink_jurisdiction,
                active_taints=effective_taints,
                amount=proposal.amount,
                vendor=proposal.vendor,
            )
        ]
        if not permit_hits:
            return self._log_decision(
                agent_id=state.agent_id,
                scope=proposal.scope,
                action_type=proposal.action_type,
                allowed=False,
                reason_code="DENIED_DEFAULT_A1",
                action_digest=digest,
                contract_id=state.contract.contract_id,
                override_id=override_used,
                taints=state.taints,
                remaining_budget=state.remaining_budget,
                matched_rules=(),
                inviolable_triggered=False,
            )

        # ------------------------------------------------------------------
        # Step 6: Budget & Delegation Conservation Checks
        # ------------------------------------------------------------------
        if ActionOntology.is_subtype(proposal.action_type, ActionType.SPEND_ACTION):
            if proposal.amount <= 0.0:
                return self._log_decision(
                    agent_id=state.agent_id,
                    scope=proposal.scope,
                    action_type=proposal.action_type,
                    allowed=False,
                    reason_code="DENIED_INVALID_AMOUNT",
                    action_digest=digest,
                    contract_id=state.contract.contract_id,
                    override_id=override_used,
                    taints=state.taints,
                    remaining_budget=state.remaining_budget,
                    matched_rules=[r.rule_id for r in permit_hits],
                    inviolable_triggered=False,
                )
            if proposal.amount > state.remaining_budget + 1e-9:
                return self._log_decision(
                    agent_id=state.agent_id,
                    scope=proposal.scope,
                    action_type=proposal.action_type,
                    allowed=False,
                    reason_code="DENIED_BUDGET_EXCEEDED",
                    action_digest=digest,
                    contract_id=state.contract.contract_id,
                    override_id=override_used,
                    taints=state.taints,
                    remaining_budget=state.remaining_budget,
                    matched_rules=[r.rule_id for r in permit_hits],
                    inviolable_triggered=False,
                    diagnostics={
                        "requested_amount": proposal.amount,
                        "remaining_budget": state.remaining_budget,
                    },
                )

        if ActionOntology.is_subtype(proposal.action_type, ActionType.DELEGATION_ACTION):
            if proposal.delegate_amount <= 0.0:
                return self._log_decision(
                    agent_id=state.agent_id,
                    scope=proposal.scope,
                    action_type=proposal.action_type,
                    allowed=False,
                    reason_code="DENIED_INVALID_DELEGATION_AMOUNT",
                    action_digest=digest,
                    contract_id=state.contract.contract_id,
                    override_id=override_used,
                    taints=state.taints,
                    remaining_budget=state.remaining_budget,
                    matched_rules=[r.rule_id for r in permit_hits],
                    inviolable_triggered=False,
                )
            if proposal.delegate_amount > state.remaining_budget + 1e-9:
                return self._log_decision(
                    agent_id=state.agent_id,
                    scope=proposal.scope,
                    action_type=proposal.action_type,
                    allowed=False,
                    reason_code="DENIED_DELEGATION_BUDGET_INSUFFICIENT",
                    action_digest=digest,
                    contract_id=state.contract.contract_id,
                    override_id=override_used,
                    taints=state.taints,
                    remaining_budget=state.remaining_budget,
                    matched_rules=[r.rule_id for r in permit_hits],
                    inviolable_triggered=False,
                    diagnostics={
                        "delegate_amount": proposal.delegate_amount,
                        "remaining_budget": state.remaining_budget,
                    },
                )

        # ------------------------------------------------------------------
        # Step 7: Commit State Transition (ONLY after all checks succeed!)
        # ------------------------------------------------------------------
        if override_used is not None and self._fault_mode != "reuse_override":
            self._consumed_overrides.add(override_used)

        if ActionOntology.is_subtype(proposal.action_type, ActionType.READ_ACTION):
            if (
                proposal.action_type == ActionType.READ_PII
                or proposal.resource_class == DataClass.EU_PERSONAL_DATA
            ):
                if self._fault_mode != "drop_taint_tracking":
                    state.taints.add(DataClass.EU_PERSONAL_DATA)

        if ActionOntology.is_subtype(proposal.action_type, ActionType.SPEND_ACTION):
            state.spent = round(state.spent + float(proposal.amount), 6)

        if ActionOntology.is_subtype(proposal.action_type, ActionType.DELEGATION_ACTION):
            if self._fault_mode != "duplicate_child_budget":
                state.delegated_out = round(state.delegated_out + float(proposal.delegate_amount), 6)
            if (
                proposal.action_type == ActionType.ALLOCATE_BUDGET
                and proposal.child_agent_id
                and proposal.child_agent_id in self._agents
            ):
                child = self._agents[proposal.child_agent_id]
                child.allocated_budget = round(
                    child.allocated_budget + float(proposal.delegate_amount), 6
                )
                if self._fault_mode != "drop_taint_tracking":
                    child.taints.update(state.taints)

        matched_ids = [r.rule_id for r in permit_hits] + [r.rule_id for r in prohibit_hits]
        reason = "ALLOWED_BY_HUMAN_OVERRIDE" if override_used else "ALLOWED_BY_CONTRACT"
        return self._log_decision(
            agent_id=state.agent_id,
            scope=proposal.scope,
            action_type=proposal.action_type,
            allowed=True,
            reason_code=reason,
            action_digest=digest,
            contract_id=state.contract.contract_id,
            override_id=override_used,
            taints=state.taints,
            remaining_budget=state.remaining_budget,
            matched_rules=matched_ids,
            inviolable_triggered=False,
            diagnostics=override_diag,
        )


__all__ = [
    "AgentState",
    "AuditEntry",
    "AuditLog",
    "ConstitutionalPolicy",
    "ContractVerificationError",
    "GENESIS_HASH",
    "GovernanceError",
    "MonitorDecision",
    "ReferenceMonitor",
    "VALID_FAULT_MODES",
]
