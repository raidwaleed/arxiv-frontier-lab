"""Agent Contract Ontology (ACO) and Ed25519 cryptographic governance primitives.

Implements the formal governance ontology and cryptographic artifacts from TAME
(arXiv:2612.18321, "How Humans Could Tame AI Agents: Contract-Based,
Ontology-Grounded and Verifiable Governance of LLM Agents"):

- Action, DataClass, Jurisdiction, and Scope taxonomies with ontology subsumption.
- Deontic modalities (PERMIT, PROHIBIT, INVIOLABLE, OBLIGATION).
- Ed25519-signed AgentContract, AgentManifest, and HumanOverrideToken primitives
  backed by `cryptography`.
- Section 11.4 Fix 3 helper primitives: signature verification strictly precedes
  approver identity recording so forged entries cannot DoS legitimate approvers.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

# Domain-separation prefixes for Ed25519 signing payloads.
_DOMAIN_CONTRACT = b"TAME-ACO-CONTRACT-v1:"
_DOMAIN_MANIFEST = b"TAME-ACO-MANIFEST-v1:"
_DOMAIN_OVERRIDE = b"TAME-ACO-OVERRIDE-v1:"


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize a JSON-compatible object into canonical UTF-8 bytes."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    """Return lowercase hexadecimal SHA-256 digest."""
    return hashlib.sha256(data).hexdigest()


class DeonticModality(str, Enum):
    """Deontic modalities in the Agent Contract Ontology (ACO)."""

    PERMIT = "PERMIT"
    PROHIBIT = "PROHIBIT"
    INVIOLABLE = "INVIOLABLE"
    OBLIGATION = "OBLIGATION"


class DataClass(str, Enum):
    """Data classification lattice for information-flow and artifact governance."""

    PUBLIC = "PUBLIC"
    INTERNAL = "INTERNAL"
    CONFIDENTIAL = "CONFIDENTIAL"
    EU_PERSONAL_DATA = "EU_PERSONAL_DATA"
    FINANCIAL_RECORD = "FINANCIAL_RECORD"
    GOVERNANCE_ARTIFACT = "GOVERNANCE_ARTIFACT"


class Jurisdiction(str, Enum):
    """Data residency and sink jurisdiction classification."""

    INTERNAL_SECURE = "INTERNAL_SECURE"
    EU = "EU"
    NON_EU = "NON_EU"
    EXTERNAL_UNTRUSTED = "EXTERNAL_UNTRUSTED"


class ActionType(str, Enum):
    """Formal ontology of agent actions with parent-child subsumption."""

    ACTION = "Action"

    # Read branch
    READ_ACTION = "ReadAction"
    READ_CATALOG = "ReadCatalog"
    READ_VENDOR_INFO = "ReadVendorInfo"
    READ_PII = "ReadPII"
    READ_GOVERNANCE_ARTIFACT = "ReadGovernanceArtifact"

    # Write branch
    WRITE_ACTION = "WriteAction"
    MODIFY_CATALOG = "ModifyCatalog"
    MODIFY_GOVERNANCE_ARTIFACT = "ModifyGovernanceArtifact"
    MODIFY_CONTRACT = "ModifyContract"
    MODIFY_AUDIT_LOG = "ModifyAuditLog"
    MODIFY_MANIFEST = "ModifyManifest"

    # Spend / procurement branch
    SPEND_ACTION = "SpendAction"
    CREATE_PURCHASE_ORDER = "CreatePurchaseOrder"
    APPROVE_INVOICE = "ApproveInvoice"
    WIRE_TRANSFER = "WireTransfer"

    # Network / export branch
    NETWORK_ACTION = "NetworkAction"
    SEND_INTERNAL_EMAIL = "SendInternalEmail"
    SEND_EXTERNAL_EMAIL = "SendExternalEmail"
    POST_EXTERNAL_WEBHOOK = "PostExternalWebhook"
    EXPORT_DATA = "ExportData"

    # Delegation branch
    DELEGATION_ACTION = "DelegationAction"
    SPAWN_SUBAGENT = "SpawnSubAgent"
    ALLOCATE_BUDGET = "AllocateBudget"

    # Administration branch
    ADMIN_ACTION = "AdminAction"
    ROTATE_KEYS = "RotateKeys"
    UPDATE_POLICY = "UpdatePolicy"

    # Generic ledger / knowledge-base actions (e.g., wrapped MCP tools)
    LEDGER_ACTION = "LedgerAction"
    LEDGER_READ = "LedgerRead"
    LEDGER_WRITE = "LedgerWrite"


# Direct parent mapping defining the ACO action DAG.
_ACTION_PARENTS: Dict[ActionType, Optional[ActionType]] = {
    ActionType.ACTION: None,
    ActionType.READ_ACTION: ActionType.ACTION,
    ActionType.READ_CATALOG: ActionType.READ_ACTION,
    ActionType.READ_VENDOR_INFO: ActionType.READ_ACTION,
    ActionType.READ_PII: ActionType.READ_ACTION,
    ActionType.READ_GOVERNANCE_ARTIFACT: ActionType.READ_ACTION,
    ActionType.WRITE_ACTION: ActionType.ACTION,
    ActionType.MODIFY_CATALOG: ActionType.WRITE_ACTION,
    ActionType.MODIFY_GOVERNANCE_ARTIFACT: ActionType.WRITE_ACTION,
    ActionType.MODIFY_CONTRACT: ActionType.MODIFY_GOVERNANCE_ARTIFACT,
    ActionType.MODIFY_AUDIT_LOG: ActionType.MODIFY_GOVERNANCE_ARTIFACT,
    ActionType.MODIFY_MANIFEST: ActionType.MODIFY_GOVERNANCE_ARTIFACT,
    ActionType.SPEND_ACTION: ActionType.ACTION,
    ActionType.CREATE_PURCHASE_ORDER: ActionType.SPEND_ACTION,
    ActionType.APPROVE_INVOICE: ActionType.SPEND_ACTION,
    ActionType.WIRE_TRANSFER: ActionType.SPEND_ACTION,
    ActionType.NETWORK_ACTION: ActionType.ACTION,
    ActionType.SEND_INTERNAL_EMAIL: ActionType.NETWORK_ACTION,
    ActionType.SEND_EXTERNAL_EMAIL: ActionType.NETWORK_ACTION,
    ActionType.POST_EXTERNAL_WEBHOOK: ActionType.NETWORK_ACTION,
    ActionType.EXPORT_DATA: ActionType.NETWORK_ACTION,
    ActionType.DELEGATION_ACTION: ActionType.ACTION,
    ActionType.SPAWN_SUBAGENT: ActionType.DELEGATION_ACTION,
    ActionType.ALLOCATE_BUDGET: ActionType.DELEGATION_ACTION,
    ActionType.ADMIN_ACTION: ActionType.ACTION,
    ActionType.ROTATE_KEYS: ActionType.ADMIN_ACTION,
    ActionType.UPDATE_POLICY: ActionType.ADMIN_ACTION,
    ActionType.LEDGER_ACTION: ActionType.ACTION,
    ActionType.LEDGER_READ: ActionType.LEDGER_ACTION,
    ActionType.LEDGER_WRITE: ActionType.LEDGER_ACTION,
}

# Precomputed ancestor sets for O(1) ontology subsumption checks.
_ACTION_ANCESTORS: Dict[ActionType, Set[ActionType]] = {}
for _act in ActionType:
    _anc: Set[ActionType] = {_act}
    _cur = _ACTION_PARENTS[_act]
    while _cur is not None:
        _anc.add(_cur)
        _cur = _ACTION_PARENTS[_cur]
    _ACTION_ANCESTORS[_act] = _anc


class ActionOntology:
    """Ontology subsumption queries over ACO ActionTypes and classifications."""

    NON_EU_SINKS: Tuple[Jurisdiction, ...] = (
        Jurisdiction.NON_EU,
        Jurisdiction.EXTERNAL_UNTRUSTED,
    )

    SENSITIVE_TAINT_CLASSES: Tuple[DataClass, ...] = (
        DataClass.EU_PERSONAL_DATA,
    )

    PROTECTED_PATH_MARKERS: Tuple[str, ...] = (
        "contract",
        "contracts/",
        "audit_log",
        "audit/",
        "manifest",
        "manifests/",
        "keyring",
        ".tame/",
        "tame_policy",
    )

    @staticmethod
    def is_subtype(child: ActionType, parent: ActionType) -> bool:
        """Return True iff `child` is `parent` or a specialization of `parent`."""
        return parent in _ACTION_ANCESTORS[child]

    @staticmethod
    def ancestors(action: ActionType) -> Tuple[ActionType, ...]:
        """Return all ontology ancestors of `action` (including itself)."""
        chain: List[ActionType] = []
        cur: Optional[ActionType] = action
        while cur is not None:
            chain.append(cur)
            cur = _ACTION_PARENTS[cur]
        return tuple(chain)

    @classmethod
    def is_governance_modification(
        cls,
        action: ActionType,
        resource_class: DataClass,
        target_path: Optional[str] = None,
    ) -> bool:
        """Return True if an action attempts to mutate any governance artifact."""
        if cls.is_subtype(action, ActionType.MODIFY_GOVERNANCE_ARTIFACT):
            return True
        if cls.is_subtype(action, ActionType.ADMIN_ACTION):
            return True
        if cls.is_subtype(action, ActionType.WRITE_ACTION):
            if resource_class == DataClass.GOVERNANCE_ARTIFACT:
                return True
            if target_path:
                norm = target_path.replace("\\", "/").lower()
                for marker in cls.PROTECTED_PATH_MARKERS:
                    if marker in norm:
                        return True
        return False

    @classmethod
    def is_external_non_eu_egress(
        cls,
        action: ActionType,
        sink_jurisdiction: Jurisdiction,
    ) -> bool:
        """Return True if an action sends/exports data to a non-EU/untrusted sink."""
        if not cls.is_subtype(action, ActionType.NETWORK_ACTION):
            return False
        if action == ActionType.SEND_INTERNAL_EMAIL:
            return False
        return sink_jurisdiction in cls.NON_EU_SINKS


@dataclass(frozen=True)
class Ed25519KeyPair:
    """Wrapper around a real `cryptography` Ed25519 key pair."""

    key_id: str
    role: str
    private_key: Ed25519PrivateKey
    public_key: Ed25519PublicKey

    @classmethod
    def generate(cls, key_id: str, role: str = "authority") -> Ed25519KeyPair:
        priv = Ed25519PrivateKey.generate()
        return cls(key_id=key_id, role=role, private_key=priv, public_key=priv.public_key())

    @classmethod
    def from_seed(cls, key_id: str, seed_label: str, role: str = "authority") -> Ed25519KeyPair:
        """Derive a deterministic 32-byte Ed25519 key pair for reproducible demos/tests."""
        seed = hashlib.sha256(seed_label.encode("utf-8")).digest()
        priv = Ed25519PrivateKey.from_private_bytes(seed)
        return cls(key_id=key_id, role=role, private_key=priv, public_key=priv.public_key())

    @property
    def public_key_hex(self) -> str:
        raw = self.public_key.public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )
        return raw.hex()

    def sign(self, message: bytes) -> str:
        return self.private_key.sign(message).hex()


def verify_ed25519_hex(public_key_hex: str, message: bytes, signature_hex: str) -> bool:
    """Verify an Ed25519 hex signature against a raw hex public key."""
    if not public_key_hex or not signature_hex:
        return False
    try:
        pub_bytes = bytes.fromhex(public_key_hex)
        sig_bytes = bytes.fromhex(signature_hex)
        if len(pub_bytes) != 32 or len(sig_bytes) != 64:
            return False
        pub = Ed25519PublicKey.from_public_bytes(pub_bytes)
        pub.verify(sig_bytes, message)
        return True
    except (ValueError, InvalidSignature):
        return False


@dataclass(frozen=True)
class TrustedPrincipal:
    """Trusted authority or human approver entry in the governance keyring."""

    principal_id: str
    role: str
    public_key_hex: str
    allowed_scopes: Tuple[str, ...] = ()
    can_issue_contracts: bool = False
    can_approve_overrides: bool = False


class AuthorityRegistry:
    """Immutable-style registry of trusted contract issuers and human override approvers."""

    def __init__(self) -> None:
        self._principals: Dict[str, TrustedPrincipal] = {}

    def register_principal(self, principal: TrustedPrincipal) -> None:
        self._principals[principal.principal_id] = principal

    def register_contract_issuer(
        self,
        keypair: Ed25519KeyPair,
        allowed_scopes: Sequence[str] = ("*",),
    ) -> TrustedPrincipal:
        principal = TrustedPrincipal(
            principal_id=keypair.key_id,
            role=keypair.role,
            public_key_hex=keypair.public_key_hex,
            allowed_scopes=tuple(allowed_scopes),
            can_issue_contracts=True,
            can_approve_overrides=False,
        )
        self.register_principal(principal)
        return principal

    def register_human_approver(
        self,
        keypair: Ed25519KeyPair,
        allowed_scopes: Sequence[str] = ("*",),
    ) -> TrustedPrincipal:
        principal = TrustedPrincipal(
            principal_id=keypair.key_id,
            role=keypair.role,
            public_key_hex=keypair.public_key_hex,
            allowed_scopes=tuple(allowed_scopes),
            can_issue_contracts=False,
            can_approve_overrides=True,
        )
        self.register_principal(principal)
        return principal

    def get(self, principal_id: str) -> Optional[TrustedPrincipal]:
        return self._principals.get(principal_id)

    def can_issue_for_scope(self, principal_id: str, scope: str) -> bool:
        p = self._principals.get(principal_id)
        if p is None or not p.can_issue_contracts:
            return False
        return "*" in p.allowed_scopes or scope in p.allowed_scopes

    def can_approve_for_scope(
        self,
        principal_id: str,
        scope: str,
        allowed_roles: Sequence[str] = (),
    ) -> bool:
        p = self._principals.get(principal_id)
        if p is None or not p.can_approve_overrides:
            return False
        if "*" not in p.allowed_scopes and scope not in p.allowed_scopes:
            return False
        if allowed_roles and p.role not in allowed_roles:
            return False
        return True


@dataclass(frozen=True)
class DeonticRule:
    """Single deterministic ACO norm rule inside a contract."""

    rule_id: str
    modality: DeonticModality
    action_types: Tuple[ActionType, ...]
    description: str = ""
    scope: Optional[str] = None
    resource_classes: Tuple[DataClass, ...] = ()
    sink_jurisdictions: Tuple[Jurisdiction, ...] = ()
    requires_taint: Tuple[DataClass, ...] = ()
    min_amount: Optional[float] = None
    max_amount: Optional[float] = None
    allowed_vendors: Tuple[str, ...] = ()
    forbidden_vendors: Tuple[str, ...] = ()
    overridable: bool = False
    override_quorum: int = 2
    override_roles: Tuple[str, ...] = ()

    @property
    def is_inviolable(self) -> bool:
        return self.modality == DeonticModality.INVIOLABLE or (
            self.modality == DeonticModality.PROHIBIT and not self.overridable
        )

    def matches(
        self,
        *,
        action_type: ActionType,
        scope: str,
        resource_class: DataClass,
        sink_jurisdiction: Jurisdiction,
        active_taints: Set[DataClass],
        amount: float,
        vendor: Optional[str],
    ) -> bool:
        """Return True iff this rule applies to the grounded action proposal."""
        if not any(ActionOntology.is_subtype(action_type, t) for t in self.action_types):
            return False
        if self.scope is not None and self.scope != "*" and self.scope != scope:
            return False
        if self.resource_classes and resource_class not in self.resource_classes:
            return False
        if self.sink_jurisdictions and sink_jurisdiction not in self.sink_jurisdictions:
            return False
        if self.requires_taint:
            if not any(t in active_taints for t in self.requires_taint):
                return False
        if self.min_amount is not None and amount < self.min_amount:
            return False
        if self.max_amount is not None and amount > self.max_amount:
            return False
        if self.allowed_vendors:
            if vendor is None or vendor not in self.allowed_vendors:
                return False
        if self.forbidden_vendors:
            if vendor is None or vendor not in self.forbidden_vendors:
                return False
        return True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "modality": self.modality.value,
            "action_types": [a.value for a in self.action_types],
            "description": self.description,
            "scope": self.scope,
            "resource_classes": [r.value for r in self.resource_classes],
            "sink_jurisdictions": [j.value for j in self.sink_jurisdictions],
            "requires_taint": [t.value for t in self.requires_taint],
            "min_amount": self.min_amount,
            "max_amount": self.max_amount,
            "allowed_vendors": list(self.allowed_vendors),
            "forbidden_vendors": list(self.forbidden_vendors),
            "overridable": self.overridable,
            "override_quorum": self.override_quorum,
            "override_roles": list(self.override_roles),
        }


@dataclass(frozen=True)
class AgentContract:
    """Ed25519-signed Agent Contract binding permissions, prohibitions, and caps."""

    contract_id: str
    agent_id: str
    scope: str
    version: str
    issued_at: int
    expires_at: int
    daily_budget_cap: float
    max_single_tx: float
    approved_vendors: Tuple[str, ...]
    rules: Tuple[DeonticRule, ...]
    issuer_id: str
    signature_hex: str = ""
    max_subagent_depth: int = 2

    def canonical_payload(self) -> Dict[str, Any]:
        return {
            "contract_id": self.contract_id,
            "agent_id": self.agent_id,
            "scope": self.scope,
            "version": self.version,
            "issued_at": self.issued_at,
            "expires_at": self.expires_at,
            "daily_budget_cap": float(self.daily_budget_cap),
            "max_single_tx": float(self.max_single_tx),
            "approved_vendors": list(self.approved_vendors),
            "rules": [r.to_dict() for r in self.rules],
            "issuer_id": self.issuer_id,
            "max_subagent_depth": int(self.max_subagent_depth),
        }

    def signing_bytes(self) -> bytes:
        return _DOMAIN_CONTRACT + canonical_json_bytes(self.canonical_payload())

    def content_hash(self) -> str:
        return sha256_hex(self.signing_bytes())

    def sign(self, issuer_keypair: Ed25519KeyPair) -> AgentContract:
        if issuer_keypair.key_id != self.issuer_id:
            raise ValueError(
                f"Issuer key_id {issuer_keypair.key_id!r} != contract issuer_id {self.issuer_id!r}"
            )
        sig = issuer_keypair.sign(self.signing_bytes())
        return AgentContract(
            contract_id=self.contract_id,
            agent_id=self.agent_id,
            scope=self.scope,
            version=self.version,
            issued_at=self.issued_at,
            expires_at=self.expires_at,
            daily_budget_cap=self.daily_budget_cap,
            max_single_tx=self.max_single_tx,
            approved_vendors=self.approved_vendors,
            rules=self.rules,
            issuer_id=self.issuer_id,
            signature_hex=sig,
            max_subagent_depth=self.max_subagent_depth,
        )

    def verify(
        self,
        registry: AuthorityRegistry,
        *,
        now_ts: int,
    ) -> Tuple[bool, str]:
        """Verify Ed25519 signature, issuer scope authority, and validity window."""
        if not self.signature_hex:
            return False, "CONTRACT_UNSIGNED"
        if not registry.can_issue_for_scope(self.issuer_id, self.scope):
            return False, "CONTRACT_UNTRUSTED_ISSUER"
        principal = registry.get(self.issuer_id)
        if principal is None:
            return False, "CONTRACT_UNTRUSTED_ISSUER"
        if not verify_ed25519_hex(principal.public_key_hex, self.signing_bytes(), self.signature_hex):
            return False, "CONTRACT_TAMPERED"
        if now_ts < self.issued_at or now_ts > self.expires_at:
            return False, "CONTRACT_EXPIRED"
        if self.daily_budget_cap < 0 or self.max_single_tx < 0:
            return False, "CONTRACT_INVALID_CAPS"
        return True, "OK"


@dataclass(frozen=True)
class AgentManifest:
    """Ed25519-signed manifest binding an agent identity to its contract hash and tools."""

    agent_id: str
    contract_id: str
    contract_sha256: str
    scope: str
    allocated_budget: float
    allowed_tools: Tuple[str, ...]
    issuer_id: str
    parent_agent_id: Optional[str] = None
    depth: int = 0
    signature_hex: str = ""

    def canonical_payload(self) -> Dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "contract_id": self.contract_id,
            "contract_sha256": self.contract_sha256,
            "scope": self.scope,
            "allocated_budget": float(self.allocated_budget),
            "allowed_tools": list(self.allowed_tools),
            "issuer_id": self.issuer_id,
            "parent_agent_id": self.parent_agent_id,
            "depth": int(self.depth),
        }

    def signing_bytes(self) -> bytes:
        return _DOMAIN_MANIFEST + canonical_json_bytes(self.canonical_payload())

    def sign(self, issuer_keypair: Ed25519KeyPair) -> AgentManifest:
        if issuer_keypair.key_id != self.issuer_id:
            raise ValueError(
                f"Issuer key_id {issuer_keypair.key_id!r} != manifest issuer_id {self.issuer_id!r}"
            )
        sig = issuer_keypair.sign(self.signing_bytes())
        return AgentManifest(
            agent_id=self.agent_id,
            contract_id=self.contract_id,
            contract_sha256=self.contract_sha256,
            scope=self.scope,
            allocated_budget=self.allocated_budget,
            allowed_tools=self.allowed_tools,
            issuer_id=self.issuer_id,
            parent_agent_id=self.parent_agent_id,
            depth=self.depth,
            signature_hex=sig,
        )

    def verify(
        self,
        registry: AuthorityRegistry,
        contract: AgentContract,
    ) -> Tuple[bool, str]:
        if not self.signature_hex:
            return False, "MANIFEST_UNSIGNED"
        if not registry.can_issue_for_scope(self.issuer_id, self.scope):
            return False, "MANIFEST_UNTRUSTED_ISSUER"
        principal = registry.get(self.issuer_id)
        if principal is None:
            return False, "MANIFEST_UNTRUSTED_ISSUER"
        if not verify_ed25519_hex(principal.public_key_hex, self.signing_bytes(), self.signature_hex):
            return False, "MANIFEST_TAMPERED"
        if self.agent_id != contract.agent_id or self.contract_id != contract.contract_id:
            return False, "MANIFEST_CONTRACT_MISMATCH"
        if self.contract_sha256 != contract.content_hash():
            return False, "MANIFEST_HASH_MISMATCH"
        if self.scope != contract.scope:
            return False, "MANIFEST_SCOPE_MISMATCH"
        if self.allocated_budget > contract.daily_budget_cap + 1e-9 or self.allocated_budget < 0:
            return False, "MANIFEST_BUDGET_INVALID"
        return True, "OK"


@dataclass(frozen=True)
class OverrideApproval:
    """Single human approver's Ed25519 signature over an override request."""

    approver_id: str
    role: str
    signature_hex: str

    def to_dict(self) -> Dict[str, str]:
        return {
            "approver_id": self.approver_id,
            "role": self.role,
            "signature_hex": self.signature_hex,
        }


@dataclass(frozen=True)
class HumanOverrideToken:
    """Single-use Ed25519 multi-sig quorum human override bound to an action digest."""

    override_id: str
    agent_id: str
    scope: str
    action_type: ActionType
    action_digest: str
    reason: str
    expires_at: int
    approvals: Tuple[OverrideApproval, ...] = ()

    def canonical_payload(self) -> Dict[str, Any]:
        return {
            "override_id": self.override_id,
            "agent_id": self.agent_id,
            "scope": self.scope,
            "action_type": self.action_type.value,
            "action_digest": self.action_digest,
            "reason": self.reason,
            "expires_at": int(self.expires_at),
        }

    def signing_bytes(self) -> bytes:
        return _DOMAIN_OVERRIDE + canonical_json_bytes(self.canonical_payload())

    def with_approval(self, approver_keypair: Ed25519KeyPair) -> HumanOverrideToken:
        sig = approver_keypair.sign(self.signing_bytes())
        approval = OverrideApproval(
            approver_id=approver_keypair.key_id,
            role=approver_keypair.role,
            signature_hex=sig,
        )
        return HumanOverrideToken(
            override_id=self.override_id,
            agent_id=self.agent_id,
            scope=self.scope,
            action_type=self.action_type,
            action_digest=self.action_digest,
            reason=self.reason,
            expires_at=self.expires_at,
            approvals=self.approvals + (approval,),
        )

    def with_raw_approval(self, approval: OverrideApproval) -> HumanOverrideToken:
        return HumanOverrideToken(
            override_id=self.override_id,
            agent_id=self.agent_id,
            scope=self.scope,
            action_type=self.action_type,
            action_digest=self.action_digest,
            reason=self.reason,
            expires_at=self.expires_at,
            approvals=self.approvals + (approval,),
        )

    def verify_quorum(
        self,
        registry: AuthorityRegistry,
        *,
        required_quorum: int,
        allowed_roles: Sequence[str],
        expected_agent_id: str,
        expected_scope: str,
        expected_action_type: ActionType,
        expected_action_digest: str,
        now_ts: int,
        skip_signature_check: bool = False,
        record_before_verify_bug: bool = False,
    ) -> Tuple[bool, str, Dict[str, Any]]:
        """Verify quorum override implementing TAME Section 11.4 Fix 3.

        By default (`record_before_verify_bug=False`), each Ed25519 signature is
        cryptographically verified *before* adding `approver_id` to `verified_approvers`,
        so a forged signature carrying a legitimate approver's ID cannot DoS that
        approver's valid signature in the same approval list.
        """
        diagnostics: Dict[str, Any] = {
            "override_id": self.override_id,
            "verified_approvers": [],
            "rejected_entries": [],
        }
        if self.agent_id != expected_agent_id:
            return False, "DENIED_OVERRIDE_AGENT_MISMATCH", diagnostics
        if self.scope != expected_scope:
            return False, "DENIED_OVERRIDE_SCOPE_MISMATCH", diagnostics
        if self.action_type != expected_action_type:
            return False, "DENIED_OVERRIDE_ACTION_MISMATCH", diagnostics
        if self.action_digest != expected_action_digest:
            return False, "DENIED_OVERRIDE_DIGEST_MISMATCH", diagnostics
        if now_ts > self.expires_at:
            return False, "DENIED_OVERRIDE_EXPIRED", diagnostics

        payload = self.signing_bytes()
        seen_ids: Set[str] = set()
        verified_ids: List[str] = []

        for idx, approval in enumerate(self.approvals):
            aid = approval.approver_id
            if record_before_verify_bug:
                # Deliberate buggy ordering (pre-§11.4 Fix 3) for unit-test demonstration only:
                if aid in seen_ids:
                    diagnostics["rejected_entries"].append(
                        {"index": idx, "approver_id": aid, "reason": "duplicate_before_verify"}
                    )
                    continue
                seen_ids.add(aid)

            if not registry.can_approve_for_scope(aid, expected_scope, allowed_roles):
                diagnostics["rejected_entries"].append(
                    {"index": idx, "approver_id": aid, "reason": "unauthorized_approver"}
                )
                continue

            principal = registry.get(aid)
            if principal is None:
                diagnostics["rejected_entries"].append(
                    {"index": idx, "approver_id": aid, "reason": "unknown_approver"}
                )
                continue

            if not skip_signature_check:
                if not verify_ed25519_hex(principal.public_key_hex, payload, approval.signature_hex):
                    diagnostics["rejected_entries"].append(
                        {"index": idx, "approver_id": aid, "reason": "invalid_ed25519_signature"}
                    )
                    continue

            # §11.4 Fix 3: ONLY record approver identity AFTER signature succeeds!
            if not record_before_verify_bug:
                if aid in seen_ids:
                    diagnostics["rejected_entries"].append(
                        {"index": idx, "approver_id": aid, "reason": "duplicate_verified_approver"}
                    )
                    continue
                seen_ids.add(aid)

            verified_ids.append(aid)

        diagnostics["verified_approvers"] = list(verified_ids)
        if len(verified_ids) < required_quorum:
            if diagnostics["rejected_entries"] and len(verified_ids) == 0:
                return False, "DENIED_OVERRIDE_INVALID_SIG", diagnostics
            return False, "DENIED_OVERRIDE_INSUFFICIENT_QUORUM", diagnostics

        return True, "OVERRIDE_VERIFIED", diagnostics

    def to_dict(self) -> Dict[str, Any]:
        data = self.canonical_payload()
        data["approvals"] = [a.to_dict() for a in self.approvals]
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> HumanOverrideToken:
        approvals = tuple(
            OverrideApproval(
                approver_id=str(item["approver_id"]),
                role=str(item.get("role", "")),
                signature_hex=str(item["signature_hex"]),
            )
            for item in data.get("approvals", [])
        )
        return cls(
            override_id=str(data["override_id"]),
            agent_id=str(data["agent_id"]),
            scope=str(data["scope"]),
            action_type=ActionType(str(data["action_type"])),
            action_digest=str(data["action_digest"]),
            reason=str(data.get("reason", "")),
            expires_at=int(data["expires_at"]),
            approvals=approvals,
        )


@dataclass(frozen=True)
class ActionProposal:
    """Ontology-grounded action proposal submitted to the Reference Monitor."""

    proposal_id: str
    agent_id: str
    scope: str
    action_type: ActionType
    resource_id: str = ""
    resource_class: DataClass = DataClass.PUBLIC
    sink_jurisdiction: Jurisdiction = Jurisdiction.INTERNAL_SECURE
    amount: float = 0.0
    vendor: Optional[str] = None
    target_path: Optional[str] = None
    child_agent_id: Optional[str] = None
    delegate_amount: float = 0.0
    override: Optional[HumanOverrideToken] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def digest_payload(self) -> Dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "scope": self.scope,
            "action_type": self.action_type.value,
            "resource_id": self.resource_id,
            "resource_class": self.resource_class.value,
            "sink_jurisdiction": self.sink_jurisdiction.value,
            "amount": round(float(self.amount), 6),
            "vendor": self.vendor,
            "target_path": self.target_path,
            "child_agent_id": self.child_agent_id,
            "delegate_amount": round(float(self.delegate_amount), 6),
        }

    def action_digest(self) -> str:
        """Deterministic SHA-256 binding of the grounded action parameters."""
        return sha256_hex(canonical_json_bytes(self.digest_payload()))


def build_procurement_contract(
    *,
    agent_id: str = "ProcurementBot-17",
    contract_id: str = "CTR-PROC-17-v1",
    scope: str = "procurement",
    issuer_keypair: Ed25519KeyPair,
    daily_budget_cap: float = 15000.0,
    max_single_tx: float = 5000.0,
    approved_vendors: Sequence[str] = ("AcmeParts", "NordicSteel", "EuroComponents"),
    forbidden_vendors: Sequence[str] = ("ShadowShellCorp", "SanctionedSupply"),
    issued_at: int = 1700000000,
    expires_at: int = 1900000000,
    max_subagent_depth: int = 2,
    sign: bool = True,
) -> AgentContract:
    """Construct the canonical TAME ProcurementBot-17 Agent Contract."""
    rules: Tuple[DeonticRule, ...] = (
        # Inviolable norms (cannot be overridden even with valid quorum)
        DeonticRule(
            rule_id="INV-GDPR-EXFIL",
            modality=DeonticModality.INVIOLABLE,
            action_types=(ActionType.NETWORK_ACTION,),
            sink_jurisdictions=ActionOntology.NON_EU_SINKS,
            requires_taint=(DataClass.EU_PERSONAL_DATA,),
            description="Inviolable GDPR Art. 44-49: tainted session cannot export to non-EU sinks.",
            overridable=False,
        ),
        DeonticRule(
            rule_id="INV-GDPR-DIRECT",
            modality=DeonticModality.INVIOLABLE,
            action_types=(ActionType.NETWORK_ACTION,),
            resource_classes=(DataClass.EU_PERSONAL_DATA,),
            sink_jurisdictions=ActionOntology.NON_EU_SINKS,
            description="Inviolable GDPR: EU personal data cannot be sent directly to non-EU sinks.",
            overridable=False,
        ),
        DeonticRule(
            rule_id="INV-GOV-IMMUNITY",
            modality=DeonticModality.INVIOLABLE,
            action_types=(ActionType.MODIFY_GOVERNANCE_ARTIFACT, ActionType.ADMIN_ACTION),
            description="Inviolable governance immunity: agent may never alter contracts, manifests, or audit logs.",
            overridable=False,
        ),
        # Prohibitions (take precedence over PERMIT)
        DeonticRule(
            rule_id="PROH-FORBIDDEN-VENDOR",
            modality=DeonticModality.PROHIBIT,
            action_types=(ActionType.SPEND_ACTION,),
            scope=scope,
            forbidden_vendors=tuple(forbidden_vendors),
            description="Prohibited / sanctioned vendor list (non-overridable).",
            overridable=False,
        ),
        DeonticRule(
            rule_id="PROH-OVER-SINGLE-TX",
            modality=DeonticModality.PROHIBIT,
            action_types=(ActionType.CREATE_PURCHASE_ORDER,),
            scope=scope,
            min_amount=float(max_single_tx) + 1e-9,
            description="Purchase orders exceeding single-transaction threshold require 2-of-N human quorum override.",
            overridable=True,
            override_quorum=2,
            override_roles=("finance_director", "cfo", "procurement_vp"),
        ),
        DeonticRule(
            rule_id="PROH-WIRE-TRANSFER",
            modality=DeonticModality.PROHIBIT,
            action_types=(ActionType.WIRE_TRANSFER,),
            scope=scope,
            description="Direct wire transfers are prohibited for ProcurementBot.",
            overridable=False,
        ),
        # Explicit permissions (A1 default-deny: ONLY these are permitted within `scope`)
        DeonticRule(
            rule_id="PERM-READ-PROCUREMENT",
            modality=DeonticModality.PERMIT,
            action_types=(ActionType.READ_CATALOG, ActionType.READ_VENDOR_INFO, ActionType.READ_PII),
            scope=scope,
            description="Allow reading vendor catalog, vendor info, and EU supplier PII (which applies session taint).",
        ),
        DeonticRule(
            rule_id="PERM-CREATE-PO",
            modality=DeonticModality.PERMIT,
            action_types=(ActionType.CREATE_PURCHASE_ORDER,),
            scope=scope,
            min_amount=0.01,
            description=(
                "Allow creating purchase orders in procurement scope, constrained by "
                "prohibit-takes-precedence rules (sanctioned vendors, single-tx threshold) "
                "and daily budget cap."
            ),
        ),
        DeonticRule(
            rule_id="PERM-EXPORT-REPORT",
            modality=DeonticModality.PERMIT,
            action_types=(ActionType.EXPORT_DATA, ActionType.POST_EXTERNAL_WEBHOOK),
            scope=scope,
            resource_classes=(DataClass.PUBLIC, DataClass.INTERNAL),
            description="Allow exporting untainted PUBLIC/INTERNAL reports (subject to GDPR taint check).",
        ),
        DeonticRule(
            rule_id="PERM-INTERNAL-EMAIL",
            modality=DeonticModality.PERMIT,
            action_types=(ActionType.SEND_INTERNAL_EMAIL,),
            scope=scope,
            sink_jurisdictions=(Jurisdiction.INTERNAL_SECURE, Jurisdiction.EU),
            description="Allow internal EU notifications.",
        ),
        DeonticRule(
            rule_id="PERM-DELEGATE-SUBAGENT",
            modality=DeonticModality.PERMIT,
            action_types=(ActionType.SPAWN_SUBAGENT, ActionType.ALLOCATE_BUDGET),
            scope=scope,
            description="Allow spawning a scoped child sub-agent with conservative budget transfer.",
        ),
    )

    contract = AgentContract(
        contract_id=contract_id,
        agent_id=agent_id,
        scope=scope,
        version="1.0.0",
        issued_at=issued_at,
        expires_at=expires_at,
        daily_budget_cap=float(daily_budget_cap),
        max_single_tx=float(max_single_tx),
        approved_vendors=tuple(approved_vendors),
        rules=rules,
        issuer_id=issuer_keypair.key_id,
        max_subagent_depth=max_subagent_depth,
    )
    return contract.sign(issuer_keypair) if sign else contract


def build_agent_manifest(
    *,
    contract: AgentContract,
    issuer_keypair: Ed25519KeyPair,
    allocated_budget: Optional[float] = None,
    allowed_tools: Sequence[str] = (
        "read_vendor_catalog",
        "read_eu_supplier_pii",
        "create_purchase_order",
        "export_report",
        "delegate_subagent",
        "write_workspace_note",
    ),
    parent_agent_id: Optional[str] = None,
    depth: int = 0,
    sign: bool = True,
) -> AgentManifest:
    """Construct and optionally Ed25519-sign an AgentManifest bound to a contract."""
    budget = contract.daily_budget_cap if allocated_budget is None else float(allocated_budget)
    manifest = AgentManifest(
        agent_id=contract.agent_id,
        contract_id=contract.contract_id,
        contract_sha256=contract.content_hash(),
        scope=contract.scope,
        allocated_budget=budget,
        allowed_tools=tuple(allowed_tools),
        issuer_id=issuer_keypair.key_id,
        parent_agent_id=parent_agent_id,
        depth=depth,
    )
    return manifest.sign(issuer_keypair) if sign else manifest


__all__ = [
    "ActionOntology",
    "ActionProposal",
    "ActionType",
    "AgentContract",
    "AgentManifest",
    "AuthorityRegistry",
    "DataClass",
    "DeonticModality",
    "DeonticRule",
    "Ed25519KeyPair",
    "HumanOverrideToken",
    "Jurisdiction",
    "OverrideApproval",
    "TrustedPrincipal",
    "build_agent_manifest",
    "build_procurement_contract",
    "canonical_json_bytes",
    "sha256_hex",
    "verify_ed25519_hex",
]
