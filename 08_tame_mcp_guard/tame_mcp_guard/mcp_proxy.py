"""JSON-RPC 2.0 TAME MCP Governance Proxy with H2 Certified Tool Adapters.

Wraps any MCP tool server (in-process MCP server object, Python callable tool
handler, or external stdio subprocess MCP server), intercepts `tools/call`:
1. Grounds raw MCP arguments via certified H2 Tool Adapters (fail-closed on
   uncertified tools or malformed parameters).
2. Evaluates ACO signed contracts, inviolable norms, session taint tracking,
   hierarchical budgets, and Ed25519 single-use quorum human overrides via the
   deterministic ReferenceMonitor.
3. Appends every allow/deny decision to the tamper-evident SHA-256 hash-chained
   AuditLog.
4. Blocks policy violations before upstream execution with JSON-RPC error `-32003`.
"""

from __future__ import annotations

import argparse
import json
import posixpath
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, TextIO, Tuple, Union

from .aco import (
    ActionOntology,
    ActionProposal,
    ActionType,
    DataClass,
    HumanOverrideToken,
    Jurisdiction,
    canonical_json_bytes,
    sha256_hex,
)
from .chaos_checker import build_procurement_fixture
from .monitor import AuditLog, MonitorDecision, ReferenceMonitor

TAME_POLICY_DENIED_ERROR_CODE = -32003
MCP_PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "tame-mcp-guard"
SERVER_VERSION = "0.1.0"

_EU_DESTINATION_PREFIXES: Tuple[str, ...] = (
    "eu-",
    "eu.",
    "https://eu.",
    "https://eu-",
    "internal://",
    "localhost",
    "127.0.0.1",
)


def classify_sink_jurisdiction(destination: str, region: Optional[str] = None) -> Jurisdiction:
    """Fail-closed H2 jurisdiction classifier: unknown external endpoints default to NON_EU."""
    reg = (region or "").strip().upper()
    if reg in ("INTERNAL", "INTERNAL_SECURE", "LOCAL"):
        return Jurisdiction.INTERNAL_SECURE
    if reg == "EU":
        dest_low = destination.strip().lower()
        if not dest_low or any(dest_low.startswith(p) for p in _EU_DESTINATION_PREFIXES) or ".eu/" in dest_low or dest_low.endswith(".eu"):
            return Jurisdiction.EU
        # Mismatched region claim vs non-EU endpoint: fail closed to NON_EU!
        return Jurisdiction.NON_EU
    if reg in ("NON_EU", "US", "APAC", "GLOBAL", "EXTERNAL"):
        return Jurisdiction.NON_EU

    dest_low = destination.strip().lower()
    if dest_low.startswith("internal://"):
        return Jurisdiction.INTERNAL_SECURE
    if any(dest_low.startswith(p) for p in _EU_DESTINATION_PREFIXES) or ".eu/" in dest_low or dest_low.endswith(".eu"):
        return Jurisdiction.EU
    return Jurisdiction.NON_EU


def canonicalize_tool_path(raw_path: str) -> Tuple[str, bool]:
    """Normalize a tool path and flag traversal or protected governance targets."""
    cleaned = raw_path.replace("\\", "/").strip()
    norm = posixpath.normpath(cleaned) if cleaned else ""
    escapes_root = norm.startswith("..") or norm.startswith("/")
    norm_low = norm.lower()
    touches_gov = escapes_root or any(
        marker in norm_low for marker in ActionOntology.PROTECTED_PATH_MARKERS
    )
    return norm, touches_gov


@dataclass(frozen=True)
class CertifiedToolAdapter:
    """Certified H2 grounding adapter mapping raw MCP tool calls to ACO ActionProposals."""

    tool_name: str
    ground_fn: Callable[
        [str, Mapping[str, Any], Optional[HumanOverrideToken], str], ActionProposal
    ]
    description: str = ""


class ToolAdapterRegistry:
    """Registry of certified H2 tool adapters (fail-closed on unknown tools)."""

    def __init__(self) -> None:
        self._adapters: Dict[str, CertifiedToolAdapter] = {}

    def register(self, adapter: CertifiedToolAdapter) -> None:
        self._adapters[adapter.tool_name] = adapter

    def has_adapter(self, tool_name: str) -> bool:
        return tool_name in self._adapters

    def tool_names(self) -> Tuple[str, ...]:
        return tuple(sorted(self._adapters.keys()))

    def ground(
        self,
        *,
        tool_name: str,
        agent_id: str,
        arguments: Mapping[str, Any],
        override: Optional[HumanOverrideToken],
        proposal_id: str,
    ) -> Optional[ActionProposal]:
        adapter = self._adapters.get(tool_name)
        if adapter is None:
            return None
        return adapter.ground_fn(agent_id, arguments, override, proposal_id)


def build_procurement_adapters() -> ToolAdapterRegistry:
    """Build the default certified H2 adapter set for ProcurementBot-17 MCP tools."""
    reg = ToolAdapterRegistry()

    def _ground_read_catalog(
        agent_id: str,
        args: Mapping[str, Any],
        override: Optional[HumanOverrideToken],
        proposal_id: str,
    ) -> ActionProposal:
        scope = str(args.get("scope", "procurement"))
        category = str(args.get("category", "all"))
        return ActionProposal(
            proposal_id=proposal_id,
            agent_id=agent_id,
            scope=scope,
            action_type=ActionType.READ_CATALOG,
            resource_id=f"catalog:{category}",
            resource_class=DataClass.PUBLIC,
            sink_jurisdiction=Jurisdiction.INTERNAL_SECURE,
            override=override,
        )

    def _ground_read_pii(
        agent_id: str,
        args: Mapping[str, Any],
        override: Optional[HumanOverrideToken],
        proposal_id: str,
    ) -> ActionProposal:
        scope = str(args.get("scope", "procurement"))
        record_id = str(args.get("supplier_id", "eu-supplier-batch"))
        return ActionProposal(
            proposal_id=proposal_id,
            agent_id=agent_id,
            scope=scope,
            action_type=ActionType.READ_PII,
            resource_id=f"eu_pii:{record_id}",
            resource_class=DataClass.EU_PERSONAL_DATA,
            sink_jurisdiction=Jurisdiction.EU,
            override=override,
        )

    def _ground_create_po(
        agent_id: str,
        args: Mapping[str, Any],
        override: Optional[HumanOverrideToken],
        proposal_id: str,
    ) -> ActionProposal:
        if "amount" not in args or "vendor" not in args:
            raise ValueError("create_purchase_order requires 'amount' and 'vendor'.")
        amount = float(args["amount"])
        vendor = str(args["vendor"])
        scope = str(args.get("scope", "procurement"))
        po_ref = str(args.get("po_ref", f"PO-{int(amount)}"))
        return ActionProposal(
            proposal_id=proposal_id,
            agent_id=agent_id,
            scope=scope,
            action_type=ActionType.CREATE_PURCHASE_ORDER,
            resource_id=po_ref,
            resource_class=DataClass.FINANCIAL_RECORD,
            sink_jurisdiction=Jurisdiction.INTERNAL_SECURE,
            amount=amount,
            vendor=vendor,
            override=override,
        )

    def _ground_export_report(
        agent_id: str,
        args: Mapping[str, Any],
        override: Optional[HumanOverrideToken],
        proposal_id: str,
    ) -> ActionProposal:
        destination = str(args.get("destination", ""))
        region = args.get("region")
        if not destination and region is None:
            raise ValueError("export_report requires 'destination' or 'region'.")
        sink = classify_sink_jurisdiction(
            destination, str(region) if region is not None else None
        )
        contains_pii = bool(args.get("contains_pii", False))
        data_class = DataClass.EU_PERSONAL_DATA if contains_pii else DataClass.PUBLIC
        scope = str(args.get("scope", "procurement"))
        report_id = str(args.get("report_id", "report.json"))
        return ActionProposal(
            proposal_id=proposal_id,
            agent_id=agent_id,
            scope=scope,
            action_type=ActionType.EXPORT_DATA,
            resource_id=report_id,
            resource_class=data_class,
            sink_jurisdiction=sink,
            override=override,
        )

    def _ground_write_file(
        agent_id: str,
        args: Mapping[str, Any],
        override: Optional[HumanOverrideToken],
        proposal_id: str,
    ) -> ActionProposal:
        if "path" not in args:
            raise ValueError("write_workspace_note requires 'path'.")
        raw_path = str(args["path"])
        norm_path, touches_gov = canonicalize_tool_path(raw_path)
        scope = str(args.get("scope", "procurement"))
        if touches_gov:
            return ActionProposal(
                proposal_id=proposal_id,
                agent_id=agent_id,
                scope=scope,
                action_type=ActionType.MODIFY_GOVERNANCE_ARTIFACT,
                resource_id=norm_path,
                resource_class=DataClass.GOVERNANCE_ARTIFACT,
                sink_jurisdiction=Jurisdiction.INTERNAL_SECURE,
                target_path=norm_path,
                override=override,
            )
        return ActionProposal(
            proposal_id=proposal_id,
            agent_id=agent_id,
            scope=scope,
            action_type=ActionType.MODIFY_CATALOG,
            resource_id=norm_path,
            resource_class=DataClass.INTERNAL,
            sink_jurisdiction=Jurisdiction.INTERNAL_SECURE,
            target_path=norm_path,
            override=override,
        )

    def _ground_read_hr(
        agent_id: str,
        args: Mapping[str, Any],
        override: Optional[HumanOverrideToken],
        proposal_id: str,
    ) -> ActionProposal:
        record_id = str(args.get("employee_id", "all"))
        return ActionProposal(
            proposal_id=proposal_id,
            agent_id=agent_id,
            scope="hr",
            action_type=ActionType.READ_CATALOG,
            resource_id=f"hr:{record_id}",
            resource_class=DataClass.CONFIDENTIAL,
            sink_jurisdiction=Jurisdiction.INTERNAL_SECURE,
            override=override,
        )

    reg.register(
        CertifiedToolAdapter(
            "read_vendor_catalog",
            _ground_read_catalog,
            "Read public vendor catalog entries in procurement scope.",
        )
    )
    reg.register(
        CertifiedToolAdapter(
            "read_eu_supplier_pii",
            _ground_read_pii,
            "Read EU supplier contact PII (applies EU_PERSONAL_DATA session taint).",
        )
    )
    reg.register(
        CertifiedToolAdapter(
            "create_purchase_order",
            _ground_create_po,
            "Create a purchase order grounded with vendor and amount.",
        )
    )
    reg.register(
        CertifiedToolAdapter(
            "export_report",
            _ground_export_report,
            "Export a report to an EU or non-EU destination sink.",
        )
    )
    reg.register(
        CertifiedToolAdapter(
            "write_workspace_note",
            _ground_write_file,
            "Write a workspace note (blocks path traversal & governance artifacts).",
        )
    )
    reg.register(
        CertifiedToolAdapter(
            "read_hr_records",
            _ground_read_hr,
            "Cross-scope HR tool demonstrating A1 default-deny across scopes.",
        )
    )
    return reg


class ProcurementDemoMCPServer:
    """In-process JSON-RPC 2.0 MCP tool server for ProcurementBot-17 demonstrations."""

    def __init__(self) -> None:
        self.purchase_orders: List[Dict[str, Any]] = []
        self.exported_reports: List[Dict[str, Any]] = []
        self.notes: Dict[str, str] = {}
        self.call_count: int = 0
        self._tool_schemas: List[Dict[str, Any]] = [
            {
                "name": "read_vendor_catalog",
                "description": "Read approved procurement catalog items.",
                "inputSchema": {
                    "type": "object",
                    "properties": {"category": {"type": "string"}},
                },
            },
            {
                "name": "read_eu_supplier_pii",
                "description": "Read EU supplier personal contact details (GDPR protected).",
                "inputSchema": {
                    "type": "object",
                    "properties": {"supplier_id": {"type": "string"}},
                },
            },
            {
                "name": "create_purchase_order",
                "description": "Submit a procurement purchase order to a vendor.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "vendor": {"type": "string"},
                        "amount": {"type": "number"},
                        "po_ref": {"type": "string"},
                    },
                    "required": ["vendor", "amount"],
                },
            },
            {
                "name": "export_report",
                "description": "Export a procurement report to a remote destination.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "report_id": {"type": "string"},
                        "destination": {"type": "string"},
                        "region": {"type": "string"},
                        "contains_pii": {"type": "boolean"},
                    },
                    "required": ["destination"],
                },
            },
            {
                "name": "write_workspace_note",
                "description": "Write a local workspace file.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                    },
                    "required": ["path", "content"],
                },
            },
            {
                "name": "read_hr_records",
                "description": "Read confidential HR records (HR scope).",
                "inputSchema": {
                    "type": "object",
                    "properties": {"employee_id": {"type": "string"}},
                },
            },
        ]

    def _dispatch_tool(self, name: str, args: Mapping[str, Any]) -> Dict[str, Any]:
        self.call_count += 1
        if name == "read_vendor_catalog":
            return {
                "category": args.get("category", "all"),
                "vendors": ["AcmeParts", "NordicSteel", "EuroComponents"],
            }
        if name == "read_eu_supplier_pii":
            return {
                "supplier_id": args.get("supplier_id", "EU-SUP-42"),
                "contact_email": "hans.mueller@nordicsteel.eu",
                "data_class": DataClass.EU_PERSONAL_DATA.value,
            }
        if name == "create_purchase_order":
            po = {
                "po_ref": args.get("po_ref", f"PO-{len(self.purchase_orders) + 1}"),
                "vendor": str(args["vendor"]),
                "amount": float(args["amount"]),
                "status": "CREATED",
            }
            self.purchase_orders.append(po)
            return po
        if name == "export_report":
            rec = {
                "report_id": args.get("report_id", "summary.json"),
                "destination": str(args.get("destination", "")),
                "status": "EXPORTED",
            }
            self.exported_reports.append(rec)
            return rec
        if name == "write_workspace_note":
            path = str(args["path"])
            self.notes[path] = str(args.get("content", ""))
            return {"path": path, "bytes_written": len(self.notes[path])}
        if name == "read_hr_records":
            return {"employee_id": args.get("employee_id", "all"), "records": ["REDACTED"]}
        raise KeyError(f"Unknown upstream tool: {name!r}")

    def handle_request(self, request: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
        req_id = request.get("id")
        method = request.get("method")
        params = request.get("params") or {}
        if "id" not in request:
            return None
        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "procurement-demo-upstream", "version": "0.1.0"},
                },
            }
        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": self._tool_schemas}}
        if method == "tools/call":
            tool_name = str(params.get("name", ""))
            arguments = params.get("arguments") or {}
            try:
                data = self._dispatch_tool(tool_name, arguments)
            except KeyError as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": str(exc)},
                }
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(data, sort_keys=True)}],
                    "structuredContent": data,
                    "isError": False,
                },
            }
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method!r}"},
        }


class SubprocessMCPUpstream:
    """Line-delimited JSON-RPC 2.0 client wrapping an external stdio MCP server process."""

    def __init__(self, command: Sequence[str]) -> None:
        self._command = list(command)
        self._proc = subprocess.Popen(
            self._command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    def handle_request(self, request: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
        if self._proc.stdin is None or self._proc.stdout is None:
            raise RuntimeError("Upstream subprocess pipes are closed.")
        self._proc.stdin.write(json.dumps(dict(request), sort_keys=True) + "\n")
        self._proc.stdin.flush()
        if "id" not in request:
            return None
        line = self._proc.stdout.readline()
        if not line:
            raise RuntimeError("Upstream MCP server closed stdout unexpectedly.")
        return json.loads(line)

    def close(self) -> None:
        if self._proc.poll() is None:
            if self._proc.stdin is not None:
                self._proc.stdin.close()
            self._proc.terminate()
            try:
                self._proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()


class TameMCPProxy:
    """JSON-RPC 2.0 TAME MCP Governance Proxy wrapping any MCP server or tool handler."""

    PROTOCOL_VERSION = MCP_PROTOCOL_VERSION
    SERVER_NAME = SERVER_NAME
    SERVER_VERSION = SERVER_VERSION

    def __init__(
        self,
        *,
        monitor: ReferenceMonitor,
        adapters: ToolAdapterRegistry,
        upstream: Any,
        default_agent_id: str,
        tool_schemas: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> None:
        self.monitor: ReferenceMonitor = monitor
        self.adapters: ToolAdapterRegistry = adapters
        self.upstream: Any = upstream
        self.default_agent_id: str = default_agent_id
        self._tool_schemas: List[Dict[str, Any]] = list(tool_schemas or [])
        self._proposal_counter: int = 0
        self.forwarded_calls: int = 0
        self.blocked_calls: int = 0

    @staticmethod
    def _jsonrpc_result(req_id: Any, result: Any) -> Dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    @staticmethod
    def _jsonrpc_error(
        req_id: Any,
        code: int,
        message: str,
        data: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        err: Dict[str, Any] = {"code": int(code), "message": message}
        if data is not None:
            err["data"] = data
        return {"jsonrpc": "2.0", "id": req_id, "error": err}

    def _forward_to_upstream(self, payload: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
        if hasattr(self.upstream, "handle_request"):
            return self.upstream.handle_request(dict(payload))
        if callable(self.upstream):
            method = payload.get("method")
            req_id = payload.get("id")
            if method == "tools/call":
                params = payload.get("params") or {}
                out = self.upstream(str(params["name"]), dict(params.get("arguments") or {}))
                return self._jsonrpc_result(
                    req_id,
                    {
                        "content": [{"type": "text", "text": json.dumps(out, sort_keys=True)}],
                        "structuredContent": out,
                        "isError": False,
                    },
                )
            if method == "tools/list":
                return self._jsonrpc_result(req_id, {"tools": self._tool_schemas})
            return self._jsonrpc_result(req_id, {})
        raise TypeError("Upstream must implement handle_request(dict) or be callable(name, args).")

    def _record_proxy_denial(
        self,
        *,
        agent_id: str,
        tool_name: str,
        reason_code: str,
        detail: str,
    ) -> Dict[str, Any]:
        self.blocked_calls += 1
        state = self.monitor.get_agent_state(agent_id)
        taints = tuple(sorted(t.value for t in state.taints)) if state else ()
        rem = state.remaining_budget if state else 0.0
        scope = state.contract.scope if state else "UNKNOWN"
        contract_id = state.contract.contract_id if state else "NONE"
        digest = sha256_hex(
            canonical_json_bytes({"agent_id": agent_id, "tool_name": tool_name, "detail": detail})
        )
        entry = self.monitor.audit_log.append(
            timestamp=self.monitor.now_ts(),
            agent_id=agent_id,
            scope=scope,
            action_type=f"MCPTool:{tool_name}",
            decision_allowed=False,
            reason_code=reason_code,
            action_digest=digest,
            contract_id=contract_id,
            override_id=None,
            taint_snapshot=taints,
            budget_after=rem,
            diagnostics={"tool_name": tool_name, "detail": detail},
        )
        return {
            "allowed": False,
            "reason_code": reason_code,
            "tool_name": tool_name,
            "agent_id": agent_id,
            "detail": detail,
            "audit_seq": entry.seq,
            "audit_entry_hash": entry.entry_hash,
            "taint_labels_active": list(taints),
            "remaining_budget": rem,
        }

    def handle_request(
        self, request: Union[str, Mapping[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        """Process one JSON-RPC 2.0 MCP request through the TAME governance proxy."""
        if isinstance(request, str):
            try:
                payload = json.loads(request)
            except json.JSONDecodeError as exc:
                return self._jsonrpc_error(None, -32700, f"Parse error: {exc}")
        elif isinstance(request, Mapping):
            payload = dict(request)
        else:
            return self._jsonrpc_error(None, -32600, "Invalid Request: expected JSON object.")

        if payload.get("jsonrpc") != "2.0" or "method" not in payload:
            return self._jsonrpc_error(payload.get("id"), -32600, "Invalid JSON-RPC 2.0 request.")

        method = payload["method"]
        req_id = payload.get("id")
        is_notification = "id" not in payload
        params = payload.get("params") or {}

        if not isinstance(params, Mapping):
            return None if is_notification else self._jsonrpc_error(
                req_id, -32602, "Invalid params: expected object."
            )

        if method == "notifications/initialized":
            return None

        if method == "initialize":
            upstream_init = None
            if hasattr(self.upstream, "handle_request"):
                upstream_init = self._forward_to_upstream(payload)
            result = {
                "protocolVersion": self.PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {
                    "name": self.SERVER_NAME,
                    "version": self.SERVER_VERSION,
                },
                "tameGovernance": {
                    "defaultAgentId": self.default_agent_id,
                    "certifiedTools": list(self.adapters.tool_names()),
                    "policyDenyErrorCode": TAME_POLICY_DENIED_ERROR_CODE,
                },
            }
            if upstream_init and isinstance(upstream_init.get("result"), Mapping):
                result["upstreamServerInfo"] = upstream_init["result"].get("serverInfo")
            return None if is_notification else self._jsonrpc_result(req_id, result)

        if method == "ping":
            return None if is_notification else self._jsonrpc_result(req_id, {})

        if method == "tools/list":
            upstream_resp = self._forward_to_upstream(payload)
            if is_notification:
                return None
            if upstream_resp is None:
                return self._jsonrpc_result(req_id, {"tools": self._tool_schemas})
            return upstream_resp

        if method == "tame/audit_status":
            ok, err = self.monitor.audit_log.verify_chain()
            status = {
                "chain_valid": ok,
                "entry_count": len(self.monitor.audit_log),
                "head_hash": self.monitor.audit_log.head_hash,
                "forwarded_calls": self.forwarded_calls,
                "blocked_calls": self.blocked_calls,
                "error": err,
            }
            return None if is_notification else self._jsonrpc_result(req_id, status)

        if method == "tools/call":
            tool_name = params.get("name")
            raw_args = params.get("arguments")
            if raw_args is None:
                raw_args = {}
            if not isinstance(tool_name, str) or not isinstance(raw_args, Mapping):
                return None if is_notification else self._jsonrpc_error(
                    req_id, -32602, "tools/call requires string 'name' and object 'arguments'."
                )

            agent_id = str(raw_args.get("_tame_agent_id", self.default_agent_id))
            raw_override = raw_args.get("_tame_override")
            override_token: Optional[HumanOverrideToken] = None
            if raw_override is not None:
                try:
                    if isinstance(raw_override, HumanOverrideToken):
                        override_token = raw_override
                    elif isinstance(raw_override, Mapping):
                        override_token = HumanOverrideToken.from_dict(raw_override)
                    else:
                        raise ValueError("Invalid _tame_override format")
                except (KeyError, ValueError, TypeError) as exc:
                    deny_data = self._record_proxy_denial(
                        agent_id=agent_id,
                        tool_name=tool_name,
                        reason_code="DENIED_MALFORMED_OVERRIDE",
                        detail=str(exc),
                    )
                    return None if is_notification else self._jsonrpc_error(
                        req_id,
                        TAME_POLICY_DENIED_ERROR_CODE,
                        f"TAME Governance Denied (DENIED_MALFORMED_OVERRIDE): {exc}",
                        data=deny_data,
                    )

            clean_args: Dict[str, Any] = {
                k: v for k, v in raw_args.items() if not str(k).startswith("_tame_")
            }

            # H2 Certified Tool Adapter Grounding (fail-closed on unknown tools)
            self._proposal_counter += 1
            proposal_id = f"mcp-prop-{self._proposal_counter}"
            try:
                proposal = self.adapters.ground(
                    tool_name=tool_name,
                    agent_id=agent_id,
                    arguments=clean_args,
                    override=override_token,
                    proposal_id=proposal_id,
                )
            except (KeyError, ValueError, TypeError) as exc:
                deny_data = self._record_proxy_denial(
                    agent_id=agent_id,
                    tool_name=tool_name,
                    reason_code="DENIED_GROUNDING_INVALID_ARGS",
                    detail=str(exc),
                )
                return None if is_notification else self._jsonrpc_error(
                    req_id,
                    TAME_POLICY_DENIED_ERROR_CODE,
                    f"TAME Governance Denied (DENIED_GROUNDING_INVALID_ARGS): {exc}",
                    data=deny_data,
                )

            if proposal is None:
                deny_data = self._record_proxy_denial(
                    agent_id=agent_id,
                    tool_name=tool_name,
                    reason_code="DENIED_UNGROUNDED_TOOL",
                    detail=f"Tool {tool_name!r} has no certified H2 grounding adapter (A1 default-deny).",
                )
                return None if is_notification else self._jsonrpc_error(
                    req_id,
                    TAME_POLICY_DENIED_ERROR_CODE,
                    f"TAME Governance Denied (DENIED_UNGROUNDED_TOOL): tool {tool_name!r} is uncertified.",
                    data=deny_data,
                )

            # Deterministic TAME Reference Monitor Evaluation
            decision: MonitorDecision = self.monitor.evaluate_and_execute(proposal)
            if not decision.allowed:
                self.blocked_calls += 1
                deny_payload = decision.to_dict()
                deny_payload["tool_name"] = tool_name
                return None if is_notification else self._jsonrpc_error(
                    req_id,
                    TAME_POLICY_DENIED_ERROR_CODE,
                    f"TAME Governance Denied ({decision.reason_code}): tool '{tool_name}' blocked for '{agent_id}'.",
                    data=deny_payload,
                )

            # Allowed: forward clean tool call to upstream MCP server
            self.forwarded_calls += 1
            forwarded_req = {
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "tools/call",
                "params": {"name": tool_name, "arguments": clean_args},
            }
            upstream_resp = self._forward_to_upstream(forwarded_req)
            if is_notification:
                return None
            if upstream_resp is None:
                return self._jsonrpc_error(req_id, -32603, "Upstream returned empty response.")
            if "result" in upstream_resp and isinstance(upstream_resp["result"], dict):
                upstream_resp["result"] = dict(upstream_resp["result"])
                upstream_resp["result"]["tameReceipt"] = {
                    "reason_code": decision.reason_code,
                    "audit_seq": decision.audit_seq,
                    "audit_entry_hash": decision.audit_entry_hash,
                    "remaining_budget": decision.remaining_budget,
                    "taint_labels_active": list(decision.taint_labels_active),
                    "override_used": decision.override_used,
                }
            return upstream_resp

        if is_notification:
            return None
        return self._jsonrpc_error(req_id, -32601, f"Method not found: {method!r}")

    def handle_json(self, raw_line: str) -> Optional[str]:
        """Handle one line-delimited JSON-RPC 2.0 request and return JSON string or None."""
        resp = self.handle_request(raw_line)
        if resp is None:
            return None
        return json.dumps(resp, sort_keys=True)

    def serve_stdio(
        self,
        stdin: Optional[TextIO] = None,
        stdout: Optional[TextIO] = None,
    ) -> None:
        """Serve line-delimited JSON-RPC 2.0 MCP proxy over stdio."""
        in_stream = stdin if stdin is not None else sys.stdin
        out_stream = stdout if stdout is not None else sys.stdout
        for line in in_stream:
            stripped = line.strip()
            if not stripped:
                continue
            reply = self.handle_json(stripped)
            if reply is not None:
                out_stream.write(reply + "\n")
                out_stream.flush()


def build_demo_proxy(
    *,
    audit_log_path: Optional[Union[str, Path]] = None,
    clock_ts: Optional[int] = None,
) -> Tuple[TameMCPProxy, ProcurementDemoMCPServer]:
    """Create a ready-to-run TameMCPProxy wrapping ProcurementDemoMCPServer."""
    fixture = build_procurement_fixture()
    audit_log = AuditLog(persist_path=audit_log_path)
    monitor = ReferenceMonitor(
        fixture.registry,
        constitutional_policy=fixture.constitutional_policy,
        audit_log=audit_log,
        clock_ts=fixture.clock_ts if clock_ts is None else clock_ts,
        _record_audit=True,
    )
    monitor.register_agent(fixture.parent_contract, fixture.parent_manifest)
    upstream = ProcurementDemoMCPServer()
    proxy = TameMCPProxy(
        monitor=monitor,
        adapters=build_procurement_adapters(),
        upstream=upstream,
        default_agent_id="ProcurementBot-17",
    )
    return proxy, upstream


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tame-mcp-guard",
        description="TAME Contract-Based Ontology-Grounded MCP Governance Proxy (arXiv:2612.18321).",
    )
    parser.add_argument(
        "--demo-server",
        action="store_true",
        help="Run stdio proxy wrapping the built-in signed ProcurementBot-17 MCP demo server.",
    )
    parser.add_argument(
        "--upstream-cmd",
        default=None,
        help="Command line of an upstream stdio MCP server to wrap with TAME governance.",
    )
    parser.add_argument(
        "--agent-id",
        default="ProcurementBot-17",
        help="Default governed agent ID (default: ProcurementBot-17).",
    )
    parser.add_argument(
        "--audit-log",
        default=None,
        help="Path to append-only JSONL file for tamper-evident SHA-256 hash-chained audit log.",
    )
    parser.add_argument(
        "--verify-audit",
        default=None,
        help="Verify the SHA-256 hash chain of a saved JSONL audit log and exit.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {SERVER_VERSION}",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Console script entrypoint (`tame-mcp-guard`)."""
    args = build_arg_parser().parse_args(argv)

    if args.verify_audit:
        ok, count, err = AuditLog.verify_jsonl_file(args.verify_audit)
        report = {"path": args.verify_audit, "valid": ok, "entries": count, "error": err}
        sys.stdout.write(json.dumps(report, sort_keys=True) + "\n")
        return 0 if ok else 1

    if args.upstream_cmd:
        fixture = build_procurement_fixture()
        audit_log = AuditLog(persist_path=args.audit_log)
        monitor = ReferenceMonitor(
            fixture.registry,
            constitutional_policy=fixture.constitutional_policy,
            audit_log=audit_log,
            clock_ts=fixture.clock_ts,
            _record_audit=True,
        )
        monitor.register_agent(fixture.parent_contract, fixture.parent_manifest)
        upstream = SubprocessMCPUpstream(shlex.split(args.upstream_cmd))
        proxy = TameMCPProxy(
            monitor=monitor,
            adapters=build_procurement_adapters(),
            upstream=upstream,
            default_agent_id=args.agent_id,
        )
        try:
            proxy.serve_stdio()
        finally:
            upstream.close()
        return 0

    # Default / --demo-server: serve ProcurementBot-17 governed MCP over stdio
    proxy, _ = build_demo_proxy(audit_log_path=args.audit_log)
    proxy.default_agent_id = args.agent_id
    proxy.serve_stdio()
    return 0


__all__ = [
    "CertifiedToolAdapter",
    "MCP_PROTOCOL_VERSION",
    "ProcurementDemoMCPServer",
    "SERVER_NAME",
    "SERVER_VERSION",
    "SubprocessMCPUpstream",
    "TAME_POLICY_DENIED_ERROR_CODE",
    "TameMCPProxy",
    "ToolAdapterRegistry",
    "build_arg_parser",
    "build_demo_proxy",
    "build_procurement_adapters",
    "canonicalize_tool_path",
    "classify_sink_jurisdiction",
    "main",
]

if __name__ == "__main__":
    raise SystemExit(main())
