from __future__ import annotations

import argparse
import ast
import json
import operator
import os
import sqlite3
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, TextIO, Tuple, Union

try:
    from .ledger import (
        BeliefNotFoundError,
        CycleDetectedError,
        ReceiptsLedger,
    )
except ImportError:
    from receipts_mcp.ledger import (
        BeliefNotFoundError,
        CycleDetectedError,
        ReceiptsLedger,
    )


_BIN_OPS: Dict[type, Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: Dict[type, Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
    ast.Not: operator.not_,
}

_CMP_OPS: Dict[type, Callable[[Any, Any], bool]] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
}

_SAFE_FUNCS: Dict[str, Callable[..., Any]] = {
    "abs": abs,
    "min": min,
    "max": max,
    "round": round,
    "len": len,
    "str": str,
    "int": int,
    "float": float,
}


def _eval_ast_node(node: ast.AST, env: Mapping[str, Any]) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body, env)
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        if node.id not in env:
            raise ValueError(f"Unknown variable {node.id!r} in relational expression.")
        return env[node.id]
    if isinstance(node, ast.BinOp):
        op_fn = _BIN_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unsupported binary operator: {type(node.op).__name__}")
        left = _eval_ast_node(node.left, env)
        right = _eval_ast_node(node.right, env)
        return op_fn(left, right)
    if isinstance(node, ast.UnaryOp):
        op_fn = _UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
        return op_fn(_eval_ast_node(node.operand, env))
    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.And):
            val: Any = True
            for v in node.values:
                val = _eval_ast_node(v, env)
                if not val:
                    return val
            return val
        if isinstance(node.op, ast.Or):
            val = False
            for v in node.values:
                val = _eval_ast_node(v, env)
                if val:
                    return val
            return val
        raise ValueError(f"Unsupported boolean operator: {type(node.op).__name__}")
    if isinstance(node, ast.Compare):
        left = _eval_ast_node(node.left, env)
        for op, comparator in zip(node.ops, node.comparators):
            cmp_fn = _CMP_OPS.get(type(op))
            if cmp_fn is None:
                raise ValueError(f"Unsupported comparison operator: {type(op).__name__}")
            right = _eval_ast_node(comparator, env)
            if not cmp_fn(left, right):
                return False
            left = right
        return True
    if isinstance(node, ast.IfExp):
        cond = _eval_ast_node(node.test, env)
        return _eval_ast_node(node.body if cond else node.orelse, env)
    if isinstance(node, ast.JoinedStr):
        parts: List[str] = []
        for value in node.values:
            parts.append(str(_eval_ast_node(value, env)))
        return "".join(parts)
    if isinstance(node, ast.FormattedValue):
        val = _eval_ast_node(node.value, env)
        if node.format_spec is not None:
            spec = str(_eval_ast_node(node.format_spec, env))
            return format(val, spec)
        return str(val)
    if isinstance(node, ast.List):
        return [_eval_ast_node(elt, env) for elt in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(_eval_ast_node(elt, env) for elt in node.elts)
    if isinstance(node, ast.Subscript):
        container = _eval_ast_node(node.value, env)
        index = _eval_ast_node(node.slice, env)
        return container[index]
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_FUNCS:
            raise ValueError("Only whitelisted pure functions may be called in relational expressions.")
        if node.keywords:
            raise ValueError("Keyword arguments are not allowed in relational expression calls.")
        args = [_eval_ast_node(arg, env) for arg in node.args]
        return _SAFE_FUNCS[node.func.id](*args)
    raise ValueError(f"Disallowed AST construct in relational expression: {type(node).__name__}")


def compile_safe_expression(expression: str, allowed_names: Iterable[str]) -> Callable[[Mapping[str, Any]], Any]:
    """Compile a pure, safe expression string against allowed parent keys (no eval/exec)."""
    allowed = set(allowed_names)
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid relational expression syntax: {exc}") from exc

    # Static AST validation pass before returning the callable.
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            raise ValueError("Attribute access is forbidden in relational expressions.")
        if isinstance(node, ast.Name):
            if node.id not in allowed and node.id not in _SAFE_FUNCS:
                raise ValueError(
                    f"Identifier {node.id!r} is not in declared parent keys {sorted(allowed)}."
                )
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_FUNCS:
                raise ValueError("Disallowed function call in relational expression.")
        if isinstance(node, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            raise ValueError(f"Disallowed construct {type(node).__name__} in relational expression.")

    def _compute(values: Mapping[str, Any]) -> Any:
        return _eval_ast_node(tree, values)

    return _compute


def _build_operation_fn(operation: str, parents: Sequence[str], separator: str = "") -> Callable[[Mapping[str, Any]], Any]:
    if operation == "add":
        def _add(values: Mapping[str, Any]) -> Any:
            acc = values[parents[0]]
            for p in parents[1:]:
                acc = acc + values[p]
            return acc
        return _add
    if operation == "sub":
        if len(parents) != 2:
            raise ValueError("'sub' operation requires exactly 2 parent keys.")
        return lambda values: values[parents[0]] - values[parents[1]]
    if operation == "mul":
        def _mul(values: Mapping[str, Any]) -> Any:
            acc = values[parents[0]]
            for p in parents[1:]:
                acc = acc * values[p]
            return acc
        return _mul
    if operation == "div":
        if len(parents) != 2:
            raise ValueError("'div' operation requires exactly 2 parent keys.")
        return lambda values: values[parents[0]] / values[parents[1]]
    if operation in ("concat", "join"):
        return lambda values: separator.join(str(values[p]) for p in parents)
    raise ValueError(f"Unsupported relational operation: {operation!r}")


def resolve_rule_spec(spec: Mapping[str, Any], parents: Sequence[str]) -> Callable[[Mapping[str, Any]], Any]:
    """Recompile a serialized relational rule spec ('expression' or 'operation') into a compute callable."""
    if spec.get("expression") is not None:
        return compile_safe_expression(str(spec["expression"]), parents)
    if spec.get("operation") is not None:
        return _build_operation_fn(
            str(spec["operation"]), parents, separator=str(spec.get("separator", ""))
        )
    raise ValueError(f"Invalid serialized relational rule spec: {dict(spec)!r}")


class LedgerStorage:
    """Zero-dependency persistent storage backend for ReceiptsLedger (atomic JSON or SQLite)."""

    def __init__(self, path: Union[str, Path], backend: str = "auto") -> None:
        self.path: Path = Path(path).expanduser()
        if backend not in ("auto", "json", "sqlite"):
            raise ValueError(f"Unsupported storage backend {backend!r}; expected 'auto', 'json', or 'sqlite'.")
        if backend == "auto":
            suffix = self.path.suffix.lower()
            self.backend: str = "sqlite" if suffix in (".sqlite", ".sqlite3", ".db") else "json"
        else:
            self.backend = backend

    def exists(self) -> bool:
        return self.path.exists() and self.path.stat().st_size > 0

    def save(self, ledger: ReceiptsLedger) -> None:
        payload = ledger.to_dict()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.backend == "sqlite":
            self._save_sqlite(payload)
        else:
            self._save_json(payload)

    def load(self) -> Optional[ReceiptsLedger]:
        if not self.exists():
            return None
        if self.backend == "sqlite":
            payload = self._load_sqlite()
        else:
            payload = self._load_json()
        if payload is None:
            return None
        return ReceiptsLedger.from_dict(payload, rule_resolver=resolve_rule_spec)

    def _save_json(self, payload: Mapping[str, Any]) -> None:
        tmp_path = self.path.with_name(f".{self.path.name}.tmp.{os.getpid()}")
        serialized = json.dumps(payload, indent=2, sort_keys=True)
        with open(tmp_path, "w", encoding="utf-8") as fh:
            fh.write(serialized)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, self.path)

    def _load_json(self) -> Optional[Dict[str, Any]]:
        with open(self.path, "r", encoding="utf-8") as fh:
            raw = fh.read().strip()
        if not raw:
            return None
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError(f"Corrupt ledger JSON file at {self.path}")
        return data

    def _init_sqlite_schema(self, conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS ledger_snapshot (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                schema_version INTEGER NOT NULL,
                turn INTEGER NOT NULL,
                payload_json TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS belief_nodes (
                node_id TEXT PRIMARY KEY,
                key TEXT NOT NULL,
                value_json TEXT NOT NULL,
                turn INTEGER NOT NULL,
                label TEXT NOT NULL,
                is_derived INTEGER NOT NULL,
                rule_id TEXT,
                pinned INTEGER NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS relational_rules (
                rule_id TEXT PRIMARY KEY,
                target_key TEXT NOT NULL,
                parent_keys_json TEXT NOT NULL,
                policy TEXT NOT NULL,
                description TEXT NOT NULL,
                spec_json TEXT
            )
            """
        )

    def _save_sqlite(self, payload: Mapping[str, Any]) -> None:
        conn = sqlite3.connect(str(self.path))
        try:
            with conn:
                self._init_sqlite_schema(conn)
                conn.execute(
                    """
                    INSERT INTO ledger_snapshot (id, schema_version, turn, payload_json)
                    VALUES (1, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        schema_version = excluded.schema_version,
                        turn = excluded.turn,
                        payload_json = excluded.payload_json
                    """,
                    (
                        int(payload.get("schema_version", 1)),
                        int(payload.get("turn", 0)),
                        json.dumps(payload, sort_keys=True),
                    ),
                )
                conn.execute("DELETE FROM belief_nodes")
                conn.executemany(
                    """
                    INSERT INTO belief_nodes
                        (node_id, key, value_json, turn, label, is_derived, rule_id, pinned)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            str(n["node_id"]),
                            str(n["key"]),
                            json.dumps(n["value"], sort_keys=True),
                            int(n["turn"]),
                            str(n["label"]),
                            1 if n.get("is_derived") else 0,
                            n.get("rule_id"),
                            1 if n.get("pinned") else 0,
                        )
                        for n in payload.get("nodes", [])
                    ],
                )
                conn.execute("DELETE FROM relational_rules")
                conn.executemany(
                    """
                    INSERT INTO relational_rules
                        (rule_id, target_key, parent_keys_json, policy, description, spec_json)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            str(r["rule_id"]),
                            str(r["target_key"]),
                            json.dumps(r["parent_keys"]),
                            str(r["policy"]),
                            str(r.get("description", "")),
                            json.dumps(r["spec"], sort_keys=True) if r.get("spec") is not None else None,
                        )
                        for r in payload.get("rules", [])
                    ],
                )
        finally:
            conn.close()

    def _load_sqlite(self) -> Optional[Dict[str, Any]]:
        conn = sqlite3.connect(str(self.path))
        try:
            self._init_sqlite_schema(conn)
            row = conn.execute(
                "SELECT payload_json FROM ledger_snapshot WHERE id = 1"
            ).fetchone()
            if row is None:
                return None
            data = json.loads(row[0])
            if not isinstance(data, dict):
                raise ValueError(f"Corrupt SQLite ledger snapshot at {self.path}")
            return data
        finally:
            conn.close()


class ReceiptsMCPServer:
    """Zero-dependency JSON-RPC 2.0 / MCP-compatible tool router backed by ReceiptsLedger."""

    PROTOCOL_VERSION = "2024-11-05"
    SERVER_NAME = "receipts-ledger-mcp"
    SERVER_VERSION = "0.2.1"

    def __init__(
        self,
        ledger: Optional[ReceiptsLedger] = None,
        *,
        storage_path: Optional[Union[str, Path]] = None,
        storage_backend: str = "auto",
        cycle_guard: bool = True,
    ) -> None:
        self.storage: Optional[LedgerStorage] = (
            LedgerStorage(storage_path, backend=storage_backend)
            if storage_path is not None
            else None
        )
        if ledger is not None:
            self.ledger: ReceiptsLedger = ledger
        elif self.storage is not None:
            loaded = self.storage.load()
            self.ledger = loaded if loaded is not None else ReceiptsLedger(cycle_guard=cycle_guard)
        else:
            self.ledger = ReceiptsLedger(cycle_guard=cycle_guard)
        self._tool_schemas: List[Dict[str, Any]] = self._define_tools()

    def save(self) -> None:
        """Flush current ledger state to disk if persistent storage is configured."""
        if self.storage is not None:
            self.storage.save(self.ledger)

    def reload(self) -> bool:
        """Reload ledger state from disk if persistent storage exists."""
        if self.storage is None:
            return False
        loaded = self.storage.load()
        if loaded is None:
            return False
        self.ledger = loaded
        return True

    def _define_tools(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": "assert_belief",
                "description": "Assert a (key, value) belief into the justification ledger, superseding older beliefs for the same key.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "key": {"type": "string", "description": "Belief slot / variable name."},
                        "value": {"description": "Belief value (JSON scalar, list, or object)."},
                        "in_nodes": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional supporting node IDs that must be IN.",
                        },
                        "out_nodes": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional defeating node IDs that must be OUT.",
                        },
                        "note": {"type": "string", "description": "Optional provenance note."},
                        "pinned": {"type": "boolean", "description": "Pin node as a revert checkpoint."},
                    },
                    "required": ["key", "value"],
                },
            },
            {
                "name": "reinstate_belief",
                "description": "Revert a belief key to the latest node matching (key, value), clearing superseding justifications and restoring dependents.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "key": {"type": "string", "description": "Belief slot to reinstate."},
                        "value": {"description": "Target historical value to restore."},
                    },
                    "required": ["key", "value"],
                },
            },
            {
                "name": "add_relational_rule",
                "description": "Register a cycle-guarded relational derivation rule computing `key` from `parents` under 'recompute' or 'retract' policy.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "key": {"type": "string", "description": "Derived target belief key."},
                        "parents": {
                            "type": "array",
                            "items": {"type": "string"},
                            "minItems": 1,
                            "description": "Parent belief keys.",
                        },
                        "expression": {
                            "type": "string",
                            "description": "Pure Python expression over parent keys (e.g. 'check_in + stay_nights').",
                        },
                        "operation": {
                            "type": "string",
                            "enum": ["add", "sub", "mul", "div", "concat", "join"],
                            "description": "Built-in operation alternative to expression.",
                        },
                        "separator": {"type": "string", "description": "Optional separator for concat/join."},
                        "policy": {
                            "type": "string",
                            "enum": ["recompute", "retract"],
                            "default": "recompute",
                        },
                        "description": {"type": "string"},
                    },
                    "required": ["key", "parents"],
                },
            },
            {
                "name": "get_active_state",
                "description": "Return all currently active (IN) key-value beliefs in the ledger.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "include_metadata": {
                            "type": "boolean",
                            "default": False,
                            "description": "Include active node IDs, turn counter, and total node count.",
                        }
                    },
                },
            },
            {
                "name": "explain_receipt",
                "description": "Explain the provenance receipt (justifications, in/out support, derivation tree, key history) for a key or node_id.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "target": {"type": "string", "description": "Belief key or node_id."},
                        "key": {"type": "string", "description": "Alias for target (belief key)."},
                        "node_id": {"type": "string", "description": "Alias for target (node_id)."},
                    },
                },
            },
            {
                "name": "compact_history",
                "description": "Safely prune unreachable superseded OUT nodes while preserving active beliefs and revert checkpoints.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "keep_last_per_key": {"type": "integer", "minimum": 0, "default": 1},
                        "preserve_initial": {"type": "boolean", "default": False},
                        "pinned_node_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                    },
                },
            },
        ]

    # ------------------------------------------------------------------
    # Tool implementations
    # ------------------------------------------------------------------

    def _call_tool(self, name: str, arguments: Mapping[str, Any]) -> Dict[str, Any]:
        if name == "assert_belief":
            if "key" not in arguments or "value" not in arguments:
                raise ValueError("assert_belief requires 'key' and 'value'.")
            node = self.ledger.Assert(
                str(arguments["key"]),
                arguments["value"],
                in_nodes=arguments.get("in_nodes"),
                out_nodes=arguments.get("out_nodes"),
                note=str(arguments.get("note", "")),
                pinned=bool(arguments.get("pinned", False)),
            )
            self.save()
            return {
                "node": node.to_summary(),
                "active_state": self.ledger.get_active_state(),
                "turn": self.ledger.turn,
            }

        if name == "reinstate_belief":
            if "key" not in arguments or "value" not in arguments:
                raise ValueError("reinstate_belief requires 'key' and 'value'.")
            node = self.ledger.Reinstate(str(arguments["key"]), arguments["value"])
            self.save()
            return {
                "reinstated_node": node.to_summary(),
                "active_state": self.ledger.get_active_state(),
                "turn": self.ledger.turn,
            }

        if name == "add_relational_rule":
            if "key" not in arguments or "parents" not in arguments:
                raise ValueError("add_relational_rule requires 'key' and 'parents'.")
            key = str(arguments["key"])
            parents = [str(p) for p in arguments["parents"]]
            policy = str(arguments.get("policy", "recompute"))
            description = str(arguments.get("description", ""))
            expression = arguments.get("expression")
            operation = arguments.get("operation")

            rule_spec: Dict[str, Any]
            if expression is not None:
                expr_str = str(expression)
                compute_fn = compile_safe_expression(expr_str, parents)
                desc = description or f"{key} = {expr_str}"
                rule_spec = {"expression": expr_str}
            elif operation is not None:
                op_str = str(operation)
                sep_str = str(arguments.get("separator", ""))
                compute_fn = _build_operation_fn(op_str, parents, separator=sep_str)
                desc = description or f"{key} = {op_str}({', '.join(parents)})"
                rule_spec = {"operation": op_str, "separator": sep_str}
            else:
                raise ValueError("add_relational_rule requires either 'expression' or 'operation'.")

            rule = self.ledger.derive(
                key,
                parents,
                compute_fn,
                policy=policy,
                description=desc,
                spec=rule_spec,
            )
            assert rule is not None
            self.save()
            return {
                "rule": {
                    "rule_id": rule.rule_id,
                    "target_key": rule.target_key,
                    "parent_keys": list(rule.parent_keys),
                    "policy": rule.policy,
                    "description": rule.description,
                },
                "active_state": self.ledger.get_active_state(),
            }

        if name == "get_active_state":
            state = self.ledger.get_active_state()
            if arguments.get("include_metadata"):
                active_nodes = {
                    k: self.ledger.get_active_node(k).to_summary()  # type: ignore[union-attr]
                    for k in sorted(state.keys())
                }
                return {
                    "active_state": state,
                    "active_nodes": active_nodes,
                    "turn": self.ledger.turn,
                    "total_nodes": len(self.ledger.nodes),
                    "rule_count": len(self.ledger.rules),
                }
            return {"active_state": state}

        if name == "explain_receipt":
            target = arguments.get("target") or arguments.get("node_id") or arguments.get("key")
            if not target:
                raise ValueError("explain_receipt requires 'target', 'key', or 'node_id'.")
            return self.ledger.explain_receipt(str(target))

        if name == "compact_history":
            report = self.ledger.compact(
                keep_last_per_key=int(arguments.get("keep_last_per_key", 1)),
                preserve_initial=bool(arguments.get("preserve_initial", False)),
                pinned_node_ids=arguments.get("pinned_node_ids"),
            )
            self.save()
            return {
                "report": report.to_dict(),
                "active_state": self.ledger.get_active_state(),
            }

        raise KeyError(f"Unknown tool: {name!r}")

    # ------------------------------------------------------------------
    # JSON-RPC 2.0 / MCP Dispatcher
    # ------------------------------------------------------------------

    @staticmethod
    def _jsonrpc_result(req_id: Any, result: Any) -> Dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    @staticmethod
    def _jsonrpc_error(req_id: Any, code: int, message: str, data: Optional[Any] = None) -> Dict[str, Any]:
        err: Dict[str, Any] = {"code": code, "message": message}
        if data is not None:
            err["data"] = data
        return {"jsonrpc": "2.0", "id": req_id, "error": err}

    def handle_request(self, request: Any) -> Optional[Dict[str, Any]]:
        """Process a single JSON-RPC 2.0 request (dict or raw JSON string)."""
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
            if is_notification:
                return None
            return self._jsonrpc_error(req_id, -32602, "Invalid params: expected object.")

        if method == "notifications/initialized":
            return None

        if method == "initialize":
            result = {
                "protocolVersion": self.PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": self.SERVER_NAME, "version": self.SERVER_VERSION},
            }
            return None if is_notification else self._jsonrpc_result(req_id, result)

        if method == "ping":
            return None if is_notification else self._jsonrpc_result(req_id, {})

        if method == "tools/list":
            result = {"tools": self._tool_schemas}
            return None if is_notification else self._jsonrpc_result(req_id, result)

        if method == "tools/call":
            tool_name = params.get("name")
            arguments = params.get("arguments") or {}
            if not isinstance(tool_name, str) or not isinstance(arguments, Mapping):
                return None if is_notification else self._jsonrpc_error(
                    req_id, -32602, "tools/call requires string 'name' and object 'arguments'."
                )
            try:
                data = self._call_tool(tool_name, arguments)
                tool_result = {
                    "content": [{"type": "text", "text": json.dumps(data, sort_keys=True)}],
                    "structuredContent": data,
                    "isError": False,
                }
            except KeyError as exc:
                return None if is_notification else self._jsonrpc_error(
                    req_id, -32602, str(exc)
                )
            except (BeliefNotFoundError, CycleDetectedError, ValueError) as exc:
                err_payload: Dict[str, Any] = {
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                }
                if isinstance(exc, CycleDetectedError):
                    err_payload["cycle"] = exc.cycle
                tool_result = {
                    "content": [{"type": "text", "text": json.dumps(err_payload, sort_keys=True)}],
                    "structuredContent": err_payload,
                    "isError": True,
                }
            except Exception as exc:  # pragma: no cover - defensive fallback
                return None if is_notification else self._jsonrpc_error(
                    req_id, -32603, f"Internal error: {exc}"
                )
            return None if is_notification else self._jsonrpc_result(req_id, tool_result)

        if is_notification:
            return None
        return self._jsonrpc_error(req_id, -32601, f"Method not found: {method!r}")

    def handle_json(self, raw_line: str) -> Optional[str]:
        """Handle a single JSON-RPC line and return serialized JSON response (or None for notifications)."""
        response = self.handle_request(raw_line)
        if response is None:
            return None
        return json.dumps(response, sort_keys=True)

    def serve_stdio(self, stdin: Optional[TextIO] = None, stdout: Optional[TextIO] = None) -> None:
        """Serve line-delimited JSON-RPC 2.0 MCP messages over stdio."""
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


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="receipts-mcp",
        description="Justification Ledger MCP Server (Doyle 1979 TMS / arXiv:2612.18963).",
    )
    parser.add_argument(
        "--storage",
        default=os.environ.get("RECEIPTS_LEDGER_STORAGE"),
        help="Path to persistent ledger file (.json for atomic JSON, .sqlite/.db for SQLite). "
        "Also reads RECEIPTS_LEDGER_STORAGE env var.",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "json", "sqlite"),
        default="auto",
        help="Storage backend override (default: auto-detected from --storage file extension).",
    )
    parser.add_argument(
        "--no-cycle-guard",
        action="store_true",
        help="Disable key-level acyclicity enforcement (not recommended for production).",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {ReceiptsMCPServer.SERVER_VERSION}",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Console entrypoint (`receipts-mcp`) serving JSON-RPC 2.0 MCP over stdio."""
    args = build_arg_parser().parse_args(argv)
    server = ReceiptsMCPServer(
        storage_path=args.storage,
        storage_backend=args.backend,
        cycle_guard=not args.no_cycle_guard,
    )
    server.serve_stdio()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
