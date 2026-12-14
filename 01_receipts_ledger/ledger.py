from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
import inspect
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple


class Label(str, Enum):
    """Doyle (1979) Truth Maintenance System belief label."""

    IN = "IN"
    OUT = "OUT"


class BeliefNotFoundError(LookupError):
    """Raised when a requested belief node or (key, value) pair cannot be found."""


class CycleDetectedError(ValueError):
    """Raised when an edge or rule would introduce a cycle in the reference graph."""

    def __init__(
        self,
        message: str,
        *,
        cycle: Optional[Sequence[str]] = None,
        edge: Optional[Tuple[str, str]] = None,
    ) -> None:
        super().__init__(message)
        self.cycle: List[str] = list(cycle) if cycle is not None else []
        self.edge: Optional[Tuple[str, str]] = edge


@dataclass
class Justification:
    """Support list (SL) justification: valid iff all in_list are IN and all out_list are OUT."""

    in_list: List[str] = field(default_factory=list)
    out_list: List[str] = field(default_factory=list)
    kind: str = "premise"
    rule_id: Optional[str] = None
    note: str = ""

    def is_valid(self, labels: Mapping[str, Label]) -> bool:
        """Evaluate Doyle TMS Equation 1 condition for this justification."""
        for node_id in self.in_list:
            if labels.get(node_id, Label.OUT) != Label.IN:
                return False
        for node_id in self.out_list:
            if labels.get(node_id, Label.OUT) != Label.OUT:
                return False
        return True

    def clone(self) -> Justification:
        return Justification(
            in_list=list(self.in_list),
            out_list=list(self.out_list),
            kind=self.kind,
            rule_id=self.rule_id,
            note=self.note,
        )


@dataclass
class BeliefNode:
    """Belief node n = (node_id, key, value, turn, justifications) in the justification ledger."""

    node_id: str
    key: str
    value: Any
    turn: int
    justifications: List[Justification] = field(default_factory=list)
    label: Label = Label.IN
    is_derived: bool = False
    rule_id: Optional[str] = None
    pinned: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_summary(self) -> Dict[str, Any]:
        return {
            "node_id": self.node_id,
            "key": self.key,
            "value": self.value,
            "turn": self.turn,
            "label": self.label.value,
            "is_derived": self.is_derived,
            "rule_id": self.rule_id,
            "pinned": self.pinned,
        }


@dataclass
class RelationalRule:
    """Derived belief rule linking parent keys to a target key with recompute/retract policy."""

    rule_id: str
    target_key: str
    parent_keys: Tuple[str, ...]
    compute_fn: Callable[..., Any]
    policy: str = "recompute"
    description: str = ""
    active: bool = True
    has_fired: bool = False
    spec: Optional[Dict[str, Any]] = None

    def __post_init__(self) -> None:
        if self.policy not in ("recompute", "retract"):
            raise ValueError(f"Unsupported relational policy: {self.policy!r}. Expected 'recompute' or 'retract'.")
        if not self.parent_keys:
            raise ValueError("RelationalRule requires at least one parent key.")

    def evaluate(self, parent_values: Mapping[str, Any]) -> Any:
        """Invoke compute_fn with parent values, supporting both kwargs/positional and single-dict signatures."""
        sig = inspect.signature(self.compute_fn)
        params = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        ]
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        has_var_pos = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
        param_names = [p.name for p in params]

        if has_var_kw and not params:
            return self.compute_fn(**dict(parent_values))

        if len(params) == len(self.parent_keys) and set(param_names) == set(self.parent_keys):
            if all(p.kind != inspect.Parameter.POSITIONAL_ONLY for p in params):
                return self.compute_fn(**{k: parent_values[k] for k in self.parent_keys})
            return self.compute_fn(*[parent_values[k] for k in self.parent_keys])

        if len(params) == 1 and not has_var_pos:
            if len(self.parent_keys) == 1 and param_names[0] == self.parent_keys[0]:
                return self.compute_fn(parent_values[self.parent_keys[0]])
            if len(self.parent_keys) == 1 and param_names[0] not in ("values", "parents", "env", "ctx", "state", "d", "data"):
                try:
                    return self.compute_fn(parent_values[self.parent_keys[0]])
                except TypeError:
                    return self.compute_fn(dict(parent_values))
            return self.compute_fn(dict(parent_values))

        if len(params) == len(self.parent_keys) or has_var_pos:
            return self.compute_fn(*[parent_values[k] for k in self.parent_keys])

        return self.compute_fn(dict(parent_values))


@dataclass
class CycleGuardEvent:
    """Audit record emitted when the Cycle Guard rejects a cycle-inducing edge or rule."""

    turn: int
    source_key: str
    target_key: str
    cycle_path: List[str]
    action: str = "rejected"
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "turn": self.turn,
            "source_key": self.source_key,
            "target_key": self.target_key,
            "cycle_path": list(self.cycle_path),
            "action": self.action,
            "reason": self.reason,
        }


@dataclass
class SweepResult:
    """Result of iterative naive TMS label sweeping (used to expose cyclic oscillation)."""

    converged: bool
    iterations: int
    max_iterations: int
    oscillating_nodes: List[str]
    history: List[Dict[str, str]]
    final_labels: Dict[str, Label]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "converged": self.converged,
            "iterations": self.iterations,
            "max_iterations": self.max_iterations,
            "oscillating_nodes": list(self.oscillating_nodes),
            "history": self.history,
            "final_labels": {k: v.value for k, v in self.final_labels.items()},
        }


@dataclass
class CompactionReport:
    """Summary of a safe history compaction pass."""

    nodes_before: int
    nodes_after: int
    pruned_count: int
    pruned_node_ids: List[str]
    preserved_checkpoints: List[str]
    reduction_ratio: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "nodes_before": self.nodes_before,
            "nodes_after": self.nodes_after,
            "pruned_count": self.pruned_count,
            "pruned_node_ids": list(self.pruned_node_ids),
            "preserved_checkpoints": list(self.preserved_checkpoints),
            "reduction_ratio": self.reduction_ratio,
        }


class ReceiptsLedger:
    """Doyle (1979) Justification Ledger for Dialogue Revision (arXiv:2612.18963) with Section 6 extensions.

    Implements:
    - Belief nodes with SL justifications (`in_list`, `out_list`) and Eq. 1 labeling
    - `Assert(key, value)` and `Reinstate(key, value)` with Theorem 2 revert guarantees
    - Single-pass O(V+E) topological `Relabel()` (Algorithm 1)
    - `relabel_naive_sweep()` reproducing oscillation on cyclic LLM-inferred edges
    - Novel Extension (a): Relational / derived justifications (`recompute` | `retract`)
    - Novel Extension (b): Key-level Cycle Guard / Acyclicity Enforcer
    - Novel Extension (c): Safe History Compaction (`compact()`) preserving revert checkpoints
    """

    def __init__(self, *, cycle_guard: bool = True) -> None:
        self.cycle_guard: bool = cycle_guard
        self.turn: int = 0
        self._node_counter: int = 0
        self._rule_counter: int = 0
        self.nodes: Dict[str, BeliefNode] = {}
        self._key_nodes: Dict[str, List[str]] = {}
        self.rules: Dict[str, RelationalRule] = {}
        self._rules_by_target: Dict[str, List[str]] = {}
        self._rules_by_parent: Dict[str, List[str]] = {}
        self._derived_index: Dict[Tuple[str, Tuple[str, ...]], str] = {}
        self._key_edges: Dict[str, Set[str]] = {}
        self.cycle_guard_events: List[CycleGuardEvent] = []
        self.relabel_count: int = 0
        self._base_justifications: Dict[str, List[Justification]] = {}

    # ------------------------------------------------------------------
    # Internal helpers & Cycle Guard
    # ------------------------------------------------------------------

    def _next_node_id(self, prefix: str = "n") -> str:
        self._node_counter += 1
        return f"{prefix}{self._node_counter}"

    def _next_rule_id(self) -> str:
        self._rule_counter += 1
        return f"r{self._rule_counter}"

    def get_key_graph(self) -> Dict[str, List[str]]:
        """Return a deterministic copy of the key-level reference graph (source_key -> sorted target_keys)."""
        all_keys: Set[str] = set(self._key_nodes.keys()) | set(self._key_edges.keys())
        for targets in self._key_edges.values():
            all_keys.update(targets)
        return {k: sorted(self._key_edges.get(k, set())) for k in sorted(all_keys)}

    def check_key_acyclicity(self, source_key: str, target_key: str) -> Optional[List[str]]:
        """Return the cycle path if adding key edge source_key -> target_key creates a cycle, else None."""
        if source_key == target_key:
            return [source_key, target_key]

        # Check if source_key is already reachable from target_key in the key graph.
        queue: deque[List[str]] = deque([[target_key]])
        visited: Set[str] = {target_key}
        while queue:
            path = queue.popleft()
            curr = path[-1]
            for nxt in sorted(self._key_edges.get(curr, set())):
                if nxt == source_key:
                    return [source_key] + path + [source_key]
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(path + [nxt])
        return None

    def _register_key_edge(
        self,
        source_key: str,
        target_key: str,
        *,
        reason: str,
        raise_on_cycle: bool = True,
        allow_same_key_supersession: bool = False,
    ) -> bool:
        if allow_same_key_supersession and source_key == target_key:
            return True

        cycle_path = self.check_key_acyclicity(source_key, target_key)
        if cycle_path is not None:
            event = CycleGuardEvent(
                turn=self.turn,
                source_key=source_key,
                target_key=target_key,
                cycle_path=cycle_path,
                action="rejected" if self.cycle_guard else "allowed_unguarded",
                reason=reason,
            )
            self.cycle_guard_events.append(event)
            if self.cycle_guard:
                if raise_on_cycle:
                    raise CycleDetectedError(
                        f"Cycle guard blocked edge {source_key!r} -> {target_key!r}: "
                        f"{' -> '.join(cycle_path)} ({reason})",
                        cycle=cycle_path,
                        edge=(source_key, target_key),
                    )
                return False

        self._key_edges.setdefault(source_key, set()).add(target_key)
        self._key_edges.setdefault(target_key, set())
        return True

    def _topological_keys(self) -> List[str]:
        """Return keys in topological order of the key reference graph (falls back safely if unguarded cycle)."""
        keys: Set[str] = set(self._key_nodes.keys()) | set(self._key_edges.keys())
        for targets in self._key_edges.values():
            keys.update(targets)

        in_deg: Dict[str, int] = {k: 0 for k in keys}
        for src, targets in self._key_edges.items():
            for dst in targets:
                if dst in in_deg:
                    in_deg[dst] += 1

        queue: deque[str] = deque(sorted(k for k, d in in_deg.items() if d == 0))
        order: List[str] = []
        while queue:
            u = queue.popleft()
            order.append(u)
            for v in sorted(self._key_edges.get(u, set())):
                if v in in_deg:
                    in_deg[v] -= 1
                    if in_deg[v] == 0:
                        queue.append(v)

        if len(order) < len(keys):
            for k in sorted(keys):
                if k not in order:
                    order.append(k)
        return order

    def _find_node_cycle(self, adj: Mapping[str, Set[str]], remaining: Set[str]) -> List[str]:
        """Find a concrete cycle path among remaining nodes for CycleDetectedError diagnostics."""
        color: Dict[str, int] = {n: 0 for n in remaining}
        parent: Dict[str, Optional[str]] = {n: None for n in remaining}

        for start in sorted(remaining):
            if color[start] != 0:
                continue
            stack: List[Tuple[str, List[str], int]] = [
                (start, sorted(v for v in adj.get(start, set()) if v in remaining), 0)
            ]
            color[start] = 1
            while stack:
                u, nbrs, idx = stack[-1]
                if idx < len(nbrs):
                    stack[-1] = (u, nbrs, idx + 1)
                    v = nbrs[idx]
                    if color[v] == 0:
                        parent[v] = u
                        color[v] = 1
                        stack.append((v, sorted(w for w in adj.get(v, set()) if w in remaining), 0))
                    elif color[v] == 1:
                        path = [v]
                        cur: Optional[str] = u
                        while cur is not None and cur != v:
                            path.append(cur)
                            cur = parent.get(cur)
                        path.append(v)
                        path.reverse()
                        return path
                else:
                    color[u] = 2
                    stack.pop()
        return sorted(remaining)

    # ------------------------------------------------------------------
    # Core TMS Operations: Assert, Reinstate, Relabel, Naive Sweep
    # ------------------------------------------------------------------

    def Assert(
        self,
        key: str,
        value: Any,
        *,
        in_nodes: Optional[Sequence[str]] = None,
        out_nodes: Optional[Sequence[str]] = None,
        note: str = "",
        pinned: bool = False,
        metadata: Optional[Dict[str, Any]] = None,
        raise_on_cycle: bool = True,
    ) -> BeliefNode:
        """Assert a belief (key, value), superseding older premise nodes for the same key.

        Adds a new belief node with an SL justification and appends its node_id to the
        out_list of older nodes for `key`, then runs Algorithm 1 `Relabel()` and
        propagates relational rules.
        """
        in_list = list(in_nodes) if in_nodes is not None else []
        out_list = list(out_nodes) if out_nodes is not None else []

        for dep_id in in_list + out_list:
            if dep_id not in self.nodes:
                raise BeliefNotFoundError(f"Referenced dependency node {dep_id!r} does not exist.")

        # Validate key-level acyclicity for any explicit cross-key or inferred dependencies.
        for dep_id in in_list:
            dep_key = self.nodes[dep_id].key
            ok = self._register_key_edge(
                dep_key,
                key,
                reason=f"in-justification {dep_id} -> {key}",
                raise_on_cycle=raise_on_cycle,
            )
            if not ok:
                in_list = [nid for nid in in_list if nid != dep_id]

        for dep_id in out_list:
            dep_key = self.nodes[dep_id].key
            ok = self._register_key_edge(
                dep_key,
                key,
                reason=f"out-justification {dep_id} -> {key}",
                raise_on_cycle=raise_on_cycle,
            )
            if not ok:
                out_list = [nid for nid in out_list if nid != dep_id]

        self.turn += 1
        node_id = self._next_node_id("n")
        kind = "inferred" if (in_list or out_list) else "premise"
        just = Justification(in_list=list(in_list), out_list=list(out_list), kind=kind, note=note)

        node = BeliefNode(
            node_id=node_id,
            key=key,
            value=value,
            turn=self.turn,
            justifications=[just],
            label=Label.IN,
            is_derived=False,
            pinned=pinned,
            metadata=dict(metadata) if metadata else {},
        )
        self.nodes[node_id] = node
        self._base_justifications[node_id] = [just.clone()]

        older_ids = self._key_nodes.setdefault(key, [])
        for old_id in older_ids:
            old_node = self.nodes.get(old_id)
            if old_node is None:
                continue
            for j in old_node.justifications:
                if node_id not in j.out_list:
                    j.out_list.append(node_id)
        older_ids.append(node_id)

        if self.cycle_guard:
            self.Relabel()
            self._propagate_relational_rules()
        else:
            try:
                self.Relabel()
                self._propagate_relational_rules()
            except CycleDetectedError:
                pass
        return node

    # Snake_case alias for ergonomic Python usage
    assert_belief = Assert

    def Reinstate(self, key: str, value: Any) -> BeliefNode:
        """Reinstate the latest belief node matching (key, value) per Theorem 2.

        Finds the latest node with `(key, value)`, clears justifications of superseding
        nodes created after it, restores its own base justification if it had been
        cleared by an earlier revert, ensures older nodes for `key` remain superseded,
        and runs single-pass `Relabel()` to restore dependents and relational derivations.
        """
        node_ids = self._key_nodes.get(key, [])
        target: Optional[BeliefNode] = None
        for nid in reversed(node_ids):
            cand = self.nodes.get(nid)
            if cand is not None and not cand.is_derived and cand.value == value:
                target = cand
                break
        if target is None:
            for nid in reversed(node_ids):
                cand = self.nodes.get(nid)
                if cand is not None and cand.value == value:
                    target = cand
                    break
        if target is None:
            raise BeliefNotFoundError(f"No belief node found for key={key!r}, value={value!r}.")

        self.turn += 1
        superseding_ids: List[str] = []
        older_ids: List[str] = []

        for nid in node_ids:
            other = self.nodes.get(nid)
            if other is None or other.node_id == target.node_id:
                continue
            if other.turn > target.turn:
                superseding_ids.append(other.node_id)
            elif other.turn < target.turn:
                older_ids.append(other.node_id)

        # Clear justifications of superseding nodes so they transition to OUT.
        for sup_id in superseding_ids:
            sup_node = self.nodes[sup_id]
            sup_node.justifications.clear()

        # If target itself had its justifications cleared by a previous revert, restore its base justification.
        if not target.justifications:
            base = self._base_justifications.get(target.node_id)
            if base:
                restored = [j.clone() for j in base]
            else:
                restored = [Justification(in_list=[], out_list=[], kind="premise", note="reinstated")]
            for j in restored:
                for sup_id in superseding_ids:
                    if sup_id not in j.out_list:
                        j.out_list.append(sup_id)
            target.justifications = restored

        # Guarantee older nodes for the same key are superseded by target (if not already).
        for old_id in older_ids:
            old_node = self.nodes[old_id]
            for j in old_node.justifications:
                if target.node_id not in j.out_list:
                    j.out_list.append(target.node_id)

        self.Relabel()
        self._propagate_relational_rules()
        return target

    reinstate_belief = Reinstate

    def Relabel(self) -> Dict[str, Label]:
        """Single-pass O(V + E) topological TMS labeling (Algorithm 1).

        Evaluates Eq. 1: L(n) = IN iff exists j in justifications(n) with all in(j) IN and all out(j) OUT.
        Raises CycleDetectedError if the node dependency graph contains a cycle.
        """
        node_ids = list(self.nodes.keys())
        adj: Dict[str, Set[str]] = {nid: set() for nid in node_ids}
        in_degree: Dict[str, int] = {nid: 0 for nid in node_ids}

        for nid, node in self.nodes.items():
            deps: Set[str] = set()
            for j in node.justifications:
                for u in j.in_list:
                    if u in self.nodes:
                        deps.add(u)
                for w in j.out_list:
                    if w in self.nodes:
                        deps.add(w)
            for dep in deps:
                adj[dep].add(nid)
                in_degree[nid] += 1

        # Deterministic Kahn topological queue
        queue: deque[str] = deque(
            nid for nid in node_ids if in_degree[nid] == 0
        )
        labels: Dict[str, Label] = {}
        processed = 0

        while queue:
            u = queue.popleft()
            processed += 1
            node = self.nodes[u]
            is_in = any(j.is_valid(labels) for j in node.justifications)
            labels[u] = Label.IN if is_in else Label.OUT

            for v in adj[u]:
                in_degree[v] -= 1
                if in_degree[v] == 0:
                    queue.append(v)

        if processed < len(node_ids):
            remaining = {nid for nid in node_ids if nid not in labels}
            cycle = self._find_node_cycle(adj, remaining)
            raise CycleDetectedError(
                f"Cannot topologically relabel cyclic node graph: {' -> '.join(cycle)}",
                cycle=cycle,
            )

        for nid, label in labels.items():
            self.nodes[nid].label = label

        self.relabel_count += 1
        return labels

    relabel = Relabel

    def relabel_naive_sweep(
        self,
        *,
        max_iterations: int = 50,
        mode: str = "sequential",
        initial_label: Label = Label.OUT,
    ) -> SweepResult:
        """Naive iterative fixed-point sweep over Equation 1.

        On acyclic graphs this converges to the exact same labeling as `Relabel()`.
        On cyclic LLM-inferred graphs (especially odd negative cycles via `out_list`),
        it exposes non-convergent oscillation.
        """
        if mode not in ("sequential", "synchronous"):
            raise ValueError(f"Unsupported sweep mode {mode!r}; expected 'sequential' or 'synchronous'.")

        node_ids = list(self.nodes.keys())
        labels: Dict[str, Label] = {nid: initial_label for nid in node_ids}
        history: List[Dict[str, str]] = [{nid: lbl.value for nid, lbl in labels.items()}]
        seen_states: Dict[Tuple[Tuple[str, str], ...], int] = {
            tuple((nid, labels[nid].value) for nid in node_ids): 0
        }

        converged = False
        oscillation_start: Optional[int] = None

        for iteration in range(1, max_iterations + 1):
            if mode == "synchronous":
                next_labels: Dict[str, Label] = {}
                for nid in node_ids:
                    node = self.nodes[nid]
                    is_in = any(j.is_valid(labels) for j in node.justifications)
                    next_labels[nid] = Label.IN if is_in else Label.OUT
                changed = next_labels != labels
                labels = next_labels
            else:
                changed = False
                for nid in node_ids:
                    node = self.nodes[nid]
                    is_in = any(j.is_valid(labels) for j in node.justifications)
                    new_lbl = Label.IN if is_in else Label.OUT
                    if new_lbl != labels[nid]:
                        labels[nid] = new_lbl
                        changed = True

            snapshot = {nid: labels[nid].value for nid in node_ids}
            history.append(snapshot)
            state_key = tuple((nid, labels[nid].value) for nid in node_ids)

            if not changed:
                converged = True
                break

            if state_key in seen_states and oscillation_start is None:
                oscillation_start = seen_states[state_key]
            else:
                seen_states[state_key] = iteration

        oscillating_nodes: List[str] = []
        if not converged:
            window = history[oscillation_start:] if oscillation_start is not None else history[max(0, len(history) - 6):]
            for nid in node_ids:
                distinct = {snap[nid] for snap in window}
                if len(distinct) > 1:
                    oscillating_nodes.append(nid)

        for nid, lbl in labels.items():
            self.nodes[nid].label = lbl

        return SweepResult(
            converged=converged,
            iterations=len(history) - 1,
            max_iterations=max_iterations,
            oscillating_nodes=oscillating_nodes,
            history=history,
            final_labels=dict(labels),
        )

    # ------------------------------------------------------------------
    # Novel Extension (a): Relational / Derived Justifications
    # ------------------------------------------------------------------

    def derive(
        self,
        key: str,
        parents: Sequence[str],
        compute_fn: Callable[..., Any],
        *,
        policy: str = "recompute",
        description: str = "",
        raise_on_cycle: bool = True,
        spec: Optional[Dict[str, Any]] = None,
    ) -> Optional[RelationalRule]:
        """Register a relational derivation rule `key = compute_fn(parents)` with policy 'recompute' or 'retract'.

        Checks the key-level reference graph for cycles before adding edges, and immediately
        evaluates the rule if all parent keys currently have active IN nodes.
        """
        parent_tuple = tuple(parents)
        if not parent_tuple:
            raise ValueError("derive() requires at least one parent key.")
        if policy not in ("recompute", "retract"):
            raise ValueError(f"Unsupported policy {policy!r}; expected 'recompute' or 'retract'.")

        # Validate all parent -> key edges before mutating graph (atomic Cycle Guard check).
        pending_edges: List[Tuple[str, str]] = []
        for parent_key in parent_tuple:
            cycle_path = self.check_key_acyclicity(parent_key, key)
            if cycle_path is not None:
                event = CycleGuardEvent(
                    turn=self.turn,
                    source_key=parent_key,
                    target_key=key,
                    cycle_path=cycle_path,
                    action="rejected" if self.cycle_guard else "allowed_unguarded",
                    reason=f"relational rule {parent_key} -> {key}",
                )
                self.cycle_guard_events.append(event)
                if self.cycle_guard:
                    if raise_on_cycle:
                        raise CycleDetectedError(
                            f"Cycle guard blocked relational rule {parent_key!r} -> {key!r}: "
                            f"{' -> '.join(cycle_path)}",
                            cycle=cycle_path,
                            edge=(parent_key, key),
                        )
                    return None
            pending_edges.append((parent_key, key))

        for src, dst in pending_edges:
            self._key_edges.setdefault(src, set()).add(dst)
            self._key_edges.setdefault(dst, set())

        rule_id = self._next_rule_id()
        rule = RelationalRule(
            rule_id=rule_id,
            target_key=key,
            parent_keys=parent_tuple,
            compute_fn=compute_fn,
            policy=policy,
            description=description,
            spec=dict(spec) if spec is not None else None,
        )
        self.rules[rule_id] = rule
        self._rules_by_target.setdefault(key, []).append(rule_id)
        for pkey in parent_tuple:
            self._rules_by_parent.setdefault(pkey, []).append(rule_id)

        self._propagate_relational_rules()
        return rule

    def _propagate_relational_rules(self) -> List[BeliefNode]:
        """Propagate relational rules in topological key order, creating derived nodes as needed."""
        if not self.rules:
            return []

        created: List[BeliefNode] = []
        topo_keys = self._topological_keys()
        changed = False

        for target_key in topo_keys:
            rule_ids = self._rules_by_target.get(target_key, [])
            for rule_id in rule_ids:
                rule = self.rules.get(rule_id)
                if rule is None or not rule.active:
                    continue

                parent_nodes: List[BeliefNode] = []
                all_active = True
                for pkey in rule.parent_keys:
                    pnode = self.get_active_node(pkey)
                    if pnode is None:
                        all_active = False
                        break
                    parent_nodes.append(pnode)

                if not all_active:
                    continue

                parent_ids = tuple(p.node_id for p in parent_nodes)
                index_key = (rule_id, parent_ids)
                existing_id = self._derived_index.get(index_key)
                if existing_id is not None and existing_id in self.nodes:
                    # Existing derived node for this exact parent tuple is already managed by Eq. 1.
                    continue

                # Under 'retract' policy, only derive on initial firing; subsequent parent changes retract.
                if rule.policy == "retract" and rule.has_fired:
                    continue

                parent_values = {p.key: p.value for p in parent_nodes}
                derived_value = rule.evaluate(parent_values)

                derived_id = self._next_node_id("d")
                just = Justification(
                    in_list=list(parent_ids),
                    out_list=[],
                    kind="derived",
                    rule_id=rule_id,
                    note=rule.description or f"{rule.target_key} = f({', '.join(rule.parent_keys)})",
                )
                derived_node = BeliefNode(
                    node_id=derived_id,
                    key=rule.target_key,
                    value=derived_value,
                    turn=self.turn,
                    justifications=[just],
                    label=Label.IN,
                    is_derived=True,
                    rule_id=rule_id,
                    metadata={"policy": rule.policy, "parent_keys": list(rule.parent_keys)},
                )
                self.nodes[derived_id] = derived_node
                self._base_justifications[derived_id] = [just.clone()]
                self._key_nodes.setdefault(rule.target_key, []).append(derived_id)
                self._derived_index[index_key] = derived_id
                rule.has_fired = True
                created.append(derived_node)
                changed = True

                # Immediately relabel so downstream multi-hop rules see this new derived node as IN.
                if self.cycle_guard:
                    self.Relabel()

        if changed and self.cycle_guard:
            self.Relabel()
        return created

    # ------------------------------------------------------------------
    # Novel Extension (b): LLM-Inferred Edge Attachment with Cycle Guard
    # ------------------------------------------------------------------

    def add_inferred_edge(
        self,
        source_node_id: str,
        target_node_id: str,
        *,
        edge_type: str = "out",
        raise_on_cycle: bool = True,
        note: str = "llm-inferred",
    ) -> bool:
        """Attach an LLM-inferred dependency edge from source_node -> target_node.

        `edge_type="out"` adds `source_node_id` to `target_node`'s `out_list` (defeasible/negation link).
        `edge_type="in"` adds `source_node_id` to `target_node`'s `in_list` (support link).
        Protected by the key-level Cycle Guard when `self.cycle_guard` is True.
        """
        if edge_type not in ("in", "out"):
            raise ValueError(f"Unsupported edge_type {edge_type!r}; expected 'in' or 'out'.")
        if source_node_id not in self.nodes:
            raise BeliefNotFoundError(f"Source node {source_node_id!r} not found.")
        if target_node_id not in self.nodes:
            raise BeliefNotFoundError(f"Target node {target_node_id!r} not found.")

        src_node = self.nodes[source_node_id]
        dst_node = self.nodes[target_node_id]

        ok = self._register_key_edge(
            src_node.key,
            dst_node.key,
            reason=f"llm-inferred {edge_type}-edge {source_node_id}({src_node.key}) -> {target_node_id}({dst_node.key})",
            raise_on_cycle=raise_on_cycle,
            allow_same_key_supersession=False,
        )
        if not ok:
            return False

        if not dst_node.justifications:
            dst_node.justifications.append(Justification(in_list=[], out_list=[], kind="inferred", note=note))

        for j in dst_node.justifications:
            target_list = j.in_list if edge_type == "in" else j.out_list
            if source_node_id not in target_list:
                target_list.append(source_node_id)

        if self.cycle_guard:
            self.Relabel()
        return True

    # ------------------------------------------------------------------
    # Novel Extension (c): Safe History Compaction
    # ------------------------------------------------------------------

    def pin_checkpoint(self, node_id: str) -> BeliefNode:
        """Mark a belief node as a pinned revert checkpoint protected from compaction."""
        node = self.nodes.get(node_id)
        if node is None:
            raise BeliefNotFoundError(f"Node {node_id!r} not found.")
        node.pinned = True
        return node

    def compact(
        self,
        *,
        keep_last_per_key: int = 1,
        preserve_initial: bool = False,
        pinned_node_ids: Optional[Iterable[str]] = None,
        keep_values: Optional[Mapping[str, Iterable[Any]]] = None,
    ) -> CompactionReport:
        """Prune unreachable superseded OUT nodes while preserving active state and revert checkpoints.

        Invariants preserved:
        1. All active (IN) nodes and their supporting ancestors are retained.
        2. Explicitly pinned nodes, `keep_last_per_key` recent superseded premise nodes per key,
           optional initial nodes, and optional `keep_values` checkpoints are retained.
        3. Derived nodes whose entire `in_list` is contained within preserved nodes are retained
           so `Reinstate` cleanly restores derived dependents (including `retract` policy nodes).
        4. Pruned always-OUT node IDs are stripped from remaining `out_list`s so Eq. 1 active state
           is strictly invariant before and after compaction.
        """
        if keep_last_per_key < 0:
            raise ValueError("keep_last_per_key must be >= 0.")

        nodes_before = len(self.nodes)
        extra_pinned: Set[str] = set(pinned_node_ids) if pinned_node_ids is not None else set()
        preserved: Set[str] = set()
        checkpoint_ids: Set[str] = set()

        # 1. Preserve all active IN nodes and explicitly pinned nodes.
        for nid, node in self.nodes.items():
            if node.label == Label.IN:
                preserved.add(nid)
            if node.pinned or nid in extra_pinned:
                preserved.add(nid)
                if node.label == Label.OUT:
                    checkpoint_ids.add(nid)

        # 2. Preserve per-key revert checkpoints (initial, keep_values, and last N superseded premise nodes).
        for key, nids in self._key_nodes.items():
            premise_nodes = [self.nodes[nid] for nid in nids if nid in self.nodes and not self.nodes[nid].is_derived]
            if not premise_nodes:
                continue

            if preserve_initial:
                first_node = premise_nodes[0]
                preserved.add(first_node.node_id)
                if first_node.label == Label.OUT:
                    checkpoint_ids.add(first_node.node_id)

            if keep_values and key in keep_values:
                wanted = list(keep_values[key])
                for val in wanted:
                    for cand in reversed(premise_nodes):
                        if cand.value == val:
                            preserved.add(cand.node_id)
                            if cand.label == Label.OUT:
                                checkpoint_ids.add(cand.node_id)
                            break

            if keep_last_per_key > 0:
                out_premises = [n for n in premise_nodes if n.label == Label.OUT]
                for cp in out_premises[-keep_last_per_key:]:
                    preserved.add(cp.node_id)
                    checkpoint_ids.add(cp.node_id)

        # 3. Closure: include in_list ancestors of preserved nodes, and derived/dependent nodes
        # whose in_list parents are ALL preserved (so reverting to a checkpoint restores dependents).
        changed = True
        while changed:
            changed = False
            for nid in list(preserved):
                node = self.nodes.get(nid)
                if node is None:
                    continue
                for j in node.justifications:
                    for dep_id in j.in_list:
                        if dep_id in self.nodes and dep_id not in preserved:
                            preserved.add(dep_id)
                            changed = True

            for nid, node in self.nodes.items():
                if nid in preserved:
                    continue
                if not node.justifications:
                    continue
                # Preserve derived or explicitly dependent nodes whose in_list support is completely preserved.
                for j in node.justifications:
                    if j.in_list and all(dep_id in preserved for dep_id in j.in_list):
                        preserved.add(nid)
                        changed = True
                        break

        pruned_ids = [nid for nid in self.nodes.keys() if nid not in preserved]
        pruned_set = set(pruned_ids)

        if pruned_set:
            for pid in pruned_ids:
                self.nodes.pop(pid, None)
                self._base_justifications.pop(pid, None)

            for key in list(self._key_nodes.keys()):
                self._key_nodes[key] = [nid for nid in self._key_nodes[key] if nid not in pruned_set]

            self._derived_index = {
                k: v for k, v in self._derived_index.items() if v not in pruned_set and all(p not in pruned_set for p in k[1])
            }

            # Strip pruned always-OUT node IDs from remaining justifications' out_lists.
            for node in self.nodes.values():
                for j in node.justifications:
                    j.out_list = [oid for oid in j.out_list if oid not in pruned_set]
                base = self._base_justifications.get(node.node_id)
                if base:
                    for bj in base:
                        bj.out_list = [oid for oid in bj.out_list if oid not in pruned_set]

            if self.cycle_guard:
                self.Relabel()

        nodes_after = len(self.nodes)
        reduction_ratio = (len(pruned_ids) / nodes_before) if nodes_before > 0 else 0.0
        return CompactionReport(
            nodes_before=nodes_before,
            nodes_after=nodes_after,
            pruned_count=len(pruned_ids),
            pruned_node_ids=pruned_ids,
            preserved_checkpoints=sorted(checkpoint_ids),
            reduction_ratio=round(reduction_ratio, 4),
        )

    # ------------------------------------------------------------------
    # Queries & Provenance Receipts
    # ------------------------------------------------------------------

    def get_active_node(self, key: str) -> Optional[BeliefNode]:
        """Return the currently active (IN) BeliefNode for `key`, or None if retracted/unset."""
        for nid in reversed(self._key_nodes.get(key, [])):
            node = self.nodes.get(nid)
            if node is not None and node.label == Label.IN:
                return node
        return None

    def get_active_state(self) -> Dict[str, Any]:
        """Return mapping of all keys that currently have an active (IN) belief to their values."""
        state: Dict[str, Any] = {}
        for key in sorted(self._key_nodes.keys()):
            active = self.get_active_node(key)
            if active is not None:
                state[key] = active.value
        return state

    def explain_receipt(self, key_or_node_id: str, *, _visited: Optional[Set[str]] = None) -> Dict[str, Any]:
        """Return a structured provenance receipt explaining why a belief is IN or OUT."""
        node: Optional[BeliefNode]
        if key_or_node_id in self.nodes:
            node = self.nodes[key_or_node_id]
        elif key_or_node_id in self._key_nodes:
            node = self.get_active_node(key_or_node_id)
            if node is None and self._key_nodes[key_or_node_id]:
                node = self.nodes.get(self._key_nodes[key_or_node_id][-1])
        else:
            node = None

        if node is None:
            raise BeliefNotFoundError(f"No belief or node found for {key_or_node_id!r}.")

        visited = set(_visited) if _visited is not None else set()
        labels = {nid: n.label for nid, n in self.nodes.items()}

        just_entries: List[Dict[str, Any]] = []
        provenance_children: List[Dict[str, Any]] = []

        visited.add(node.node_id)
        for j in node.justifications:
            in_refs = [
                self.nodes[uid].to_summary()
                if uid in self.nodes
                else {"node_id": uid, "label": Label.OUT.value, "pruned": True}
                for uid in j.in_list
            ]
            out_refs = [
                self.nodes[wid].to_summary()
                if wid in self.nodes
                else {"node_id": wid, "label": Label.OUT.value, "pruned": True}
                for wid in j.out_list
            ]
            just_entries.append(
                {
                    "kind": j.kind,
                    "rule_id": j.rule_id,
                    "note": j.note,
                    "valid": j.is_valid(labels),
                    "in_list": in_refs,
                    "out_list": out_refs,
                }
            )
            for uid in j.in_list:
                if uid in self.nodes and uid not in visited:
                    provenance_children.append(self.explain_receipt(uid, _visited=visited))

        history = [
            self.nodes[nid].to_summary()
            for nid in self._key_nodes.get(node.key, [])
            if nid in self.nodes
        ]

        rule_info: Optional[Dict[str, Any]] = None
        if node.rule_id and node.rule_id in self.rules:
            rule = self.rules[node.rule_id]
            rule_info = {
                "rule_id": rule.rule_id,
                "target_key": rule.target_key,
                "parent_keys": list(rule.parent_keys),
                "policy": rule.policy,
                "description": rule.description,
            }

        return {
            "node": node.to_summary(),
            "rule": rule_info,
            "justifications": just_entries,
            "provenance": provenance_children,
            "key_history": history,
        }

    # ------------------------------------------------------------------
    # Lossless Snapshot Serialization (JSON / SQLite persistence support)
    # ------------------------------------------------------------------

    @staticmethod
    def _serialize_justification(j: Justification) -> Dict[str, Any]:
        return {
            "in_list": list(j.in_list),
            "out_list": list(j.out_list),
            "kind": j.kind,
            "rule_id": j.rule_id,
            "note": j.note,
        }

    @staticmethod
    def _deserialize_justification(data: Mapping[str, Any]) -> Justification:
        return Justification(
            in_list=[str(x) for x in data.get("in_list", [])],
            out_list=[str(x) for x in data.get("out_list", [])],
            kind=str(data.get("kind", "premise")),
            rule_id=data.get("rule_id"),
            note=str(data.get("note", "")),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the complete ledger state (nodes, rules, DAG edges, checkpoints, counters)."""
        nodes_payload = [
            {
                "node_id": n.node_id,
                "key": n.key,
                "value": n.value,
                "turn": n.turn,
                "label": n.label.value,
                "is_derived": n.is_derived,
                "rule_id": n.rule_id,
                "pinned": n.pinned,
                "metadata": dict(n.metadata),
                "justifications": [self._serialize_justification(j) for j in n.justifications],
            }
            for n in self.nodes.values()
        ]
        base_just_payload = {
            nid: [self._serialize_justification(j) for j in jlist]
            for nid, jlist in self._base_justifications.items()
        }
        rules_payload = [
            {
                "rule_id": r.rule_id,
                "target_key": r.target_key,
                "parent_keys": list(r.parent_keys),
                "policy": r.policy,
                "description": r.description,
                "active": r.active,
                "has_fired": r.has_fired,
                "spec": dict(r.spec) if r.spec is not None else None,
            }
            for r in self.rules.values()
        ]
        derived_index_payload = [
            {"rule_id": rule_id, "parent_ids": list(parent_ids), "node_id": nid}
            for (rule_id, parent_ids), nid in self._derived_index.items()
        ]
        return {
            "schema_version": 1,
            "cycle_guard": self.cycle_guard,
            "turn": self.turn,
            "node_counter": self._node_counter,
            "rule_counter": self._rule_counter,
            "relabel_count": self.relabel_count,
            "nodes": nodes_payload,
            "base_justifications": base_just_payload,
            "key_nodes": {k: list(v) for k, v in self._key_nodes.items()},
            "key_edges": {k: sorted(v) for k, v in self._key_edges.items()},
            "rules": rules_payload,
            "derived_index": derived_index_payload,
            "cycle_guard_events": [ev.to_dict() for ev in self.cycle_guard_events],
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        rule_resolver: Optional[Callable[[Mapping[str, Any], Sequence[str]], Callable[..., Any]]] = None,
    ) -> ReceiptsLedger:
        """Restore a ReceiptsLedger from a `to_dict()` snapshot."""
        ledger = cls(cycle_guard=bool(data.get("cycle_guard", True)))
        ledger.turn = int(data.get("turn", 0))
        ledger._node_counter = int(data.get("node_counter", 0))
        ledger._rule_counter = int(data.get("rule_counter", 0))
        ledger.relabel_count = int(data.get("relabel_count", 0))

        for nd in data.get("nodes", []):
            node = BeliefNode(
                node_id=str(nd["node_id"]),
                key=str(nd["key"]),
                value=nd["value"],
                turn=int(nd["turn"]),
                justifications=[
                    cls._deserialize_justification(jd) for jd in nd.get("justifications", [])
                ],
                label=Label(str(nd.get("label", Label.IN.value))),
                is_derived=bool(nd.get("is_derived", False)),
                rule_id=nd.get("rule_id"),
                pinned=bool(nd.get("pinned", False)),
                metadata=dict(nd.get("metadata") or {}),
            )
            ledger.nodes[node.node_id] = node

        for nid, jlist in (data.get("base_justifications") or {}).items():
            ledger._base_justifications[str(nid)] = [
                cls._deserialize_justification(jd) for jd in jlist
            ]

        for k, nids in (data.get("key_nodes") or {}).items():
            ledger._key_nodes[str(k)] = [str(x) for x in nids]

        for src, dsts in (data.get("key_edges") or {}).items():
            ledger._key_edges[str(src)] = {str(x) for x in dsts}

        for rd in data.get("rules", []):
            parent_keys = tuple(str(p) for p in rd["parent_keys"])
            spec = rd.get("spec")
            compute_fn: Optional[Callable[..., Any]] = None
            if spec is not None and rule_resolver is not None:
                compute_fn = rule_resolver(spec, parent_keys)
            if compute_fn is None:
                # Fallback no-op marker if a non-MCP Python lambda rule was serialized without a spec.
                def _unserialized_rule(values: Mapping[str, Any]) -> Any:
                    raise ValueError("Relational rule has no serializable spec; re-register compute_fn.")
                compute_fn = _unserialized_rule
            rule = RelationalRule(
                rule_id=str(rd["rule_id"]),
                target_key=str(rd["target_key"]),
                parent_keys=parent_keys,
                compute_fn=compute_fn,
                policy=str(rd.get("policy", "recompute")),
                description=str(rd.get("description", "")),
                active=bool(rd.get("active", True)),
                has_fired=bool(rd.get("has_fired", False)),
                spec=dict(spec) if spec is not None else None,
            )
            ledger.rules[rule.rule_id] = rule
            ledger._rules_by_target.setdefault(rule.target_key, []).append(rule.rule_id)
            for pkey in parent_keys:
                ledger._rules_by_parent.setdefault(pkey, []).append(rule.rule_id)

        for entry in data.get("derived_index", []):
            idx_key = (str(entry["rule_id"]), tuple(str(p) for p in entry["parent_ids"]))
            ledger._derived_index[idx_key] = str(entry["node_id"])

        for ev in data.get("cycle_guard_events", []):
            ledger.cycle_guard_events.append(
                CycleGuardEvent(
                    turn=int(ev["turn"]),
                    source_key=str(ev["source_key"]),
                    target_key=str(ev["target_key"]),
                    cycle_path=[str(x) for x in ev.get("cycle_path", [])],
                    action=str(ev.get("action", "rejected")),
                    reason=str(ev.get("reason", "")),
                )
            )

        if ledger.cycle_guard and ledger.nodes:
            saved_count = ledger.relabel_count
            ledger.Relabel()
            ledger.relabel_count = saved_count
        return ledger
