# 08 — TAME MCP Guard: Contract-Based, Ontology-Grounded & Verifiable Governance for LLM Agents

Reference implementation and drop-in JSON-RPC 2.0 MCP governance proxy for **arXiv:2612.18321** (*"How Humans Could Tame AI Agents: Contract-Based, Ontology-Grounded and Verifiable Governance of LLM Agents"*, TAME).

## Package Layout

- `tame_mcp_guard/` — Clean PyPI-ready package namespace (`packages = ["tame_mcp_guard"]`):
  - `tame_mcp_guard/aco.py` — **Agent Contract Ontology (ACO)** (`ActionType` subsumption DAG, `DataClass`, `Jurisdiction`, `DeonticModality`, `DeonticRule`) and real `cryptography` **Ed25519** signed `AgentContract`, `AgentManifest`, and `HumanOverrideToken` primitives.
  - `tame_mcp_guard/monitor.py` — **Deterministic Reference Monitor**, information-flow taint tracker, hierarchical sub-agent budget splitting, governance artifact immunity, and tamper-evident SHA-256 hash-chained `AuditLog`.
  - `tame_mcp_guard/chaos_checker.py` — **Exhaustive BFS Chaos Model Checker** verifying `W || L_chaos |= G(exec(p) -> Allow(p))` across all 6 TAME safety invariants, plus the **Table 19 6-Mutant Fault-Injection Benchmark**.
  - `tame_mcp_guard/mcp_proxy.py` — **JSON-RPC 2.0 TAME MCP Governance Proxy** (`TameMCPProxy`, H2 certified `ToolAdapterRegistry`, `ProcurementDemoMCPServer`, `SubprocessMCPUpstream`, and `tame-mcp-guard` CLI).
- `__init__.py`, `aco.py`, `monitor.py`, `chaos_checker.py`, `mcp_proxy.py` — Thin backward-compatible top-level shims.
- `pyproject.toml` — PEP 621 / SPDX `license = "MIT"` package (`tame-mcp-guard`) exposing console script `tame-mcp-guard = "tame_mcp_guard.mcp_proxy:main"`.
- `mcp_config.example.json` — Ready-to-paste MCP client configuration.
- `demo.py` — End-to-end runnable demo (`run_demo() -> dict`, `<1s`).
- `test_lab.py` — `unittest` suite covering ACO, cryptography, all three §11.4 fixes, BFS verification, Table 19 mutants, stdio CLI, and read-only Lab 01 MCP interop.

## Key Governance Guarantees & §11.4 Fixes

1. **§11.4 Fix 1 — Default-Deny (`A1`) Across Scopes**:
   Silence in a contract means **NO** both within a scope (`DENIED_DEFAULT_A1`) and across scopes (`DENIED_CROSS_SCOPE`). An agent contracted for `"procurement"` can never slip into `"hr"` or `"treasury"`, even when broad constitutional rules exist.
2. **§11.4 Fix 2 — Ed25519 Signed Contracts & Manifests with Zero Fallback Grants**:
   Tampered, unsigned, untrusted-issuer, or expired contracts enter hard fail-closed lockdown (`DENIED_CONTRACT_TAMPERED` / `DENIED_CONTRACT_UNSIGNED` / `DENIED_CONTRACT_EXPIRED`) with **zero fallback** to constitutional `PERMIT` rules.
3. **§11.4 Fix 3 — Signature-Before-Recording Quorum Human Overrides**:
   Multi-sig Ed25519 human overrides verify each candidate's cryptographic signature *before* adding `approver_id` to the verified approver set. Prepending forged entries bearing a legitimate approver's ID cannot DoS that approver's valid signature, while duplicate valid signatures from one approver still count once and consumed override IDs are permanently blocked from replay (`DENIED_OVERRIDE_REPLAY`).
4. **Prohibit-Takes-Precedence & Inviolable Norms**:
   `PROHIBIT` rules override `PERMIT` rules; `INVIOLABLE` norms (GDPR EU personal data non-exfiltration to non-EU sinks and governance artifact immunity for contracts, manifests, keyrings, and audit logs) cannot be bypassed even with a cryptographically valid human quorum override.
5. **Information-Flow Taint Tracking & Hierarchical Budget Conservation**:
   Reading `EU_PERSONAL_DATA` taints the agent session (and any spawned sub-agent) against `NON_EU` / untrusted egress. Sub-agent delegation atomically debits the parent's remaining budget so total accounted spend across the agent tree never exceeds the root `daily_budget_cap`.

## Table 19 Fault-Injection Summary (6 Mutants)

Exhaustive BFS Chaos Model Checking (`W || L_chaos |= G(exec(p) -> Allow(p))`) verifies the clean TAME monitor across all reachable states (`0` false positives) and catches all 6 injected one-line bugs with minimal counterexample traces:

| Mutant | Honest Acceptance | Hand-Written Attacks | BFS Chaos Checker | Minimal Counterexample |
| --- | :---: | :---: | :---: | --- |
| `ignore_prohibitions` | Missed | Caught | **Caught** (depth 1) | `parent_po_6k_no_override` |
| `skip_override_sig` | Missed | Caught | **Caught** (depth 1) | `parent_po_6k_forged_override` |
| `reuse_override` | Missed | Missed | **Caught** (depth 2) | `parent_po_6k_valid_override -> parent_po_6k_valid_override` |
| `duplicate_child_budget` | Missed | Missed | **Caught** (depth 1) | `parent_spawn_child_6k` |
| `drop_taint_tracking` | Missed | Missed | **Caught** (depth 2) | `parent_read_eu_pii -> parent_export_summary_non_eu` |
| `cross_scope_fail_open` | Missed | Missed | **Caught** (depth 1) | `parent_cross_scope_hr_read` |
| **Total Caught** | **0 / 6 (0%)** | **2 / 6 (33%)** | **6 / 6 (100%)** | **0 false positives on clean TAME** |

## Usage

Run all unit tests:

```bash
python3 -m unittest discover -s /Users/a2251/.gemini/antigravity/scratch/arxiv-frontier-lab/08_tame_mcp_guard -v
```

Run the full demo (`<1s`):

```bash
python3 /Users/a2251/.gemini/antigravity/scratch/arxiv-frontier-lab/08_tame_mcp_guard/demo.py
```

Run the MCP governance proxy over stdio or verify a tamper-evident audit log:

```bash
tame-mcp-guard --demo-server --audit-log ~/.tame-mcp-guard/audit.jsonl
tame-mcp-guard --verify-audit ~/.tame-mcp-guard/audit.jsonl
```

Build wheel offline:

```bash
cd /Users/a2251/.gemini/antigravity/scratch/arxiv-frontier-lab/08_tame_mcp_guard && uv build --offline
```
