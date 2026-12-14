# 01 — Keep the Receipts: Justification Ledger for Dialogue Revision

Reference implementation of **arXiv:2612.18963** (*"Keep the Receipts: A Justification Ledger Helps Open LLMs Approach Frontier Performance on Dialogue Revision"*) built on **Doyle (1979)** Truth Maintenance Systems, extended with three Section 6 capabilities and a zero-dependency MCP JSON-RPC 2.0 server.

## Files

- `receipts_mcp/` — Clean PyPI package namespace (`receipts_mcp/__init__.py`, `receipts_mcp/ledger.py`, `receipts_mcp/mcp_server.py`):
  - `receipts_mcp/ledger.py` — Core Doyle (1979) TMS belief nodes, Eq. 1 labeling, `Assert`/`Reinstate` (Theorem 2), single-pass `O(V + E)` topological `Relabel` (Algorithm 1), `relabel_naive_sweep()`, lossless `to_dict()`/`from_dict()` snapshots, and three novel extensions.
  - `receipts_mcp/mcp_server.py` — Zero-dependency JSON-RPC 2.0 / MCP-compatible tool router (`ReceiptsMCPServer`, `LedgerStorage`, `main()`) exposing `assert_belief`, `reinstate_belief`, `add_relational_rule`, `get_active_state`, `explain_receipt`, and `compact_history`, with persistent atomic JSON & SQLite disk storage (`--storage <path>`), AST expression sandbox, and `stdio` transport.
- `ledger.py`, `mcp_server.py`, `__init__.py` — Thin backward-compatible re-export shims forwarding to `receipts_mcp`.
- `pyproject.toml` — Installable Python package `receipts-ledger-mcp` (SPDX `license = "MIT"`, `packages = ["receipts_mcp"]`) exposing console script `receipts-mcp = "receipts_mcp.mcp_server:main"`.
- `mcp_config.example.json` — Ready-to-paste MCP client configuration for Antigravity, Claude Desktop, and Cursor.
- `demo.py` — Runnable demonstration (`run_demo() -> dict`) covering Theorem 2 revision/revert/restate-then-revert, relational cascading, naive sweep oscillation vs. Cycle Guard stability, compaction savings, and an MCP roundtrip.
- `test_lab.py` — Comprehensive `unittest` test suite (including subprocess stdio JSON-RPC persistence & restart tests).
- `__init__.py` — Package exports.

## Core TMS & Novel Section 6 Extensions

1. **Doyle (1979) TMS + Theorem 2 Dialogue Revision**
   - Belief nodes `n = (node_id, key, value, turn, justifications)` with Support-List (`in_list`, `out_list`) justifications.
   - **Equation 1**: `L(n) = IN` iff there exists `j` in `justifications(n)` with all `in(j)` `IN` and all `out(j)` `OUT`.
   - `Assert(key, value)` adds a premise node and appends its ID to the `out_list` of older nodes sharing `key`.
   - `Reinstate(key, value)` finds the latest node matching `(key, value)`, clears superseding justifications, restores its base justification if previously cleared, and runs single-pass `O(V + E)` topological `Relabel()` (Algorithm 1) to restore dependent beliefs cleanly across revision, revert, and restate-then-revert sequences.

2. **Extension (a) — Relational / Derived Justifications (`derive()`)**
   - Registers `derive(key, parents, compute_fn, policy="recompute" | "retract")` rules (e.g., `check_out = check_in + stay_nights`, `client_url = base_url + api_version`).
   - Supports multi-hop cascading in topological key order, full recursive provenance receipts via `explain_receipt()`, automatic retraction on parent drift under `policy="retract"`, and exact restoration on `Reinstate()`.

3. **Extension (b) — Cycle Guard / Acyclicity Enforcer**
   - Checks the key-level reference graph before adding relational rules or LLM-inferred edges, blocking self-loops and multi-hop cycles with `CycleDetectedError` and structured `CycleGuardEvent` audit logs.
   - Guarantees Algorithm 1 `Relabel()` always terminates in a single `O(V + E)` pass with a unique labeling, avoiding the non-convergent oscillation exposed by `relabel_naive_sweep()` on cyclic odd negative loops.

4. **Extension (c) — Safe History Compaction (`compact()`)**
   - Prunes unreachable superseded `OUT` nodes while preserving all active `IN` nodes, configurable per-key revert checkpoints (`keep_last_per_key`, `preserve_initial`, pinned nodes, `keep_values`), and derived dependents of preserved checkpoints.
   - Strips pruned always-`OUT` IDs from remaining `out_list`s so active state is strictly invariant before and after compaction.

## Usage

Run the full `unittest` suite:

```bash
python3 -m unittest discover -s /Users/a2251/.gemini/antigravity/scratch/arxiv-frontier-lab/01_receipts_ledger -v
```

Run the end-to-end demo:

```bash
python3 /Users/a2251/.gemini/antigravity/scratch/arxiv-frontier-lab/01_receipts_ledger/demo.py
```

Run the MCP server over stdio (in-memory or with persistent JSON / SQLite disk storage):

```bash
# Direct invocation with persistent SQLite storage (auto-selected for .sqlite / .db)
python3 /Users/a2251/.gemini/antigravity/scratch/arxiv-frontier-lab/01_receipts_ledger/mcp_server.py --storage ~/.receipts-mcp/ledger.sqlite

# Or atomic JSON storage
python3 /Users/a2251/.gemini/antigravity/scratch/arxiv-frontier-lab/01_receipts_ledger/mcp_server.py --storage ~/.receipts-mcp/ledger.json
```

### Install as a Daily MCP Tool (`receipts-ledger-mcp` / `receipts-mcp`)

```bash
pip install receipts-ledger-mcp
# or editable from local checkout:
pip install -e /Users/a2251/.gemini/antigravity/scratch/arxiv-frontier-lab/01_receipts_ledger
receipts-mcp --storage ~/.receipts-mcp/ledger.sqlite
```

Paste `mcp_config.example.json` into your Antigravity / Claude Desktop / Cursor MCP configuration:

```json
{
  "mcpServers": {
    "receipts-ledger": {
      "command": "receipts-mcp",
      "args": ["--storage", "~/.receipts-mcp/ledger.sqlite"],
      "env": {}
    }
  }
}
```

