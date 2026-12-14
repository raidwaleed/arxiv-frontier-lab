from __future__ import annotations

try:
    from .receipts_mcp.mcp_server import (
        LedgerStorage,
        ReceiptsMCPServer,
        build_arg_parser,
        compile_safe_expression,
        main,
        resolve_rule_spec,
    )
except ImportError:
    from receipts_mcp.mcp_server import (
        LedgerStorage,
        ReceiptsMCPServer,
        build_arg_parser,
        compile_safe_expression,
        main,
        resolve_rule_spec,
    )

__all__ = [
    "LedgerStorage",
    "ReceiptsMCPServer",
    "build_arg_parser",
    "compile_safe_expression",
    "main",
    "resolve_rule_spec",
]

if __name__ == "__main__":
    raise SystemExit(main())
