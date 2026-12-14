from __future__ import annotations

try:
    from .tame_mcp_guard.mcp_proxy import (
        MCP_PROTOCOL_VERSION,
        SERVER_NAME,
        SERVER_VERSION,
        TAME_POLICY_DENIED_ERROR_CODE,
        CertifiedToolAdapter,
        ProcurementDemoMCPServer,
        SubprocessMCPUpstream,
        TameMCPProxy,
        ToolAdapterRegistry,
        build_arg_parser,
        build_demo_proxy,
        build_procurement_adapters,
        canonicalize_tool_path,
        classify_sink_jurisdiction,
        main,
    )
except ImportError:
    from tame_mcp_guard.mcp_proxy import (
        MCP_PROTOCOL_VERSION,
        SERVER_NAME,
        SERVER_VERSION,
        TAME_POLICY_DENIED_ERROR_CODE,
        CertifiedToolAdapter,
        ProcurementDemoMCPServer,
        SubprocessMCPUpstream,
        TameMCPProxy,
        ToolAdapterRegistry,
        build_arg_parser,
        build_demo_proxy,
        build_procurement_adapters,
        canonicalize_tool_path,
        classify_sink_jurisdiction,
        main,
    )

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
