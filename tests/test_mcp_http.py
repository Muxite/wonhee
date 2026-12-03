"""--http switches the MCP server to streamable HTTP with Host-header protection; stdio stays the default."""
from wonhee import mcp_server


def test_stdio_is_default(monkeypatch):
    calls = []
    monkeypatch.setattr(mcp_server.mcp, "run", lambda transport="stdio": calls.append(transport))
    mcp_server.main([])
    assert calls == ["stdio"]


def test_http_allows_extra_hosts(monkeypatch):
    calls = []
    monkeypatch.setattr(mcp_server.mcp, "run", lambda transport="stdio": calls.append(transport))
    monkeypatch.setenv("WONHEE_MCP_ALLOWED_HOSTS", "b.example")
    mcp_server.main(["--http", "--port", "9999", "--allow-host", "a.example"])
    assert calls == ["streamable-http"]
    ts = mcp_server.mcp.settings.transport_security
    assert ts.enable_dns_rebinding_protection
    assert {"a.example", "a.example:*", "b.example", "localhost:*"} <= set(ts.allowed_hosts)
    assert mcp_server.mcp.settings.port == 9999
