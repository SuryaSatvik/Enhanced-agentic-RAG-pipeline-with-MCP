"""ToolRegistry + configuration tests (spec's six MCP servers)."""
from __future__ import annotations

import pytest

from src.config import (
    LayerConfig, ServerConfig, ToolSpec, TransportConfig, TransportKind, default_config,
)
from src.registry import SchemaValidationError, ToolRegistry, UnknownToolError
from src.backends import make_hr_handler


def _registry():
    return ToolRegistry(default_config(),
                        handler_factories={"hr": lambda: make_hr_handler()})


def test_default_config_lists_the_six_named_mcp_servers():
    cfg = default_config()
    names = {s.name for s in cfg.servers}
    assert names == {"filesystem", "vector_db", "employee_db",
                     "hris_calendar", "web_search", "python_exec"}
    cfg.validate()


def test_registry_indexes_spec_tools():
    reg = _registry()
    for tool in ("list_files", "read_file", "search_files", "vector_search",
                 "get_by_id", "get_my_profile", "get_leave_balance",
                 "check_eligibility", "check_calendar", "submit_leave_request",
                 "web_search", "fetch_url", "run_python"):
        assert reg.has_tool(tool), tool
    assert not reg.has_tool("compound_lookup")  # the off-domain tool is gone


def test_unknown_tool_spec_raises():
    with pytest.raises(UnknownToolError):
        _registry().get_spec("ghost")


def test_validate_required_and_type():
    reg = _registry()
    with pytest.raises(SchemaValidationError):
        reg.validate_arguments("vector_search", {})              # missing query
    with pytest.raises(SchemaValidationError):
        reg.validate_arguments("vector_search", {"query": "x", "k": "five"})  # bad type
    reg.validate_arguments("vector_search", {"query": "x", "k": 5,
                                             "filter": {"applies_to_grade": "M3"}})


def test_vector_search_authority_is_signed_corpus():
    assert _registry().get_spec("vector_search").authority == 100
    assert _registry().get_spec("web_search").authority == 10


def test_duplicate_tool_name_rejected():
    s1 = ServerConfig(name="a", transport=TransportConfig(
        kind=TransportKind.IN_MEMORY, backend="hr"), tools=(ToolSpec(name="dup", server="a"),))
    s2 = ServerConfig(name="b", transport=TransportConfig(
        kind=TransportKind.IN_MEMORY, backend="hr"), tools=(ToolSpec(name="dup", server="b"),))
    with pytest.raises(ValueError):
        ToolRegistry(LayerConfig(servers=(s1, s2)),
                     handler_factories={"hr": lambda: make_hr_handler()})


def test_config_roundtrip_real_network_transport():
    cfg = LayerConfig.from_dict({
        "servers": [{
            "name": "x",
            "transport": {"kind": "streamable_http", "url": "https://h/mcp",
                          "headers": {"Authorization": "Bearer t"}},
            "tools": [{"name": "t", "source": "web_search", "authority": 10,
                       "params": [{"name": "q", "type": "string"}]}],
        }],
    })
    assert cfg.servers[0].transport.kind is TransportKind.STREAMABLE_HTTP


def test_http_transport_requires_url():
    with pytest.raises(ValueError):
        TransportConfig(kind=TransportKind.STREAMABLE_HTTP).validate()
