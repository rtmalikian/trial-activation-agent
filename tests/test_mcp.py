from trial_activation.mcp_server import MCPServer


def test_mcp_tools_list_and_search():
    server = MCPServer("data/protocol_docs")
    listed = server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    names = {t["name"] for t in listed["result"]["tools"]}
    assert {"search_protocol", "build_checklist", "record_review"} <= names

    called = server.handle(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "search_protocol",
                "arguments": {"query": "IRB approval timeline", "top_k": 2},
            },
        }
    )
    assert "irb_checklist" in called["result"]["content"][0]["text"]


def test_mcp_build_checklist_tool():
    server = MCPServer("data/protocol_docs")
    result = server.call_tool("build_checklist", {})
    assert result["tasks"]
    assert result["grounding_rate"] >= 0.8
