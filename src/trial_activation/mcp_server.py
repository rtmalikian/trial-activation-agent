"""MCP server exposing the activation agent as tools.

Implements the Model Context Protocol over stdio (JSON-RPC 2.0) so MCP
clients (Claude Code, IDE agents, other LangGraph agents) can call:

- ``search_protocol``      — hybrid search over the protocol corpus
- ``build_checklist``      — run the full activation agent
- ``record_review``        — human-in-the-loop decision capture
- ``pending_reviews``      — list checklists awaiting review

Run: ``python -m trial_activation.mcp_server --data-dir data/protocol_docs``
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from .agent import ActivationAgent
from .config import load_settings
from .review import ReviewQueue
from .schemas import ReviewDecision

TOOLS = [
    {
        "name": "search_protocol",
        "description": "Hybrid BM25+vector search over synthetic protocol documents with reranking.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "top_k": {"type": "integer", "default": 5},
            },
            "required": ["query"],
        },
    },
    {
        "name": "build_checklist",
        "description": "Run the LangGraph activation agent and return a citation-grounded activation checklist.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "default": ""},
                "study_id": {"type": "string", "default": "SYN-2041"},
            },
        },
    },
    {
        "name": "record_review",
        "description": "Record a human reviewer's decision on a checklist.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "checklist_id": {"type": "string"},
                "reviewer": {"type": "string"},
                "decision": {"type": "string", "enum": ["approved", "rejected", "edited"]},
                "notes": {"type": "string", "default": ""},
            },
            "required": ["checklist_id", "reviewer", "decision"],
        },
    },
    {
        "name": "pending_reviews",
        "description": "List checklists awaiting human review.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


class MCPServer:
    def __init__(self, data_dir: str):
        self.settings = load_settings()
        self.agent = ActivationAgent(data_dir, settings=self.settings)
        self.review_queue = ReviewQueue(self.settings.review_queue_path)

    def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        if name == "search_protocol":
            hits = self.agent.retriever.search(
                arguments["query"], top_k=int(arguments.get("top_k", 5))
            )
            return [
                {
                    "chunk_id": h.chunk.chunk_id,
                    "doc_id": h.chunk.doc_id,
                    "heading": h.chunk.heading,
                    "score": round(h.score, 4),
                    "text": h.chunk.text,
                }
                for h in hits
            ]
        if name == "build_checklist":
            checklist = self.agent.run(
                query=arguments.get("query", ""),
                study_id=arguments.get("study_id", "SYN-2041"),
            )
            return checklist.model_dump(mode="json")
        if name == "record_review":
            decision = ReviewDecision(
                checklist_id=arguments["checklist_id"],
                reviewer=arguments["reviewer"],
                decision=arguments["decision"],
                notes=arguments.get("notes", ""),
            )
            self.review_queue.record_decision(decision)
            return {"recorded": True, "checklist_id": decision.checklist_id}
        if name == "pending_reviews":
            return self.review_queue.pending()
        raise ValueError(f"unknown tool: {name}")

    def handle(self, message: dict[str, Any]) -> dict[str, Any] | None:
        method = message.get("method", "")
        msg_id = message.get("id")
        if method == "initialize":
            return self._result(
                msg_id,
                {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "trial-activation-agent", "version": "0.1.0"},
                },
            )
        if method == "tools/list":
            return self._result(msg_id, {"tools": TOOLS})
        if method == "tools/call":
            params = message.get("params", {})
            try:
                result = self.call_tool(params.get("name", ""), params.get("arguments", {}))
                return self._result(
                    msg_id,
                    {"content": [{"type": "text", "text": json.dumps(result, indent=2)}]},
                )
            except Exception as exc:  # surface as tool error, keep server alive
                return self._result(
                    msg_id,
                    {"content": [{"type": "text", "text": f"error: {exc}"}], "isError": True},
                )
        if method.startswith("notifications/"):
            return None
        return self._error(msg_id, -32601, f"method not found: {method}")

    @staticmethod
    def _result(msg_id: Any, result: Any) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": msg_id, "result": result}

    @staticmethod
    def _error(msg_id: Any, code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}

    def serve(self) -> None:  # pragma: no cover - stdio loop
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            response = self.handle(json.loads(line))
            if response is not None:
                sys.stdout.write(json.dumps(response) + "\n")
                sys.stdout.flush()


def main() -> None:  # pragma: no cover
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/protocol_docs")
    args = parser.parse_args()
    MCPServer(args.data_dir).serve()


if __name__ == "__main__":  # pragma: no cover
    main()
