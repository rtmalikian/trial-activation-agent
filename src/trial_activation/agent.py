"""LangGraph activation agent.

Graph: plan -> retrieve -> extract -> verify -> (retry retrieve with a
broader query when grounding is weak) -> route_review -> finalize.

Every node runs inside an observability span; the run's grounding rate and
task count are recorded as trace scores, and low-grounding checklists are
routed to the human review queue instead of being presented as final.
"""

from __future__ import annotations

from typing import TypedDict

from langgraph.graph import END, StateGraph

from .config import Settings, load_settings
from .corpus import Chunk, load_corpus
from .extraction import LocalExtractor, VertexExtractor
from .guardrails import scan_phi, verify_grounding
from .observability import Trace, Tracer
from .retrieval import HybridRetriever
from .review import ReviewQueue
from .schemas import ActivationChecklist, ActivationTask

DEFAULT_QUERY = (
    "site activation requirements timelines IRB pharmacy laboratory "
    "contracting training systems access"
)


class AgentState(TypedDict, total=False):
    query: str
    study_id: str
    retrieved: list[Chunk]
    tasks: list[ActivationTask]
    grounding_rate: float
    review_reasons: list[str]
    retries: int
    checklist: ActivationChecklist
    blocked: str


class ActivationAgent:
    def __init__(
        self,
        data_dir: str,
        settings: Settings | None = None,
        tracer: Tracer | None = None,
        review_queue: ReviewQueue | None = None,
    ):
        self.settings = settings or load_settings()
        self.chunks = load_corpus(data_dir)
        self.retriever = HybridRetriever(self.chunks)
        self.extractor = (
            VertexExtractor(
                self.settings.gcp_project,
                self.settings.gcp_location,
                self.settings.vertex_model,
            )
            if self.settings.vertex_enabled
            else LocalExtractor()
        )
        self.tracer = tracer or Tracer(self.settings)
        self.review_queue = review_queue or ReviewQueue(self.settings.review_queue_path)
        self.trace: Trace | None = None
        self.graph = self._build_graph()

    # -- nodes ------------------------------------------------------------
    def _plan(self, state: AgentState) -> AgentState:
        assert self.trace is not None
        with self.tracer.span(self.trace, "plan", input=state.get("query")) as span:
            phi_hits = scan_phi(state.get("query", ""))
            if phi_hits:
                span.output = {"blocked": "phi_detected"}
                return {"blocked": "Request blocked: possible PHI detected."}
            query = state.get("query") or DEFAULT_QUERY
            span.output = {"query": query}
            return {"query": query, "retries": 0}

    def _retrieve(self, state: AgentState) -> AgentState:
        assert self.trace is not None
        with self.tracer.span(self.trace, "retrieve", input=state["query"]) as span:
            top_k = 8 if state.get("retries", 0) else 5
            hits = self.retriever.search(state["query"], top_k=top_k)
            span.output = [h.chunk.chunk_id for h in hits]
            span.metadata = {
                "bm25_ranks": [h.bm25_rank for h in hits],
                "vector_ranks": [h.vector_rank for h in hits],
            }
            return {"retrieved": [h.chunk for h in hits]}

    def _extract(self, state: AgentState) -> AgentState:
        assert self.trace is not None
        with self.tracer.span(self.trace, "extract") as span:
            tasks = self.extractor.extract(state["retrieved"])
            span.output = {"task_count": len(tasks)}
            span.metadata = {
                "backend": type(self.extractor).__name__,
                "model": self.settings.vertex_model
                if self.settings.vertex_enabled
                else "local-deterministic",
            }
            return {"tasks": tasks}

    def _verify(self, state: AgentState) -> AgentState:
        assert self.trace is not None
        with self.tracer.span(self.trace, "verify_grounding") as span:
            kept, rate, reasons = verify_grounding(state["tasks"], state["retrieved"])
            span.output = {"grounding_rate": rate, "kept": len(kept)}
            self.tracer.score(self.trace, "grounding_rate", rate)
            return {"tasks": kept, "grounding_rate": rate, "review_reasons": reasons}

    def _route_after_verify(self, state: AgentState) -> str:
        if state.get("blocked"):
            return "finalize"
        weak = state.get("grounding_rate", 0.0) < self.settings.grounding_threshold
        if weak and state.get("retries", 0) < 1:
            return "retry"
        return "finalize"

    def _retry(self, state: AgentState) -> AgentState:
        assert self.trace is not None
        with self.tracer.span(self.trace, "retry_broaden_query") as span:
            broader = state["query"] + " requirements must within days before activation"
            span.output = {"query": broader}
            return {"query": broader, "retries": state.get("retries", 0) + 1}

    def _finalize(self, state: AgentState) -> AgentState:
        assert self.trace is not None
        with self.tracer.span(self.trace, "finalize") as span:
            reasons = list(state.get("review_reasons", []))
            low_conf = [t for t in state.get("tasks", []) if t.confidence < 0.75]
            if low_conf:
                reasons.append(f"{len(low_conf)} low-confidence task(s)")
            needs_review = bool(
                state.get("grounding_rate", 0.0) < self.settings.grounding_threshold
                or low_conf
            )
            checklist = ActivationChecklist(
                study_id=state.get("study_id", "SYN-2041"),
                tasks=state.get("tasks", []),
                grounding_rate=state.get("grounding_rate", 0.0),
                needs_human_review=needs_review,
                review_reasons=reasons,
            )
            if needs_review:
                self.review_queue.enqueue(checklist, self.trace.trace_id)
            self.tracer.score(self.trace, "task_count", float(len(checklist.tasks)))
            span.output = {
                "needs_human_review": needs_review,
                "task_count": len(checklist.tasks),
            }
            return {"checklist": checklist}

    # -- graph ------------------------------------------------------------
    def _build_graph(self):
        graph = StateGraph(AgentState)
        graph.add_node("plan", self._plan)
        graph.add_node("retrieve", self._retrieve)
        graph.add_node("extract", self._extract)
        graph.add_node("verify", self._verify)
        graph.add_node("retry", self._retry)
        graph.add_node("finalize", self._finalize)
        graph.set_entry_point("plan")
        graph.add_edge("plan", "retrieve")
        graph.add_edge("retrieve", "extract")
        graph.add_edge("extract", "verify")
        graph.add_conditional_edges(
            "verify", self._route_after_verify, {"retry": "retry", "finalize": "finalize"}
        )
        graph.add_edge("retry", "retrieve")
        graph.add_edge("finalize", END)
        return graph.compile()

    def run(self, query: str = "", study_id: str = "SYN-2041") -> ActivationChecklist:
        self.trace = self.tracer.new_trace(
            "activation_checklist",
            metadata={"study_id": study_id, "vertex": self.settings.vertex_enabled},
        )
        final = self.graph.invoke({"query": query, "study_id": study_id})
        self.tracer.flush(self.trace)
        if final.get("blocked"):
            return ActivationChecklist(
                study_id=study_id,
                tasks=[],
                grounding_rate=0.0,
                needs_human_review=True,
                review_reasons=[final["blocked"]],
            )
        return final["checklist"]
