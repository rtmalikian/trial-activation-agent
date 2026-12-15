"""Validated structured outputs for the activation workflow."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field, field_validator


class Owner(str, Enum):
    REGULATORY = "regulatory"
    PHARMACY = "pharmacy"
    LABORATORY = "laboratory"
    CLINICAL_OPS = "clinical_ops"
    CONTRACTING = "contracting"
    SITE_STAFF = "site_staff"


class ActivationTask(BaseModel):
    task: str = Field(min_length=8)
    owner: Owner
    due: str = Field(description="Timeline exactly as stated in the source text")
    citations: list[str] = Field(min_length=1, description="Chunk IDs grounding this task")
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("citations")
    @classmethod
    def _citations_nonempty(cls, v: list[str]) -> list[str]:
        if not v or any(not c.strip() for c in v):
            raise ValueError("every task must cite at least one source chunk")
        return v


class ActivationChecklist(BaseModel):
    study_id: str
    tasks: list[ActivationTask]
    grounding_rate: float = Field(ge=0.0, le=1.0)
    needs_human_review: bool = False
    review_reasons: list[str] = Field(default_factory=list)


class ReviewDecision(BaseModel):
    checklist_id: str
    reviewer: str
    decision: str  # "approved" | "rejected" | "edited"
    notes: str = ""
    corrected_tasks: list[ActivationTask] = Field(default_factory=list)
