from enum import StrEnum
from typing import Annotated, Any, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=1600)]
Category = Literal["dispute", "inventory", "profit", "policy"]


class Query(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: Question
    session_id: UUID = Field(default_factory=uuid4)
    consistency: bool | None = None
    reflexion: bool | None = None
    samples: int | None = Field(None, ge=1, le=9)
    top_k: int | None = Field(None, ge=1, le=9)


class Decision(StrEnum):
    REJECT = "REJECT_REFUND"
    EVIDENCE = "REQUEST_EVIDENCE"
    REFUND = "RECOMMEND_REFUND"
    REPLACE = "RECOMMEND_REPLACEMENT"
    DECLINE = "DECLINE_STANDARD_RETURN"
    REVIEW = "RECOMMEND_REVIEW"
    ESCALATE = "ESCALATE"
    REORDER = "REORDER"
    HOLD = "HOLD_STOCK"
    PROFIT = "PROFITABLE"
    LOSS = "LOSS_MAKING"
    BREAK_EVEN = "BREAK_EVEN"
    ANSWER = "POLICY_ANSWER"


class Assessment(BaseModel):
    decision: Decision
    relevant_facts: list[str]
    applicable_policies: list[str]
    missing_information: list[str]
    supporting_sources: list[str]
    brief_justification: str
    recommended_actions: list[str]

    @field_validator("decision", mode="before")
    @classmethod
    def normalize_decision(cls, value):
        return (
            value.strip().replace("-", "_").replace(" ", "_").upper()
            if isinstance(value, str)
            else value
        )


class Passage(BaseModel):
    source: str
    file: str
    page: int
    title: str
    text: str
    score: float


class Event(BaseModel):
    tool: str
    arguments: dict[str, Any]
    ok: bool
    observation: dict[str, Any]


class Vote(BaseModel):
    counts: dict[str, int]
    requested: int
    failed: int
    agreement: float
    resolved: bool


class Metrics(BaseModel):
    latency_ms: float
    model_calls: int
    input_tokens: int | None = None
    output_tokens: int | None = None


class Failure(StrEnum):
    RETRIEVAL = "INCOMPLETE_RETRIEVAL"
    MISSING = "MISSING_REQUIRED_EVIDENCE"
    CITATION = "INVALID_POLICY_CITATION"
    CONFLICT = "CONTRADICTORY_EVIDENCE"
    CALCULATION = "INCORRECT_CALCULATION"
    AGREEMENT = "LOW_VOTING_AGREEMENT"
    TOOL = "TOOL_EXECUTION_FAILURE"
    POLICY = "OUTDATED_POLICY"
    DECISION = "INVALID_RECOMMENDATION"
    TERMINAL = "UNRECOVERABLE_FAILURE"


class Action(StrEnum):
    SEARCH = "RETRIEVE_MORE_EVIDENCE"
    ANALYZE = "REANALYZE"
    TOOL = "RETRY_TOOL"
    STOP = "ESCALATE"


class Reflection(BaseModel):
    failure_type: Failure
    root_cause: str = Field(max_length=400)
    failed_decision: Decision | None
    corrective_lesson: str = Field(max_length=400)
    suggested_queries: list[str] = Field(max_length=5)
    missing_evidence: list[str] = Field(max_length=8)
    next_action: Action
    retryable: bool


class Attempt(BaseModel):
    number: int
    candidate: Decision | None
    validation_errors: list[str]
    new_tools: list[str]
    new_sources: list[str]
    elapsed_ms: float
    model_calls: int
    failure: Failure | None
    reflection: Reflection | None = None


class Recovery(BaseModel):
    attempts: list[Attempt]
    loaded_lessons: list[str]
    saved_lessons: list[str]
    memory_status: str
    stop_reason: str | None
    additional_model_calls: int
    additional_latency_ms: float


class Result(BaseModel):
    session_id: UUID
    notice: str
    mode: Literal["live", "offline"]
    category: Category
    assessment: Assessment
    sources: list[Passage]
    history: list[Event]
    candidates: list[Assessment]
    vote: Vote
    validation_errors: list[str]
    errors: list[str]
    metrics: Metrics
    recovery: Recovery | None = None
