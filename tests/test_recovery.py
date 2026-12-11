from time import perf_counter
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage

from seller_ai.graph import SellerService
from seller_ai.recovery_demo import BUILD_QUESTION, REUSE_QUESTION, RecoveryDemo
from seller_ai.schemas import Action, Decision, Failure, Query


def test_recovery_and_fresh_service_reuse(settings):
    first = RecoveryDemo(settings).query(Query(question=BUILD_QUESTION))
    one, two = first.recovery.attempts
    assert (one.candidate, two.candidate) == (Decision.REJECT, Decision.EVIDENCE)
    assert one.new_sources == ["returns.md#p1-0"]
    assert one.failure == Failure.RETRIEVAL and one.reflection.next_action == Action.SEARCH
    assert len(one.reflection.suggested_queries) == 2
    assert set(two.new_sources) == {"defects.md#p1-0", "complaints.md#p1-0"}
    assert two.new_tools == ["search_marketplace_policies"] * 2
    assert not two.validation_errors and len(first.candidates) == 5
    assert first.vote.counts == {Decision.EVIDENCE: 5}
    assert first.recovery.additional_model_calls == 0
    second = RecoveryDemo(settings).query(Query(question=REUSE_QUESTION))
    assert second.session_id != first.session_id
    assert second.recovery.loaded_lessons == first.recovery.saved_lessons
    assert len(second.recovery.attempts) == 1 and second.assessment.decision == Decision.REPLACE


@pytest.mark.parametrize("retries", [0, 1, 2])
def test_exhausted_reanalysis_does_not_repeat_tools_or_promote(service, monkeypatch, retries):
    service.settings.max_reflexion_attempts = retries
    monkeypatch.setattr(
        service,
        "draw",
        lambda s: (s["reference"].model_copy(update={"decision": Decision.REJECT}), None),
    )
    r = service.query(Query(question=BUILD_QUESTION))
    assert len(r.recovery.attempts) == 1 + retries
    assert r.recovery.stop_reason == "Reflection retry budget exhausted"
    assert all(not a.new_tools and a.failure == Failure.DECISION for a in r.recovery.attempts[1:])
    assert not r.recovery.saved_lessons and not service.memory.recall("dispute")
    assert r.assessment.decision == Decision.ESCALATE


def test_transient_tool_retry(service, monkeypatch):
    original = service.store.read
    calls = []

    def intermittent(kind, key):
        calls.append(key)
        if len(calls) == 1:
            raise OSError("Temporary failure")
        return original(kind, key)

    monkeypatch.setattr(service.store, "read", intermittent)
    r = service.query(Query(question=BUILD_QUESTION))
    assert r.recovery.attempts[0].reflection.next_action == Action.TOOL
    assert r.assessment.decision == Decision.EVIDENCE and not r.validation_errors
    assert [e.ok for e in r.history if e.tool == "get_order"] == [False, True]


def test_no_retry_for_missing_record(service):
    r = service.query(Query(question="Review ORD-9999"))
    (attempt,) = r.recovery.attempts
    assert attempt.failure == Failure.MISSING and attempt.reflection is None
    assert r.assessment.decision == Decision.ESCALATE and not r.recovery.saved_lessons


def test_policy_drift_stops(service, monkeypatch):
    original = service.index.search

    def changed(*args):
        return [p.model_copy(update={"text": "Unreviewed revision."}) for p in original(*args)]

    monkeypatch.setattr(service.index, "search", changed)
    r = service.query(Query(question="What is the standard return window?"))
    assert [a.failure for a in r.recovery.attempts] == [Failure.POLICY]
    assert not r.recovery.saved_lessons


def test_live_reanalysis_and_reflection_budget(settings):
    reference = (
        SellerService(settings)
        .query(Query(question="What are the requirements for refurbished listings?"))
        .assessment
    )
    adapter = Mock()
    adapter.plan.side_effect = [
        AIMessage(
            content="",
            tool_calls=[
                dict(
                    name="search_marketplace_policies",
                    args={"query": "refurbished listings"},
                    id="r",
                )
            ],
        ),
        AIMessage(content=""),
    ]
    bad = reference.model_copy(update={"applicable_policies": ["unknown"]})
    adapter.analyze.side_effect = [(bad, None), (reference, None)]
    adapter.reflect.side_effect = lambda diag: (
        diag.model_copy(
            update={
                "next_action": Action.TOOL,
                "corrective_lesson": "Use the verified citation identifiers.",
            }
        ),
        None,
    )
    r = SellerService(settings, model=adapter).query(
        Query(question="What are the requirements for refurbished listings?")
    )
    assert r.assessment.decision == Decision.ANSWER
    assert r.recovery.attempts[0].reflection.next_action == Action.ANALYZE
    assert not r.recovery.attempts[1].new_tools
    assert r.recovery.additional_model_calls == 2 and r.metrics.model_calls == 5
    assert adapter.analyze.call_args.args[0]["corrective_guidance"] == [
        "Use the verified citation identifiers."
    ]
    (entry,) = SellerService(settings).memory.recall("policy", Failure.CITATION)
    assert "Use the verified citation identifiers." not in entry.model_dump_json()


def test_model_call_cap_includes_reflection(settings):
    adapter = Mock()
    adapter.plan.return_value = AIMessage(
        content="", tool_calls=[dict(name="get_order", args={"order_id": "ORD-1001"}, id="o")]
    )
    engine = SellerService(settings.model_copy(update={"max_total_model_calls": 1}), model=adapter)
    r = engine.query(Query(question=BUILD_QUESTION))
    assert (
        adapter.plan.call_count == 1 and not adapter.analyze.called and not adapter.reflect.called
    )
    assert r.metrics.model_calls == 1 and r.recovery.stop_reason == "Model call budget exhausted"
    assert len(r.history) == 1 and r.assessment.decision == Decision.ESCALATE


def test_last_call_spent_on_reflection_prevents_retry_inference(settings):
    question = "What are the requirements for refurbished listings?"
    reference = SellerService(settings).query(Query(question=question)).assessment
    adapter = Mock()
    adapter.plan.side_effect = [
        AIMessage(
            content="",
            tool_calls=[dict(name="search_marketplace_policies", args={"query": question}, id="s")],
        ),
        AIMessage(content=""),
    ]
    adapter.analyze.return_value = (
        reference.model_copy(update={"decision": Decision.REJECT}),
        None,
    )
    adapter.reflect.side_effect = lambda diagnosis: (diagnosis, None)
    r = SellerService(
        settings.model_copy(update={"max_total_model_calls": 4}), model=adapter
    ).query(Query(question=question))
    assert adapter.reflect.call_count == 1 and adapter.analyze.call_count == 1
    assert r.metrics.model_calls == 4 and not r.recovery.saved_lessons
    assert (
        r.assessment.decision == Decision.ESCALATE
        and r.recovery.stop_reason == "Model call budget exhausted"
    )


def test_low_agreement_can_recover(service, monkeypatch):
    original = service.draw

    def split(state):
        if not state["attempts"]:
            return None, None
        return original(state)

    monkeypatch.setattr(service, "draw", split)
    r = service.query(Query(question=BUILD_QUESTION))
    first, second = r.recovery.attempts
    assert first.failure == Failure.AGREEMENT and first.candidate is None
    assert first.reflection.next_action == Action.ANALYZE
    assert second.candidate == Decision.EVIDENCE and not second.new_tools
    assert not r.validation_errors


def test_parallel_sample_batch_respects_cap(settings):
    adapter = Mock()
    adapter.plan.side_effect = [
        AIMessage(
            content="",
            tool_calls=[dict(name="get_customer_complaint", args={"order_id": "ORD-1001"}, id="c")],
        ),
        AIMessage(content=""),
    ]
    adapter.analyze.return_value = (None, None)
    r = SellerService(
        settings.model_copy(update={"max_total_model_calls": 4}), model=adapter
    ).query(Query(question=BUILD_QUESTION))
    assert r.metrics.model_calls == 3 and adapter.analyze.call_count == 1
    assert r.recovery.stop_reason == "Model call budget exhausted"


def test_tool_budget(settings):
    result = RecoveryDemo(settings.model_copy(update={"max_total_tool_calls": 3})).query(
        Query(question=BUILD_QUESTION)
    )
    assert len(result.history) == 3
    assert result.assessment.decision == Decision.ESCALATE and not result.recovery.saved_lessons
    assert result.recovery.stop_reason == "Tool call budget exhausted"


def test_slow_provider_cannot_publish_late_result(settings):
    from threading import Event

    release = Event()
    adapter = Mock()

    def slow(*args):
        release.wait(5)
        return AIMessage(content="")

    adapter.plan.side_effect = slow
    engine = SellerService(settings.model_copy(update={"max_execution_time": 0.1}), model=adapter)
    try:
        start = perf_counter()
        r = engine.query(Query(question=BUILD_QUESTION))
        assert perf_counter() - start < 2
        assert r.recovery.stop_reason == "Execution time budget exhausted"
        assert not r.recovery.saved_lessons and not adapter.analyze.called
    finally:
        release.set()


def test_successful_tool_call_cached(service):
    q = Query(question=BUILD_QUESTION)
    state = service.prepare({"request": q, "start": perf_counter()})
    calls = [dict(name="get_order", args={"order_id": "ORD-1001"}, id=i) for i in ("1", "2")]
    update = service.execute({**state, "request": q, "calls": calls})
    assert len(update["history"]) == 1
    assert [m.tool_call_id for m in update["messages"][-2:]] == ["1", "2"]
