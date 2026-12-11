"""Exercise the actual SDK and LangChain adapter over an in-memory HTTP transport."""

import json
import os
from functools import partial

import httpx
import pytest
from langchain_openai import ChatOpenAI

from seller_ai import model
from seller_ai.config import Settings
from seller_ai.graph import SellerService
from seller_ai.routing import EXAMPLES
from seller_ai.schemas import Query


@pytest.mark.parametrize("needs_reflection", [False, True])
def test_openai_protocol_and_independent_samples(service, settings, monkeypatch, needs_reflection):
    example = service.query(Query(question=EXAMPLES[0]))
    rounds = iter(
        [
            [
                ("get_order", {"order_id": "ORD-1001"}),
                ("get_customer_complaint", {"order_id": "ORD-1001"}),
            ],
            [
                ("search_marketplace_policies", {"query": q})
                for q in [
                    "standard returns",
                    "defective product exception",
                    "customer complaint evidence",
                ]
            ],
            [],
        ]
    )
    requests = []

    def respond(request):
        body = json.loads(request.content)
        requests.append(body)
        schema = body["tools"][0]["function"]["name"]
        if schema == "Reflection":
            calls = [("Reflection", json.loads(body["messages"][-1]["content"]))]
        elif schema == "Assessment":
            assessment = example.assessment.model_dump(mode="json")
            if needs_reflection and len(requests) <= 8:
                assessment["decision"] = "REJECT_REFUND"
            calls = [("Assessment", assessment)]
        else:
            calls = next(rounds)
        answer = {"role": "assistant", "content": None if calls else "Evidence collected."}
        if calls:
            answer["tool_calls"] = [
                {
                    "id": f"call-{len(requests)}-{i}",
                    "type": "function",
                    "function": {"name": n, "arguments": json.dumps(a)},
                }
                for i, (n, a) in enumerate(calls)
            ]
        return httpx.Response(
            200,
            json={
                "id": "completion",
                "object": "chat.completion",
                "created": 1,
                "model": "fixture",
                "choices": [
                    {
                        "index": 0,
                        "message": answer,
                        "finish_reason": "tool_calls" if calls else "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
            },
        )

    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        monkeypatch.setattr(model, "ChatOpenAI", partial(ChatOpenAI, http_client=http))
        config = Settings(
            _env_file=None,
            mode="live",
            api_key="test-transport-only",
            base_url="https://fixture.invalid/v1",
            home=settings.home,
        )
        result = SellerService(config).query(Query(question=EXAMPLES[0]))
    assert result.assessment.decision == "REQUEST_EVIDENCE" and not result.validation_errors
    assert result.vote.requested == 5 and result.vote.failed == 0
    expected = 14 if needs_reflection else 8
    assert result.metrics.model_calls == len(requests) == expected
    assert (result.metrics.input_tokens, result.metrics.output_tokens) == (
        10 * expected,
        2 * expected,
    )
    assert len(result.recovery.attempts) == (2 if needs_reflection else 1)
    assert any(m["role"] == "tool" for m in requests[1]["messages"])
    assert [r["temperature"] for r in requests[-5:]] == [config.temperature] * 5
    assert len({json.dumps(r["messages"]) for r in requests[-5:]}) == 1


def test_denied_tool_scope(service):
    state = {
        "request": Query(question="Review ORD-1001"),
        "entity": "ORD-1001",
        "history": [],
        "sources": [],
        "messages": [],
        "iterations": 0,
        "calls": [
            {"id": "other", "name": "get_order", "args": {"order_id": "ORD-1002"}},
            {"id": "write", "name": "issue_refund", "args": {}},
        ],
    }
    results = service.execute(state)["history"]
    assert all(not e.ok and e.observation["error"] == "PermissionError" for e in results)


@pytest.mark.live
@pytest.mark.skipif(
    os.getenv("SELLER_TEST_LIVE") != "1", reason="Explicit paid test opt-in required"
)
def test_live_endpoint(tmp_path):
    result = SellerService(Settings(home=tmp_path, mode="live")).query(Query(question=EXAMPLES[3]))
    assert result.assessment.decision == "POLICY_ANSWER" and result.sources
    assert result.metrics.model_calls >= 2
