import json
import runpy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage

from seller_ai.graph import SellerService
from seller_ai.schemas import Decision, Query

MODULE = runpy.run_path(str(Path(__file__).parents[1] / "evaluation/evaluate.py"))
CASES = [
    json.loads(line)
    for line in (Path(__file__).parents[1] / "evaluation/dataset.jsonl")
    .read_text(encoding="utf-8")
    .splitlines()
]


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_labelled_scenarios(service, case):
    row = MODULE["measure"](service, case, "E")
    assert row["correct"], row
    assert row["tool_set_correct"]
    assert row["retrieval_recall"] in (None, 1)
    assert row["citations_valid"] in (None, True)


@pytest.mark.parametrize("variant,expected_calls", [("A", 1), ("B", 1), ("C", 3)])
def test_baseline_context(settings, variant, expected_calls):
    adapter = Mock()
    usage = {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12}
    adapter.plan.side_effect = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "search",
                    "name": "search_marketplace_policies",
                    "args": {"query": "refurbished electronics"},
                }
            ],
            usage_metadata=usage,
        ),
        AIMessage(content="", usage_metadata=usage),
    ]
    answer = adapter.client.with_structured_output.return_value.invoke
    answer.return_value = {
        "parsed": MODULE["BasicDecision"](decision=Decision.ANSWER, citations=[]),
        "raw": SimpleNamespace(usage_metadata=usage),
    }
    result = MODULE["baseline"](
        SellerService(settings, model=adapter),
        Query(question="Which refurbished electronics listing requirements apply?"),
        variant,
    )
    assert result["model_calls"] == expected_calls
    assert result["input_tokens"] == 10 * expected_calls
    payload = json.loads(answer.call_args.args[0][-1].content)
    assert ("passages" in payload) == (variant == "B")
    assert ("observations" in payload) == (variant == "C")
