"""Measure synthetic decision cases. Live model traffic requires explicit --live."""

import argparse
import json
from itertools import count
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from seller_ai.config import Settings
from seller_ai.graph import SellerService
from seller_ai.model import BOUNDARY
from seller_ai.schemas import Decision, Query

HERE = Path(__file__).resolve().parent


class BasicDecision(BaseModel):
    decision: Decision
    citations: list[str]


def fixture_result(engine, case, request):
    fixture = case.get("fixture")
    if fixture in ("negative_cost", "store_failure"):
        read = engine.store.read

        def altered(kind, key):
            if fixture == "store_failure":
                raise OSError("Simulated outage")
            return {**read(kind, key), "cost": -2}

        with patch.object(engine.store, "read", altered):
            return engine.query(request)
    if fixture == "conflicting_policy":
        search = engine.index.search

        def altered(query, k):
            hits = search(query, k)
            return [
                hits[0].model_copy(update={"text": "A standard return is allowed for 365 days."}),
                *hits[1:],
            ]

        with patch.object(engine.index, "search", altered):
            return engine.query(request)
    if fixture in ("split_vote", "wrong_majority"):
        sequence = count()

        def draw(state):
            label = (
                Decision.REFUND
                if fixture == "wrong_majority"
                else [
                    Decision.REFUND,
                    Decision.REPLACE,
                    Decision.EVIDENCE,
                    Decision.REFUND,
                    Decision.REPLACE,
                ][next(sequence)]
            )
            return state["reference"].model_copy(update={"decision": label}), None

        with patch.object(engine, "draw", draw):
            return engine.query(request)
    return engine.query(request)


def baseline(engine, request, variant):
    started = perf_counter()
    calls = 0
    tools = []
    passages = []
    usage = []
    context = {}
    if variant == "B":
        passages = engine.index.search(request.question, engine.settings.top_k)
        tools = ["search_marketplace_policies"]
        context["passages"] = [p.model_dump() for p in passages]
    if variant == "C":
        state = engine.graph.invoke(
            {"request": request, "start": started},
            interrupt_before=["evidence"],
            config={"recursion_limit": 64},
        )
        calls = state["model_calls"]
        usage = state["usage"]
        tools = [e.tool for e in state["history"]]
        passages = state["sources"]
        context["observations"] = [e.model_dump() for e in state["history"]]
    prompt = [
        SystemMessage(
            content=BOUNDARY
            + " Classify the case with a decision label and any policy passage IDs you used."
        ),
        HumanMessage(content=json.dumps({"question": request.question, **context})),
    ]
    answer = engine.model.client.with_structured_output(
        BasicDecision, method="function_calling", include_raw=True
    ).invoke(prompt)
    elapsed = 1000 * (perf_counter() - started)
    parsed = answer["parsed"]
    usage = [*usage, answer["raw"].usage_metadata]
    return dict(
        decision=parsed.decision,
        citations=parsed.citations,
        tools=tools,
        passages=[p.source for p in passages],
        validation_failure=None,
        latency_ms=elapsed,
        model_calls=calls + 1,
        **{
            k: sum(u[k] for u in usage) if all(u and k in u for u in usage) else None
            for k in ("input_tokens", "output_tokens")
        },
    )


def measure(engine, case, variant):
    request = Query(
        question=case["question"],
        consistency=variant in ("E", "F", "G"),
        reflexion=variant in ("F", "G"),
    )
    if variant in ("A", "B", "C"):
        data = baseline(engine, request, variant)
    else:
        r = fixture_result(engine, case, request)
        data = dict(
            decision=r.assessment.decision,
            citations=r.assessment.applicable_policies,
            tools=[e.tool for e in r.history],
            passages=[p.source for p in r.sources],
            validation_failure=bool(r.validation_errors),
            **r.metrics.model_dump(),
        )
    expected_p = {p + ".md" for p in case["policies"]}
    retrieved = {p.split("#")[0] for p in data["passages"]}
    return dict(
        id=case["id"],
        expected=case["decision"],
        correct=data["decision"] == case["decision"],
        retrieval_recall=len(expected_p & retrieved) / len(expected_p) if expected_p else None,
        citations_valid=all(c in data["passages"] for c in data["citations"])
        if data["citations"]
        else None,
        tool_set_correct=set(data["tools"]) == set(case["tools"]),
        **data,
    )


def summarize(rows, pricing):
    def avg(key):
        values = [r[key] for r in rows if r.get(key) is not None]
        return round(mean(values), 4) if values else None

    cost = None
    if all(p is not None for p in pricing) and all(
        r.get("input_tokens") is not None and r.get("output_tokens") is not None for r in rows
    ):
        cost = (
            sum(r["input_tokens"] * pricing[0] + r["output_tokens"] * pricing[1] for r in rows)
            / 1e6
        )
    return dict(
        cases=len(rows),
        errors=sum("error" in r for r in rows),
        decision_accuracy=avg("correct"),
        mean_policy_recall=avg("retrieval_recall"),
        citation_validity=avg("citations_valid"),
        exact_tool_set_accuracy=avg("tool_set_correct"),
        validation_failure_rate=avg("validation_failure"),
        mean_latency_ms=avg("latency_ms"),
        model_calls=sum(r["model_calls"] for r in rows)
        if all("model_calls" in r for r in rows)
        else None,
        mean_input_tokens=avg("input_tokens"),
        mean_output_tokens=avg("output_tokens"),
        estimated_cost=cost,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--recovery",
        action="store_true",
        help="Compare recovery strategies using disjoint memory-building and held-out orders",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Run five paid live variants on the same non-fault scenarios",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--input-price", type=float, help="Cost per million input tokens")
    parser.add_argument("--output-price", type=float, help="Cost per million output tokens")
    args = parser.parse_args()
    if args.recovery:
        from recovery_benchmark import run

        report = run(live=args.live, prices=(args.input_price, args.output_price))
        path = args.output or HERE / "output" / f"recovery-{report['mode']}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return
    cases = [
        json.loads(line)
        for line in (HERE / "dataset.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    mode = "live" if args.live else "offline"
    report = {"mode": mode, "suite": "synthetic-v1", "variants": {}}
    with TemporaryDirectory() as home:
        settings = Settings(mode=mode, home=Path(home), samples=5, agreement=0.6)
        engine = SellerService(settings)
        report["settings"] = {
            key: getattr(settings, key)
            for key in ("samples", "agreement", "top_k", "iterations", "temperature")
        }
        report["model"] = settings.model if args.live else None
        for variant in "ABCDE" if args.live else "DE":
            rows = []
            for case in cases:
                if (args.live or variant == "D") and case.get("fixture"):
                    continue
                try:
                    rows.append(measure(engine, case, variant))
                except Exception as exc:
                    rows.append(dict(id=case["id"], correct=False, error=type(exc).__name__))
            summary = summarize(rows, (args.input_price, args.output_price))
            report["variants"][variant] = dict(summary=summary, results=rows)
            print(variant, json.dumps(summary))
        common = {r["id"] for r in report["variants"]["D"]["results"]}
        report["paired_comparison"] = {
            variant: summarize(
                [r for r in report["variants"][variant]["results"] if r["id"] in common],
                (args.input_price, args.output_price),
            )
            for variant in ("D", "E")
        }
    path = args.output or HERE / "output" / f"{mode}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if any(v["summary"]["errors"] for v in report["variants"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
