"""Matched recovery experiment with a frozen, order-disjoint memory building split."""

import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from seller_ai.budget import within_deadline
from seller_ai.config import Settings
from seller_ai.graph import SellerService
from seller_ai.model import BOUNDARY
from seller_ai.recovery_demo import RecoveryDemo
from seller_ai.rules import validate
from seller_ai.schemas import Decision, Query


class OrdinaryRetry:
    """Rerun the same actor with its observations and no corrective feedback."""

    def generate_reflection(self, state):
        return {}

    def save_candidate(self, state):
        return {}

    def route_recovery(self, state):
        return dict(candidates=[], selected=None, vote=None, pending=[], calls=[], feedback=None)

    def retry_target(self, state):
        return "react"


class OfflineRetry(OrdinaryRetry, RecoveryDemo):
    pass


class LiveRetry(OrdinaryRetry, SellerService):
    pass


class DirectLabel(BaseModel):
    decision: Decision
    citations: list[str]


def react_only(engine, request):
    started = perf_counter()
    state = engine.graph.invoke(
        {"request": request, "start": started},
        interrupt_before=["analysis"],
        config={"recursion_limit": 64},
    )
    if engine.model:
        if stop := engine.budget_stop(state, 1):
            raise RuntimeError(stop)
        endpoint = engine.model.client.with_structured_output(
            DirectLabel, method="function_calling", include_raw=True
        )
        raw = within_deadline(
            state["deadline"],
            endpoint.invoke,
            [
                SystemMessage(
                    content=BOUNDARY
                    + " Return one decision label and its policy citations based on these observations."
                ),
                HumanMessage(
                    content=json.dumps(
                        {
                            "question": request.question,
                            "observations": [e.model_dump() for e in state["history"]],
                        }
                    )
                ),
            ],
        )
        answer = raw["parsed"]
        label = answer.decision
        proposal = state["reference"].model_copy(
            update={"decision": label, "applicable_policies": answer.citations}
        )
        usage = [*state["usage"], raw["raw"].usage_metadata]
    else:
        proposal, _ = engine.draw(state)
        label = proposal.decision
        usage = []
    _, errors = validate(proposal, state["reference"], True)
    return dict(
        first=label,
        final=label,
        attempts=1,
        failed_attempts=int(bool(errors)),
        first_failure=bool(errors),
        final_valid=not errors,
        repeat_failures=0,
        retries=0,
        additional_model_calls=0,
        latency_ms=(perf_counter() - started) * 1000,
        recovery_ms=0,
        model_calls=state["model_calls"] + int(engine.model is not None),
        input_tokens=sum(u["input_tokens"] for u in usage) if usage and all(usage) else None,
        output_tokens=sum(u["output_tokens"] for u in usage) if usage and all(usage) else None,
        memory_hits=0,
    )


def observe(engine, case, variant):
    req = Query(
        question=case["question"],
        consistency=variant != "D",
        reflexion=variant in ("ordinary", "F", "G"),
    )
    if variant == "C":
        row = react_only(engine, req)
    else:
        r = engine.query(req)
        rec = r.recovery
        attempts = rec.attempts
        row = dict(
            first=attempts[0].candidate,
            final=r.assessment.decision,
            attempts=len(attempts),
            failed_attempts=sum(a.failure is not None for a in attempts),
            first_failure=bool(attempts[0].failure),
            final_valid=not r.validation_errors,
            retries=len(attempts) - 1,
            repeat_failures=sum(
                bool(b.failure and b.failure == a.failure)
                for a, b in zip(attempts, attempts[1:], strict=False)
            ),
            additional_model_calls=rec.additional_model_calls,
            recovery_ms=rec.additional_latency_ms,
            memory_hits=len(rec.loaded_lessons),
            **r.metrics.model_dump(),
        )
    return dict(order=case["order"], expected=case["expected"], **row)


def summarize(rows, prices):
    retries = sum(r["retries"] for r in rows)
    first_failures = [r for r in rows if r["first_failure"]]
    cost = None
    if all(p is not None for p in prices) and all(
        r["input_tokens"] is not None and r["output_tokens"] is not None for r in rows
    ):
        cost = (
            sum(r["input_tokens"] * prices[0] + r["output_tokens"] * prices[1] for r in rows) / 1e6
        )
    return dict(
        cases=len(rows),
        first_attempt_accuracy=mean(r["first"] == r["expected"] for r in rows),
        final_accuracy=mean(r["final"] == r["expected"] for r in rows),
        recovery_success_rate=mean(
            r["final_valid"] and r["final"] == r["expected"] and r["retries"] > 0
            for r in first_failures
        )
        if first_failures
        else None,
        validation_failure_rate=sum(r["failed_attempts"] for r in rows)
        / sum(r["attempts"] for r in rows),
        repeated_mistake_rate=sum(r["repeat_failures"] for r in rows) / retries
        if retries
        else None,
        average_retries=mean(r["retries"] for r in rows),
        escalation_rate=mean(r["final"] in (Decision.REVIEW, Decision.ESCALATE) for r in rows),
        mean_additional_model_calls=mean(r["additional_model_calls"] for r in rows),
        mean_latency_ms=round(mean(r["latency_ms"] for r in rows), 2),
        mean_recovery_ms=round(mean(r["recovery_ms"] for r in rows), 2),
        model_calls=sum(r["model_calls"] for r in rows),
        input_tokens=sum(r["input_tokens"] for r in rows)
        if all(r["input_tokens"] is not None for r in rows)
        else None,
        output_tokens=sum(r["output_tokens"] for r in rows)
        if all(r["output_tokens"] is not None for r in rows)
        else None,
        estimated_cost=cost,
    )


def run(live=False, prices=(None, None)):
    split = json.loads(Path(__file__).with_name("recovery_cases.json").read_text(encoding="utf-8"))
    build_ids = {c["order"] for c in split["build"]}
    if build_ids & {c["order"] for c in split["held_out"]}:
        raise ValueError("Overlapping memory-building and held-out orders")
    mode = "live" if live else "offline"
    report = {
        "mode": mode,
        "suite": "recovery-v1",
        "build_orders": sorted(build_ids),
        "variants": {},
    }
    with TemporaryDirectory() as temp:
        for variant in ["C", "D", "E", "ordinary", "F", "G"]:
            settings = Settings(
                mode=mode,
                home=Path(temp) / variant,
                enable_reflexion=variant in ("ordinary", "F", "G"),
                enable_persistent_memory=variant == "G",
                max_reflexion_attempts=2,
            )
            cls = SellerService if live else RecoveryDemo
            report["model"] = settings.model if live else None
            report["budgets"] = {
                k: getattr(settings, k)
                for k in (
                    "iterations",
                    "max_total_model_calls",
                    "max_total_tool_calls",
                    "max_execution_time",
                    "max_reflexion_attempts",
                    "samples",
                    "top_k",
                )
            }
            if variant == "ordinary":
                cls = LiveRetry if live else OfflineRetry
            if variant == "G":
                for case in split["build"]:
                    result = cls(settings).query(Query(question=case["question"]))
                    report["memory_build"] = {
                        "saved_lessons": len(result.recovery.saved_lessons),
                        **result.metrics.model_dump(),
                    }
            engine = cls(settings, learn=False)
            rows = [observe(engine, case, variant) for case in split["held_out"]]
            summary = summarize(rows, prices)
            report["variants"][variant] = {"summary": summary, "results": rows}
            print(variant, json.dumps(summary))
    baseline = report["variants"]["E"]["summary"]["mean_latency_ms"]
    for result in report["variants"].values():
        result["summary"]["mean_latency_delta_vs_E_ms"] = round(
            result["summary"]["mean_latency_ms"] - baseline, 2
        )
    return report
