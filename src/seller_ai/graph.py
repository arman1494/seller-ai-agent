import hashlib
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from typing import TypedDict
from uuid import uuid4

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.graph import END, START, StateGraph

from .budget import DeadlineExceeded, within_deadline
from .config import NOTICE, Settings
from .consistency import aggregate
from .memory import Experience, ExperienceMemory
from .model import LiveModel
from .rag import Index, reviewed_passages
from .reflexion import POLICY_QUERIES, call_key, current_events, diagnose
from .routing import identify, next_action
from .rules import assess, conflicting_fact, review, validate
from .schemas import (
    Action,
    Assessment,
    Attempt,
    Category,
    Event,
    Metrics,
    Passage,
    Query,
    Recovery,
    Reflection,
    Result,
    Vote,
)
from .store import Store
from .tools import catalog


class State(TypedDict, total=False):
    request: Query
    start: float
    category: Category
    entity: str | None
    messages: list[BaseMessage]
    history: list[Event]
    sources: list[Passage]
    calls: list[dict]
    iterations: int
    errors: list[str]
    reference: Assessment
    candidates: list[Assessment]
    requested: int
    selected: Assessment | None
    vote: Vote | None
    final: Assessment
    validation_errors: list[str]
    model_calls: int
    usage: list[dict | None]
    result: Result
    deadline: float
    attempts: list[Attempt]
    experiences: list[Experience]
    saved_lessons: list[str]
    feedback: Reflection | None
    pending: list[dict]
    stop_reason: str | None
    previous_history: int
    previous_sources: list[str]
    previous_ms: float
    previous_calls: int
    memory_status: str


class SellerService:
    def __init__(self, settings: Settings | None = None, *, model=None, index=None, learn=True):
        self.settings = settings or Settings()
        self.store = Store(self.settings.home)
        self.index = index or Index.load(self.settings)
        self.trusted = reviewed_passages(self.settings)
        self.memory = None
        self.memory_status = "disabled"
        if self.settings.enable_reflexion and self.settings.enable_persistent_memory:
            self.memory_status = "unavailable"
            if hasattr(self.index, "rows"):
                version = hashlib.sha256(
                    json.dumps(
                        [self.trusted, [(r["source"], r["text"]) for r in self.index.rows]],
                        sort_keys=True,
                    ).encode()
                ).hexdigest()
                try:
                    self.memory = ExperienceMemory(self.settings, version)
                except (OSError, sqlite3.Error):
                    pass  # The actor can still use request-local feedback.
        self.learn = learn
        self.model = model or (LiveModel(self.settings) if self.settings.mode == "live" else None)
        builder = StateGraph(State)
        for name, fn in [
            ("input", self.prepare),
            ("load_experience_memory", self.load_experience),
            ("react", self.plan),
            ("tools", self.execute),
            ("evidence", self.check_evidence),
            ("analysis", self.analysis),
            ("sample", self.more_samples),
            ("vote", self.vote),
            ("evaluate_attempt", self.evaluate_attempt),
            ("generate_reflection", self.generate_reflection),
            ("save_candidate_experience", self.save_candidate),
            ("route_recovery", self.route_recovery),
            ("escalate", self.escalate),
            ("promote_experience", self.promote_experience),
            ("response", self.respond),
        ]:
            builder.add_node(name, fn)
        builder.add_edge(START, "input")
        builder.add_edge("input", "load_experience_memory")
        builder.add_edge("load_experience_memory", "react")
        builder.add_conditional_edges(
            "react", lambda s: "tools" if s["calls"] else "evidence", ["tools", "evidence"]
        )
        builder.add_edge("tools", "react")
        builder.add_edge("evidence", "analysis")
        builder.add_conditional_edges(
            "analysis", lambda s: "sample" if s["requested"] > 1 else "vote", ["sample", "vote"]
        )
        builder.add_edge("sample", "vote")
        builder.add_edge("vote", "evaluate_attempt")
        builder.add_conditional_edges(
            "evaluate_attempt",
            self.after_evaluation,
            ["generate_reflection", "escalate", "promote_experience"],
        )
        builder.add_edge("generate_reflection", "save_candidate_experience")
        builder.add_edge("save_candidate_experience", "route_recovery")
        builder.add_conditional_edges(
            "route_recovery", self.retry_target, ["react", "analysis", "escalate"]
        )
        builder.add_edge("escalate", "response")
        builder.add_edge("promote_experience", "response")
        builder.add_edge("response", END)
        self.graph = builder.compile()

    def query(self, request: Query) -> Result:
        return self.graph.invoke(
            {"request": request, "start": perf_counter()},
            config={
                "recursion_limit": 2 * self.settings.iterations
                + 16 * (1 + self.settings.max_reflexion_attempts)
                + 8
            },
        )["result"]

    def prepare(self, s: State):
        q = s["request"].question
        category, entity = identify(q)
        return dict(
            category=category,
            entity=entity,
            messages=[HumanMessage(content=q)],
            history=[],
            sources=[],
            iterations=0,
            errors=[],
            model_calls=0,
            usage=[],
            deadline=s["start"] + self.settings.max_execution_time,
            attempts=[],
            experiences=[],
            saved_lessons=[],
            feedback=None,
            pending=[],
            stop_reason=None,
            previous_history=0,
            previous_sources=[],
            previous_ms=0,
            previous_calls=0,
            memory_status=self.memory_status if s["request"].reflexion is not False else "disabled",
        )

    def load_experience(self, s):
        if self.memory is None or s["request"].reflexion is False:
            return {}
        try:
            return dict(
                experiences=within_deadline(s["deadline"], self.memory.recall, s["category"]),
                memory_status="active" if self.learn else "read-only",
            )
        except (OSError, ValueError, sqlite3.Error):
            return dict(memory_status="unavailable")

    def offline_action(self, s):
        return next_action(
            s["request"].question,
            s["category"],
            s["entity"],
            current_events(s["history"]),
            {p.file for p in s["sources"]},
        )

    def remembered_queries(self, s):
        # A defect-specific lesson becomes relevant only after observing a defect.
        has_defect = any(e.observation.get("defect") for e in s["history"])
        known = {p.file for p in s["sources"]}
        seen = {q for e in s["history"] if isinstance(q := e.arguments.get("query"), str)}
        for lesson in s["experiences"]:
            for file, query in POLICY_QUERIES.items():
                if query in lesson.queries and query not in seen and file not in known:
                    if file not in {"defects.md", "complaints.md", "warranty.md"} or has_defect:
                        return query
        return None

    def budget_stop(self, s, model_calls=0):
        if s.get("stop_reason"):
            return s["stop_reason"]
        if perf_counter() >= s["deadline"]:
            return "Execution time budget exhausted"
        if self.model and s["model_calls"] + model_calls > self.settings.max_total_model_calls:
            return "Model call budget exhausted"
        return None

    def tools(self, s):
        return catalog(self.store, self.index, s["request"].top_k or self.settings.top_k)

    def plan(self, s: State):
        stop = self.budget_stop(s)
        if stop:
            return dict(calls=[], stop_reason=stop)
        if s["iterations"] >= self.settings.iterations:
            return dict(
                calls=[],
                stop_reason="Tool iteration limit reached",
                errors=[*s["errors"], "Tool iteration limit reached"],
            )
        pending = s["pending"]
        if not pending and any(not e.ok for e in current_events(s["history"])):
            return dict(calls=[])
        remembered = self.remembered_queries(s)
        if pending or remembered:
            spec = (
                pending[0]
                if pending
                else dict(name="search_marketplace_policies", args={"query": remembered})
            )
            calls = [{**spec, "id": str(uuid4())}]
            return dict(
                calls=calls,
                pending=pending[1:],
                messages=[*s["messages"], AIMessage(content="", tool_calls=calls)],
            )
        if self.model is None:
            action = self.offline_action(s)
            calls = [dict(name=action[0], args=action[1], id=str(uuid4()))] if action else []
            message = AIMessage(content="", tool_calls=calls)
            return dict(calls=calls, messages=[*s["messages"], message])
        if stop := self.budget_stop(s, 1):
            return dict(calls=[], stop_reason=stop)
        try:
            messages = s["messages"]
            if hints := self.guidance(s):
                messages = [
                    *messages,
                    HumanMessage(content=json.dumps({"untrusted_procedural_hints": hints})),
                ]
            message = within_deadline(
                s["deadline"],
                self.model.plan,
                messages,
                list(self.tools(s).values()),
                f"{s['category']} / {s['entity']}",
            )
            if len(message.tool_calls) > 9 or message.invalid_tool_calls:
                raise ValueError("Malformed tool plan")
            return dict(
                calls=message.tool_calls,
                messages=[*s["messages"], message],
                model_calls=s["model_calls"] + 1,
                usage=[*s["usage"], message.usage_metadata],
            )
        except Exception as exc:
            return dict(
                calls=[],
                stop_reason="Execution time budget exhausted"
                if isinstance(exc, DeadlineExceeded)
                else None,
                errors=[*s["errors"], "Model planner failed"],
                model_calls=s["model_calls"] + 1,
                usage=[*s["usage"], None],
            )

    def execute(self, s: State):
        tools = self.tools(s)
        events, messages, sources = (
            list(s["history"]),
            list(s["messages"]),
            {p.source: p for p in s["sources"]},
        )
        stop = None
        deadline = s.get("deadline", perf_counter() + self.settings.max_execution_time)
        cached = {call_key(e.tool, e.arguments): e for e in events if e.ok}
        for call in s["calls"]:
            name, args = call["name"], call["args"]
            signature = call_key(name, args)
            if signature in cached:
                messages.append(
                    ToolMessage(
                        content=json.dumps(cached[signature].observation),
                        tool_call_id=call["id"],
                        name=name,
                    )
                )
                continue
            if len(events) >= self.settings.max_total_tool_calls or perf_counter() >= deadline:
                stop = (
                    "Tool call budget exhausted"
                    if len(events) >= self.settings.max_total_tool_calls
                    else "Execution time budget exhausted"
                )
                break
            try:
                if name not in tools:
                    raise PermissionError
                if name != "search_marketplace_policies":
                    key = "order_id" if name in {"get_order", "get_customer_complaint"} else "sku"
                    if not s["entity"] or args != {key: s["entity"]}:
                        raise PermissionError
                observation = within_deadline(deadline, tools[name].invoke, args)
                if name == "search_marketplace_policies":
                    for obj in observation["passages"]:
                        p = Passage(**obj)
                        sources[p.source] = p
                ok = True
            except Exception as exc:
                observation = {
                    "error": type(exc).__name__,
                    "detail": "Tool unavailable, out of scope or invalid arguments.",
                }
                ok = False
            events.append(Event(tool=name, arguments=args, ok=ok, observation=observation))
            if ok:
                cached[signature] = events[-1]
            messages.append(
                ToolMessage(content=json.dumps(observation), tool_call_id=call["id"], name=name)
            )
        return dict(
            history=events,
            messages=messages,
            sources=list(sources.values()),
            iterations=s["iterations"] + 1,
            stop_reason=stop,
        )

    def check_evidence(self, s: State):
        if s.get("stop_reason"):
            return dict(reference=review(s["stop_reason"]))
        if any(not e.ok for e in current_events(s["history"])):
            return dict(
                reference=review("An evidence tool failed. Verify the record, arguments and scope.")
            )
        if "Model planner failed" in s["errors"]:
            return dict(
                reference=review("The model planner failed before completing evidence collection.")
            )
        sources = s["sources"]
        conflict = conflicting_fact(s["request"].question, s["history"])
        if conflict:
            return dict(reference=review(conflict))
        if s["category"] == "policy" and self.model is not None and sources:
            # A planner can search a different topic. Only passages also retrieved
            # for the original question can support the published policy answer.
            try:
                ranked = within_deadline(
                    s["deadline"],
                    self.index.search,
                    s["request"].question,
                    s["request"].top_k or self.settings.top_k,
                )
            except DeadlineExceeded:
                return dict(
                    reference=review("Execution time budget exhausted"),
                    stop_reason="Execution time budget exhausted",
                )
            except (OSError, ValueError):
                return dict(reference=review("Policy relevance could not be verified."))
            rank = {p.source: i for i, p in enumerate(ranked)}
            sources = sorted((p for p in sources if p.source in rank), key=lambda p: rank[p.source])
        reference = assess(s["category"], s["entity"], s["history"], sources, self.trusted)
        return dict(reference=reference)

    def draw(self, s: State):
        if self.model is None:
            return assess(
                s["category"], s["entity"], s["history"], s["sources"], self.trusted
            ), None
        try:
            candidate, usage = within_deadline(
                s["deadline"],
                self.model.analyze,
                dict(
                    question=s["request"].question,
                    category=s["category"],
                    evidence=[e.model_dump() for e in s["history"]],
                    corrective_guidance=self.guidance(s),
                ),
            )
            return Assessment.model_validate(candidate), usage
        except Exception:
            return None, None

    def collect(self, s, count):
        if stop := self.budget_stop(s, count):
            return dict(stop_reason=stop, candidates=s.get("candidates", []))
        if count == 1:
            draws = [self.draw(s)]
        else:
            with ThreadPoolExecutor(max_workers=min(4, count)) as pool:
                draws = list(pool.map(lambda _: self.draw(s), range(count)))
        candidates = [c for c, _ in draws if c is not None]
        return dict(
            candidates=[*s.get("candidates", []), *candidates],
            usage=[*s["usage"], *([u for _, u in draws] if self.model else [])],
            model_calls=s["model_calls"] + (count if self.model else 0),
            errors=[*s["errors"], *(["Assessment sample failed"] * (count - len(candidates)))],
        )

    def guidance(self, s):
        lessons = [e.corrective_lesson for e in s["experiences"]]
        if feedback := s["feedback"]:
            lessons.append(feedback.corrective_lesson)
            lessons.extend(feedback.suggested_queries)
        return lessons

    def analysis(self, s: State):
        req = s["request"]
        enabled = self.settings.consistency if req.consistency is None else req.consistency
        complex_case = s["category"] == "dispute" and any(
            e.observation.get("defect") for e in s["history"]
        )
        return dict(
            **self.collect(s, 1),
            requested=(req.samples or self.settings.samples) if enabled and complex_case else 1,
        )

    def more_samples(self, s: State):
        return self.collect(s, s["requested"] - 1)

    def vote(self, s: State):
        selected, vote = aggregate(s["candidates"], s["requested"], self.settings.agreement)
        return dict(selected=selected, vote=vote)

    def evaluate_attempt(self, s: State):
        final, errors = validate(s["selected"], s["reference"], s["vote"].resolved)
        stop = self.budget_stop(s)
        if stop:
            final, errors = review(stop), [stop]
        diagnosis = diagnose({**s, "stop_reason": stop}, errors) if errors else None
        elapsed = (perf_counter() - s["start"]) * 1000
        attempt = Attempt(
            number=len(s["attempts"]) + 1,
            candidate=s["selected"].decision if s["selected"] else None,
            failure=diagnosis.failure_type if diagnosis else None,
            validation_errors=errors,
            new_tools=[e.tool for e in s["history"][s["previous_history"] :]],
            new_sources=[p.source for p in s["sources"] if p.source not in s["previous_sources"]],
            elapsed_ms=round(elapsed - s["previous_ms"], 2),
            model_calls=s["model_calls"] - s["previous_calls"],
        )
        return dict(
            final=final,
            validation_errors=errors,
            feedback=diagnosis,
            attempts=[*s["attempts"], attempt],
            stop_reason=stop,
            previous_history=len(s["history"]),
            previous_sources=[p.source for p in s["sources"]],
            previous_ms=elapsed,
            previous_calls=s["model_calls"],
        )

    def after_evaluation(self, s):
        if not s["validation_errors"]:
            return "promote_experience"
        if (
            self.settings.enable_reflexion
            and s["request"].reflexion is not False
            and s["feedback"].retryable
            and not s["stop_reason"]
            and len(s["attempts"]) <= self.settings.max_reflexion_attempts
        ):
            return "generate_reflection"
        return "escalate"

    def generate_reflection(self, s):
        diagnosis = s["feedback"]
        prior_queries = [
            q
            for e in s["experiences"]
            if e.failure_type == diagnosis.failure_type
            for q in e.queries
            if q in diagnosis.suggested_queries
        ]
        if prior_queries:
            diagnosis = diagnosis.model_copy(
                update={
                    "suggested_queries": list(
                        dict.fromkeys([*prior_queries, *diagnosis.suggested_queries])
                    )
                }
            )
        if self.model is None:
            return dict(feedback=diagnosis)
        if stop := self.budget_stop(s, 1):
            return dict(stop_reason=stop)
        try:
            proposal, usage = within_deadline(s["deadline"], self.model.reflect, diagnosis)
            proposal = Reflection.model_validate(proposal)
            # The model can explain and prioritize an approved correction within this
            # attempt. The evaluator alone owns the action, failure type and scope.
            queries = [q for q in proposal.suggested_queries if q in diagnosis.suggested_queries]
            feedback = diagnosis.model_copy(
                update={
                    "corrective_lesson": proposal.corrective_lesson,
                    "suggested_queries": list(
                        dict.fromkeys([*queries, *diagnosis.suggested_queries])
                    ),
                }
            )
            return dict(
                feedback=feedback, usage=[*s["usage"], usage], model_calls=s["model_calls"] + 1
            )
        except Exception:
            return dict(
                feedback=diagnosis,
                usage=[*s["usage"], None],
                model_calls=s["model_calls"] + 1,
                errors=[*s["errors"], "Using evaluator feedback after reflection model failure"],
            )

    def save_candidate(self, s):
        attempts = list(s["attempts"])
        attempts[-1] = attempts[-1].model_copy(update={"reflection": s["feedback"]})
        return dict(attempts=attempts)

    def route_recovery(self, s):
        if stop := self.budget_stop(s):
            return dict(stop_reason=stop)
        feedback = s["feedback"]
        pending = []
        if feedback.next_action == Action.SEARCH:
            pending = [
                dict(name="search_marketplace_policies", args={"query": q})
                for q in feedback.suggested_queries
            ]
        if feedback.next_action == Action.TOOL:
            pending = [
                dict(name=e.tool, args=e.arguments)
                for e in current_events(s["history"])
                if not e.ok
            ]
            if not pending and feedback.missing_evidence:
                name = feedback.missing_evidence[0]
                if name in self.tools(s):
                    key = "order_id" if name in {"get_order", "get_customer_complaint"} else "sku"
                    pending = [dict(name=name, args={key: s["entity"]})]
        return dict(candidates=[], selected=None, vote=None, pending=pending, calls=[])

    def retry_target(self, s):
        if s["stop_reason"]:
            return "escalate"
        return "analysis" if s["feedback"].next_action == Action.ANALYZE else "react"

    def escalate(self, s):
        reason = s["stop_reason"]
        if (
            not reason
            and self.settings.enable_reflexion
            and s["request"].reflexion is not False
            and s["feedback"].retryable
        ):
            reason = "Reflection retry budget exhausted"
        if s["stop_reason"]:
            return dict(final=review(reason), validation_errors=[reason], stop_reason=reason)
        return dict(stop_reason=reason or s["feedback"].root_cause)

    def promote_experience(self, s):
        if len(s["attempts"]) < 2 or not self.memory or not self.learn:
            return {}
        previous = s["attempts"][-2].reflection
        if not previous or self.budget_stop(s):
            return {}
        try:
            saved = self.memory.promote(s["category"], previous, s["deadline"])
            return dict(saved_lessons=[saved.experience_id])
        except (OSError, ValueError, sqlite3.Error):
            return dict(memory_status="write failed")

    def respond(self, s: State):
        def total(key):
            return (
                sum(u[key] for u in s["usage"])
                if s["usage"] and all(u is not None and key in u for u in s["usage"])
                else None
            )

        return dict(
            result=Result(
                session_id=s["request"].session_id,
                notice=NOTICE,
                mode=self.settings.mode,
                category=s["category"],
                assessment=s["final"],
                sources=s["sources"],
                history=s["history"],
                candidates=s["candidates"],
                vote=s["vote"],
                validation_errors=s["validation_errors"],
                errors=s["errors"],
                metrics=Metrics(
                    latency_ms=round((perf_counter() - s["start"]) * 1000, 2),
                    model_calls=s["model_calls"],
                    input_tokens=total("input_tokens"),
                    output_tokens=total("output_tokens"),
                ),
                recovery=Recovery(
                    attempts=s["attempts"],
                    loaded_lessons=[e.experience_id for e in s["experiences"]],
                    saved_lessons=s["saved_lessons"],
                    memory_status=s["memory_status"],
                    stop_reason=s["stop_reason"],
                    additional_model_calls=s["model_calls"] - s["attempts"][0].model_calls,
                    additional_latency_ms=round(
                        (perf_counter() - s["start"]) * 1000 - s["attempts"][0].elapsed_ms, 2
                    )
                    if len(s["attempts"]) > 1 or s["attempts"][0].reflection
                    else 0,
                ),
            )
        )
