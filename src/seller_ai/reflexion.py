"""Public recovery diagnoses derived from the independent evaluator."""

import json

from .schemas import Action, Failure, Reflection

POLICY_QUERIES = {
    "returns.md": "standard returns eligibility and delivery window",
    "defects.md": "defective product exception verified fault remedy",
    "complaints.md": "customer complaint evidence photo diagnostic report",
    "warranty.md": "warranty review after 90 days",
    "fees.md": "marketplace fee commission per item",
    "inventory.md": "inventory replenishment safety buffer",
}
LESSONS = {
    Failure.RETRIEVAL: "Retrieve the missing reviewed policies before deciding the case.",
    Failure.MISSING: "Identify the missing source record or ask the seller for evidence.",
    Failure.CITATION: "Rebuild citations using only the applicable retrieved passage IDs.",
    Failure.CONFLICT: "Ask a reviewer to reconcile the conflicting records.",
    Failure.CALCULATION: "Reconcile the calculator output with the verified numerical inputs.",
    Failure.AGREEMENT: "Reassess the same evidence independently against the policy conditions.",
    Failure.TOOL: "Repeat only the transiently failed read within the original entity scope.",
    Failure.POLICY: "Obtain a reviewed, current policy before making a recommendation.",
    Failure.DECISION: "Recheck the proposed remedy against the verified evidence and policy conditions.",
    Failure.TERMINAL: "Refer the case and the validation feedback for human review.",
}


def call_key(tool, args):
    return tool, json.dumps(args, sort_keys=True)


def current_events(history):
    return list({call_key(e.tool, e.arguments): e for e in history}.values())


def diagnose(state, errors) -> Reflection:
    reference = state["reference"]
    reason = errors[0]
    failure, action = Failure.TERMINAL, Action.STOP
    queries, missing = [], []
    failed = [e for e in current_events(state["history"]) if not e.ok]
    if state.get("stop_reason"):
        reason = state["stop_reason"]
    elif failed:
        failure = Failure.TOOL
        kinds = {e.observation.get("error") for e in failed}
        if kinds <= {"TimeoutError", "OSError", "OperationalError", "ConnectionError"}:
            action = Action.TOOL
        elif kinds <= {"LookupError", "KeyError"}:
            failure = Failure.MISSING
        missing = [e.tool for e in failed][:8]
    elif reason.startswith("Missing required evidence:"):
        item = reason.removeprefix("Missing required evidence: ").rstrip(".")
        missing = [item]
        if item in POLICY_QUERIES:
            failure, action = Failure.RETRIEVAL, Action.SEARCH
            if item == "defects.md":
                missing.append("complaints.md")
            seen = {p.file for p in state["sources"]}
            searched = [e.arguments.get("query") for e in state["history"] if e.ok]
            queries = [
                POLICY_QUERIES[k]
                for k in missing
                if k not in seen and POLICY_QUERIES[k] not in searched
            ]
            if not queries:
                action = Action.STOP
                reason = "The targeted searches did not provide the required reviewed policy."
        else:
            failure = Failure.MISSING
            # A planner omission can be repaired if the entity and record tool are known.
            if state["entity"] and item.startswith(("get_", "calculate_")):
                action = Action.TOOL
    elif "differs from the reviewed policy" in reason:
        failure = Failure.POLICY
    elif "conflict" in reason.lower() and reference.decision == "ESCALATE":
        failure = Failure.CONFLICT
    elif "disagrees" in reason or "numerical inputs" in reason:
        failure = Failure.CALCULATION
    elif (
        "No relevant policy" in reason
        or "needed to identify" in reason
        or "preferred remedy" in reason
    ):
        failure = Failure.MISSING
    elif reference.decision != "ESCALATE" and not state["vote"].resolved:
        failure, action = Failure.AGREEMENT, Action.ANALYZE
    elif any("citations" in e for e in errors):
        failure, action = Failure.CITATION, Action.ANALYZE
    elif reference.decision != "ESCALATE":
        failure, action = Failure.DECISION, Action.ANALYZE
    return Reflection(
        failure_type=failure,
        root_cause=reason,
        failed_decision=state["selected"].decision if state["selected"] else None,
        corrective_lesson=LESSONS[failure],
        suggested_queries=queries,
        missing_evidence=missing,
        next_action=action,
        retryable=action != Action.STOP,
    )
