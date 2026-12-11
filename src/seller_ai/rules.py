"""Independent policy and arithmetic checks, also used as the offline analyst."""

import re
from decimal import Decimal

from .business import coverage, profit
from .schemas import Assessment, Decision, Event, Passage

D = Decision


def conflicting_fact(question: str, events: list[Event]) -> str | None:
    records = {e.tool: e.observation for e in events if e.ok}
    checks = [
        ("get_order", "days_since_delivery", r"(\d+)\s+days ago"),
        ("get_product_inventory", "stock", r"(\d+)\s+units (?:remaining|on hand|left)"),
    ]
    for tool in ("get_order", "get_product_costs"):
        checks.append(
            (
                tool,
                "price",
                r"(?:sold|sell|selling|priced) (?:[^?!.,]{0,40}? )?(?:for |at )?(?:€|eur\s*)(-?\d[\d,]*(?:\.\d+)?)",
            )
        )
    for tool, field, pattern in checks:
        for value in re.findall(pattern, question, flags=re.IGNORECASE):
            if field in records.get(tool, {}) and Decimal(
                value.rstrip(",").replace(",", "")
            ) != Decimal(str(records[tool][field])):
                return f"The stated {field.replace('_', ' ')} conflicts with the {tool} record. Confirm the input."
    return None


def review(reason: str, decision=D.ESCALATE) -> Assessment:
    return Assessment(
        decision=decision,
        relevant_facts=[],
        applicable_policies=[],
        missing_information=[reason],
        supporting_sources=[],
        brief_justification=reason,
        recommended_actions=["Send the case and available records to a human reviewer."],
    )


def assess(
    category: str, entity: str | None, events: list[Event], passages: list[Passage], trusted: dict
) -> Assessment:
    if any((p.file, p.title, p.text) != trusted.get(p.source) for p in passages):
        return review(
            "Retrieved policy differs from the reviewed policy set. Resolve the discrepancy."
        )
    by_file = {p.file: p for p in passages}
    records = {
        e.tool: e.observation for e in events if e.ok and e.tool != "search_marketplace_policies"
    }
    sources = []
    missing = []
    facts = []

    def result(decision, why, action):
        return Assessment(
            decision=decision,
            relevant_facts=facts,
            applicable_policies=sources,
            missing_information=missing,
            supporting_sources=[*records, *sources],
            brief_justification=why,
            recommended_actions=[action],
        )

    if category == "policy":
        if not passages:
            return review("No relevant policy passage was retrieved.")
        p = passages[0]
        sources.append(p.source)
        facts.append(p.title)
        return result(
            D.ANSWER, p.text, "Use the cited passage when preparing your marketplace submission."
        )
    if not entity:
        return review("A single order ID or SKU is needed to identify the record.")
    if any(
        e.observation.get("id", e.observation.get("sku")) != entity
        for e in events
        if e.ok and e.tool != "search_marketplace_policies"
    ):
        return review("The retrieved records do not match the requested entity.")
    try:
        if category == "dispute":
            order, claim = records["get_order"], records["get_customer_complaint"]
            age = order["days_since_delivery"]
            sources.append(by_file["returns.md"].source)
            facts += [
                f"{entity} was delivered {age} days ago for EUR {order['price']}.",
                claim["description"],
            ]
            if claim["defect"]:
                sources += [by_file["defects.md"].source, by_file["complaints.md"].source]
                if age > 90:
                    sources.append(by_file["warranty.md"].source)
                    return result(
                        D.REVIEW,
                        "The defect claim is outside the 90-day exception.",
                        "Review warranty terms with purchase and diagnostic records.",
                    )
                if not claim["verified"] or not claim["evidence"]:
                    missing.append("A verified photo or diagnostic report documenting the fault.")
                    return result(
                        D.EVIDENCE,
                        "The defect exception applies for assessment, but the fault still needs verification.",
                        "Request a photo or diagnostic report from the buyer.",
                    )
                facts.append(claim["evidence"])
                if claim["preference"] == "replacement":
                    return result(
                        D.REPLACE,
                        "The verified defect qualifies for the requested replacement.",
                        "Offer a replacement for seller approval.",
                    )
                if claim["preference"] != "refund":
                    return review("Confirm the buyer's preferred remedy.")
                return result(
                    D.REFUND,
                    "The verified defect qualifies for the requested refund.",
                    "Recommend a refund for seller approval.",
                )
            if age <= 30:
                return result(
                    D.REFUND,
                    "The change-of-mind return falls within 30 days.",
                    "Offer the standard return process.",
                )
            return result(
                D.DECLINE,
                "The 30-day standard return window has expired.",
                "Explain the return window and document the buyer's request.",
            )
        if category == "profit":
            sources.append(by_file["fees.md"].source)
            row = records["get_product_costs"]
            expected = profit(*(row[k] for k in ("price", "cost", "shipping", "ads")))
            if records["calculate_profit"] != {"sku": entity, **expected}:
                return review("Profit calculation disagrees with the source costs.")
            net = Decimal(expected["net_profit"])
            facts += [f"{k}: {v}" for k, v in expected.items()]
            return result(
                D.PROFIT if net > 0 else D.LOSS if net < 0 else D.BREAK_EVEN,
                f"Per-unit net profit is EUR {net} with a {expected['margin_pct']}% margin.",
                f"Compare price with the EUR {expected['break_even_price']} break-even price and review advertising spend.",
            )
        sources.append(by_file["inventory.md"].source)
        inv, sales, supplier = (
            records[k]
            for k in ("get_product_inventory", "get_sales_history", "get_supplier_information")
        )
        expected = coverage(
            inv["stock"], sales["sold"], sales["period_days"], supplier["lead_days"]
        )
        if records["calculate_stock_coverage"] != {"sku": entity, **expected}:
            return review("Stock coverage disagrees with the inventory and sales records.")
        facts += [
            f"{inv['stock']} units on hand",
            f"{sales['sold']} sold in {sales['period_days']} days",
            f"{supplier['lead_days']}-day supplier lead time",
        ]
        if expected["reorder"] is None:
            missing.append("A representative demand estimate.")
            return result(
                D.REVIEW,
                "Zero observed sales prevent a coverage estimate.",
                "Check demand before placing a purchase order.",
            )
        return result(
            D.REORDER if expected["reorder"] else D.HOLD,
            f"At the recent sales rate, coverage is {expected['coverage_days']} days against a {expected['threshold_days']}-day threshold.",
            "Confirm demand with the supplier and prepare a reorder."
            if expected["reorder"]
            else "Monitor sales and reassess at the reorder threshold.",
        )
    except KeyError as exc:
        return review(f"Missing required evidence: {exc.args[0]}.")
    except (ValueError, TypeError, ArithmeticError):
        return review("Source records contain invalid numerical inputs.")


def validate(selected: Assessment | None, reference: Assessment, resolved: bool):
    if reference.decision == D.ESCALATE:
        return reference, [reference.brief_justification]
    if not resolved or selected is None:
        return review("Sample agreement was insufficient for a decision.", D.REVIEW), [
            "Unresolved vote"
        ]
    errors = []
    if selected.decision != reference.decision:
        errors.append("Decision conflicts with the evidence and demonstration rules")
    required = set(reference.applicable_policies)
    if set(selected.applicable_policies) != required or not set(selected.supporting_sources) <= set(
        reference.supporting_sources
    ):
        errors.append("Unsupported or missing evidence citations")
    if errors:
        return review("Human review required. " + "; ".join(errors) + "."), errors
    # Publish only facts, citations and actions reconstructed from verified observations.
    return reference, []
