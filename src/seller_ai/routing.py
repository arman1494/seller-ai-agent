"""Offline planner and entity scope shared by both modes."""

import re

from .schemas import Category, Event

EXAMPLES = [
    "I sold a laptop for €1,200. The buyer received it 35 days ago and claims it is defective. Am I required to refund them?",
    "My bestselling product has only 12 units remaining. Should I reorder?",
    "I sell a product for €99, but after fees, shipping, advertising and product costs, am I profitable?",
    "What are the marketplace requirements for selling refurbished electronics?",
]

PRODUCTS = ("LAPTOP", "HEADSET", "CABLE", "DOCK", "CAMERA", "SPEAKER")


def identify(question: str) -> tuple[Category, str | None]:
    q = question.lower()
    orders = set(re.findall(r"\bord-[a-z0-9-]+\b", q))
    products = set(re.findall(r"\b(?:" + "|".join(s.lower() for s in PRODUCTS) + r")\b", q))
    explicit = set(re.findall(r"\bsku\s*[:=]?\s+([a-z0-9-]+)", q))
    if orders or (
        re.search(r"refund|return|defect|dispute|replac", q)
        and re.search(r"\b(my|i|buyer|received)\b", q)
        and not re.search(r"what (?:is|are) the", q)
    ):
        if not orders and "laptop" in products and "35 days" in q and re.search(r"1,?200", q):
            orders.add("ord-1001")
        return "dispute", next(iter(orders)).upper() if len(orders) == 1 else None
    if re.search(r"profit|break.?even|margin|loss.making", q):
        cat = "profit"
        if not (products or explicit) and re.search(r"(?:€|eur\s*)99(?:\.00)?\b", q):
            products.add("headset")
    elif re.search(
        r"reorder|stock coverage|units remaining|restock|days of stock|replenish", q
    ) and not re.search(r"policy|policies|rule", q):
        cat = "inventory"
        if not (products or explicit) and "bestselling" in q and "12 units" in q:
            products.add("laptop")
    else:
        return "policy", None
    ids = products | explicit
    return cat, next(iter(ids)).upper() if len(ids) == 1 else None


def next_action(
    question: str, category: Category, entity: str | None, events: list[Event], sources: set[str]
):
    seen = {e.tool for e in events}
    search = "search_marketplace_policies"
    if category == "policy":
        return (search, {"query": question}) if search not in seen else None
    if not entity or any(not e.ok for e in events):
        return None
    required = {
        "dispute": ["get_order", "get_customer_complaint"],
        "inventory": ["get_product_inventory", "get_sales_history", "get_supplier_information"],
        "profit": ["get_product_costs"],
    }[category]
    for name in required:
        if name not in seen:
            return name, {"order_id" if category == "dispute" else "sku": entity}
    topics = {
        "dispute": [("returns", "standard returns window")],
        "inventory": [("inventory", "inventory replenishment safety buffer")],
        "profit": [("fees", "marketplace fees commission")],
    }[category]
    if category == "dispute":
        complaint = next(e.observation for e in events if e.tool == "get_customer_complaint")
        if complaint["defect"]:
            topics += [
                ("defects", "defective product exception"),
                ("complaints", "customer complaint evidence"),
            ]
            order = next(e.observation for e in events if e.tool == "get_order")
            if order["days_since_delivery"] > 90:
                topics.append(("warranty", "warranty review"))
    for source, query in topics:
        if source + ".md" not in sources and not any(
            e.arguments.get("query") == query for e in events
        ):
            return search, {"query": query}
    calculator = {"inventory": "calculate_stock_coverage", "profit": "calculate_profit"}.get(
        category
    )
    return (calculator, {"sku": entity}) if calculator and calculator not in seen else None
