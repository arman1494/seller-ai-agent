"""Controlled offline actor fault used only by the demo and recovery benchmark."""

from pathlib import Path
from tempfile import TemporaryDirectory

from .config import Settings
from .graph import SellerService
from .rag import Index
from .schemas import Assessment, Decision, Query

BUILD_QUESTION = "The buyer reports a defective laptop 35 days after delivery. Review ORD-1001."
REUSE_QUESTION = "How should I handle the laptop defect claim on ORD-1004?"


class NarrowIndex(Index):
    def search(self, query, top_k):
        hits = super().search(query, top_k)
        if query == "standard returns window":
            return [p for p in hits if p.file == "returns.md"]
        return hits


class RecoveryDemo(SellerService):
    def __init__(self, settings, **kwargs):
        if settings.mode != "offline":
            raise ValueError("The controlled demonstration requires offline mode")
        index = Index.load(settings)
        super().__init__(settings, index=NarrowIndex(index.rows, index.idf), **kwargs)

    def offline_action(self, s):
        files = {p.file for p in s["sources"]}
        if (
            "returns.md" in files
            and "defects.md" not in files
            and any(e.observation.get("defect") for e in s["history"])
        ):
            return None
        return super().offline_action(s)

    def draw(self, s):
        if (
            s["category"] == "dispute"
            and any(e.observation.get("defect") for e in s["history"])
            and {p.file for p in s["sources"]} == {"returns.md"}
        ):
            citations = [p.source for p in s["sources"]]
            order = next(e.observation for e in s["history"] if e.tool == "get_order" and e.ok)
            expired = order["days_since_delivery"] > 30
            return Assessment(
                decision=Decision.REJECT if expired else Decision.REFUND,
                relevant_facts=[f"Delivery was {order['days_since_delivery']} days ago."],
                applicable_policies=citations,
                missing_information=[],
                supporting_sources=["get_order", *citations],
                brief_justification="The simulated actor applied the standard return rule without checking defect exceptions.",
                recommended_actions=[
                    "Reject the refund under the standard return rule."
                    if expired
                    else "Offer the standard return process."
                ],
            ), None
        return super().draw(s)


def demo_runs():
    with TemporaryDirectory() as home:
        settings = Settings(
            mode="offline", home=Path(home), enable_reflexion=True, enable_persistent_memory=True
        )
        first = RecoveryDemo(settings).query(Query(question=BUILD_QUESTION))
        second = RecoveryDemo(settings).query(Query(question=REUSE_QUESTION))
        return first, second
