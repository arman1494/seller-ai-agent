from typing import Annotated

from langchain_core.tools import tool
from pydantic import Field

from .business import coverage, profit
from .rag import Index
from .store import Store

Order = Annotated[str, Field(pattern=r"^ORD-[0-9]{4}$")]
SKU = Annotated[str, Field(pattern=r"^[A-Z][A-Z0-9-]{0,31}$")]
Search = Annotated[str, Field(min_length=2, max_length=1600)]


def catalog(store: Store, index: Index, top_k: int):
    def fields(sku, *keys):
        row = store.read("products", sku)
        return {k: row[k] for k in ("sku", *keys)}

    @tool
    def get_order(order_id: Order) -> dict:
        """Read a synthetic order, delivery age and sale price by order ID."""
        return {k: v for k, v in store.read("orders", order_id).items() if k != "complaint"}

    @tool
    def get_customer_complaint(order_id: Order) -> dict:
        """Read the claim, verified evidence status and preferred remedy."""
        complaint = store.read("orders", order_id).get("complaint")
        if not complaint:
            raise LookupError("Complaint unavailable")
        return {"id": order_id, **complaint}

    @tool
    def search_marketplace_policies(query: Search) -> dict:
        """Search synthetic policy passages for one focused topic."""
        return {"passages": [p.model_dump() for p in index.search(query, top_k)]}

    @tool
    def get_product_inventory(sku: SKU) -> dict:
        """Read available units for a SKU."""
        return fields(sku, "stock")

    @tool
    def get_sales_history(sku: SKU) -> dict:
        """Read units sold and length of the observation period."""
        return fields(sku, "sold", "period_days")

    @tool
    def get_supplier_information(sku: SKU) -> dict:
        """Read the supplier lead time in days."""
        return fields(sku, "lead_days")

    @tool
    def get_product_costs(sku: SKU) -> dict:
        """Read per-unit EUR price, cost, shipping and advertising."""
        return fields(sku, "price", "cost", "shipping", "ads")

    @tool
    def calculate_profit(sku: SKU) -> dict:
        """Calculate per-unit economics for the identified SKU from recorded inputs."""
        row = store.read("products", sku)
        return {"sku": sku, **profit(*(row[k] for k in ("price", "cost", "shipping", "ads")))}

    @tool
    def calculate_stock_coverage(sku: SKU) -> dict:
        """Calculate coverage from recorded stock, recent sales and lead time."""
        row = store.read("products", sku)
        return {
            "sku": sku,
            **coverage(*(row[k] for k in ("stock", "sold", "period_days", "lead_days"))),
        }

    return {
        t.name: t
        for t in (
            get_order,
            get_customer_complaint,
            search_marketplace_policies,
            get_product_inventory,
            get_sales_history,
            get_supplier_information,
            get_product_costs,
            calculate_profit,
            calculate_stock_coverage,
        )
    }
