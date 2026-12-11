"""Exact per-unit EUR economics and inventory projections."""

from decimal import ROUND_FLOOR, ROUND_HALF_UP, Decimal

CENT = Decimal("0.01")
RATE = Decimal("0.10")
FIXED = Decimal("0.30")


Amount = Decimal | str | int | float


def profit(price: Amount, cost: Amount, shipping: Amount, ads: Amount) -> dict[str, str]:
    price, cost, shipping, ads = (Decimal(str(n)) for n in (price, cost, shipping, ads))
    if (
        not all(n.is_finite() for n in (price, cost, shipping, ads))
        or price <= 0
        or min(cost, shipping, ads) < 0
    ):
        raise ValueError("Positive price and nonnegative costs required")
    if any(n != n.quantize(CENT) for n in (price, cost, shipping, ads)):
        raise ValueError("EUR inputs must use whole cents")
    fees = (price * RATE + FIXED).quantize(CENT, rounding=ROUND_HALF_UP)
    costs = cost + shipping + ads
    floor = ((costs + FIXED) / (1 - RATE)).quantize(CENT, rounding=ROUND_FLOOR)
    floor_fee = (floor * RATE + FIXED).quantize(CENT, rounding=ROUND_HALF_UP)
    net = price - cost - shipping - ads - fees
    values = dict(
        price=price,
        gross_profit=price - cost,
        net_profit=net,
        margin_pct=100 * net / price,
        fees=fees,
        advertising=ads,
        break_even_price=floor if floor >= costs + floor_fee else floor + CENT,
    )
    return {k: str(v.quantize(CENT, rounding=ROUND_HALF_UP)) for k, v in values.items()}


def coverage(stock: int, sold: int, period_days: int, lead_days: int) -> dict:
    if min(stock, sold, lead_days) < 0 or period_days <= 0:
        raise ValueError("Invalid stock, sales or lead time")
    return dict(
        units_per_day=round(sold / period_days, 4),
        coverage_days=round(stock * period_days / sold, 2) if sold else None,
        threshold_days=lead_days + 3,
        reorder=stock * period_days <= sold * (lead_days + 3) if sold else None,
    )
