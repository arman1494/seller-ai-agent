from decimal import Decimal

import pytest
from pydantic import ValidationError

from seller_ai.business import coverage, profit
from seller_ai.config import Settings
from seller_ai.schemas import Query
from seller_ai.store import Store
from seller_ai.tools import catalog


def test_unit_economics():
    result = profit(99, 48, 7, 12)
    assert result == {
        "price": "99.00",
        "gross_profit": "51.00",
        "net_profit": "21.80",
        "margin_pct": "22.02",
        "fees": "10.20",
        "advertising": "12.00",
        "break_even_price": "74.78",
    }
    assert Decimal(profit(result["break_even_price"], 48, 7, 12)["net_profit"]) >= 0


@pytest.mark.parametrize("price,cost", [(0, 1), (-1, 1), (99, -3), ("NaN", 2), ("Infinity", 4)])
def test_bad_money(price, cost):
    with pytest.raises(ValueError):
        profit(price, cost, 0, 0)


@pytest.mark.parametrize(
    "stock,sold,lead,reorder,days",
    [
        (12, 60, 10, True, 6),
        (13, 30, 10, True, 13),
        (14, 30, 10, False, 14),
        (12, 0, 8, None, None),
        (0, 15, 4, True, 0),
    ],
)
def test_coverage(stock, sold, lead, reorder, days):
    r = coverage(stock, sold, 30, lead)
    assert (r["reorder"], r["coverage_days"]) == (reorder, days)


def test_invalid_period():
    with pytest.raises(ValueError):
        coverage(5, 2, 0, 1)


def test_db_idempotency_and_parameters(settings):
    store = Store(settings.home)
    assert Store(settings.home).read("orders", "ORD-1001") == store.read("orders", "ORD-1001")
    with pytest.raises(LookupError):
        store.read("orders", "' OR '1'='1")
    assert store.read("products", "HEADSET")["price"] == 99


def test_read_only_tool_scope(service):
    endpoints = catalog(service.store, service.index, 3)
    with pytest.raises(ValidationError):
        endpoints["get_order"].invoke({"order_id": "invalid!"})
    with pytest.raises(ValidationError):
        endpoints["search_marketplace_policies"].invoke({"query": "x"})
    assert not any(key.startswith(("issue", "purchase", "delete")) for key in endpoints)


@pytest.mark.parametrize(
    "overrides",
    [
        {"samples": 0},
        {"mode": "live", "api_key": None},
        {"chunk_size": 400, "overlap": 400},
        {"timeout": 0},
    ],
)
def test_config_invalid(overrides):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **overrides)


def test_env_settings(monkeypatch):
    monkeypatch.setenv("SELLER_SAMPLES", "3")
    assert Settings(_env_file=None).samples == 3


@pytest.mark.parametrize(
    "payload",
    [
        {"question": "   "},
        {"question": "a" * 1601},
        {"question": "valid", "model": "xx"},
        {"question": "valid", "top_k": 10},
    ],
)
def test_request_validation(payload):
    with pytest.raises(ValidationError):
        Query(**payload)
