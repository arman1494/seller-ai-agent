from pathlib import Path

from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from seller_ai.api import create_app
from seller_ai.routing import EXAMPLES


def test_api(service):
    with TestClient(create_app(service)) as client:
        assert client.get("/health").json() == {"status": "ok", "mode": "offline"}
        assert client.get("/api/v1/examples").json() == EXAMPLES
        assert client.get("/openapi.json").status_code == 200
        assert client.post("/api/v1/query", json={"question": " "}).status_code == 422
        r = client.post("/api/v1/query", json={"question": EXAMPLES[2]})
        assert r.status_code == 200 and r.json()["assessment"]["decision"] == "PROFITABLE"


def test_dashboard(tmp_path, monkeypatch):
    monkeypatch.setenv("SELLER_HOME", str(tmp_path))
    monkeypatch.setenv("SELLER_MODE", "offline")
    app = AppTest.from_file(
        str(Path(__file__).parents[1] / "src/seller_ai/dashboard.py"), default_timeout=30
    ).run()
    app.button[0].click().run()
    assert not app.exception
    assert app.subheader[0].value == "Request Evidence"
    app.selectbox[0].select(2).run()
    app.button[0].click().run()
    assert app.subheader[0].value == "Profitable"
    app.button[1].click().run()
    assert not app.exception
    result = app.session_state["result"]
    assert [a.candidate.value for a in result.recovery.attempts] == [
        "REJECT_REFUND",
        "REQUEST_EVIDENCE",
    ]
    assert any(e.label == "Reflexion and recovery" for e in app.expander)
