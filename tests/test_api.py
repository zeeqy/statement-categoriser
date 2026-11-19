import pytest
from fastapi.testclient import TestClient

from statements import CATEGORIES
from statements.api import app


@pytest.fixture(scope="module")
def client(monkeypatch_module):
    with TestClient(app) as c:  # runs the lifespan, so the model trains once
        yield c


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    mp.setenv("LLM_BACKEND", "off")  # never call a real LLM in tests
    yield mp
    mp.undo()


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "llm": False}


def test_categorise_known_rows(client):
    body = {
        "transactions": [
            {"description": "SALARY ACME SDN BHD", "amount": 4200, "direction": "CR"},
            {"description": "99 SPEEDMART 1234 SHAH ALAM", "amount": 18.4},
            {"description": "NETFLIX.COM", "amount": 55},
        ]
    }
    r = client.post("/categorise", json=body)
    assert r.status_code == 200
    res = r.json()["results"]
    assert [x["category"] for x in res] == ["income", "groceries", "entertainment"]
    assert all(x["source"] == "rules" for x in res)


def test_unknown_merchant_goes_to_model(client):
    r = client.post("/categorise", json={"transactions": [{"description": "XQZ 77", "amount": 9}]})
    row = r.json()["results"][0]
    assert row["source"] == "model" and row["category"] in CATEGORIES


def test_validation_errors(client):
    assert client.post("/categorise", json={"transactions": []}).status_code == 422
    bad = {"transactions": [{"description": "X", "amount": -1}]}
    assert client.post("/categorise", json=bad).status_code == 422
