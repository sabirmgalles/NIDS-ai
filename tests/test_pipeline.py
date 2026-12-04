import json
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from nids.data import CLASSES, FEATURES, load_nsl_kdd
from nids.prevention import PreventionEngine


@pytest.fixture(scope="module")
def client():
    from nids.server import app
    with TestClient(app) as c:
        yield c


def test_health_and_metrics(client):
    assert client.get("/api/health").json()["status"] == "ok"
    m = client.get("/api/metrics").json()
    assert 0.5 < m["accuracy"] <= 1 and len(m["confusion_matrix"]) == len(CLASSES)


def test_websocket_streams_realtime(client):
    with client.websocket_connect("/ws") as ws:
        hello = ws.receive_json()
        assert hello["type"] == "hello" and hello["classes"] == CLASSES
        client.post("/api/control", json={"rate": 200, "paused": False})
        got, t0 = 0, time.time()
        while got < 100 and time.time() - t0 < 10:
            m = ws.receive_json()
            if m["type"] == "events":
                got += len(m["events"])
                e = m["events"][0]
                assert e["label"] in CLASSES and 0 <= e["confidence"] <= 1
        assert got >= 100, "flux trop lent"
    client.post("/api/control", json={"rate": 20})


def test_predict_real_flows(client):
    df = load_nsl_kdd("data/KDDTest+.txt").head(50)
    r = client.post("/api/predict", json={"flows": df[FEATURES].to_dict("records")})
    assert r.status_code == 200 and r.json()["count"] == 50
    bad = client.post("/api/predict", json={"flows": [{"duration": 1}]})
    assert bad.status_code == 422


def test_pause(client):
    client.post("/api/control", json={"paused": True})
    a = client.get("/api/stats").json()["total"]
    time.sleep(0.5)
    assert client.get("/api/stats").json()["total"] == a
    client.post("/api/control", json={"paused": False})


def test_prevention_blocks_then_expires():
    p = PreventionEngine(hits=3, ttl_s=10)
    t = 1000.0
    acts = [p.evaluate("203.0.113.9", "DoS", 0.99, t + i) for i in range(3)]
    assert acts == ["observed", "observed", "blocked"]
    assert p.evaluate("203.0.113.9", "DoS", 0.99, t + 4) == "already_blocked"
    assert p.evaluate("10.0.0.5", "DoS", 0.99, t) == "whitelisted"
    assert p.evaluate("not-an-ip", "DoS", 0.99, t) == "observed"
    p.sweep(t + 100)
    assert not p.active_blocks(t + 100)


# ---------------------------------------------------------------- import de données
def _read(name):
    return open(f"datasets/{name}", "rb").read()


def test_import_batch_labeled(client):
    r = client.post("/api/import?mode=batch&name=t", content=_read("01_mixte_1000.csv"))
    d = r.json()
    assert r.status_code == 200 and d["rows"] == 1000 and 0.6 < d["accuracy"] <= 1
    assert len(d["confusion_matrix"]) == 5 and d["flows_per_s"] > 100


def test_import_formats(client):
    d = client.post("/api/import?mode=batch", content=_read("12_format_original_tab_300.txt")).json()
    assert d["rows"] == 300 and d["has_labels"]                      # TSV brut, 43 colonnes, sans en-tête
    d = client.post("/api/import?mode=batch", content=_read("07_sans_labels_avec_ip_300.csv")).json()
    assert d["rows"] == 300 and not d["has_labels"] and "accuracy" not in d


def test_import_errors(client):
    for body, frag in [(b"", "vide"), (b"a,b,c\n1,2,3\n", "colonnes"), (b"duration,x\n1,2\n", "manquantes")]:
        r = client.post("/api/import?mode=batch", content=body)
        assert r.status_code == 422 and frag in r.json()["detail"], r.text
    assert client.post("/api/import?mode=zzz", content=b"x").status_code == 422


def test_import_replay_blocks_ip_then_reset(client):
    r = client.post("/api/import?mode=replay&name=demo&rate=300", content=_read("08_demo_blocage_ip.csv"))
    assert r.status_code == 200 and r.json()["rows"] == 100
    t0, s = time.time(), {}
    while time.time() - t0 < 8:
        s = client.get("/api/stats").json()
        if s["finished"]:
            break
        time.sleep(0.2)
    assert s["finished"] and s["total"] == 100 and s["live_accuracy"] > 0.9
    assert any(b["ip"] == "203.0.113.77" for b in client.get("/api/blocklist").json())
    client.post("/api/source/reset")
    s = client.get("/api/stats").json()
    assert not s["finished"] and "par défaut" in s["source_name"] and not client.get("/api/blocklist").json()
    client.post("/api/control", json={"rate": 20})


def test_datasets_listing(client):
    lst = client.get("/api/datasets").json()
    assert len(lst) >= 10 and client.get(lst[0]["url"]).status_code == 200
