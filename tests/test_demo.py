from fastapi.testclient import TestClient

from queryrl import demo

CTX = "CREATE TABLE t (id INT); INSERT INTO t VALUES (1),(2);"


def test_ask_runs_read_only(monkeypatch):
    fake = {"base": "DROP TABLE t", "trained": "```sql\nSELECT COUNT(*) AS n FROM t\n```"}
    monkeypatch.setattr(demo, "answers", lambda context, question: fake)
    client = TestClient(demo.app)
    out = client.post("/ask", json={"context": CTX, "question": "How many?"}).json()
    assert out["base"]["error"] and out["base"]["rows"] == []
    assert out["trained"] == {"sql": "SELECT COUNT(*) AS n FROM t", "columns": ["n"],
                              "rows": [[2]], "error": None}
    assert "QueryRL demo" in client.get("/").text
