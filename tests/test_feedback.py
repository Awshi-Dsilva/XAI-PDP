# tests/test_feedback.py - opt-in feedback loop and admin review queue
import sys, os, re
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import pytest
import app as A
import database

@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(database, "DB_PATH", str(tmp_path / "t.db"))
    database.init_db()
    A.app.config.update(TESTING=True, WTF_CSRF_ENABLED=False)
    A.limiter.enabled = False
    return A.app.test_client()

def admin(client):
    with client.session_transaction() as s:
        s["role"] = "admin"

GOOD = {"input_type": "url", "user_label": "legitimate", "model_result": "Phishing",
        "feedback_text": "https://www.example-school.edu/login"}

def test_feedback_is_saved_to_queue(client):
    r = client.post("/feedback", data=GOOD)
    assert r.status_code == 200 and b"Thank you" in r.data
    rows = database.get_pending_feedback()
    assert len(rows) == 1 and rows[0][3] == GOOD["feedback_text"] and rows[0][5] == "legitimate"

@pytest.mark.parametrize("bad", [
    {**GOOD, "input_type": "sms"}, {**GOOD, "user_label": "maybe"}, {**GOOD, "feedback_text": "abc"}, {}])
def test_bad_feedback_rejected_and_not_stored(client, bad):
    assert client.post("/feedback", data=bad).status_code == 400
    assert database.get_pending_feedback() == []

def test_feedback_text_is_length_limited(client):
    client.post("/feedback", data={**GOOD, "feedback_text": "x" * 20000})
    assert len(database.get_pending_feedback()[0][3]) <= 3000

def test_csrf_is_enforced_when_enabled(client):
    A.app.config["WTF_CSRF_ENABLED"] = True
    try:
        assert client.post("/feedback", data=GOOD).status_code == 400
    finally:
        A.app.config["WTF_CSRF_ENABLED"] = False

def test_admin_pages_require_admin(client):
    for path in ("/admin/feedback", "/admin/feedback.csv"):
        r = client.get(path); assert r.status_code == 302 and "/login" in r.headers["Location"]
    r = client.post("/admin/feedback/1", data={"decision": "phishing"}); assert r.status_code == 302

def test_review_flow_and_csv_export(client):
    client.post("/feedback", data=GOOD)
    client.post("/feedback", data={**GOOD, "input_type": "email", "user_label": "phishing",
                                   "feedback_text": "Verify your account now http://paypa1.com"})
    admin(client)
    assert b"example-school" in client.get("/admin/feedback").data
    ids = [r[0] for r in database.get_pending_feedback()]
    client.post(f"/admin/feedback/{ids[0]}", data={"decision": "phishing"})      # newest -> phishing
    client.post(f"/admin/feedback/{ids[1]}", data={"decision": "discard"})
    assert database.get_pending_feedback() == []
    csv_text = client.get("/admin/feedback.csv").get_data(as_text=True)
    assert "paypa1.com" in csv_text and "example-school" not in csv_text         # discarded rows never exported
    assert csv_text.splitlines()[0] == "input_type,text,label"

def test_unreviewed_items_never_exported(client):
    client.post("/feedback", data=GOOD); admin(client)
    assert client.get("/admin/feedback.csv").get_data(as_text=True).count("\n") == 1   # header only

def test_invalid_decision_ignored(client):
    client.post("/feedback", data=GOOD); admin(client)
    fid = database.get_pending_feedback()[0][0]
    client.post(f"/admin/feedback/{fid}", data={"decision": "delete-everything"})
    assert len(database.get_pending_feedback()) == 1

def test_html_in_feedback_is_escaped_in_admin_page(client):
    client.post("/feedback", data={**GOOD, "feedback_text": "<script>alert(1)</script> hello there"})
    admin(client)
    html = client.get("/admin/feedback").get_data(as_text=True)
    assert "<script>alert(1)</script>" not in html and "&lt;script&gt;" in html

def test_result_page_offers_the_opposite_label(client):
    h = client.post("/predict", data={"input_type": "url", "input_text": "http://paypa1.com/login"}).get_data(as_text=True)
    assert "This is actually safe" in h and 'name="feedback_text"' in h
    h = client.post("/predict", data={"input_type": "url", "input_text": "https://www.google.com"}).get_data(as_text=True)
    assert "This is actually phishing" in h
