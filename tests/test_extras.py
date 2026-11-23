# tests/test_extras.py - scam wording, verified-facts split, uncertainty notice, blocklist export
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import pytest
import app as A, database
from utils.decision import (apply_email_rules, apply_decision_rules, analyse_url, split_findings,
                            uncertainty_note, blocklist_domains)
from features import extract_url_features

STRONG = [
    "Sir, your account is compromised. Please transfer your balance to the safe account number I will give you.",
    "This is the bank fraud team. Do not tell your bank about this call and keep this secret between us.",
    "To clear the fine you must pay using gift cards or bitcoin today.",
    "Read out the gift card codes on the back so we can verify the payment.",
    "Police notice: an arrest warrant is issued. Pay the fine immediately to avoid arrest.",
]
LEGIT = [
    "Hi Sam, are we still meeting at 3pm tomorrow to go over the project notes? Thanks, Priya",
    "Your one-time code is 482913. Never share this code with anyone, including bank staff.",
    "Reminder from IT: never tell anyone your password or PIN. Report suspicious emails to the security team.",
    "Get 20% off when you buy a gift card for a friend this weekend. Offer ends Sunday.",
    "Your parcel has been delivered to the front door. No payment is required. Thanks for shopping with us.",
    "Dear customer, your invoice #4471 is attached. Payment is due in 14 days by bank transfer.",
    "Our records show the balance is unpaid. Please settle it by the due date to avoid late charges.",
    "Thank you for calling. As discussed, your appointment is confirmed for Tuesday at 2:30pm.",
    "Your tax return was received. You can track the refund status on the official government website.",
    "Hello, the quarterly security briefing is on Friday. Attendance is mandatory for all staff.",
    "We have moved your savings to the new account type you asked for last week. Statement attached.",
    "Court hearing moved to room 4B at 10am; please bring the signed documents. Regards, the clerk",
    "Please keep this between the project team until the announcement on Monday.",
    "Your delivery is on its way and will arrive tomorrow between 9 and 12. Track it in the app.",
    "The helpdesk can help you. When you are ready, call us on the number on our website.",
]

@pytest.mark.parametrize("text", STRONG)
def test_strong_scam_wording_is_floored(text):
    p, notes = apply_email_rules(text, 0.10)
    assert p >= 0.85 and any(n.startswith("Rule:") for n in notes)

@pytest.mark.parametrize("text", LEGIT)
def test_legitimate_messages_are_not_floored(text):
    p, notes = apply_email_rules(text, 0.20)
    assert p == 0.20, notes

def test_ambiguous_wording_is_caution_only():
    for text in ("Please download TeamViewer so I can help you fix the printer.",
                 "Your parcel is held at the depot; a small delivery fee is needed.",
                 "Unpaid invoices may lead to legal action; please pay within 7 days."):
        p, notes = apply_email_rules(text, 0.20)
        assert p == 0.20 and any(n.startswith("Caution:") for n in notes), text

# ---- facts versus judgements -------------------------------------------------------------------------
def test_facts_and_judgements_are_separated():
    ip = analyse_url("http://192.168.4.5/bank/login")["notes"]
    typo = analyse_url("https://www.facedook.com")["notes"]
    brand = analyse_url("http://paypal.com.account-review.tk/signin")["notes"]
    assert split_findings(ip)[0] and not split_findings(ip)[1]                  # raw IP = verifiable fact
    assert split_findings(typo)[1] and not split_findings(typo)[0]              # typosquat = judgement
    assert split_findings(brand)[1] and not split_findings(brand)[0]            # brand-in-domain = judgement

def test_every_url_rule_message_is_classified_as_expected():
    expected_fact = ["http://google.com@evil.tk/a", "http://\u0430pple.com/id", "http://192.168.4.5/x",
                     "http://example.com/%68%74%74%70%3a%2f%2f%65%76%69%6c"]
    for u in expected_fact:
        f, j = split_findings(analyse_url(u)["notes"]); assert f, u
    scam = apply_email_rules(STRONG[0], 0.1)[1]
    assert split_findings(scam) == ([], [n.replace("Rule: ", "") for n in scam])   # wording = judgement

def test_email_header_findings_are_classified():
    from utils.email_forensics import analyse_raw_email
    raw = ('From: "PayPal Support" <service@paypa1-security.com>\nTo: a@b.example\nSubject: s\n'
           'Authentication-Results: mx; spf=fail smtp.mailfrom=x; dkim=pass\nContent-Type: text/plain\n\nHello there, please check.\n')
    f, j = split_findings(analyse_raw_email(raw)["notes"])
    assert any("SPF" in x for x in f) and j                                       # SPF = fact; brand claim = judgement

# ---- uncertainty ----------------------------------------------------------------------------------------------
def test_uncertainty_note_only_when_model_is_unsure_and_no_rule_decided():
    assert "not sure" in uncertainty_note(0.50, 0.50)
    assert uncertainty_note(0.90, 0.90) is None and uncertainty_note(0.10, 0.10) is None
    assert uncertainty_note(0.50, 0.90) is None                                    # a rule decided

# ---- blocklist --------------------------------------------------------------------------------------------------
def test_blocklist_only_confirmed_untrusted_url_hosts():
    rows = [("url", "http://evil-login.tk/steal", 1), ("url", "https://www.google.com/x", 1),
            ("url", "http://fine-site.example/page", 0), ("email", "http://mail-evil.tk/a", 1),
            ("url", "http://evil-login.tk/other", 1), ("url", "http://[bad", 1), ("url", "http://\u0430pple.com/id", 1)]
    out = blocklist_domains(rows)
    assert out == sorted(set(out)) and "evil-login.tk" in out
    assert "www.google.com" not in out and "fine-site.example" not in out and "mail-evil.tk" not in out
    assert any(d.startswith("xn--") for d in out)                                  # homograph host is listed in punycode

# ---- app level ----------------------------------------------------------------------------------------------------------
@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(database, "DB_PATH", str(tmp_path / "t.db")); database.init_db()
    A.app.config.update(TESTING=True, WTF_CSRF_ENABLED=False); A.limiter.enabled = False
    return A.app.test_client()

def test_result_page_shows_both_lists(client):
    h = client.post("/predict", data={"input_type": "url", "input_text": "http://192.168.4.5/bank/login"}).get_data(as_text=True)
    assert "Verifiable facts" in h and "raw IP" in h
    h = client.post("/predict", data={"input_type": "url", "input_text": "https://www.facedook.com"}).get_data(as_text=True)
    assert "Judgements made by the rules" in h

def test_api_has_new_fields(client):
    j = client.post("/api/check", json={"type": "url", "text": "http://192.168.4.5/bank/login"}).get_json()
    assert j["verified_facts"] and "rule_judgements" in j and j["uncertain"] in (True, False)
    assert j["rule_findings"]                                                      # old field still present

def test_blocklist_route_is_admin_only_and_exports_reviewed_hosts(client):
    assert client.get("/admin/blocklist.txt").status_code == 302
    client.post("/feedback", data={"input_type": "url", "user_label": "phishing", "model_result": "Legitimate",
                                   "feedback_text": "http://evil-login.tk/steal"})
    with client.session_transaction() as s: s["role"] = "admin"
    fid = database.get_pending_feedback()[0][0]
    assert "evil-login.tk" not in client.get("/admin/blocklist.txt").get_data(as_text=True)   # not reviewed yet
    client.post(f"/admin/feedback/{fid}", data={"decision": "phishing"})
    r = client.get("/admin/blocklist.txt")
    assert r.status_code == 200 and "evil-login.tk" in r.get_data(as_text=True) and r.mimetype == "text/plain"
