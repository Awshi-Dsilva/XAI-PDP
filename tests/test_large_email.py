# tests/test_large_email.py - realistic large raw emails must work end to end
import sys, os, re, base64
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import pytest
import app as A, database

@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(database, "DB_PATH", str(tmp_path / "t.db")); database.init_db()
    A.app.config.update(TESTING=True, WTF_CSRF_ENABLED=False); A.limiter.enabled = False
    return A.app.test_client()

def big_raw_email(attachment_bytes=15000, repeat=180):
    recv = "".join(f"Received: from mail{i}.relay{i}.example.net ([203.0.113.{i}])\n\tby mx{i}.example.org with ESMTPS id ABCDEF{i:04d}\n"
                   f"\tfor <victim@example.org>; Tue, 27 Oct 2026 09:{i:02d}:00 +0000\n" for i in range(1, 9))
    dkim = "DKIM-Signature: v=1; a=rsa-sha256; d=paypa1-security.com; s=sel; h=from:to:subject;\n\tb=" + "A1b2C3d4E5" * 80 + "\n"
    html = "<html><body>" + "<p>Dear customer, please review your account details carefully today.</p>" * repeat + "</body></html>"
    att = base64.b64encode(os.urandom(attachment_bytes)).decode()
    return f'''From: "PayPal Support" <service@paypa1-security.com>
To: victim@example.org
Subject: Action required
Authentication-Results: mx.example.org; spf=fail smtp.mailfrom=paypa1-security.com; dkim=fail; dmarc=fail
{recv}{dkim}MIME-Version: 1.0
Content-Type: multipart/mixed; boundary="B1"

--B1
Content-Type: text/html; charset=utf-8

{html}
--B1
Content-Type: application/octet-stream; name="invoice.pdf.exe"
Content-Disposition: attachment; filename="invoice.pdf.exe"
Content-Transfer-Encoding: base64

{att}
--B1--
'''

def test_realistic_large_raw_email_is_fully_analysed(client):
    raw = big_raw_email()
    assert len(raw) > 30000                                   # well above the old 10,000-character / 20 KB limits
    r = client.post("/predict", data={"input_type": "email", "input_text": raw})
    h = r.get_data(as_text=True)
    assert r.status_code == 200 and "Phishing" in h
    assert "invoice.pdf.exe" in h and "SPF" in h              # attachment at the END and SPF at the top both found

def test_too_large_input_gets_friendly_page(client):
    r = client.post("/predict", data={"input_type": "email", "input_text": "x" * (600 * 1024)})
    assert r.status_code == 413 and "too large" in r.get_data(as_text=True).lower()

def test_feedback_field_stays_small_for_big_inputs(client):
    h = client.post("/predict", data={"input_type": "email", "input_text": big_raw_email()}).get_data(as_text=True)
    value = re.search(r'name="feedback_text" value="([^"]*)"', h).group(1)
    assert len(value) <= 3500                                 # 3,000 characters (a little extra for HTML escaping)

def test_url_length_is_still_limited(client):
    r = client.post("/predict", data={"input_type": "url", "input_text": "http://example.com/" + "a" * 50000})
    assert r.status_code == 200                               # truncated safely, no crash

def test_email_box_accepts_large_pastes():
    html = A.app.test_client().get("/").get_data(as_text=True)
    assert 'maxlength="200000"' in html and "0 / 200000" in html

def test_api_accepts_large_email(client):
    r = client.post("/api/check", json={"type": "email", "text": big_raw_email()})
    assert r.status_code == 200 and r.get_json()["verdict"] == "phishing"
