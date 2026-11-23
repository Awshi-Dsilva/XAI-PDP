# tests/test_email_forensics.py - header / HTML / attachment analysis of raw emails
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import pytest
from utils.email_forensics import looks_like_raw_email, email_body_for_model, analyse_raw_email
from utils.decision import apply_email_rules

LEGIT = """From: "Priya Fernando" <priya@acme-widgets.example>
To: sam@acme-widgets.example
Subject: Project notes
Date: Tue, 27 Oct 2026 09:14:00 +0000
Authentication-Results: mx.example; spf=pass smtp.mailfrom=acme-widgets.example; dkim=pass; dmarc=pass
Content-Type: text/plain; charset=utf-8

Hi Sam, are we still meeting at 3pm tomorrow to go over the project notes? Thanks, Priya
"""

PAYPAL_SPOOF = """From: "PayPal Support" <service@paypa1-security.com>
Reply-To: collect@gmail-secure.tk
To: victim@example.org
Subject: Your account is limited
Authentication-Results: mx.example; spf=fail smtp.mailfrom=paypa1-security.com; dkim=none; dmarc=fail
Content-Type: text/plain

Please verify your account details today to avoid closure of your account.
"""

DISPLAY_DOMAIN_SPOOF = """From: "support@paypal.com" <alerts@random-mailer.net>
To: a@b.example
Subject: Notice
Content-Type: text/plain

Please review the attached notice regarding your recent activity on the account.
"""

SPF_FAIL_ONLY = """From: "Mark" <mark@acme-widgets.example>
To: a@b.example
Subject: Invoice
Authentication-Results: mx.example; spf=fail smtp.mailfrom=acme-widgets.example; dkim=pass
Content-Type: text/plain

Hello, please find the invoice details below for last month's work as discussed earlier.
"""

HTML_MISMATCH = """From: "Bank Alerts" <alerts@acme-widgets.example>
To: a@b.example
Subject: Security
MIME-Version: 1.0
Content-Type: text/html; charset=utf-8

<html><body><p>Please sign in to review activity.</p>
<a href="http://evil-login.tk/paypal">https://www.paypal.com/signin</a></body></html>
"""

NEWSLETTER = """From: "Shop News" <news@shop-example.com>
To: a@b.example
Subject: Offers
MIME-Version: 1.0
Content-Type: text/html; charset=utf-8

<html><body><p>Our weekly offers are here, enjoy.</p>
<a href="http://click.mailer-example.net/r/12345">www.shop-example.com/offers</a></body></html>
"""

def multipart(filename):
    return f"""From: "Accounts" <accounts@acme-widgets.example>
To: a@b.example
Subject: Invoice
MIME-Version: 1.0
Content-Type: multipart/mixed; boundary="XX"

--XX
Content-Type: text/plain

Hello, the invoice is attached for your records, please review it today.
--XX
Content-Type: application/octet-stream; name="{filename}"
Content-Disposition: attachment; filename="{filename}"
Content-Transfer-Encoding: base64

QUJD
--XX--
"""

# ---- detection of raw email -------------------------------------------------------------
def test_plain_body_is_not_raw():
    assert not looks_like_raw_email("Hi Sam, are we still meeting at 3pm tomorrow? Thanks, Priya")

def test_single_subject_line_is_not_raw():
    assert not looks_like_raw_email("Subject: Hello\nThis is a normal pasted email body with enough text.")

def test_body_with_colons_is_not_raw():
    assert not looks_like_raw_email("Note: please read\nTime: 3pm\nPlace: room 4\n\nSee you there, everyone.")

def test_raw_email_detected_and_crlf_ok():
    assert looks_like_raw_email(LEGIT) and looks_like_raw_email(LEGIT.replace("\n", "\r\n"))

def test_body_for_model_strips_headers():
    body = email_body_for_model(LEGIT)
    assert body.startswith("Hi Sam") and "Authentication-Results" not in body

def test_body_for_model_leaves_plain_text_alone():
    assert email_body_for_model("Just a normal body of text here.") == "Just a normal body of text here."

# ---- legitimate raw emails must NOT be flagged -----------------------------------------------
def test_legit_raw_email_untouched():
    fx = analyse_raw_email(LEGIT)
    assert fx["floor"] == 0.0 and fx["notes"] == []
    assert apply_email_rules(LEGIT, 0.20) == (0.20, [])

def test_newsletter_tracking_link_is_caution_only():
    fx = analyse_raw_email(NEWSLETTER)
    assert fx["floor"] == 0.0 and any("link text" in c for c in fx["cautions"])

def test_normal_pdf_attachment_is_clean():
    fx = analyse_raw_email(multipart("report.pdf"))
    assert fx["floor"] == 0.0 and fx["cautions"] == []

# ---- attacks -------------------------------------------------------------------------------------
def test_paypal_spoof_is_detected_with_reasons():
    fx = analyse_raw_email(PAYPAL_SPOOF)
    text = " ".join(fx["notes"])
    assert fx["floor"] >= 0.85 and "Sender address" in text and "SPF" in text

def test_display_name_domain_mismatch():
    assert analyse_raw_email(DISPLAY_DOMAIN_SPOOF)["floor"] >= 0.85

def test_spf_fail_alone_is_enough():
    p, notes = apply_email_rules(SPF_FAIL_ONLY, 0.10)
    assert p >= 0.85 and any("SPF" in n for n in notes)

def test_html_link_text_mismatch_to_known_brand():
    p, notes = apply_email_rules(HTML_MISMATCH, 0.10)
    assert p >= 0.85 and any("link text" in n for n in notes)

@pytest.mark.parametrize("fname,minimum", [("invoice.pdf.exe", 0.90), ("setup.exe", 0.80), ("photo.jpg.scr", 0.90)])
def test_dangerous_attachments_floor(fname, minimum):
    assert analyse_raw_email(multipart(fname))["floor"] >= minimum

@pytest.mark.parametrize("fname", ["budget.xlsm", "page.html", "files.zip"])
def test_risky_attachments_caution_only(fname):
    fx = analyse_raw_email(multipart(fname))
    assert fx["floor"] == 0.0 and fx["cautions"]

# ---- robustness ----------------------------------------------------------------------------------------
@pytest.mark.parametrize("raw", [
    "From: a@b.c\nTo: x@y.z\nSubject: only headers\n",
    "From: =?utf-8?b?###bad###?= <a@b.c>\nTo: x\nSubject: s\n\nbody text here is long enough to count",
    "From: a@b.c\nTo: x\nSubject: s\nContent-Type: multipart/mixed; boundary=\"Q\"\n\n--Q\nContent-Disposition: attachment; filename=\"a.exe\"\nContent-Transfer-Encoding: base64\n\n!!!notbase64!!!\n--Q--",
    "From: " + "a" * 5000 + "@b.c\nTo: x\nSubject: s\n\nhello there",
])
def test_odd_raw_emails_never_crash(raw):
    for fn in (lambda: analyse_raw_email(raw), lambda: email_body_for_model(raw), lambda: apply_email_rules(raw, 0.3)):
        try:
            fn()
        except Exception as e:                       # analyse/body must not raise
            pytest.fail(f"crashed: {type(e).__name__}: {e}")
