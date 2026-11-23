# tests/test_decision.py  (v2) - rule layer behaviour
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import pytest
from features import extract_url_features
from utils.decision import apply_decision_rules, apply_email_rules, analyse_url

def run(url, prob):
    return apply_decision_rules(url, extract_url_features(url), prob)

# ---- trusted domains ----------------------------------------------------
@pytest.mark.parametrize("url", ["https://www.google.com", "bbc.co.uk/news", "https://www.dialog.lk",
                                 "https://accounts.google.com/signin", "https://en.wikipedia.org/wiki/Python"])
def test_trusted_hosts_are_capped(url):
    assert run(url, 0.99)[0] <= 0.10

def test_trusted_site_with_redirect_is_not_capped():
    p, notes = run("https://www.google.com/url?q=http://evil-login.tk/steal", 0.40)
    assert p == 0.40 and any("redirect" in n for n in notes)

# ---- hard rules (floor to >= 0.80) ---------------------------------------
@pytest.mark.parametrize("url,minimum", [
    ("https://www.facedook.com", .90), ("http://paypa1.com/login", .90), ("http://192.168.4.5/bank/login", .90),
    ("http://xn--pypal-4ve.com/login", .90), ("http://\u0430pple.com/id", .90),
    ("http://google.com@evil.tk/a", .90), ("http://example.com/%68%74%74%70%3a%2f%2f%65%76%69%6c", .85),
    ("http://paypal.com.account-review.tk/signin", .80), ("https://secure.paypal.verify-id.com/home", .80),
    ("http://hnb-online-secure.com/login", .80), ("https://paypal-help.weebly.com/", .80),
])
def test_attack_patterns_are_floored(url, minimum):
    assert run(url, 0.05)[0] >= minimum

def test_lookalike_subdomain_not_trusted():
    assert run("https://www.google.com.evil-site.tk/login", 0.97)[0] >= 0.97

# ---- cautions never change the probability --------------------------------
def test_shortener_gets_caution_only():
    p, notes = run("https://bit.ly/3xYzAbC", 0.42)
    assert p == 0.42 and any("shortened" in n for n in notes)

def test_unknown_domain_left_to_model():
    assert run("http://some-random-shop.example/offer", 0.42) == (0.42, [])

@pytest.mark.parametrize("url", ["https://www.amazon.in/dp/B08", "https://support.apple.com/en-gb",
                                 "https://github.com/user/repo", "https://docs.python.org/3/"])
def test_real_sites_not_floored(url):
    assert analyse_url(url)["floor"] == 0.0

# ---- emails ---------------------------------------------------------------
def test_email_credential_request_is_floored():
    p, n = apply_email_rules("Please reply with your OTP and PIN so we can restore access.", 0.10)
    assert p >= 0.85 and n

def test_email_security_advice_not_flagged():
    p, n = apply_email_rules("Reminder: never share your password or PIN with anyone, including us.", 0.10)
    assert p == 0.10

def test_email_advance_fee_is_floored():
    t = "I am the beneficiary lawyer. The inheritance of 12 million USD must be transferred via Western Union."
    assert apply_email_rules(t, 0.10)[0] >= 0.85

def test_email_with_typosquat_link_is_floored():
    assert apply_email_rules("Confirm delivery here: http://paypa1-track.com/parcel thanks", 0.10)[0] >= 0.80

def test_email_with_normal_links_untouched():
    t = "Hi, the shared document is here: https://docs.python.org/3/ please comment by Friday."
    assert apply_email_rules(t, 0.20) == (0.20, [])

def test_email_ordinary_text_untouched():
    t = "Hi Sam, are we still meeting at 3pm tomorrow to go over the project notes? Thanks, Priya"
    assert apply_email_rules(t, 0.30) == (0.30, [])

def test_email_risky_attachment_caution_only():
    p, n = apply_email_rules("Please open invoice_2026.exe attached.", 0.30)
    assert p == 0.30 and n

# ---- feature extractor robustness ----------------------------------------
def test_scheme_does_not_change_features():
    a, b = extract_url_features("www.example.com/page"), extract_url_features("https://www.example.com/page")
    assert all(a[k] == b[k] for k in a if k != "no_https")

def test_malformed_url_does_not_crash():
    assert extract_url_features("http://[abc/login")["suspicious_tld"] in (0, 1)


# ---- fail-safe: rules must never crash the app --------------------------------
def test_rule_failure_falls_back_to_model(monkeypatch):
    import utils.decision as d
    monkeypatch.setattr(d, "analyse_url", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    from utils.decision import apply_rules
    assert apply_rules("url", "http://example.com", {}, 0.37) == (0.37, [])

@pytest.mark.parametrize("junk", ["", " ", "http://", "://", "[", "http://[::1", "\x00\x01", "a" * 5000, "\U0001F600" * 500,
                                  "http://" + "%" * 5000, "@@@@", "http://a@b@c@d", "\n\n\n", "www.", "http://.."])
def test_hostile_input_never_crashes_rules(junk):
    from utils.decision import apply_rules
    for kind in ("url", "email"):
        p, notes = apply_rules(kind, junk, {}, 0.5)
        assert 0.0 <= p <= 1.0 and isinstance(notes, list)
