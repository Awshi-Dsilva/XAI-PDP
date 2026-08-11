# tests/test_features.py
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import pytest
from features import (extract_url_features, extract_email_features,
                      validate_input, extract_features)

def test_url_feature_count():
    """URL extraction must return exactly 19 features."""
    assert len(extract_url_features("http://example.com")) == 19

def test_email_feature_count():
    """Email extraction must return exactly 18 features."""
    assert len(extract_email_features("Hello, how are you today?")) == 18

def test_no_https_when_http():
    """HTTP URLs must have no_https=1 (phishing signal)."""
    assert extract_url_features("http://example.com")["no_https"] == 1

def test_no_https_when_https():
    """HTTPS URLs must have no_https=0 (legitimate signal)."""
    assert extract_url_features("https://example.com")["no_https"] == 0

def test_ip_address_detection():
    """Raw IP addresses in URLs should be flagged."""
    assert extract_url_features("http://192.168.1.1/login")["has_ip"] == 1

def test_phishing_keyword_detection():
    """Multiple phishing keywords should be detected."""
    feats = extract_url_features("http://secure-login-verify-account.com")
    assert feats["keyword_count"] >= 3

def test_typosquat_facedook():
    """facedook.com must be detected as typosquat of facebook."""
    assert extract_url_features("https://www.facedook.com")["typosquat"] == 1

def test_typosquat_paypa1():
    """paypa1.com must be detected as digit substitution typosquat."""
    assert extract_url_features("http://paypa1.com/login")["typosquat"] == 1

def test_typosquat_g00gle():
    """g00gle.com must be detected as digit substitution typosquat."""
    assert extract_url_features("https://g00gle.com")["typosquat"] == 1

def test_typosquat_gooogle():
    """gooogle.com (extra letter) must be detected as typosquat."""
    assert extract_url_features("https://www.gooogle.com")["typosquat"] == 1

def test_real_domain_not_typosquat():
    """Real legitimate domains must NOT be flagged as typosquats."""
    assert extract_url_features("https://www.facebook.com")["typosquat"] == 0
    assert extract_url_features("https://www.paypal.com")["typosquat"] == 0
    assert extract_url_features("https://www.google.com")["typosquat"] == 0
    assert extract_url_features("https://www.bbc.co.uk")["typosquat"] == 0

def test_validate_input_rejects_empty():
    is_valid, _ = validate_input("", "url")
    assert is_valid is False

def test_validate_input_accepts_valid_url():
    is_valid, _ = validate_input("http://example.com", "url")
    assert is_valid is True

def test_extract_features_dispatcher_url():
    feats = extract_features("http://example.com", "url")
    assert "no_https" in feats
    assert "typosquat" in feats

def test_extract_features_dispatcher_email():
    feats = extract_features(
        "Hello team, please review the attached document.", "email")
    assert "has_urgent" in feats

def test_extract_features_invalid_type_raises_error():
    with pytest.raises(ValueError):
        extract_features("http://example.com", "unknown_type")

def test_suspicious_tld_couk():
    """Fix 4: urlparse must correctly read .co.uk as a safe TLD."""
    assert extract_url_features("https://www.bbc.co.uk/news")["suspicious_tld"] == 0
    assert extract_url_features("https://www.gov.uk/renew-passport")["suspicious_tld"] == 0
    assert extract_url_features("http://steal-me.tk/login")["suspicious_tld"] == 1


def test_visual_similarity_typosquat():
    """Fix 7: visual lookalike substitutions must be detected as typosquat."""
    assert extract_url_features("http://rnicrosoft.com")["typosquat"] == 1
    assert extract_url_features("https://www.microsoft.com")["typosquat"] == 0