# features.py
# Feature extraction for URLs and Emails
# Converts raw text into numerical features for the ML model
# XAI-PDP — Explainable AI Phishing Detection Platform

import re
import math


# ─── Phishing keyword lists (used in feature extraction) ──────────
URL_PHISHING_KEYWORDS = [
    "login", "verify", "secure", "account", "update",
    "confirm", "banking", "paypal", "signin", "webscr",
    "password", "ebayisapi", "submit", "redirect"
]

EMAIL_PHISHING_KEYWORDS = [
    "urgent", "verify", "click here", "account", "suspend",
    "password", "winner", "bank", "limited time", "act now",
    "dear customer", "congratulations", "free", "claim",
    "validate", "confirm your", "immediate action", "dear user"
]


# ─── Helper: Shannon entropy ──────────────────────────────────────
def _entropy(text):
    """
    Calculates Shannon entropy of a string.
    Higher entropy = more random characters = often machine-generated (phishing).
    """
    if not text:
        return 0.0
    freq = {}
    for ch in text:
        freq[ch] = freq.get(ch, 0) + 1
    n = len(text)
    return -sum((count / n) * math.log2(count / n) for count in freq.values())


# ─── Input validation ─────────────────────────────────────────────
def validate_input(input_text, input_type):
    """
    Validates the user input before feature extraction.
    Returns (is_valid: bool, error_message: str)
    """
    if not input_text or not input_text.strip():
        return False, "Input is empty. Please enter a URL or email text."

    if len(input_text.strip()) < 5:
        return False, "Input is too short to analyse reliably."

    if input_type == "url":
        if not re.search(r'[./]', input_text):
            return False, "This does not look like a URL. Include a domain (e.g. example.com)."

    if input_type == "email":
        if len(input_text.strip()) < 20:
            return False, "Email is too short. Paste the full email body for accurate results."

    return True, ""


# ─── URL feature extraction ───────────────────────────────────────
def extract_url_features(url):
    """
    Extracts 18 numerical features from a raw URL string.
    Each feature is based on known phishing URL behaviour patterns.
    Returns a dictionary of {feature_name: numeric_value}
    """
    url       = url.strip()
    url_lower = url.lower()

    # Count how many phishing keywords appear in the URL
    keyword_count = sum(1 for kw in URL_PHISHING_KEYWORDS if kw in url_lower)

    # Check if the TLD is unusual (not one of the common trusted ones)
    common_tlds   = [".com", ".org", ".net", ".edu", ".gov", ".co.uk", ".ac.uk"]
    suspicious_tld = 0 if any(url_lower.endswith(t) for t in common_tlds) else 1

    return {
        "length":          len(url),
        "dots":            url.count('.'),
        "https":           1 if url_lower.startswith("https") else 0,
        "has_login":       1 if "login"   in url_lower else 0,
        "has_at":          1 if "@"       in url       else 0,
        "has_dash":        1 if "-"       in url       else 0,
        "num_digits":      sum(c.isdigit() for c in url),
        "has_ip":          1 if re.search(r'\d{1,3}(\.\d{1,3}){3}', url) else 0,
        "has_verify":      1 if "verify"  in url_lower else 0,
        "has_secure":      1 if "secure"  in url_lower else 0,
        "has_account":     1 if "account" in url_lower else 0,
        "double_slash":    1 if url.count('//') > 1    else 0,
        "num_subdomains":  max(url.count('.') - 1, 0),
        "url_depth":       url.count('/'),
        "has_hex":         1 if '%'       in url       else 0,
        "keyword_count":   keyword_count,
        "suspicious_tld":  suspicious_tld,
        "url_entropy":     round(_entropy(url), 4),
    }


# ─── Email feature extraction ─────────────────────────────────────
def extract_email_features(email_text):
    """
    Extracts 18 numerical features from raw email body text.
    Each feature is based on known phishing email behaviour patterns.
    Returns a dictionary of {feature_name: numeric_value}
    """
    text       = email_text.strip()
    lower      = text.lower()
    words      = text.split()
    word_count = max(len(words), 1)

    # Count phishing keyword hits
    keyword_count = sum(1 for kw in EMAIL_PHISHING_KEYWORDS if kw in lower)

    # Ratio of ALL-CAPS words (shouting = pressure tactic)
    upper_word_ratio = sum(1 for w in words if w.isupper() and len(w) > 1) / word_count

    # Average word length (unusual in machine-generated text)
    avg_word_len = sum(len(w) for w in words) / word_count

    return {
        "length":            len(text),
        "has_urgent":        1 if "urgent"     in lower else 0,
        "has_verify":        1 if "verify"     in lower else 0,
        "has_click_here":    1 if "click here" in lower else 0,
        "has_account":       1 if "account"    in lower else 0,
        "has_suspend":       1 if any(w in lower for w in ["suspend", "suspended", "deactivate"]) else 0,
        "has_password":      1 if "password"   in lower else 0,
        "has_winner":        1 if any(w in lower for w in ["winner", "won", "prize", "lottery"]) else 0,
        "has_bank":          1 if any(w in lower for w in ["bank", "credit card", "paypal"]) else 0,
        "exclamation_count": text.count('!'),
        "has_url_in_body":   1 if "http" in lower else 0,
        "has_attachment":    1 if any(w in lower for w in ["attachment", "attached", "open file"]) else 0,
        "dear_customer":     1 if any(p in lower for p in ["dear customer", "dear user", "dear account"]) else 0,
        "uppercase_ratio":   round(sum(1 for c in text if c.isupper()) / max(len(text), 1), 4),
        "num_links":         len(re.findall(r'https?://', text)),
        "keyword_count":     keyword_count,
        "upper_word_ratio":  round(upper_word_ratio, 4),
        "avg_word_len":      round(avg_word_len, 4),
    }


# ─── Unified dispatcher ───────────────────────────────────────────
def extract_features(input_text, input_type):
    """
    Main entry point for feature extraction.
    Validates input then routes to the correct extractor.
    
    Args:
        input_text (str): Raw URL string or email body text
        input_type (str): Either 'url' or 'email'
    Returns:
        dict: {feature_name: numeric_value} with 18 features
    Raises:
        ValueError: If input is invalid
    """
    is_valid, error_msg = validate_input(input_text, input_type)
    if not is_valid:
        raise ValueError(error_msg)

    if input_type == "url":
        return extract_url_features(input_text)
    elif input_type == "email":
        return extract_email_features(input_text)
    else:
        raise ValueError(f"Unknown input_type: '{input_type}'. Must be 'url' or 'email'.")
    