# features.py
# Feature extraction for URLs and Emails
# Converts raw text into numerical features for the ML model
# XAI-PDP — Explainable AI Phishing Detection Platform
from urllib.parse import urlparse
import re
import math


# ─── Phishing keyword lists ────────────────────────────────────────
URL_PHISHING_KEYWORDS = [
    # Original 14
    "login", "verify", "secure", "account", "update",
    "confirm", "banking", "paypal", "signin", "webscr",
    "password", "ebayisapi", "submit", "redirect",
    # Fix 5 additions (10)
    "billing", "refund", "locked", "suspended", "validate",
    "authenticate", "recover", "alert", "notification",
    # New high-confidence additions (16)
    "token", "session", "credential", "otp",
    "prize", "winner", "free", "bonus",
    "expire", "urgent", "claim", "reset",
    "activation", "gift", "click", 
]

EMAIL_PHISHING_KEYWORDS = [
    "urgent", "verify", "click here", "account", "suspend",
    "password", "winner", "bank", "limited time", "act now",
    "dear customer", "congratulations", "free", "claim",
    "validate", "confirm your", "immediate action", "dear user"
]

# ─── Known brand names for typosquatting detection ────────────────
KNOWN_BRANDS = [
    # Global tech and social
    'google', 'facebook', 'paypal', 'amazon', 'apple', 'microsoft',
    'netflix', 'instagram', 'twitter', 'linkedin', 'ebay', 'yahoo',
    'outlook', 'office', 'dropbox', 'spotify', 'adobe', 'airbnb',
    'coinbase', 'binance', 'whatsapp', 'telegram', 'tiktok', 'snapchat',
    'pinterest', 'reddit', 'tumblr', 'discord', 'twitch', 'zoom',
    # Financial and banking (global)
    'bankofamerica', 'chase', 'wellsfargo', 'citibank', 'capitalone',
    'hsbc', 'barclays', 'natwest', 'halifax', 'lloyds', 'santander',
    'rbs', 'nationwide', 'monzo', 'revolut', 'starling',
    'venmo', 'zelle', 'cashapp', 'stripe', 'square',
    'experian', 'equifax', 'transunion', 'intuit', 'turbotax',
    # Shopping, delivery and cloud
    'walmart', 'target', 'bestbuy', 'etsy', 'aliexpress', 'alibaba',
    'steam', 'playstation', 'xbox', 'nintendo', 'roblox',
    'gmail', 'icloud', 'onedrive', 'wetransfer',
    'fedex', 'ups', 'dhl', 'royalmail', 'hermes',
    'uber', 'lyft', 'doordash', 'shopify',
    # Dev, media and productivity
    'github', 'gitlab', 'bitbucket', 'stackoverflow', 'medium',
    'canva', 'figma', 'slack', 'asana', 'trello', 'salesforce',
    'cloudflare', 'wordpress', 'hulu', 'disneyplus', 'primevideo', 'crunchyroll',
    # Sri Lankan banks and financial
    'combank', 'commercialbank', 'hnb', 'sampath', 'peoplesbank',
    'boc', 'bankofceylon', 'ndb', 'seylan', 'amanabank',
    'cargillsbank', 'dfcc', 'panasia',
    # Sri Lankan services and telco
    'daraz', 'kapruka', 'ikman', 'pickme',
    'dialog', 'mobitel', 'slt', 'hutch', 'srilankan', 'ceb',
]

MULTI_PART_TLDS = [".co.uk", ".ac.uk", ".org.uk", ".gov.uk",
                   ".com.au", ".co.nz", ".co.in"]


# ─── Helper: Shannon entropy ───────────────────────────────────────
def _entropy(text):
    if not text:
        return 0.0
    freq = {}
    for ch in text:
        freq[ch] = freq.get(ch, 0) + 1
    n = len(text)
    return -sum((count / n) * math.log2(count / n)
                for count in freq.values())


# ─── Helper: Extract base domain name ─────────────────────────────
def _extract_domain_name(url):
    url = url.lower().strip()
    url = re.sub(r'https?://', '', url)
    url = re.sub(r'^www\.', '', url)
    domain_full = url.split('/')[0].split('?')[0]
    for tld in MULTI_PART_TLDS:
        if domain_full.endswith(tld):
            base = domain_full[:-len(tld)]
            parts = base.split('.')
            return parts[-1] if parts else base
    parts = domain_full.split('.')
    if len(parts) >= 2:
        return parts[-2]
    return parts[0]


# ─── Helper: Digit substitution check ─────────────────────────────
def _digit_substitution_check(domain):
    """
    Detects digit-for-letter substitutions like paypa1 → paypal
    or g00gle → google.
    """
    digit_map = {
        '0': 'o', '1': 'l', '3': 'e',
        '4': 'a', '5': 's', '6': 'g',
        '7': 't', '8': 'b'
    }
    normalized = domain
    for digit, letter in digit_map.items():
        normalized = normalized.replace(digit, letter)
    for brand in KNOWN_BRANDS:
        if normalized == brand and domain != brand:
            return True
    return False


# ─── Helper: One character difference check ───────────────────────
def _one_char_difference(s1, s2):
    """
    Returns True if two strings differ by exactly one character
    (substitution, insertion, or deletion).
    e.g. facedook vs facebook, facebok vs facebook
    """
    if len(s1) < 5 or len(s2) < 5:
        return False
    if abs(len(s1) - len(s2)) > 1:
        return False
    if len(s1) == len(s2):
        diffs = sum(a != b for a, b in zip(s1, s2))
        return diffs == 1
    shorter = s1 if len(s1) < len(s2) else s2
    longer  = s2 if len(s1) < len(s2) else s1
    for i in range(len(longer)):
        if longer[:i] + longer[i+1:] == shorter:
            return True
    return False

def _visual_similarity_check(domain, brand):
    """
    Catches visual lookalike substitutions where two ASCII characters
    combine to visually resemble one character of the real brand.
    Examples: rnicrosoft → microsoft (rn looks like m)
              vvalmart → walmart (vv looks like w)
    """
    visual_pairs = {
        'rn': 'm',
        'vv': 'w',
        'cl': 'd',
        'ii': 'u'
    }
    normalized = domain
    for fake, real in visual_pairs.items():
        normalized = normalized.replace(fake, real)
    return normalized == brand and domain != brand

def _normalize_unicode(text):
    """Catches homograph attacks using Cyrillic lookalike characters."""
    import unicodedata
    try:
        return unicodedata.normalize('NFKD', text).encode(
            'ascii', 'ignore').decode('ascii')
    except Exception:
        return text
    
# ─── Helper: Typosquatting detection ──────────────────────────────
def _typosquat_score(url):
    """
    Returns 1 if URL domain looks like a typosquatted version
    of a known legitimate brand, 0 otherwise.
    Detects: letter substitutions, digit substitutions,
    extra/missing letters against 30 known brand names.
    Real domains like facebook.com, paypal.com return 0.
    """
    domain = _normalize_unicode(_extract_domain_name(url))
    for brand in KNOWN_BRANDS:
        if domain == brand:
            return 0
        if _digit_substitution_check(domain):
            return 1
        if _one_char_difference(domain, brand):
            return 1
        if _visual_similarity_check(domain, brand):
            return 1
    return 0


# ─── Input validation ──────────────────────────────────────────────
def validate_input(input_text, input_type):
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


# ─── URL feature extraction ────────────────────────────────────────
def extract_url_features(url):
    """
    Extracts 19 numerical features from a raw URL string.

    KEY CHANGE — no_https feature:
    Instead of https=1 (which could confusingly correlate with phishing
    in training data), we use no_https=1 when HTTPS is MISSING.
    This guarantees: no_https=1 always signals phishing risk (no encryption)
                     no_https=0 always signals legitimate (has encryption)
    This gives correct SHAP direction for all URLs.

    Also includes typosquat feature to detect misspelled brand domains
    like facedook.com, paypa1.com, g00gle.com.
    """
    raw       = url.strip()
    # The training URLs were stored WITHOUT a scheme, so strip it here so that
    # "google.com" and "https://google.com" produce identical length/depth/entropy.
    url       = re.sub(r'^[a-zA-Z][a-zA-Z0-9+.\-]*://', '', raw)
    url_lower = url.lower()

    keyword_count  = sum(1 for kw in URL_PHISHING_KEYWORDS
                         if kw in url_lower)
    common_tlds    = [".com", ".org", ".net", ".edu", ".gov",
                      ".co.uk", ".ac.uk", ".gov.uk", ".lk"]
    try:
        domain_for_tld = urlparse(f"http://{url_lower}").netloc.split(':')[0]
    except ValueError:                      # malformed input such as "http://[abc"
        domain_for_tld = url_lower.split('/')[0].split(':')[0]
    suspicious_tld = 0 if any(domain_for_tld.endswith(t)
                               for t in common_tlds) else 1

    return {
        "length":          len(url),
        "dots":            url.count('.'),
        "no_https":        0 if raw.lower().startswith("https") else 1,
        "has_login":       1 if "login"   in url_lower else 0,
        "has_at":          1 if "@"       in url       else 0,
        "has_dash":        1 if "-"       in url       else 0,
        "num_digits":      sum(c.isdigit() for c in url),
        "has_ip":          1 if re.search(
                               r'\d{1,3}(\.\d{1,3}){3}', url) else 0,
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
        "typosquat":       _typosquat_score(url),
    }


# ─── Email feature extraction ──────────────────────────────────────
def extract_email_features(email_text):
    """
    Extracts 18 numerical features from raw email body text.
    Each feature is based on known phishing email behaviour patterns.
    """
    text       = email_text.strip()
    lower      = text.lower()
    words      = text.split()
    word_count = max(len(words), 1)

    keyword_count    = sum(1 for kw in EMAIL_PHISHING_KEYWORDS
                           if kw in lower)
    upper_word_ratio = sum(1 for w in words
                           if w.isupper() and len(w) > 1) / word_count
    avg_word_len     = sum(len(w) for w in words) / word_count

    return {
        "length":            len(text),
        "has_urgent":        1 if "urgent"     in lower else 0,
        "has_verify":        1 if "verify"     in lower else 0,
        "has_click_here":    1 if "click here" in lower else 0,
        "has_account":       1 if "account"    in lower else 0,
        "has_suspend":       1 if any(w in lower for w in
                                 ["suspend","suspended","deactivate"])
                             else 0,
        "has_password":      1 if "password"   in lower else 0,
        "has_winner":        1 if any(w in lower for w in
                                 ["winner","won","prize","lottery"])
                             else 0,
        "has_bank":          1 if any(w in lower for w in
                                 ["bank","credit card","paypal"])
                             else 0,
        "exclamation_count": text.count('!'),
        "has_url_in_body":   1 if "http"       in lower else 0,
        "has_attachment":    1 if any(w in lower for w in
                                 ["attachment","attached","open file"])
                             else 0,
        "dear_customer":     1 if any(p in lower for p in
                                 ["dear customer","dear user",
                                  "dear account"])
                             else 0,
        "uppercase_ratio":   round(sum(1 for c in text
                                   if c.isupper()) / max(len(text),1),4),
        "num_links":         len(re.findall(r'https?://', text)),
        "keyword_count":     keyword_count,
        "upper_word_ratio":  round(upper_word_ratio, 4),
        "avg_word_len":      round(avg_word_len, 4),
    }


# ─── Unified dispatcher ────────────────────────────────────────────
def extract_features(input_text, input_type):
    """
    Main entry point. Validates then routes to correct extractor.
    Returns dict of {feature_name: numeric_value}.
    Raises ValueError if input is invalid or type is unknown.
    """
    is_valid, error_msg = validate_input(input_text, input_type)
    if not is_valid:
        raise ValueError(error_msg)
    if input_type == "url":
        return extract_url_features(input_text)
    elif input_type == "email":
        return extract_email_features(input_text)
    else:
        raise ValueError(
            f"Unknown input_type: '{input_type}'. Must be 'url' or 'email'.")
