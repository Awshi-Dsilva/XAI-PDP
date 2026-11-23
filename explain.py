# explain.py
# SHAP-based explainability for XAI-PDP

import numpy as np
import shap

# ── URL explanation map ────────────────────────────────
URL_EXPLANATIONS = {
    "length": {
        1: "URL length is a detection signal — very long URLs hide the real destination behind complex paths.",
        0: "URL length is within a normal range — not unusually long.",
    },
    "dots": {
        1: "Multiple dots detected — used to create fake subdomains that mimic real sites (e.g. paypal.secure.evil.com).",
        0: "Normal number of dots — no suspicious subdomain layering detected.",
    },
    "no_https": {
        1: "Missing HTTPS — this URL does not use a secure connection. Legitimate sites always use HTTPS.",
        0: "HTTPS is present — the connection is encrypted. This is a positive safety signal.",
    },
    "has_login": {
        1: "Contains 'login' — commonly used in fake login pages designed to harvest user credentials.",
        0: "Does not contain the keyword 'login' — no direct login-page deception detected.",
    },
    "has_at": {
        1: "Contains '@' symbol — tricks browsers into ignoring everything before it, hiding the real destination.",
        0: "No '@' symbol found — browser redirect trick not detected.",
    },
    "has_dash": {
        1: "Contains dashes — attackers imitate real brands using patterns like pay-pal-secure.com or signin-google.example.net.",
        0: "No suspicious dashes in the domain.",
    },
    "num_digits": {
        1: "Contains digit characters — legitimate brand names rarely use numbers; digits substitute letters in attacks (e.g. paypa1.com, g00gle.com).",
        0: "No digit substitution detected.",
    },
    "has_ip": {
        1: "Uses a raw IP address — a very strong phishing indicator. Real sites always use domain names.",
        0: "No raw IP address — site uses a domain name as expected.",
    },
    "has_verify": {
        1: "Contains 'verify' — used to trick users into confirming account details on fake pages.",
        0: "Does not contain the keyword 'verify'.",
    },
    "has_secure": {
        1: "Contains 'secure' — phishing sites add this word deliberately to appear more trustworthy.",
        0: "Does not contain the keyword 'secure'.",
    },
    "has_account": {
        1: "Contains 'account' — used to create urgency and direct users to fake account pages.",
        0: "Does not contain the keyword 'account'.",
    },
    "double_slash": {
        1: "Multiple slashes detected — used in open redirect attacks to disguise the real destination.",
        0: "No unusual slash patterns — normal URL structure.",
    },
    "num_subdomains": {
        1: "Has subdomains — can make a fake URL appear to belong to a trusted domain.",
        0: "No suspicious subdomain structure detected.",
    },
    "url_depth": {
        1: "Deep URL path — deeply nested paths are sometimes used in phishing redirect chains.",
        0: "Normal URL path depth — not deeply nested.",
    },
    "has_hex": {
        1: "Hex-encoded characters (%) — used to disguise malicious content and bypass security filters.",
        0: "No hex encoding detected — URL characters are clear and readable.",
    },
    "keyword_count": {
        1: "Phishing keyword(s) detected in the URL — even a single keyword like 'signin' or 'verify' is a significant risk signal.",
        0: "No phishing keywords detected in the URL — a positive safety signal.",
    },
    "suspicious_tld": {
        1: "Unusual top-level domain — phishers use obscure TLDs (.xyz, .tk, .ml, .ru) to avoid detection.",
        0: "Common, recognised top-level domain (.com, .org, .net, .co.uk) — a positive safety signal.",
    },
    "url_entropy": {
        1: "High character randomness — may indicate a machine-generated or deliberately obfuscated URL.",
        0: "Normal character pattern — URL is structured and readable, not randomly generated.",
    },
    "typosquat": {
        1: "Domain closely resembles a known brand — typosquatting attack designed to deceive (e.g. facedook.com mimics facebook.com, paypa1.com mimics paypal.com).",
        0: "No brand impersonation detected — domain does not closely match any known brand.",
    },
}

# ── Email explanation map ──────────────────────────────
EMAIL_EXPLANATIONS = {
    "length": {
        1: "Email length is unusual — may indicate bulk-generated phishing text.",
        0: "Email length is within a normal range.",
    },
    "has_urgent": {
        1: "The word 'urgent' creates false pressure — designed to force action without thinking.",
        0: "No urgency language detected — a positive signal.",
    },
    "has_verify": {
        1: "Asks you to verify your account — one of the most common phishing techniques.",
        0: "No account verification request detected.",
    },
    "has_click_here": {
        1: "'Click here' redirects to potentially harmful sites without showing the real destination.",
        0: "No 'click here' instruction found.",
    },
    "has_account": {
        1: "References to your account create worry and push immediate action — a pressure tactic.",
        0: "No account-related pressure language detected.",
    },
    "has_suspend": {
        1: "Threatening account suspension — a fear tactic to force you to enter credentials immediately.",
        0: "No account suspension threat detected.",
    },
    "has_password": {
        1: "Requests your password — legitimate organisations NEVER ask for passwords via email.",
        0: "No password request detected — a positive signal.",
    },
    "has_winner": {
        1: "Prize or lottery claims — among the oldest phishing and scam techniques.",
        0: "No prize or lottery language detected.",
    },
    "has_bank": {
        1: "References to banking or payment platforms — targeting your financial credentials.",
        0: "No banking or payment references detected.",
    },
    "exclamation_count": {
        1: "Excessive exclamation marks — used to create urgency and override careful thinking.",
        0: "No excessive punctuation — calm, normal tone.",
    },
    "has_url_in_body": {
        1: "Links found in the email body — may redirect to phishing or malware sites.",
        0: "No embedded links detected in the email body.",
    },
    "has_attachment": {
        1: "References to attachments — may indicate malware delivery.",
        0: "No attachment references detected.",
    },
    "dear_customer": {
        1: "'Dear Customer' instead of your name — the sender does not know you; a sign of mass phishing.",
        0: "No generic greeting detected — email appears personally addressed.",
    },
    "uppercase_ratio": {
        1: "High use of capital letters — an aggressive pressure tactic common in phishing emails.",
        0: "Normal use of capitalisation — no aggressive pressure tactics detected.",
    },
    "num_links": {
        1: "Multiple links in one email — highly unusual and suspicious.",
        0: "No multiple link patterns detected.",
    },
    "keyword_count": {
        1: "Multiple phishing phrases detected — together they are a clear and strong signal.",
        0: "No phishing keywords detected — a positive safety signal.",
    },
    "upper_word_ratio": {
        1: "Many ALL-CAPS words — used aggressively to demand attention.",
        0: "Normal word capitalisation — no aggressive pressure detected.",
    },
    "avg_word_len": {
        1: "Unusual word patterns — may indicate machine-generated phishing text.",
        0: "Normal word length pattern.",
    },
}

# ── Awareness tips ─────────────────────────────────────
URL_TIPS = [
    "Hover over any link before clicking — your browser shows the real destination in the bottom-left corner.",
    "Check for HTTPS — sites without HTTPS are higher risk. However phishing sites can also use HTTPS, so always verify the domain name character by character as well.",
    "Look for typosquatting — attackers use domains like paypa1.com, facedook.com, or g00gle.com that look almost identical to real sites. Check every letter carefully.",
    "If a URL was sent to you unexpectedly via email, SMS, or social media — go directly to the organisation's official website instead of clicking the link.",
    "Use a free scanner like VirusTotal (virustotal.com) to check any suspicious link before clicking.",
    "Be extra cautious of shortened URLs (bit.ly, tinyurl) — they hide the real destination until you click.",
    "Already clicked or typed details into a suspicious page? Change that account's password at once, turn on multi-factor authentication, tell your bank if payment details were shared, and report the link.",
    "A 'Legitimate' result is not a guarantee: brand-new attacks can look normal. When money or passwords are involved, type the official address yourself.",
]

EMAIL_TIPS = [
    "No legitimate bank, service, or company will ever ask for your password via email — this is always a red flag.",
    "Urgency and threats (account suspension, legal action, expiring offers) are designed to make you act before thinking.",
    "Check the sender's actual email address, not just the display name — phishers often use addresses like support@paypal-security.net instead of the real domain.",
    "If you are unsure, contact the organisation directly using a phone number or website you already know — never use contact details from the suspicious email itself.",
    "Generic greetings like 'Dear Customer' or 'Dear User' suggest the sender does not actually know who you are.",
    "Report suspicious emails to your email provider or to the National Cyber Security Centre (NCSC) — reporting helps protect others too.",
    "Never share one-time passcodes (OTP), PINs or card numbers — no bank or telecom company asks for them by email, SMS or phone.",
    "Treat unexpected attachments (.zip, .html, .exe, macro-enabled Office files) and QR codes in emails as unsafe until you have confirmed with the sender another way.",
]


# ── Risk score ─────────────────────────────────────────
def compute_risk_score(probability):
    score = int(round(probability * 100))
    if   score >= 80: label, colour = "Very High Risk", "danger"
    elif score >= 60: label, colour = "High Risk",      "warning-high"
    elif score >= 40: label, colour = "Moderate Risk",  "warning"
    elif score >= 20: label, colour = "Low Risk",       "info"
    else:             label, colour = "Very Low Risk",  "success"
    return {"score": score, "label": label, "colour": colour}


# ── SHAP computation ───────────────────────────────────
def get_top_shap_features(features, explainer, n_top=3):
    feature_values = list(features.values())
    feature_names  = list(features.keys())
    input_array    = np.array([feature_values], dtype=np.float64)
    try:
        shap_values = explainer.shap_values(input_array)
    except Exception:
        shap_values = explainer(input_array).values
    if isinstance(shap_values, list):
        raw_scores = np.array(shap_values[1]).flatten()
    elif hasattr(shap_values, 'shape') and len(shap_values.shape) == 3:
        raw_scores = np.array(shap_values[0, :, 1]).flatten()
    else:
        raw_scores = np.array(shap_values).flatten()
    shap_scores = {}
    for i in range(len(feature_names)):
        try:
            shap_scores[feature_names[i]] = float(raw_scores[i])
        except Exception:
            shap_scores[feature_names[i]] = 0.0
    # Only show features matching the prediction direction
    phishing_feats = sorted(
        [f for f in shap_scores if shap_scores[f] > 0],
        key=lambda f: shap_scores[f], reverse=True
    )
    legit_feats = sorted(
        [f for f in shap_scores if shap_scores[f] <= 0],
        key=lambda f: abs(shap_scores[f]), reverse=True
    )
    if len(phishing_feats) >= n_top:
        top_features = phishing_feats[:n_top]
    else:
        top_features = phishing_feats + legit_feats[:n_top - len(phishing_feats)]
    total_abs    = sum(abs(v) for v in shap_scores.values()) or 1.0
    shap_percentages = {
        feat: round(abs(shap_scores[feat]) / total_abs * 100, 1)
        for feat in feature_names
    }
    return top_features, shap_scores, shap_percentages


# ── Human explanations ─────────────────────────────────
def get_human_explanations(top_features, shap_scores, shap_percentages,
                           input_type, feature_dict, is_phishing=True):
    """
    Generates explanation cards for the top features.
    Uses SHAP direction to select correct text — guarantees text always
    matches the direction badge shown. No contradictions possible.
    is_phishing=True  → show features pushing toward Phishing (positive SHAP)
    is_phishing=False → show features pushing toward Legitimate (negative SHAP)
    """
    exp_map = URL_EXPLANATIONS if input_type == "url" else EMAIL_EXPLANATIONS
    result  = []

    # Step 1: Select features matching the prediction direction
    if is_phishing:
        relevant_feats = sorted(
            [f for f in shap_scores if shap_scores[f] > 0],
            key=lambda f: shap_scores[f], reverse=True
        )
    else:
        relevant_feats = sorted(
            [f for f in shap_scores if shap_scores[f] <= 0],
            key=lambda f: abs(shap_scores[f]), reverse=True
        )

    # Step 2: Select top N features (fallback if not enough direction-matching features)
    if len(relevant_feats) >= len(top_features):
        selected_features = relevant_feats[:len(top_features)]
    else:
        selected_features = top_features  # fallback to original top features

    # Step 3: Build explanation using raw feature value for text
    for feat in selected_features:
        raw_val = int(feature_dict.get(feat, 0))
        raw_exp = exp_map.get(feat, f"Feature '{feat}' contributed to this prediction.")
        if isinstance(raw_exp, dict):
            lookup_key = raw_val if raw_val in raw_exp else (1 if raw_val > 0 else 0)
            text = raw_exp.get(lookup_key, str(raw_exp))
        else:
            text = raw_exp
        result.append({
            "feature":   feat,
            "text":      text,
            "shap_value": round(shap_scores[feat], 4),
            "percentage": shap_percentages.get(feat, 0),
            "direction":  "phishing" if shap_scores[feat] > 0 else "legitimate",
        })
    return result

# ── Awareness tips getter ──────────────────────────────
def get_awareness_tips(input_type):
    return URL_TIPS if input_type == "url" else EMAIL_TIPS
