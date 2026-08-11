# explain.py
# SHAP-based explainability for XAI-PDP
# Supports all 4 model types: RandomForest, SVM, Naive Bayes, Logistic Regression

import numpy as np
import shap


# ── URL explanation map ────────────────────────────────
URL_EXPLANATIONS = {
    "length":         "The URL is unusually long — attackers use long URLs to hide the real destination.",
    "dots":           "Too many dots — used to create fake subdomains that mimic legitimate sites.",
    "https":          "The URL does not use HTTPS — a secure site always uses an encrypted connection.",
    "has_login":      "Contains 'login' — used to harvest credentials on fake login pages.",
    "has_at":         "Contains '@' — tricks browsers into ignoring everything before it.",
    "has_dash":       "Excessive dashes — attackers imitate real brands (e.g. pay-pal-secure.com).",
    "num_digits":     "Unusually high number of digits — legitimate domains rarely contain many numbers.",
    "has_ip":         "Uses a raw IP address instead of a domain name — a very strong phishing signal.",
    "has_verify":     "Contains 'verify' — tricks users into confirming account details on fake pages.",
    "has_secure":     "Contains 'secure' — phishing sites add this word to appear trustworthy.",
    "has_account":    "Contains 'account' — used to urgently direct users to fake account pages.",
    "double_slash":   "Double slashes in the URL — used for open redirect attacks.",
    "num_subdomains": "Excessive subdomains — makes a fake URL look like it belongs to a trusted domain.",
    "url_depth":      "Unusually deep URL path — common structure in phishing redirect chains.",
    "has_hex":        "Hex-encoded characters (%) — used to disguise malicious content from filters.",
    "keyword_count":  "Multiple phishing keywords detected — a strong combined indicator.",
    "suspicious_tld": "Unusual top-level domain — phishers use obscure TLDs to avoid detection.",
    "url_entropy":    "High character randomness — indicates a machine-generated or obfuscated URL.",
}

# ── Email explanation map ──────────────────────────────
EMAIL_EXPLANATIONS = {
    "length":            "The email length is unusual compared to typical legitimate messages.",
    "has_urgent":        "The word 'urgent' creates false pressure — forcing the reader to act without thinking.",
    "has_verify":        "Asking you to verify your account is one of the most common phishing techniques.",
    "has_click_here":    "'Click here' redirects you to potentially harmful sites.",
    "has_account":       "References to your account create worry and push immediate action.",
    "has_suspend":       "Threatening account suspension is a fear tactic to force credential entry.",
    "has_password":      "Legitimate organisations never ask for your password via email — red flag.",
    "has_winner":        "Prize or lottery claims are among the oldest phishing and scam techniques.",
    "has_bank":          "References to banking or payment platforms target your financial credentials.",
    "exclamation_count": "Excessive exclamation marks create urgency to override careful thinking.",
    "has_url_in_body":   "Links in the email body may redirect to phishing or malware sites.",
    "has_attachment":    "References to attachments may indicate malware delivery.",
    "dear_customer":     "'Dear Customer' instead of your name means the sender does not know you.",
    "uppercase_ratio":   "High use of capital letters is a pressure tactic common in phishing emails.",
    "num_links":         "Multiple links in one email is highly unusual and suspicious.",
    "keyword_count":     "Multiple phishing phrases detected — together they are a clear signal.",
    "upper_word_ratio":  "Many ALL-CAPS words are used aggressively to demand attention.",
    "avg_word_len":      "Unusual word patterns may indicate machine-generated phishing text.",
}

# ── Awareness tips ─────────────────────────────────────
URL_TIPS = [
    "Hover over any link before clicking — your browser shows the real destination in the bottom-left corner.",
    "Check for HTTPS and a padlock icon — but note: phishing sites can also use HTTPS, so this alone is not proof of safety.",
    "Compare the domain carefully — paypa1.com, go0gle.com, and rnicrosoft.com use lookalike characters to deceive you.",
    "If a URL was sent to you unexpectedly via email, SMS, or social media, verify through the organisation's official app or website directly.",
    "Use a free scanner like VirusTotal (virustotal.com) before clicking any suspicious link.",
    "Be extra cautious of shortened URLs (bit.ly, tinyurl) — they hide the real destination until you click.",
]

EMAIL_TIPS = [
    "No legitimate bank, service, or company will ever ask for your password via email — this is always a red flag.",
    "Urgency and threats (account suspension, legal action, expiring offers) are designed to make you act before thinking.",
    "Check the sender's actual email address, not just the display name — phishers often use addresses like 'support@paypal-security.net' instead of the real domain.",
    "If you're unsure, contact the organisation directly using a phone number or website you already know — never use contact details from the suspicious email itself.",
    "Generic greetings like 'Dear Customer' or 'Dear User' suggest the sender does not actually know who you are.",
    "Report suspicious emails to your email provider or to the National Cyber Security Centre (NCSC) — reporting helps protect others too.",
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


# ── SHAP explainer — works for all 4 model types ───────
def get_top_shap_features(features, explainer, n_top=3):
    """
    Computes SHAP values safely for any of the 4 model types.
    Handles TreeExplainer, LinearExplainer, and KernelExplainer output formats.
    """
    feature_values = list(features.values())
    feature_names  = list(features.keys())

    input_array = np.array([feature_values], dtype=np.float64)

    # ── Get SHAP values — handle all explainer types ────────
    try:
        shap_values = explainer.shap_values(input_array)
    except Exception:
        # Fallback for KernelExplainer differences
        shap_values = explainer(input_array).values

    # ── Extract phishing class scores (index 1) ─────────────
    if isinstance(shap_values, list):
        # TreeExplainer and LinearExplainer return a list [class0, class1]
        raw_scores = np.array(shap_values[1]).flatten()
    elif hasattr(shap_values, 'shape') and len(shap_values.shape) == 3:
        # KernelExplainer sometimes returns shape (1, features, classes)
        raw_scores = np.array(shap_values[0, :, 1]).flatten()
    else:
        raw_scores = np.array(shap_values).flatten()

    # ── Build scores dictionary safely ──────────────────────
    shap_scores = {}
    for i in range(len(feature_names)):
        try:
            shap_scores[feature_names[i]] = float(raw_scores[i])
        except Exception:
            shap_scores[feature_names[i]] = 0.0

    # ── Sort by absolute importance ──────────────────────────
    sorted_feats = sorted(
        shap_scores,
        key=lambda f: abs(shap_scores[f]),
        reverse=True
    )
    top_features = sorted_feats[:n_top]

    # ── Calculate percentage of total importance ─────────────
    total_abs = sum(abs(v) for v in shap_scores.values()) or 1.0
    shap_percentages = {
        feat: round(abs(shap_scores[feat]) / total_abs * 100, 1)
        for feat in feature_names
    }

    return top_features, shap_scores, shap_percentages


# ── Human explanations ─────────────────────────────────
def get_human_explanations(top_features, shap_scores,
                           shap_percentages, input_type):
    exp_map = (URL_EXPLANATIONS if input_type == "url"
               else EMAIL_EXPLANATIONS)
    result  = []
    for feat in top_features:
        result.append({
            "feature":    feat,
            "text":       exp_map.get(feat, f"Suspicious pattern in '{feat}'."),
            "shap_value": round(shap_scores[feat], 4),
            "percentage": shap_percentages.get(feat, 0),
            "direction":  "phishing" if shap_scores[feat] > 0 else "legitimate",
        })
    return result


# ── Awareness tips getter ──────────────────────────────
def get_awareness_tips(input_type):
    return URL_TIPS if input_type == "url" else EMAIL_TIPS
