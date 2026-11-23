# utils/decision.py  (v2)
# Rule layer applied AFTER the Random Forest. The ML model stays the core decision-maker;
# these explicit, explainable, testable rules cover well-known attack patterns that
# hand-crafted numeric features and public training data cannot teach reliably.
# All lists are plain data at the top of the file so they can be updated without retraining.
import re
from urllib.parse import unquote
from features import extract_url_features

# ---------------------------------------------------------------- data (easy to extend)
TRUSTED_DOMAINS = {
    "google.com","youtube.com","facebook.com","instagram.com","twitter.com","x.com","linkedin.com",
    "microsoft.com","live.com","office.com","outlook.com","microsoftonline.com","office365.com",
    "apple.com","icloud.com","amazon.com","amazon.co.uk","amazon.de","amazon.fr","amazon.in","amazon.ca",
    "netflix.com","spotify.com","adobe.com","dropbox.com","github.com","gitlab.com","stackoverflow.com",
    "wikipedia.org","mozilla.org","python.org","zoom.us","slack.com","paypal.com","paypal.me","paypal.co.uk",
    "ebay.com","reddit.com","whatsapp.com","telegram.org","tiktok.com","pinterest.com","yahoo.com",
    "bing.com","duckduckgo.com","cloudflare.com","wordpress.com","medium.com","canva.com","notion.so",
    "google.co.uk","google.lk","google.de","google.fr","google.ca",
    "hsbc.com","barclays.co.uk","lloydsbank.com","natwest.com","santander.co.uk","chase.com",
    "wellsfargo.com","bankofamerica.com","visa.com","mastercard.com","fedex.com","ups.com","dhl.com",
    "royalmail.com","usps.com",
    "bbc.co.uk","bbc.com","theguardian.com","nytimes.com","cnn.com","reuters.com","gov.uk","nhs.uk",
    "nasa.gov","who.int","un.org","harvard.edu","mit.edu","stanford.edu","ox.ac.uk","cam.ac.uk","bcu.ac.uk",
    "dialog.lk","mobitel.lk","slt.lk","sltmobitel.lk","hnb.net","combank.lk","sampath.lk","seylan.lk",
    "peoplesbank.lk","boc.lk","nsb.lk","dfcc.lk","ndbbank.com","gov.lk","police.lk","cbsl.gov.lk",
    "keellssuper.com","cargillsceylon.com","airlanka.com","srilankan.com",
}
# Specific official sub-domains (NOT whole domains: e.g. sites.google.com hosts user pages, so it is excluded)
TRUSTED_HOSTS = {"accounts.google.com","mail.google.com","myaccount.google.com","login.microsoftonline.com",
                 "login.live.com","appleid.apple.com","support.apple.com","outlook.live.com"}
# Brand names that attackers impersonate by putting them inside another domain
BRAND_TOKENS = {
    "paypal","google","facebook","microsoft","apple","icloud","amazon","netflix","instagram","whatsapp",
    "linkedin","dropbox","outlook","office365","hsbc","barclays","lloyds","natwest","santander","chase",
    "wellsfargo","citibank","dhl","fedex","royalmail","dialog","mobitel","seylan","sampath","hnb","boc",
    "commercialbank","peoplesbank","nsb","dfcc","slt","srilankan",
}
SHORTENERS = {"bit.ly","tinyurl.com","t.co","goo.gl","ow.ly","is.gd","buff.ly","rebrand.ly","cutt.ly",
              "shorturl.at","tiny.cc","lnkd.in","rb.gy"}
FREE_HOSTS = ("github.io","weebly.com","wixsite.com","blogspot.com","web.app","firebaseapp.com","netlify.app",
              "pages.dev","workers.dev","herokuapp.com","000webhostapp.com","sites.google.com","glitch.me",
              "vercel.app","myshopify.com")
MULTI = (".co.uk",".ac.uk",".org.uk",".gov.uk",".com.au",".co.nz",".co.in",".gov.lk",".ac.lk")

CRED_REQUEST = re.compile(
    r"\b(send|reply with|provide|enter|share|confirm|submit|give|type|tell us)\b[^.\n]{0,40}?"
    r"\b(password|passcode|pin|otp|one[- ]time (?:code|password|pin)|cvv|card number|bank details|"
    r"account number|national id|nic number|ssn|social security)\b", re.I)
ADVANCE_FEE = re.compile(
    r"\b(next of kin|beneficiary|inheritance|unclaimed funds?|transfer (?:the )?(?:sum|funds?|amount)|"
    r"million (?:usd|dollars|pounds|us dollars)|lottery (?:winner|prize)|processing fee|release fee|"
    r"western union|moneygram|bank details)\b", re.I)
RISKY_ATTACHMENT = re.compile(r"\b[\w\- ]+\.(exe|scr|js|vbs|iso|docm|xlsm|jar|bat|hta)\b", re.I)
# Scam wording typical of phone calls, SMS and WhatsApp messages (text only: no audio is analysed).
# STRONG patterns raise the risk; CAUTION patterns only add a note, because honest organisations can use similar words.
SCAM_STRONG = [
    (re.compile(r"\b(transfer|move)\b.{0,50}\b(to|into)\b.{0,15}\b(safe|secure|protected)\s+account\b", re.I | re.S),
     "the message asks you to move money to a 'safe' or 'secure' account, a well-known bank-impersonation scam."),
    (re.compile(r"\bkeep (this|it|the (matter|call|transfer))\s+(secret|confidential|private|between us)\b", re.I),
     "the message asks you to keep it secret, a common pressure tactic."),
    (re.compile(r"\b(do not|don't|dont)\s+(tell|inform)\s+(your\s+)?(bank|family|anyone|staff|police)\s+(about|regarding)\b", re.I),
     "the message tells you not to tell your bank, family or police about it, a common pressure tactic."),
    (re.compile(r"\b(pay|payment|settle|clear)\b.{0,60}\b(with|using|via|in|by)\b.{0,15}\b(gift ?cards?|itunes|google play|bitcoin|crypto(?:currency)?|usdt)\b", re.I | re.S),
     "the message asks you to pay with gift cards or cryptocurrency, which legitimate organisations do not request."),
    (re.compile(r"\b(send|read out|share|give)\b.{0,30}\b(gift ?card|voucher)\b.{0,15}\b(codes?|numbers?|pins?)\b", re.I | re.S),
     "the message asks for gift-card codes, which is a payment scam."),
    (re.compile(r"\b(arrest|warrant)\b.{0,80}\b(pay|payment|fine|transfer|immediately|within)\b", re.I | re.S),
     "the message threatens arrest unless you pay or act immediately."),
]
SCAM_CAUTION = [
    (re.compile(r"\b(install|download|open|run)\b.{0,40}\b(anydesk|teamviewer|ultraviewer|quick ?support|remote (access|desktop|support))\b", re.I | re.S),
     "the message asks you to install a remote-access tool. Scammers use these to take control of devices; only do this with support you contacted yourself."),
    (re.compile(r"\b(parcel|package|delivery|courier)\b.{0,80}\b(fee|charge|pay|payment)\b", re.I | re.S),
     "a delivery message asks for a payment; check on the courier's official website instead of using any link."),
    (re.compile(r"\b(legal action|court|prosecution)\b.{0,80}\b(pay|payment|immediately|within \d+ (hours?|days?))\b", re.I | re.S),
     "the message threatens legal action; real organisations also write this, so confirm through their official contact details."),
]

URL_IN_TEXT = re.compile(r"(?:https?://|www\.)[^\s<>\"')\]]+", re.I)

# ---------------------------------------------------------------- helpers
def _authority(raw):
    u = re.sub(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://", "", raw.strip())
    return re.split(r"[/?#]", u, 1)[0], u

def _host(raw):
    auth, _ = _authority(raw)
    return auth.split("@")[-1].split(":")[0].lower()

def _registered(host):
    for m in MULTI:
        if host.endswith(m):
            return host[:-len(m)].split(".")[-1] + m
    parts = host.split(".")
    return ".".join(parts[-2:]) if len(parts) >= 2 else host

_DIGITS = str.maketrans({"0":"o","1":"l","3":"e","4":"a","5":"s","7":"t","8":"b"})
def _norm_token(tok):
    """paypa1 -> paypal, g00gle -> google, rnicrosoft -> microsoft (look-alike characters undone)."""
    return tok.translate(_DIGITS).replace("rn", "m").replace("vv", "w")

def _is_trusted_exact(host):
    return (host in TRUSTED_DOMAINS or host in TRUSTED_HOSTS or host.endswith(".wikipedia.org")
            or (host.startswith("www.") and host[4:] in TRUSTED_DOMAINS))

# ---------------------------------------------------------------- URL analysis
def analyse_url(raw, features=None):
    """Returns dict(floor, notes, cautions, trusted). floor = minimum phishing probability."""
    raw = raw.strip()
    feats = features or extract_url_features(raw)
    auth, rest = _authority(raw)
    host = _host(raw)
    reg = _registered(host)
    path_part = rest[len(auth):] if len(rest) >= len(auth) else ""
    notes, cautions, floor = [], [], 0.0

    def hit(f, msg):
        nonlocal floor
        floor = max(floor, f); notes.append(msg)

    if "@" in auth:
        hit(0.90, "Rule: the address contains '@' — browsers ignore everything before it, so the real "
                  "destination is hidden.")
    if any(ord(c) > 127 for c in host) or any(l.startswith("xn--") for l in host.split(".")):
        hit(0.90, "Rule: the domain uses look-alike (non-English or punycode) characters to imitate a "
                  "familiar site.")
    if feats.get("typosquat") == 1:
        hit(0.90, "Rule: the domain closely imitates a well-known brand with a small spelling change "
                  "(typosquatting).")
    if re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}", host):
        hit(0.90, "Rule: the address uses a raw IP instead of a registered domain name.")
    if raw.count("%") >= 6 or re.search(r"https?(?:://|%3a%2f%2f)", unquote(path_part), re.I) and "%" in path_part:
        hit(0.85, "Rule: heavy percent-encoding hides the real address inside the link.")
    tokens = {t for tok in re.split(r"[.\-_]", host) for t in (tok, _norm_token(tok))}
    brands = sorted(tokens & BRAND_TOKENS)
    if brands and reg not in TRUSTED_DOMAINS:
        hit(0.80, f"Rule: the address uses the well-known name '{brands[0]}' but is not that "
                  f"organisation's official domain.")
    if host in SHORTENERS:
        cautions.append("Caution: this is a shortened link — the real destination is hidden until you click.")
    if any(host.endswith("." + h) or host == h for h in FREE_HOSTS):
        cautions.append("Caution: this page is on a free hosting service that anyone can use, including attackers.")
    redirect_inside = bool(re.search(r"https?(?:://|%3a%2f%2f)", path_part, re.I))
    trusted = _is_trusted_exact(host) and floor == 0.0
    if trusted and redirect_inside:
        trusted = False
        cautions.append("Caution: this trusted site's link contains another web address — it may redirect you elsewhere.")
    return {"floor": floor, "notes": notes, "cautions": cautions, "trusted": trusted}

def apply_decision_rules(url, features, prob):
    r = analyse_url(url, features)
    notes = list(r["notes"])
    if r["floor"]:
        prob = max(prob, r["floor"])
    elif r["trusted"]:
        prob = min(prob, 0.10)
        notes.append("Rule: this is the official domain of a well-known organisation (trusted-domain list). "
                     "Always still check the full address.")
    return prob, notes + r["cautions"]

# ---------------------------------------------------------------- email analysis
def apply_email_rules(text, prob):
    notes, floor = [], 0.0
    extra_links = []
    try:                                   # raw email (headers + body): sender, HTML and attachment checks
        from utils.email_forensics import analyse_raw_email
        fx = analyse_raw_email(text)
    except Exception:
        fx = None
    if fx:
        floor = fx["floor"]; notes += fx["notes"] + fx["cautions"]
        extra_links = fx["links"]; text = fx["body"] or text
    for m in CRED_REQUEST.finditer(text):
        before = text[max(0, m.start() - 25):m.start()].lower()
        if re.search(r"never|do not|don't|won't|will not|not ask", before):
            continue
        floor = max(floor, 0.85)
        notes.append("Rule: the email asks you to send or enter a password, PIN, one-time code or card/bank "
                     "details — legitimate organisations never do this.")
        break
    if len({m.group(1).lower() for m in ADVANCE_FEE.finditer(text)}) >= 2:
        floor = max(floor, 0.85)
        notes.append("Rule: the wording matches an advance-fee / inheritance / prize scam "
                     "(inheritance, beneficiary, transfer fees, Western Union and similar).")
    seen = 0
    for link in list(dict.fromkeys(URL_IN_TEXT.findall(text) + extra_links)):
        if seen >= 10: break
        seen += 1
        try:
            r = analyse_url(link.rstrip(".,;:!?"))
        except Exception:
            continue
        if r["floor"]:
            floor = max(floor, r["floor"])
            notes.append(f"Link {link[:60]}: " + r["notes"][0].replace("Rule: ", ""))
        for c in r["cautions"]:
            notes.append(f"Link {link[:60]}: " + c.replace("Caution: ", ""))
    if RISKY_ATTACHMENT.search(text):
        notes.append("Caution: the email mentions a file type that can carry malware "
                     "(.exe, .scr, .js, .iso, macro-enabled Office files). Do not open unexpected attachments.")
    if re.search(r"scan (?:the|this|our) qr", text, re.I):
        notes.append("Caution: QR codes in emails can lead to fake sites — open the organisation's official app or site yourself.")
    for pattern, msg_ in SCAM_STRONG:
        if pattern.search(text):
            floor = max(floor, 0.85)
            notes.append("Rule: " + msg_)
    for pattern, msg_ in SCAM_CAUTION:
        if pattern.search(text):
            notes.append("Caution: " + msg_)
    if floor:
        prob = max(prob, floor)
    return prob, notes

def apply_rules(input_type, text, features, prob):
    """Fail-safe wrapper: if any rule ever raises, fall back to the plain model probability."""
    try:
        if input_type == "url":
            return apply_decision_rules(text, features, prob)
        return apply_email_rules(text, prob)
    except Exception:
        return prob, []


# ---------------------------------------------------------------- how the findings are presented
# A "verifiable fact" is something a person can check directly in the address or the pasted headers.
# Everything else is a "judgement": it depends on wording patterns or on our own lists, so it is not proof.
FACT_MARKERS = ("contains '@'", "look-alike (non-English or punycode)", "raw IP", "percent-encoding",
                "recorded SPF", "recorded DKIM", "recorded DMARC", "the sender name shows", "link text shows",
                "double extension", "program/script type")

def split_findings(notes):
    """Returns (verifiable_facts, rule_judgements), with the 'Rule:' prefix removed for display."""
    facts, judgements = [], []
    for n in notes:
        shown = n.replace("Rule: ", "", 1)
        (facts if any(m in n for m in FACT_MARKERS) else judgements).append(shown)
    return facts, judgements

def uncertainty_note(model_prob, final_prob):
    """A plain warning when the model is close to 50/50 and no rule decided the result."""
    if abs(model_prob - final_prob) < 1e-9 and 0.35 <= model_prob <= 0.65:
        return (f"Caution: the model is not sure about this one (it estimates a {round(model_prob * 100)}% chance of phishing). "
                f"Treat the result as a hint and confirm through the official website or the sender.")
    return None

def blocklist_domains(rows):
    """rows = (input_type, text, label) of HUMAN-REVIEWED reports. Hosts confirmed as phishing; trusted domains are never listed."""
    out = set()
    for kind, text, label in rows:
        if kind != "url" or label != 1:
            continue
        host = _host(text)
        try:
            host = host.encode("idna").decode("ascii")
        except Exception:
            continue
        if "." not in host or not re.fullmatch(r"[a-z0-9.\-]+", host):
            continue
        if _is_trusted_exact(host) or _registered(host) in TRUSTED_DOMAINS:
            continue
        out.add(host)
    return sorted(out)
