# utils/email_forensics.py
# Header, HTML and attachment analysis for a RAW email (headers + body pasted or from a .eml file).
# Pure standard library, no machine learning. Every finding is an explainable rule:
#   * sender authentication results (SPF / DKIM / DMARC) recorded in the headers
#   * display-name spoofing  ("PayPal Support" <service@paypa1-security.com>)
#   * look-alike / brand-impersonating sender and Reply-To domains
#   * HTML links whose visible text shows one site but whose real address is another
#   * dangerous attachments (.exe, double extensions such as invoice.pdf.exe, macros, html, archives)
# analyse_raw_email() returns None when the text is not a raw email, so normal pasted bodies are untouched.
import re
from email import message_from_string, policy
from email.utils import parseaddr
from html.parser import HTMLParser

_HEADER_LINE = re.compile(r"^[A-Za-z][A-Za-z0-9\-]*:")
_DOMAIN_IN_TEXT = re.compile(r"(?:https?://)?((?:[a-z0-9\-]+\.)+[a-z]{2,})(?:[/:?#]|\s|$)", re.I)
_DOUBLE_EXT = re.compile(r"\.(pdf|docx?|xlsx?|pptx?|jpe?g|png|gif|txt|csv)\.(exe|scr|js|vbs|bat|cmd|com|hta|jar|lnk|iso)$", re.I)
_EXEC_EXT   = (".exe", ".scr", ".js", ".vbs", ".bat", ".cmd", ".com", ".hta", ".jar", ".lnk", ".iso", ".img", ".msi", ".ps1")
_MACRO_EXT  = (".docm", ".xlsm", ".pptm")
_RISKY_EXT  = (".html", ".htm", ".zip", ".rar", ".7z", ".svg")


def looks_like_raw_email(text):
    """True if the text starts with a block of e-mail header lines (From:, Received:, ...)."""
    head = text.lstrip("\ufeff\r\n ").replace("\r\n", "\n").split("\n\n", 1)[0]
    lines = [l for l in head.split("\n") if l.strip() and l[0] not in " \t"]      # skip folded continuation lines
    names = [l.split(":", 1)[0].lower() for l in lines if _HEADER_LINE.match(l)]
    return (len(names) >= 3 and len(names) == len(lines)
            and any(n in names for n in ("from", "return-path", "received", "authentication-results")))


class _Html(HTMLParser):
    """Collects visible text and every <a href> with the text shown for it."""
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.text, self.anchors, self._href, self._atext, self._skip = [], [], None, [], 0
    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"): self._skip += 1
        if tag == "a":
            self._href = dict(attrs).get("href"); self._atext = []
    def handle_endtag(self, tag):
        if tag in ("script", "style") and self._skip: self._skip -= 1
        if tag == "a" and self._href is not None:
            self.anchors.append((self._href.strip(), " ".join(self._atext).strip())); self._href = None
    def handle_data(self, data):
        if self._skip: return
        self.text.append(data)
        if self._href is not None: self._atext.append(data)


def _payload(part):
    try:
        raw = part.get_payload(decode=True)
        if raw is None: return part.get_payload() if isinstance(part.get_payload(), str) else ""
        return raw.decode(part.get_content_charset() or "utf-8", errors="replace")
    except Exception:
        return ""


def _parts(msg):
    plain, html, attachments = [], [], []
    for part in msg.walk():
        if part.is_multipart(): continue
        name, ctype = part.get_filename(), part.get_content_type()
        if name: attachments.append(name)
        elif ctype == "text/plain": plain.append(_payload(part))
        elif ctype == "text/html":  html.append(_payload(part))
    return "\n".join(plain), "\n".join(html), attachments


def email_body_for_model(text):
    """The machine-learning model was trained on bodies only, so strip headers (and HTML tags) from raw emails."""
    if not looks_like_raw_email(text): return text
    try:
        msg = message_from_string(text.replace("\r\n", "\n"), policy=policy.default)
        plain, html, _ = _parts(msg)
        if plain.strip(): return plain.strip()
        if html.strip():
            p = _Html(); p.feed(html); return re.sub(r"\s+", " ", " ".join(p.text)).strip()
        return text.split("\n\n", 1)[-1].strip() or text
    except Exception:
        return text


def analyse_raw_email(text):
    """None if not a raw email. Else dict(floor, notes, cautions, body, links)."""
    if not looks_like_raw_email(text): return None
    from utils.decision import analyse_url, _registered, TRUSTED_DOMAINS, BRAND_TOKENS   # lazy: avoids a circular import
    msg = message_from_string(text.replace("\r\n", "\n"), policy=policy.default)
    plain, html, attachments = _parts(msg)
    notes, cautions, floor, links = [], [], 0.0, []

    def hit(f, msg_):
        nonlocal floor
        floor = max(floor, f); notes.append(msg_)

    # ---- sender ----------------------------------------------------------------------------
    disp, addr = parseaddr(str(msg.get("From", "")))
    from_dom = addr.split("@")[-1].lower().strip(">") if "@" in addr else ""
    from_reg = _registered(from_dom) if from_dom else ""
    if from_dom:
        r = analyse_url("http://" + from_dom)
        if r["floor"]:
            hit(r["floor"], "Sender address: " + r["notes"][0].replace("Rule: ", ""))
        elif from_reg and from_reg not in TRUSTED_DOMAINS and disp:
            tokens = set(re.split(r"[^a-z0-9]+", disp.lower()))
            claimed = sorted(tokens & BRAND_TOKENS)
            if claimed:
                hit(0.85, f"Rule: the sender name claims to be '{claimed[0]}' but the email really comes from "
                          f"'{from_dom}', which is not that organisation's official domain.")
    m = _DOMAIN_IN_TEXT.search(disp or "")
    if m and from_reg and _registered(m.group(1).lower()) != from_reg:
        hit(0.85, f"Rule: the sender name shows '{m.group(1).lower()}' but the real sender domain is '{from_dom}'.")
    # ---- Reply-To / Return-Path ---------------------------------------------------------------
    _, rto = parseaddr(str(msg.get("Reply-To", "")))
    if "@" in rto:
        rdom = rto.split("@")[-1].lower().strip(">")
        r = analyse_url("http://" + rdom)
        if r["floor"]: hit(r["floor"], "Reply-To address: " + r["notes"][0].replace("Rule: ", ""))
        elif from_reg and _registered(rdom) != from_reg:
            cautions.append(f"Caution: replies would go to '{rdom}', a different domain from the sender '{from_dom}'.")
    _, rpath = parseaddr(str(msg.get("Return-Path", "")))
    if "@" in rpath and from_reg and _registered(rpath.split("@")[-1].lower().strip(">")) != from_reg:
        cautions.append("Caution: the technical return address domain differs from the visible sender domain.")
    # ---- SPF / DKIM / DMARC recorded by the receiving server ------------------------------------
    auth = " ".join(str(h) for h in (msg.get_all("Authentication-Results") or []))
    spf_hdr = " ".join(str(h) for h in (msg.get_all("Received-SPF") or []))
    for mech in ("spf", "dkim", "dmarc"):
        mm = re.search(rf"\b{mech}=(\w+)", auth, re.I) or (re.match(r"\s*(\w+)", spf_hdr) if mech == "spf" and spf_hdr else None)
        if not mm: continue
        res = mm.group(1).lower()
        if res in ("fail", "permerror"):
            hit(0.85, f"Rule: the receiving mail server recorded {mech.upper()} = {res}, meaning the email did not "
                      f"pass sender verification.")
        elif res == "softfail":
            cautions.append(f"Caution: {mech.upper()} = softfail (sender verification was inconclusive).")
    # ---- HTML links: visible text vs real destination ----------------------------------------------
    body_text = plain
    if html:
        p = _Html(); p.feed(html)
        if not body_text.strip(): body_text = re.sub(r"\s+", " ", " ".join(p.text)).strip()
        for href, shown in p.anchors:
            if not href.lower().startswith(("http://", "https://", "www.")): continue
            links.append(href)
            sm = _DOMAIN_IN_TEXT.search(shown or "")
            if sm:
                shown_reg = _registered(sm.group(1).lower())
                real_reg = _registered(re.sub(r"^[a-z]+://", "", href.lower()).split("/")[0].split("@")[-1].split(":")[0])
                if shown_reg != real_reg:
                    msg_ = (f"the link text shows '{sm.group(1).lower()}' but it really goes to '{real_reg}'.")
                    if shown_reg in TRUSTED_DOMAINS or shown_reg.split(".")[0] in BRAND_TOKENS:
                        hit(0.85, "Rule: " + msg_)
                    else:
                        cautions.append("Caution: " + msg_)
    # ---- attachments ------------------------------------------------------------------------------------
    for fname in attachments:
        low = fname.lower()
        if _DOUBLE_EXT.search(low):
            hit(0.90, f"Rule: the attachment '{fname}' hides a program behind a document-style name (double extension).")
        elif low.endswith(_EXEC_EXT):
            hit(0.80, f"Rule: the attachment '{fname}' is a program/script type that can run malware.")
        elif low.endswith(_MACRO_EXT):
            cautions.append(f"Caution: the attachment '{fname}' is a macro-enabled Office file — macros are a common malware route.")
        elif low.endswith(_RISKY_EXT):
            cautions.append(f"Caution: the attachment '{fname}' is a file type often used to deliver phishing pages or malware.")
    return {"floor": floor, "notes": notes, "cautions": cautions, "body": body_text, "links": links}
