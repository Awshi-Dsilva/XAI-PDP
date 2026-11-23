# evaluation/behaviour_check.py
# Runs hand-picked real-world attack patterns and legitimate examples through the REAL pipeline
# (features -> Random Forest -> rule layer) and prints a table + summary for the report.
#   python evaluation/behaviour_check.py
import os, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import app as A
A.app.config.update(TESTING=True, WTF_CSRF_ENABLED=False, RATELIMIT_ENABLED=False)
A.limiter.enabled = False          # evaluation only: bypass the 20-per-minute limit
c = A.app.test_client()

PHISH_URLS = {
 "typosquat (letter change)":"https://www.facedook.com", "digit substitution":"http://paypa1.com/login",
 "digit substitution 2":"https://g00gle.com", "visual pair rn->m":"http://rnicrosoft.com/login",
 "extra letter":"https://www.gooogle.com", "cyrillic homograph":"http://\u0430pple.com/id",
 "punycode":"http://xn--pypal-4ve.com/login", "raw IP host":"http://192.168.4.5/bank/login",
 "@ trick":"http://google.com@evil.tk/a", "brand as subdomain":"http://paypal.com.account-review.tk/signin",
 "brand + keywords":"http://login-paypal-secure.com/verify/account", "brand in longer subdomain":"https://secure.paypal.verify-id.com/home",
 "lookalike suffix":"https://www.google.com.evil-site.tk/login", "percent-encoded address":"http://example.com/%68%74%74%70%3a%2f%2f%65%76%69%6c",
 "Sri Lankan bank lookalike":"http://hnb-online-secure.com/login", "Sri Lankan telecom lookalike":"http://dialog-bill-verify.tk/login",
 "free-hosting abuse":"https://paypal-help.weebly.com/", "digit + suffix":"http://paypa1-track.com/parcel",
 "obscure TLD + login":"http://account-update-secure.xyz/signin/confirm",
}
LEGIT_URLS = {
 "search engine":"https://www.google.com", "no prefix":"google.com", "news article":"https://www.bbc.co.uk/news/technology-12345678",
 "wikipedia":"https://en.wikipedia.org/wiki/Phishing", "code host":"https://github.com/pallets/flask", "docs":"https://docs.python.org/3/library/re.html",
 "Q&A":"https://stackoverflow.com/questions/11227809/why-is-processing-a-sorted-array-faster", "shop product":"https://www.amazon.com/dp/B08N5WRWNW",
 "Google login":"https://accounts.google.com/signin", "Sri Lankan telecom":"https://www.dialog.lk", "Sri Lankan bank":"https://www.hnb.net",
 "university":"https://www.bcu.ac.uk/computing", "gov.uk":"https://www.gov.uk/renew-driving-licence",
}
PHISH_EMAILS = {
 "urgent + fake link":"URGENT: Your PayPal account has been suspended. Verify your password immediately: http://paypa1-secure.com/login or your account will be closed!",
 "OTP request":"Dear customer, our system detected a problem. Please reply with your OTP and PIN so that we can restore your mobile banking access today.",
 "advance fee":"I am the beneficiary lawyer for your late relative. The inheritance of 12 million USD must be transferred. Pay the processing fee via Western Union to release the funds.",
 "parcel lure":"Your parcel is waiting. Confirm delivery details here: http://paypa1-track.com/parcel so we can redeliver tomorrow.",
 "prize scam":"Congratulations winner! You have won the lottery prize. Claim your free reward now, act now, limited time! Send your bank details to claim.",
}
LEGIT_EMAILS = {
 "short chat":"Hi Sam, are we still meeting at 3pm tomorrow to go over the project notes? Thanks, Priya",
 "meeting minutes":"Hello team, please find the minutes from yesterday's planning meeting below. Action items: Alice to update the roadmap, Bob to review the budget, and Carol to schedule the demo. Best regards, Dan",
 "shared doc link":"Hi, here is the link to the shared document we discussed: https://docs.python.org/3/library/re.html. Please add your comments by Friday.",
 "security advice":"Reminder from IT: never share your password or PIN with anyone, including IT staff. If you receive a suspicious email, forward it to the security team.",
}

def verdict(kind, text):
    h = c.post("/predict", data={"input_type": kind, "input_text": text}).get_data(as_text=True)
    v = re.search(r"(Phishing|Legitimate)", h)
    return v.group(1) if v else "ERROR"

def section(title, kind, cases, expect):
    ok = 0
    print(f"\n== {title} (expected: {expect}) ==")
    for name, text in cases.items():
        got = verdict(kind, text); good = (got == expect); ok += good
        print(f"  {'PASS' if good else 'FAIL'}  {name:30s} -> {got}")
    return ok, len(cases)

res = [section("Phishing URLs", "url", PHISH_URLS, "Phishing"), section("Legitimate URLs", "url", LEGIT_URLS, "Legitimate"),
       section("Phishing emails", "email", PHISH_EMAILS, "Phishing"), section("Legitimate emails", "email", LEGIT_EMAILS, "Legitimate")]
print("\n== SUMMARY ==")
for (ok, n), t in zip(res, ["phishing URLs caught", "legitimate URLs passed", "phishing emails caught", "legitimate emails passed"]):
    print(f"  {t:26s} {ok}/{n}  ({ok/n:.0%})")
print("\nNote: hand-picked cases, not a statistical accuracy measure. Use evaluate.py for dataset metrics.")
