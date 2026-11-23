# app.py
# Flask web application — main entry point for XAI-PDP
# Run with: python app.py

import logging
import logging.handlers
import time

from flask import Response, jsonify, Flask, render_template, request, session, redirect
from flask_wtf.csrf import CSRFProtect
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
import joblib


from features import extract_features
from explain import (
    get_top_shap_features,
    get_human_explanations,
    get_awareness_tips,
    compute_risk_score
)
from werkzeug.security import check_password_hash
from config import (
    URL_MODEL_PATH, EMAIL_MODEL_PATH,
    URL_EXPLAINER_PATH, EMAIL_EXPLAINER_PATH,
    SECRET_KEY, DEBUG, HOST, PORT,
    ADMIN_USERNAME, ADMIN_PASSWORD_HASH, USER_PASSWORD_HASH,
    SESSION_COOKIE_HTTPONLY, SESSION_COOKIE_SAMESITE,
    PERMANENT_SESSION_LIFETIME, MAX_CONTENT_LENGTH
)
from utils.decision import apply_rules, split_findings, uncertainty_note, blocklist_domains
from utils.email_forensics import email_body_for_model
from utils.helpers import sanitise_input, log_prediction


# ─── Logging setup ────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger(__name__)

file_handler = logging.handlers.RotatingFileHandler(
    "xai_pdp.log", maxBytes=1_000_000, backupCount=2
)
file_handler.setFormatter(logging.Formatter(
    "%(asctime)s [%(levelname)s] %(message)s"
))
log.addHandler(file_handler)


# ─── Flask app initialisation ────────────────────────────────────
app = Flask(__name__)
app.secret_key = SECRET_KEY
app.config["SESSION_COOKIE_HTTPONLY"]    = SESSION_COOKIE_HTTPONLY
app.config["SESSION_COOKIE_SAMESITE"]    = SESSION_COOKIE_SAMESITE
app.config["PERMANENT_SESSION_LIFETIME"] = PERMANENT_SESSION_LIFETIME
app.config["MAX_CONTENT_LENGTH"]         = MAX_CONTENT_LENGTH
app.config["WTF_CSRF_TIME_LIMIT"] = 3600
csrf = CSRFProtect(app)
limiter = Limiter(get_remote_address, app=app, default_limits=["200 per day", "50 per hour"])


# ── Security headers on every response ──────────────────
@app.after_request
def set_security_headers(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "SAMEORIGIN"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return response


# ─── Load all 4 models at startup ────────────────────────────────
log.info("Loading models from disk...")
try:
    url_model = joblib.load(URL_MODEL_PATH)
    email_model = joblib.load(EMAIL_MODEL_PATH)
    url_explainer = joblib.load(URL_EXPLAINER_PATH)
    email_explainer = joblib.load(EMAIL_EXPLAINER_PATH)
    log.info("All 4 model files loaded successfully.")
    import database
    database.init_db()
except FileNotFoundError as e:
    log.error(f"Model file not found: {e}")
    log.error("You must run  python train_model.py  before starting the app.")
    raise


# ─── Routes ──────────────────────────────────────────────────────

@app.route("/")
def home():
    """Render the home page with the input form."""
    checks_done = session.get("checks_done", 0)
    return render_template("index.html", checks_done=checks_done)

@app.route("/predict", methods=["POST"])
@limiter.limit("20 per minute")
def predict():
    """
    Main prediction endpoint.
    Receives URL or email text from the form, runs the full pipeline,
    and returns the result page.
    """
    input_type = request.form.get("input_type", "url").strip().lower()
    raw_input = request.form.get("input_text", "").strip()
    input_text = sanitise_input(raw_input, max_length=200000 if input_type == "email" else 10000)
    t_start = time.time()

    log.info(f"New request — input_type: {input_type} | length: {len(input_text)} chars")

    # ── Step 1: Validate and extract features ────────────────
    try:
        model_text = email_body_for_model(input_text) if input_type == "email" else input_text
        features = extract_features(model_text, input_type)
    except ValueError as validation_error:
        log.warning(f"Validation failed: {validation_error}")
        return render_template(
            "index.html",
            error=str(validation_error),
            checks_done=session.get("checks_done", 0)
        )

    # ── Step 2–7: Model, SHAP, risk score, history ────────────
    try:
        model = url_model if input_type == "url" else email_model
        explainer = url_explainer if input_type == "url" else email_explainer

        feature_values = list(features.values())
        prediction = model.predict([feature_values])[0]
        probabilities = model.predict_proba([feature_values])[0]
        phishing_prob = float(probabilities[1])
        model_prob = phishing_prob
        phishing_prob, rule_notes = apply_rules(input_type, input_text, features, phishing_prob)
        if phishing_prob != model_prob:          # a rule changed the probability -> update the verdict
            prediction = 1 if phishing_prob > 0.5 else 0
        result_label = "Phishing" if prediction == 1 else "Legitimate"
        confidence = round(max(phishing_prob, 1 - phishing_prob) * 100, 1)
        _unc = uncertainty_note(model_prob, phishing_prob)
        if _unc:
            rule_notes = rule_notes + [_unc]
        rule_facts, rule_judgements = split_findings(rule_notes)
        risk = compute_risk_score(phishing_prob)

        top_features, shap_scores, shap_pcts = get_top_shap_features(
            features, explainer, n_top=3
        )
        is_phishing = (prediction == 1)
        explanations = get_human_explanations(
        top_features, shap_scores, shap_pcts, input_type, features, is_phishing
        )
        tips = get_awareness_tips(input_type)

        session["checks_done"] = session.get("checks_done", 0) + 1

        input_type_label = "URL" if input_type == "url" else "Email"
        display_input = input_text[:80] + "..." if len(input_text) > 80 else input_text

        database.save_prediction(
            input_type, display_input, result_label,
            confidence, risk["score"], top_features[0] if top_features else ""
        )


        # Save to admin history
        history = session.get("prediction_history", [])
        history.append({
            "time": time.strftime("%H:%M:%S"),
            "type": input_type_label,
            "input": display_input,
            "result": result_label,
            "confidence": confidence,
        })
        session["prediction_history"] = history[-50:]

        elapsed_ms = round((time.time() - t_start) * 1000, 1)
        log_prediction(input_type, result_label, confidence, elapsed_ms)
        log.info(f"Result: {result_label} | Confidence: {confidence}% | {elapsed_ms}ms")

    except Exception as e:
        log.error(f"Prediction pipeline failed: {e}")
        return render_template(
            "index.html",
            error="Something went wrong while analysing this input. Please try again.",
            checks_done=session.get("checks_done", 0)
        )

    return render_template(
        "result.html",
        result=result_label,
        confidence=confidence,
        risk=risk,
        input_type=input_type,
        input_type_label=input_type_label,
        display_input=display_input,
        explanations=explanations,
        tips=tips,
        features=features,
        shap_scores=shap_scores,
        shap_pcts=shap_pcts,
        elapsed_ms=elapsed_ms,
        rule_notes=rule_notes,
        rule_facts=rule_facts,
        rule_judgements=rule_judgements,
        feedback_text=input_text[:3000],
    )


@app.route("/api/check", methods=["POST"])
@csrf.exempt
@limiter.limit("20 per minute")
def api_check():
    """JSON API: POST {"type": "url"|"email", "text": "..."} -> verdict, risk score, reasons."""
    data = request.get_json(silent=True) or {}
    input_type = str(data.get("type", "url")).strip().lower()
    text = sanitise_input(str(data.get("text", "")), max_length=200000 if input_type == "email" else 10000)
    if input_type not in ("url", "email"):
        return jsonify(error="type must be 'url' or 'email'"), 400
    try:
        model_text = email_body_for_model(text) if input_type == "email" else text
        features = extract_features(model_text, input_type)
    except ValueError as err:
        return jsonify(error=str(err)), 400
    model = url_model if input_type == "url" else email_model
    explainer = url_explainer if input_type == "url" else email_explainer
    values = list(features.values())
    model_prob = float(model.predict_proba([values])[0][1])
    prob, notes = apply_rules(input_type, text, features, model_prob)
    top, shap_scores, _ = get_top_shap_features(features, explainer, n_top=3)
    risk = compute_risk_score(prob)
    return jsonify(
        verdict="phishing" if prob > 0.5 else "legitimate",
        phishing_probability=round(prob, 4),
        model_probability=round(model_prob, 4),
        risk_score=risk["score"], risk_label=risk["label"],
        rule_findings=notes,
        verified_facts=split_findings(notes)[0],
        rule_judgements=split_findings(notes)[1],
        uncertain=uncertainty_note(model_prob, prob) is not None,
        top_model_signals=[{"feature": f, "shap": round(shap_scores[f], 4)} for f in top],
        disclaimer="Educational tool - no automated system can guarantee 100% detection.",
    )


@app.route("/feedback", methods=["POST"])
@limiter.limit("10 per minute")
def feedback():
    """Opt-in report that a result was wrong. Goes to a review queue; nothing is trained automatically."""
    input_type = request.form.get("input_type", "").strip().lower()
    user_label = request.form.get("user_label", "").strip().lower()
    model_result = request.form.get("model_result", "").strip()[:20]
    text = sanitise_input(request.form.get("feedback_text", ""))[:3000]
    if input_type not in ("url", "email") or user_label not in ("phishing", "legitimate") or len(text) < 5:
        return render_template("feedback_thanks.html", ok=False), 400
    database.save_feedback(input_type, text, model_result, user_label)
    return render_template("feedback_thanks.html", ok=True)


@app.route("/admin/feedback")
def admin_feedback():
    if session.get("role") != "admin":
        return redirect("/login")
    return render_template("admin_feedback.html", rows=database.get_pending_feedback(50))


@app.route("/admin/feedback/<int:feedback_id>", methods=["POST"])
def admin_feedback_review(feedback_id):
    if session.get("role") != "admin":
        return redirect("/login")
    database.review_feedback(feedback_id, request.form.get("decision", "").strip().lower())
    return redirect("/admin/feedback")


@app.route("/admin/feedback.csv")
def admin_feedback_csv():
    """Human-reviewed reports as text,label CSV (label 1 = phishing) for the next retraining round."""
    if session.get("role") != "admin":
        return redirect("/login")
    import csv, io
    buf = io.StringIO(); w = csv.writer(buf)
    w.writerow(["input_type", "text", "label"])
    for t, x, lab in database.get_reviewed_feedback():
        w.writerow([t, x, lab])
    return Response(buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=reviewed_feedback.csv"})


@app.route("/admin/blocklist.txt")
def admin_blocklist():
    """Hosts that a human reviewer confirmed as phishing, as a plain list for a DNS filter or firewall.
    This app only WARNS; blocking is done by the tool that imports this list."""
    if session.get("role") != "admin":
        return redirect("/login")
    domains = blocklist_domains(database.get_reviewed_feedback())
    body = ("# XAI-PDP blocklist: hosts a human reviewer confirmed as phishing\n"
            "# Review before use and remove anything you do not want blocked.\n"
            + "\n".join(domains) + ("\n" if domains else ""))
    return Response(body, mimetype="text/plain",
                    headers={"Content-Disposition": "attachment; filename=xai_pdp_blocklist.txt"})


@app.route("/about")
def about():
    """Renders the 'How it works' page."""
    return render_template("about.html")


# ─── Login system ────────────────────────────────────────────────

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()
        if username == ADMIN_USERNAME and check_password_hash(ADMIN_PASSWORD_HASH, password):
            session["user"] = "admin"
            session["role"] = "admin"
            return redirect("/admin")
        elif check_password_hash(USER_PASSWORD_HASH, password):
            session["user"] = username or "user"
            session["role"] = "user"
            return redirect("/")
        else:
            return render_template("login.html", error="Incorrect username or password.")
    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect("/login")


@app.route("/admin")
def admin():
    if session.get("role") != "admin":
        return redirect("/login")
    stats = database.get_stats()
    history = database.get_recent_predictions(10)
    return render_template(
        "admin.html",
        total_checks=stats["total"],
        phishing_count=stats["phishing"],
        legit_count=stats["legitimate"],
        active_sessions=1,
        history=history
    )


# ─── Error handlers ─────────────────────────────────────────────

@app.errorhandler(413)
def too_large(e):
    return render_template("too_large.html"), 413


@app.errorhandler(404)
def page_not_found(e):
    return render_template("404.html"), 404


@app.errorhandler(500)
def internal_error(e):
    log.error(f"Internal server error: {e}")
    return render_template("500.html"), 500


# ─── Entry point ──────────────────────────────────────────────────
if __name__ == "__main__":
    log.info(f"Starting XAI-PDP on http://{HOST}:{PORT}")
    app.run(host=HOST, port=PORT, debug=DEBUG)