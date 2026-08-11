# app.py
# Flask web application — main entry point for XAI-PDP
# Run with: python app.py

import logging
import logging.handlers
import time

from flask import Flask, render_template, request, session, redirect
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
    input_text = sanitise_input(raw_input)
    t_start = time.time()

    log.info(f"New request — input_type: {input_type} | length: {len(input_text)} chars")

    # ── Step 1: Validate and extract features ────────────────
    try:
        features = extract_features(input_text, input_type)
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
        result_label = "Phishing" if prediction == 1 else "Legitimate"
        confidence = round(max(probabilities) * 100, 1)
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
    )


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