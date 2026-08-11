# config.py
# Central configuration file for XAI-PDP
# All other files import their paths and settings from here
from dotenv import load_dotenv
load_dotenv()
import os

# ── Model file paths ───────────────────────────────────
URL_MODEL_PATH       = "model/url_model.pkl"
EMAIL_MODEL_PATH     = "model/email_model.pkl"
URL_EXPLAINER_PATH   = "model/url_explainer.pkl"
EMAIL_EXPLAINER_PATH = "model/email_explainer.pkl"

# ── Dataset paths ──────────────────────────────────────
URL_DATASET_PATH     = "data/url_dataset.csv"
EMAIL_DATASET_PATH   = "data/email_dataset.csv"

# ── Flask web application settings ────────────────────
import secrets

SECRET_KEY = os.environ.get("XAI_SECRET_KEY") or secrets.token_hex(32)
DEBUG      = os.environ.get("XAI_DEBUG", "True") == "True"
HOST       = "127.0.0.1"
PORT       = 5000
WTF_CSRF_TIME_LIMIT = 3600  # CSRF tokens valid for 1 hour instead of default ~30 min

# ── SHAP settings ──────────────────────────────────────
SHAP_TOP_N = 3
# ── User roles ─────────────────────────────────────────
from werkzeug.security import generate_password_hash

ADMIN_USERNAME      = "admin"
ADMIN_PASSWORD_HASH = generate_password_hash("xaipdp2025")
USER_PASSWORD_HASH  = generate_password_hash("user2025")

# ── Session and request security ───────────────────────
SESSION_COOKIE_HTTPONLY    = True
SESSION_COOKIE_SAMESITE    = "Lax"
PERMANENT_SESSION_LIFETIME = 1800
MAX_CONTENT_LENGTH         = 20 * 1024