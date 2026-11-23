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
DEBUG      = os.environ.get("XAI_DEBUG", "False") == "True"
HOST       = "127.0.0.1"
PORT       = 5000
WTF_CSRF_TIME_LIMIT = 3600  # CSRF tokens valid for 1 hour instead of default ~30 min

# ── SHAP settings ──────────────────────────────────────
SHAP_TOP_N = 3
# ── User roles ─────────────────────────────────────────
from werkzeug.security import generate_password_hash

ADMIN_USERNAME = os.environ.get("XAI_ADMIN_USERNAME", "admin")
_admin_pw = os.environ.get("XAI_ADMIN_PASSWORD")
if not _admin_pw:
    _admin_pw = secrets.token_urlsafe(9)
    print(f"[XAI-PDP] XAI_ADMIN_PASSWORD is not set. Temporary admin password for this run: {_admin_pw}")
_user_pw = os.environ.get("XAI_USER_PASSWORD") or secrets.token_urlsafe(12)
ADMIN_PASSWORD_HASH = generate_password_hash(_admin_pw)
USER_PASSWORD_HASH  = generate_password_hash(_user_pw)


# ── Session and request security ───────────────────────
SESSION_COOKIE_HTTPONLY    = True
SESSION_COOKIE_SAMESITE    = "Lax"
PERMANENT_SESSION_LIFETIME = 1800
MAX_CONTENT_LENGTH         = 400 * 1024              # raw emails with headers/attachments can be large