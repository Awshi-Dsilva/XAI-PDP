# XAI-PDP

Flask/Python web app for detecting phishing emails and URLs with explainable AI outputs to help users understand risk indicators.

## Structure
- `app.py` - routes and main server entry point
- `config.py`, `database.py` - app settings and persistence
- `features.py`, `explain.py`, `train_model.py` - feature extraction, XAI explanations, and training scripts
- `utils/` - decision logic, email forensics helpers, and utilities
- `templates/`, `static/` - HTML templates and stylesheets
- `evaluation/`, `tests/` - evaluation scripts and automated tests

## Running Locally
1. Copy `.env.example` to `.env` and set any required local values.
2. Create a virtual environment and install dependencies from `requirements.txt`.
3. Run `app.py`.

Local databases, logs, `.env`, and raw datasets are excluded via `.gitignore`. Depending on the environment, some trained model or explainer files may need to be present locally or mocked when running tests.
