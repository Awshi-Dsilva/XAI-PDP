# train_model.py
# Model training script for XAI-PDP
# Run this once: python train_model.py
# Trains 4 models, selects the best, saves to model/ folder

import os
import time
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import joblib
import shap

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score,
    confusion_matrix,
    f1_score
)

from features import extract_url_features, extract_email_features

os.makedirs("model", exist_ok=True)


# ─── Dataset loading functions ────────────────────────────────────

def load_url_dataset(csv_path):
    """
    Loads url_dataset.csv, extracts features from each raw URL,
    and returns X (features) and y (labels).
    Handles multiple CSV formats automatically.
    """
    print(f"\n  Loading URL dataset: {csv_path}")

    try:
        df = pd.read_csv(csv_path, encoding='utf-8')
    except UnicodeDecodeError:
        df = pd.read_csv(csv_path, encoding='latin-1')

    print(f"  Rows: {len(df):,}  |  Columns: {list(df.columns)}")

    # ── Auto-detect URL column ──────────────────────────────
    url_col = None
    for col in df.columns:
        if col.strip().lower() in ['url', 'urls', 'domain', 'website', 'link', 'address']:
            url_col = col
            break
    if url_col is None:
        str_cols = df.select_dtypes(include='object').columns.tolist()
        if str_cols:
            url_col = max(str_cols, key=lambda c: df[c].astype(str).str.len().mean())
    print(f"  URL column detected: '{url_col}'")

    # ── Auto-detect label column ────────────────────────────
    label_col = None
    for col in df.columns:
        if col.strip().lower() in ['label', 'labels', 'type', 'class', 'target',
                                   'result', 'status', 'category', 'tag']:
            label_col = col
            break
    if label_col is None:
        label_col = df.columns[-1]
    print(f"  Label column detected: '{label_col}'")
    print(f"  Label values found: {df[label_col].unique()[:6]}")

    # ── Convert labels to 0/1 ───────────────────────────────
    def convert_label(v):
        if isinstance(v, (int, float)):
            return int(v)
        s = str(v).strip().lower()
        if s in ['phishing', 'spam', 'malicious', 'bad', '1', 'defacement', 'malware']:
            return 1
        return 0

    # ── Extract features from each URL ─────────────────────
    print(f"  Extracting features from {len(df):,} URLs...")
    rows, labels = [], []
    skipped = 0

    for idx, row in df.iterrows():
        try:
            url   = str(row[url_col]).strip()
            label = convert_label(row[label_col])
            if len(url) < 3 or url in ['nan', 'None', '']:
                skipped += 1
                continue
            feats = extract_url_features(url)
            rows.append(list(feats.values()))
            labels.append(label)
        except Exception:
            skipped += 1
            continue

    feature_names = list(extract_url_features("http://example.com").keys())
    X = pd.DataFrame(rows, columns=feature_names)
    y = pd.Series(labels, name='label')

    print(f"  Extracted: {len(X):,} rows  |  Skipped: {skipped}")
    phish_pct = y.mean() * 100
    print(f"  Phishing: {y.sum():,} ({phish_pct:.1f}%)  "
          f"Legitimate: {(~y.astype(bool)).sum():,} ({100-phish_pct:.1f}%)")

    return X, y


def load_email_dataset(csv_path):
    """
    Loads email_dataset.csv, extracts features from each raw email text,
    and returns X (features) and y (labels).
    """
    print(f"\n  Loading Email dataset: {csv_path}")

    try:
        df = pd.read_csv(csv_path, encoding='utf-8')
    except UnicodeDecodeError:
        df = pd.read_csv(csv_path, encoding='latin-1')

    df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
    print(f"  Rows: {len(df):,}  |  Columns: {list(df.columns)}")

    # ── Auto-detect text column ─────────────────────────────
    text_col = None
    for col in df.columns:
        if col.strip().lower() in ['v2', 'text', 'message', 'body',
                                   'email', 'content', 'msg', 'sms']:
            text_col = col
            break
    if text_col is None:
        str_cols = df.select_dtypes(include='object').columns.tolist()
        if str_cols:
            text_col = max(str_cols, key=lambda c: df[c].astype(str).str.len().mean())
    print(f"  Text column detected: '{text_col}'")
    _before = len(df)
    df = df.drop_duplicates(subset=text_col)
    print(f"  Removed {_before - len(df):,} duplicate emails")

    # ── Auto-detect label column ────────────────────────────
    label_col = None
    for col in df.columns:
        if col.strip().lower() in ['v1', 'label', 'labels', 'class',
                                   'spam', 'type', 'target', 'category']:
            label_col = col
            break
    if label_col is None:
        remaining = [c for c in df.columns if c != text_col]
        label_col = remaining[0] if remaining else df.columns[0]
    print(f"  Label column detected: '{label_col}'")
    print(f"  Label values found: {df[label_col].unique()[:6]}")

    # ── Convert labels to 0/1 ───────────────────────────────
    def convert_label(v):
        if isinstance(v, (int, float)):
            return int(v)
        s = str(v).strip().lower()
        if s in ['spam', 'phishing', 'ham_bad', 'malicious', 'bad',
                 '1', 'junk', 'scam', 'fraud']:
            return 1
        return 0

    # ── Extract features from each email ────────────────────
    print(f"  Extracting features from {len(df):,} emails...")
    rows, labels = [], []
    skipped = 0

    for idx, row in df.iterrows():
        try:
            text  = str(row[text_col]).strip()
            label = convert_label(row[label_col])
            if len(text) < 5 or text in ['nan', 'None', '']:
                skipped += 1
                continue
            feats = extract_email_features(text)
            rows.append(list(feats.values()))
            labels.append(label)
        except Exception:
            skipped += 1
            continue

    feature_names = list(extract_email_features("hello world").keys())
    X = pd.DataFrame(rows, columns=feature_names)
    y = pd.Series(labels, name='label')

    print(f"  Extracted: {len(X):,} rows  |  Skipped: {skipped}")
    spam_pct = y.mean() * 100
    print(f"  Spam/Phishing: {y.sum():,} ({spam_pct:.1f}%)  "
          f"Legitimate: {(~y.astype(bool)).sum():,} ({100-spam_pct:.1f}%)")

    return X, y


# ─── SHAP explainer selector ──────────────────────────────────────

def get_explainer(model, X_train_sample):
    """
    Returns the correct SHAP explainer type based on which
    of the 4 candidate models was selected as best.
    TreeExplainer  — Random Forest (fast, exact)
    LinearExplainer — Logistic Regression (fast, exact)
    KernelExplainer — SVM / Naive Bayes (slower but universal)
    """
    model_type = type(model).__name__

    if model_type in ["RandomForestClassifier", "DecisionTreeClassifier",
                      "ExtraTreesClassifier", "GradientBoostingClassifier"]:
        print(f"  Using TreeExplainer for {model_type}")
        return shap.TreeExplainer(model)

    elif model_type == "LogisticRegression":
        print(f"  Using LinearExplainer for {model_type}")
        return shap.LinearExplainer(model, X_train_sample)

    else:
        # SVM and Naive Bayes — use KernelExplainer with 100 background samples
        print(f"  Using KernelExplainer for {model_type} (this may take a few minutes...)")
        background = shap.sample(X_train_sample, 100)
        return shap.KernelExplainer(model.predict_proba, background)


# ─── 4-model comparison and selection ────────────────────────────

def train_and_save(X, y, model_path, explainer_path, model_name):
    """
    Trains 4 candidate models on identical data, compares them,
    selects the best by F1-Score, builds the correct SHAP explainer,
    and saves both model and explainer to disk.
    """
    print(f"\n{'='*60}")
    print(f"  TRAINING 4 CANDIDATE MODELS — {model_name}")
    print(f"{'='*60}")
    print(f"  Features: {X.shape[1]}  |  Total samples: {len(X):,}")

    # ── Train/test split with stratification ────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )
    print(f"  Training set: {len(X_train):,}  |  Test set: {len(X_test):,}\n")

    # ── Define all 4 candidate models ───────────────────────
    candidates = {
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1
        ),
        "Logistic Regression": LogisticRegression(
            class_weight='balanced',
            max_iter=1000,
            random_state=42
        ),
        "Naive Bayes": GaussianNB(),
        "SVM": SVC(
           kernel='linear',
           class_weight='balanced',
           probability=True,
           random_state=42,
           max_iter=1000
        ),
    }

    results = []
    trained_models = {}

    # ── Train and evaluate each model ───────────────────────
    for name, model in candidates.items():
        print(f"  Training {name}...")
        t0 = time.time()
        model.fit(X_train, y_train)
        elapsed = round(time.time() - t0, 1)

        y_pred  = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        acc  = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec  = recall_score(y_test, y_pred, zero_division=0)
        f1   = f1_score(y_test, y_pred, zero_division=0)
        auc  = roc_auc_score(y_test, y_proba)

        results.append({
            "Model":     name,
            "Accuracy":  round(acc,  4),
            "Precision": round(prec, 4),
            "Recall":    round(rec,  4),
            "F1-Score":  round(f1,   4),
            "ROC-AUC":   round(auc,  4),
        })
        trained_models[name] = model
        print(f"    Done in {elapsed}s — Accuracy={acc:.4f}  "
              f"Precision={prec:.4f}  Recall={rec:.4f}  "
              f"F1={f1:.4f}  ROC-AUC={auc:.4f}\n")

    # ── Print comparison table ───────────────────────────────
    comparison_df = pd.DataFrame(results).sort_values("F1-Score", ascending=False)
    print(f"\n  {'='*55}")
    print(f"  {model_name} — MODEL COMPARISON TABLE (sorted by F1-Score)")
    print(f"  {'='*55}")
    print(comparison_df.to_string(index=False))
    print(f"  {'='*55}\n")

    # ── Select best model ────────────────────────────────────
    best_name  = comparison_df.iloc[0]["Model"]
    best_model = trained_models[best_name]
    print(f"  >>> BEST MODEL SELECTED: {best_name} <<<")
    print(f"  >>> F1-Score: {comparison_df.iloc[0]['F1-Score']} | "
          f"ROC-AUC: {comparison_df.iloc[0]['ROC-AUC']} <<<\n")

    # ── Full evaluation of best model ───────────────────────
    y_pred  = best_model.predict(X_test)
    y_proba = best_model.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred)

    print(f"  ── Full Evaluation of Best Model ({best_name}) ──")
    print(f"  Accuracy : {accuracy_score(y_test, y_pred):.4f}")
    print(f"  F1 Score : {f1_score(y_test, y_pred):.4f}")
    print(f"  ROC-AUC  : {roc_auc_score(y_test, y_proba):.4f}")
    print(f"\n  Confusion Matrix:")
    print(f"    True Negatives  (correct legitimate): {cm[0,0]:>6,}")
    print(f"    False Positives (wrong — said phishing): {cm[0,1]:>4,}")
    print(f"    False Negatives (missed phishing):    {cm[1,0]:>6,}")
    print(f"    True Positives  (correct phishing):   {cm[1,1]:>6,}")
    print(f"\n  Classification Report:")
    print(classification_report(y_test, y_pred,
          target_names=["Legitimate", "Phishing"], digits=4))

    # ── Save comparison table to CSV ─────────────────────────
    csv_path = model_path.replace(".pkl", "_comparison.csv")
    comparison_df.to_csv(csv_path, index=False)
    print(f"  Comparison table saved → {csv_path}")

    # ── Save best model ──────────────────────────────────────
    joblib.dump(best_model, model_path)
    print(f"  Best model saved → {model_path}")

    # ── Build correct SHAP explainer ─────────────────────────
    explainer = get_explainer(best_model, X_train)
    joblib.dump(explainer, explainer_path)
    print(f"  Explainer saved → {explainer_path}")

    return best_model, explainer, best_name, comparison_df


# ─── Main execution ───────────────────────────────────────────────

if __name__ == "__main__":
    print("\n" + "="*60)
    print("  XAI-PDP — 4-Model Comparison Training")
    print("  Models: Random Forest | Logistic Regression |")
    print("          Naive Bayes   | SVM")
    print("="*60)

    total_start = time.time()

    # ── Train URL phishing model ────────────────────────────
    try:
        X_url, y_url = load_url_dataset("data/url_dataset.csv")
        url_model, url_explainer, url_best_name, url_comparison = train_and_save(
            X_url, y_url,
            model_path     = "model/url_model.pkl",
            explainer_path = "model/url_explainer.pkl",
            model_name     = "URL Phishing Detector"
        )
    except FileNotFoundError:
        print("\n  ERROR: data/url_dataset.csv not found!")
        raise

    # ── Train Email phishing model ──────────────────────────
    try:
        X_email, y_email = load_email_dataset("data/email_dataset.csv")
        email_model, email_explainer, email_best_name, email_comparison = train_and_save(
            X_email, y_email,
            model_path     = "model/email_model.pkl",
            explainer_path = "model/email_explainer.pkl",
            model_name     = "Email Phishing Detector"
        )
    except FileNotFoundError:
        print("\n  ERROR: data/email_dataset.csv not found!")
        raise

    # ── Final summary ────────────────────────────────────────
    total_elapsed = round(time.time() - total_start, 1)
    print(f"\n{'='*60}")
    print(f"  ALL TRAINING COMPLETE in {total_elapsed} seconds")
    print(f"\n  Best URL model:   {url_best_name}")
    print(f"  Best Email model: {email_best_name}")
    print(f"\n  Files saved in model/:")
    print(f"    url_model.pkl              — Best URL model")
    print(f"    url_model_comparison.csv   — URL comparison table")
    print(f"    url_explainer.pkl          — URL SHAP explainer")
    print(f"    email_model.pkl            — Best Email model")
    print(f"    email_model_comparison.csv — Email comparison table")
    print(f"    email_explainer.pkl        — Email SHAP explainer")
    print(f"\n  Next step: python app.py")
    print(f"{'='*60}\n")
