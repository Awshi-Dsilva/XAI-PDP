# train_model.py
# Model training script for XAI-PDP
# Run this once: python train_model.py
# Produces 4 files in model/ folder

import os
import time
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import joblib
import shap

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import (
    classification_report,
    accuracy_score,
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
        # Use the column with longest average string length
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
        label_col = df.columns[-1]  # fallback: last column
    print(f"  Label column detected: '{label_col}'")
    print(f"  Label values found: {df[label_col].unique()[:6]}")

    # ── Convert labels to 0/1 ───────────────────────────────
    def convert_label(v):
        if isinstance(v, (int, float)):
            return int(v)
        s = str(v).strip().lower()
        if s in ['phishing', 'spam', 'malicious', 'bad', '1', 'defacement', 'malware']:
            return 1
        return 0  # legitimate, benign, ham, good, 0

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
    Handles multiple CSV formats automatically including SMS Spam format.
    """
    print(f"\n  Loading Email dataset: {csv_path}")

    try:
        df = pd.read_csv(csv_path, encoding='utf-8')
    except UnicodeDecodeError:
        df = pd.read_csv(csv_path, encoding='latin-1')

    # Remove unnamed columns (common in exported CSVs)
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
        return 0  # ham, legitimate, good, 0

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


# ─── Core training function ───────────────────────────────────────

def train_and_save(X, y, model_path, explainer_path, model_name):
    """
    Trains a RandomForest, evaluates it, builds SHAP explainer,
    and saves both to disk.
    """
    print(f"\n{'='*55}")
    print(f"  Training: {model_name}")
    print(f"{'='*55}")
    print(f"  Features: {X.shape[1]}  |  Total samples: {len(X):,}")

    # ── Train/test split with stratification ────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )
    print(f"  Training set: {len(X_train):,}  |  Test set: {len(X_test):,}")

    # ── Train RandomForest ──────────────────────────────────
    print(f"\n  Training RandomForest (100 trees)...")
    t0 = time.time()

    model = RandomForestClassifier(
    n_estimators      = 100,
    max_depth         = 15,
    min_samples_split = 5,
    min_samples_leaf  = 2,
    random_state      = 42,
    n_jobs            = -1,     # use all CPU cores
    class_weight      = 'balanced'
)
    model.fit(X_train, y_train)

    elapsed = round(time.time() - t0, 1)
    print(f"  Training complete in {elapsed} seconds")

    # ── Evaluation metrics ──────────────────────────────────
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    f1  = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)
    cm  = confusion_matrix(y_test, y_pred)

    print(f"\n  ── Test Set Results ──────────────────────")
    print(f"  Accuracy : {acc:.4f}  ({acc * 100:.2f}%)")
    print(f"  F1 Score : {f1:.4f}")
    print(f"  ROC-AUC  : {auc:.4f}")
    print(f"\n  Confusion Matrix:")
    print(f"    True Negatives  (correct legitimate): {cm[0,0]:>6,}")
    print(f"    False Positives (wrong — said phishing): {cm[0,1]:>4,}")
    print(f"    False Negatives (missed phishing):    {cm[1,0]:>6,}")
    print(f"    True Positives  (correct phishing):   {cm[1,1]:>6,}")
    print(f"\n  Classification Report:")
    print(classification_report(y_test, y_pred,
          target_names=["Legitimate", "Phishing"], digits=4))

    # ── 5-fold cross-validation ─────────────────────────────
    print(f"  Running 5-fold cross-validation...")
    cv      = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_f1   = cross_val_score(model, X, y, cv=cv, scoring='f1',       n_jobs=-1)
    cv_acc  = cross_val_score(model, X, y, cv=cv, scoring='accuracy', n_jobs=-1)
    print(f"  CV F1 Score : {cv_f1.mean():.4f}  (+/- {cv_f1.std():.4f})")
    print(f"  CV Accuracy : {cv_acc.mean():.4f}  (+/- {cv_acc.std():.4f})")

    # ── Top 5 feature importances ───────────────────────────
    importances = pd.Series(model.feature_importances_, index=X.columns)
    top5        = importances.nlargest(5)
    print(f"\n  Top 5 most important features:")
    for feat, score in top5.items():
        bar = '█' * int(score * 60)
        print(f"    {feat:<22}  {bar}  {score:.4f}")

    # ── Save trained model ──────────────────────────────────
    joblib.dump(model, model_path)
    print(f"\n  Model saved → {model_path}")

    # ── Build and save SHAP TreeExplainer ───────────────────
    print(f"  Building SHAP TreeExplainer...")
    explainer = shap.TreeExplainer(model)
    joblib.dump(explainer, explainer_path)
    print(f"  Explainer saved → {explainer_path}")

    return model, explainer


# ─── Main execution ───────────────────────────────────────────────

if __name__ == "__main__":
    print("\n" + "="*55)
    print("  XAI-PDP — Model Training")
    print("  Training URL model and Email model")
    print("="*55)

    total_start = time.time()

    # ── Train URL phishing model ────────────────────────────
    try:
        X_url, y_url = load_url_dataset("data/url_dataset.csv")
        url_model, url_explainer = train_and_save(
            X_url, y_url,
            model_path     = "model/url_model.pkl",
            explainer_path = "model/url_explainer.pkl",
            model_name     = "URL Phishing Detector"
        )
    except FileNotFoundError:
        print("\n  ERROR: data/url_dataset.csv not found!")
        print("  Download it from Kaggle and place in the data/ folder.")
        raise

    # ── Train Email phishing model ──────────────────────────
    try:
        X_email, y_email = load_email_dataset("data/email_dataset.csv")
        email_model, email_explainer = train_and_save(
            X_email, y_email,
            model_path     = "model/email_model.pkl",
            explainer_path = "model/email_explainer.pkl",
            model_name     = "Email Phishing Detector"
        )
    except FileNotFoundError:
        print("\n  ERROR: data/email_dataset.csv not found!")
        print("  Download it from Kaggle and place in the data/ folder.")
        raise

    # ── Summary ─────────────────────────────────────────────
    total_elapsed = round(time.time() - total_start, 1)
    print(f"\n{'='*55}")
    print(f"  All training complete in {total_elapsed} seconds")
    print(f"\n  Files saved in model/:")
    print(f"    url_model.pkl        — URL RandomForest")
    print(f"    url_explainer.pkl    — URL SHAP explainer")
    print(f"    email_model.pkl      — Email RandomForest")
    print(f"    email_explainer.pkl  — Email SHAP explainer")
    print(f"\n  Next step: python app.py")
    print(f"{'='*55}\n")