# evaluation/evaluate.py
# Generates all evaluation plots for the XAI-PDP project report
# Run after training: python evaluation/evaluate.py

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import joblib
import shap
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving files
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_curve,
    roc_auc_score,
    accuracy_score,
    f1_score
)
from sklearn.model_selection import train_test_split

from features import extract_url_features, extract_email_features

PLOTS_DIR = os.path.join(os.path.dirname(__file__), "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

# Use a clean plot style
plt.rcParams.update({
    'font.family':  'DejaVu Sans',
    'font.size':    11,
    'axes.spines.top':   False,
    'axes.spines.right': False,
})


def load_url_data():
    """Re-load and extract URL features for evaluation."""
    try:
        df = pd.read_csv("data/url_dataset.csv", encoding='latin-1')
    except UnicodeDecodeError:
        df = pd.read_csv("data/url_dataset.csv")

    url_col = None
    for c in df.columns:
        if c.lower() in ['url','urls','domain','link','website']:
            url_col = c; break
    if url_col is None:
        url_col = df.select_dtypes('object').columns[0]

    lbl_col = None
    for c in df.columns:
        if c.lower() in ['label','labels','type','class','target','result']:
            lbl_col = c; break
    if lbl_col is None:
        lbl_col = df.columns[-1]

    def cvt(v):
        s = str(v).strip().lower()
        return 1 if s in ['phishing','spam','malicious','bad','1'] else 0

    rows, labels = [], []
    for _, row in df.iterrows():
        try:
            feats = extract_url_features(str(row[url_col]))
            rows.append(list(feats.values()))
            labels.append(cvt(row[lbl_col]))
        except: pass

    cols = list(extract_url_features("http://x.com").keys())
    return pd.DataFrame(rows, columns=cols), pd.Series(labels)


def load_email_data():
    """Re-load and extract email features for evaluation."""
    try:
        df = pd.read_csv("data/email_dataset.csv", encoding='latin-1')
    except UnicodeDecodeError:
        df = pd.read_csv("data/email_dataset.csv")
    df = df.loc[:, ~df.columns.str.contains('^Unnamed')]

    txt_col = None
    for c in df.columns:
        if c.lower() in ['v2','text','message','body','email','content','sms','msg']:
            txt_col = c; break
    if txt_col is None:
        txt_col = max(df.select_dtypes('object').columns,
                      key=lambda c: df[c].astype(str).str.len().mean())

    lbl_col = None
    for c in df.columns:
        if c.lower() in ['v1','label','class','spam','type','target','category']:
            lbl_col = c; break
    if lbl_col is None:
        lbl_col = [c for c in df.columns if c != txt_col][0]

    def cvt(v):
        s = str(v).strip().lower()
        return 1 if s in ['spam','phishing','1','malicious','junk','bad'] else 0

    rows, labels = [], []
    for _, row in df.iterrows():
        try:
            feats = extract_email_features(str(row[txt_col]))
            rows.append(list(feats.values()))
            labels.append(cvt(row[lbl_col]))
        except: pass

    cols = list(extract_email_features("hello").keys())
    return pd.DataFrame(rows, columns=cols), pd.Series(labels)


def plot_confusion_matrix(cm, title, save_path, classes=("Legitimate","Phishing")):
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=classes, yticklabels=classes,
        linewidths=0.5, ax=ax, cbar_kws={'shrink': 0.8}
    )
    ax.set_title(title, fontsize=13, fontweight='bold', pad=14)
    ax.set_ylabel('True label',      fontsize=11)
    ax.set_xlabel('Predicted label', fontsize=11)
    total = cm.sum()
    for i in range(2):
        for j in range(2):
            pct = cm[i,j] / total * 100
            ax.text(j + 0.5, i + 0.75, f"({pct:.1f}%)",
                    ha='center', va='center', fontsize=9, color='gray')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


def plot_roc_curve(fpr, tpr, auc_score, title, save_path):
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, color='#1a73e8', lw=2.5,
            label=f'ROC curve (AUC = {auc_score:.4f})')
    ax.plot([0,1], [0,1], color='#9ca3af', linestyle='--', lw=1.5,
            label='Random classifier')
    ax.fill_between(fpr, tpr, alpha=0.08, color='#1a73e8')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.02])
    ax.set_xlabel('False Positive Rate', fontsize=11)
    ax.set_ylabel('True Positive Rate',  fontsize=11)
    ax.set_title(title, fontsize=13, fontweight='bold', pad=14)
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


def plot_shap_importance(model, X_sample, feature_names, title, save_path):
    explainer   = shap.TreeExplainer(model)
    # Fix: use numpy array for SHAP compatibility
    input_array = np.array(X_sample, dtype=np.float64)
    shap_values = explainer.shap_values(input_array)

    # Handle different SHAP output formats
    if isinstance(shap_values, list):
        vals = np.array(shap_values[1])
    else:
        vals = np.array(shap_values)

    # Make sure vals is 2D (samples x features)
    if vals.ndim == 3:
        vals = vals[:, :, 1]

    # Calculate mean absolute SHAP per feature
    mean_abs = np.abs(vals).mean(axis=0)

    # Make sure mean_abs is 1D
    if mean_abs.ndim > 1:
        mean_abs = mean_abs.flatten()

    importance = pd.Series(
        mean_abs[:len(feature_names)],
        index=feature_names
    ).sort_values(ascending=True)

    fig, ax = plt.subplots(
        figsize=(7, max(4, len(feature_names) * 0.36))
    )
    colours = [
        '#1a73e8' if v > importance.mean() else '#93b8f5'
        for v in importance.values
    ]
    bars = ax.barh(
        importance.index,
        importance.values,
        color=colours,
        height=0.65,
        edgecolor='white'
    )
    ax.set_xlabel('Mean |SHAP value|', fontsize=11)
    ax.set_title(title, fontsize=13, fontweight='bold', pad=14)
    ax.grid(axis='x', alpha=0.25)
    for bar, val in zip(bars, importance.values):
        ax.text(
            val + importance.max() * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f'{val:.4f}', va='center', fontsize=9, color='#374151'
        )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


def evaluate_model(name, short, model_path, data_loader):
    print(f"\n{'='*55}")
    print(f"  Evaluating: {name}")
    print(f"{'='*55}")

    model = joblib.load(model_path)
    X, y  = data_loader()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    f1  = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)
    cm  = confusion_matrix(y_test, y_pred)
    fpr, tpr, _ = roc_curve(y_test, y_proba)

    print(f"\n  Accuracy : {acc:.4f}  ({acc*100:.2f}%)")
    print(f"  F1 Score : {f1:.4f}")
    print(f"  ROC-AUC  : {auc:.4f}")
    print(f"\n  Classification Report:")
    print(classification_report(y_test, y_pred,
          target_names=["Legitimate", "Phishing"], digits=4))

    print(f"\n  Generating plots...")

    plot_confusion_matrix(
        cm, f"Confusion Matrix — {name}",
        os.path.join(PLOTS_DIR, f"confusion_matrix_{short}.png")
    )
    plot_roc_curve(
        fpr, tpr, auc, f"ROC Curve — {name}",
        os.path.join(PLOTS_DIR, f"roc_curve_{short}.png")
    )
    sample = X_test.sample(min(300, len(X_test)), random_state=42)
    plot_shap_importance(
        model, sample, list(X.columns),
        f"SHAP Feature Importance — {name}",
        os.path.join(PLOTS_DIR, f"shap_summary_{short}.png")
    )

    return {"name": name, "acc": acc, "f1": f1, "auc": auc}


if __name__ == "__main__":
    print("\n" + "="*55)
    print("  XAI-PDP — Model Evaluation")
    print("="*55)

    results = []
    results.append(evaluate_model(
        "URL Phishing Detector", "url",
        "model/url_model.pkl", load_url_data
    ))
    results.append(evaluate_model(
        "Email Phishing Detector", "email",
        "model/email_model.pkl", load_email_data
    ))

    print(f"\n{'='*55}")
    print(f"  SUMMARY")
    print(f"{'='*55}")
    print(f"  {'Model':<30} {'Accuracy':>9} {'F1':>8} {'AUC':>8}")
    print(f"  {'-'*55}")
    for r in results:
        print(f"  {r['name']:<30} {r['acc']:>9.4f} {r['f1']:>8.4f} {r['auc']:>8.4f}")
    print(f"\n  Plots saved to: {PLOTS_DIR}")
    print(f"  Files: confusion_matrix_url.png, roc_curve_url.png,")
    print(f"         shap_summary_url.png, confusion_matrix_email.png,")
    print(f"         roc_curve_email.png, shap_summary_email.png")
    print(f"{'='*55}\n")