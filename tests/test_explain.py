# tests/test_explain.py
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from explain import compute_risk_score, get_awareness_tips

def test_risk_score_very_high():
    risk = compute_risk_score(0.95)
    assert risk["label"] == "Very High Risk"
    assert risk["score"] == 95

def test_risk_score_very_low():
    risk = compute_risk_score(0.05)
    assert risk["label"] == "Very Low Risk"
    assert risk["score"] == 5

def test_risk_score_boundary_80():
    risk = compute_risk_score(0.80)
    assert risk["score"] == 80
    assert risk["label"] == "Very High Risk"

def test_risk_score_moderate():
    assert compute_risk_score(0.50)["label"] == "Moderate Risk"

def test_awareness_tips_url_returns_list():
    tips = get_awareness_tips("url")
    assert isinstance(tips, list) and len(tips) > 0

def test_awareness_tips_email_returns_list():
    tips = get_awareness_tips("email")
    assert isinstance(tips, list) and len(tips) > 0