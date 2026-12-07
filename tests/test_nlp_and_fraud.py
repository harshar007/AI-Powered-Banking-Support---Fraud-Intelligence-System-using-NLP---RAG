"""Automated tests for NLP intent/sentiment/risk models and XGBoost fraud scorer."""

from __future__ import annotations

import pytest

from src.fraud_model import FraudRiskScorer
from src.nlp_models import BankingNLPAnalyzer, extract_amount_inr, train_nlp_models


def test_amount_extraction() -> None:
    assert extract_amount_inr("I see a transaction of ₹10,000 I didn't make") == 10000.0
    assert extract_amount_inr("Transferred Rs. 55,500 via UPI") == 55500.0
    assert extract_amount_inr("Loan up to 40 lakh") == 4_000_000.0
    assert extract_amount_inr("How do I reset my password?") is None


def test_nlp_intent_sentiment_and_risk() -> None:
    analyzer = BankingNLPAnalyzer()

    fraud_res = analyzer.analyze("I see a transaction of ₹10,000 I didn't make")
    assert fraud_res.intent == "Fraud/Unauthorized"
    assert fraud_res.risk_level == "High"
    assert fraud_res.sentiment == "Urgent"
    assert fraud_res.urgency_score >= 0.85

    loan_res = analyzer.analyze("What is the minimum CIBIL score required for a personal loan?")
    assert loan_res.intent == "Loan"
    assert loan_res.risk_level == "Low"

    kyc_res = analyzer.analyze("Why is my account restricted? I submitted KYC documents last week.")
    assert kyc_res.intent == "KYC"
    assert kyc_res.risk_level in {"Medium", "High"}

    access_res = analyzer.analyze("I'm locked out of my net banking. How do I regain access?")
    assert access_res.intent == "Account Access"

    with pytest.raises(ValueError):
        analyzer.analyze("   ")


def test_fraud_risk_scorer_high_vs_low() -> None:
    scorer = FraudRiskScorer()

    high_risk_tx = {
        "amount_inr": 42000.0,
        "transaction_type": "Card-Not-Present",
        "merchant_category": "Unknown",
        "city": "Dubai",
        "hour_of_day": 2,
        "day_of_week": "Sunday",
        "is_international": "Yes",
        "velocity_flag": "Yes",
        "geo_anomaly_flag": "Yes",
        "high_amount_flag": "Yes",
    }
    low_risk_tx = {
        "amount_inr": 450.0,
        "transaction_type": "UPI",
        "merchant_category": "Food Delivery",
        "city": "Chennai",
        "hour_of_day": 13,
        "day_of_week": "Tuesday",
        "is_international": "No",
        "velocity_flag": "No",
        "geo_anomaly_flag": "No",
        "high_amount_flag": "No",
    }

    high_scored = scorer.score_transaction(high_risk_tx)
    low_scored = scorer.score_transaction(low_risk_tx)

    assert high_scored["fraud_probability"] >= 0.8
    assert high_scored["risk_tier"] == "High"
    assert low_scored["fraud_probability"] <= 0.2
    assert low_scored["risk_tier"] == "Low"


def test_per_model_classification_metrics() -> None:
    required_keys = {"accuracy", "precision", "recall", "f1", "roc_auc", "confusion_matrix"}

    nlp_metrics = train_nlp_models()
    for model_name in ("intent", "risk_nlp", "sentiment"):
        model_metrics = nlp_metrics[model_name]
        assert required_keys.issubset(model_metrics.keys())
        assert isinstance(model_metrics["confusion_matrix"], list)
        assert model_metrics["roc_auc"] is not None

    fraud_metrics = FraudRiskScorer().metrics
    for model_name in ("operational_xgb", "behavioral_xgb", "behavioral_rf"):
        model_metrics = fraud_metrics[model_name]
        assert required_keys.issubset(model_metrics.keys())
        assert isinstance(model_metrics["confusion_matrix"], list)
        assert model_metrics["roc_auc"] is not None
