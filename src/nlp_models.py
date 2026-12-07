"""NLP layer: Intent classification, sentiment/urgency detection, and query risk scoring."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

from src.config import (
    HIGH_RISK_AMOUNT_INR,
    INTENT_MODEL_PATH,
    INTENT_NORMALIZATION_MAP,
    MEDIUM_RISK_AMOUNT_INR,
    MODELS_DIR,
    NLP_METRICS_PATH,
    RISK_NLP_MODEL_PATH,
    SENTIMENT_MODEL_PATH,
    SENTIMENT_URGENCY_WEIGHTS,
    TICKETS_CSV,
)

logger = logging.getLogger(__name__)

_AMOUNT_RE = re.compile(
    r"(?:₹|rs\.?|inr)\s*([\d,]+(?:\.\d+)?)", flags=re.IGNORECASE
)
_LAKH_RE = re.compile(
    r"([\d,]+(?:\.\d+)?)\s*(?:lakh|lac|l)\b", flags=re.IGNORECASE
)

URGENT_KEYWORDS = {
    "unauthorized",
    "didn't make",
    "did not make",
    "fraud",
    "scam",
    "stolen",
    "hacked",
    "phishing",
    "vishing",
    "cvv",
    "otp",
    "sim swap",
    "immediately",
    "urgent",
    "emergency",
    "frozen",
    "blocked",
    "skimming",
    "multiple small",
    "lost my job",
}

FRUSTRATED_KEYWORDS = {
    "again",
    "still",
    "never",
    "unable",
    "keeps failing",
    "not credited",
    "hasn't been credited",
    "haven't received",
    "locked out",
    "rejected",
    "why is my",
}


@dataclass
class NLPAnalysisResult:
    """Structured output from the NLP analysis layer."""

    intent: str
    intent_confidence: float
    intent_probabilities: dict[str, float]
    sentiment: str
    urgency_score: float
    risk_level: str
    risk_confidence: float
    extracted_amount_inr: float | None
    risk_reasons: list[str]


def normalize_intent_label(label: str) -> str:
    """Normalize category names across datasets (e.g., Fraud -> Fraud/Unauthorized)."""
    cleaned = str(label).strip().lower()
    return INTENT_NORMALIZATION_MAP.get(cleaned, str(label).strip())


def extract_amount_inr(text: str) -> float | None:
    """Extract the largest monetary amount in INR mentioned in a customer query."""
    amounts: list[float] = []
    for match in _AMOUNT_RE.findall(text):
        try:
            amounts.append(float(match.replace(",", "")))
        except ValueError:
            continue
    for match in _LAKH_RE.findall(text):
        try:
            amounts.append(float(match.replace(",", "")) * 100_000.0)
        except ValueError:
            continue
    return max(amounts) if amounts else None


def _build_text_pipeline(c_reg: float = 3.0) -> Pipeline:
    """Build a word + char n-gram TF-IDF + LogisticRegression text classifier."""
    features = FeatureUnion(
        transformer_list=[
            (
                "word_tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=5000,
                    sublinear_tf=True,
                    lowercase=True,
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    max_features=5000,
                    sublinear_tf=True,
                    lowercase=True,
                ),
            ),
        ]
    )
    return Pipeline(
        steps=[
            ("features", features),
            (
                "clf",
                LogisticRegression(
                    C=c_reg,
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )


def _augment_training_examples(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Combine ticket query_text and clean template cues for robust generalization."""
    texts = df["query_text"].astype(str).tolist()
    labels = df["category"].astype(str).tolist()

    # Add domain anchor phrases so short/unseen phrasings remain accurate
    domain_anchors = [
        ("unauthorized transaction card fraud otp cvv phishing vishing scam debited", "Fraud/Unauthorized"),
        ("someone asked for my cvv pin otp over phone call fraud", "Fraud/Unauthorized"),
        ("multiple unknown small charges debited from my bank account", "Fraud/Unauthorized"),
        ("personal loan home loan car loan education loan emi cibil foreclosure", "Loan"),
        ("lost my job pause loan emi moratorium interest rate loan rejected", "Loan"),
        ("maximum education loan studying abroad eligibility documents", "Loan"),
        ("kyc verification aadhaar pan video kyc v-cip name mismatch account frozen", "KYC"),
        ("how often update kyc periodic review documents required", "KYC"),
        ("net banking locked out reset ipin password joint account salary not credited", "Account Access"),
        ("cannot log in mobile banking branch visit passbook cheque book statement", "Account Access"),
    ]
    for phrase, cat in domain_anchors:
        texts.append(phrase)
        labels.append(cat)

    return pd.Series(texts), pd.Series(labels)


def compute_classification_metrics(
    y_true: Any,
    y_pred: Any,
    y_prob: np.ndarray | None = None,
    labels: list[str] | None = None,
    average: str = "macro",
) -> dict[str, Any]:
    """Compute accuracy, precision, recall, F1, ROC-AUC, and confusion matrix."""
    label_list = (
        list(labels)
        if labels is not None
        else sorted({str(v) for v in y_true} | {str(v) for v in y_pred})
    )
    metrics: dict[str, Any] = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(
            float(precision_score(y_true, y_pred, labels=label_list, average=average, zero_division=0)),
            4,
        ),
        "recall": round(
            float(recall_score(y_true, y_pred, labels=label_list, average=average, zero_division=0)),
            4,
        ),
        "f1": round(
            float(f1_score(y_true, y_pred, labels=label_list, average=average, zero_division=0)),
            4,
        ),
        "roc_auc": None,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=label_list).tolist(),
        "labels": [str(lbl) for lbl in label_list],
    }
    if y_prob is not None:
        try:
            probs_arr = np.asarray(y_prob, dtype=float)
            if len(label_list) == 2:
                prob_pos = probs_arr[:, 1] if probs_arr.ndim == 2 else probs_arr
                metrics["roc_auc"] = round(float(roc_auc_score(y_true, prob_pos)), 4)
            else:
                if probs_arr.ndim == 2:
                    row_sums = probs_arr.sum(axis=1, keepdims=True)
                    probs_arr = np.where(row_sums > 0, probs_arr / row_sums, probs_arr)
                metrics["roc_auc"] = round(
                    float(
                        roc_auc_score(
                            y_true,
                            probs_arr,
                            multi_class="ovr",
                            average=average,
                            labels=label_list,
                        )
                    ),
                    4,
                )
        except ValueError:
            metrics["roc_auc"] = None
    return metrics


def _evaluate_holdout_split(
    x_raw: pd.Series,
    y_target: pd.Series,
    c_reg: float,
) -> tuple[dict[str, Any], pd.Series, np.ndarray]:
    """Fit a text pipeline on an 80/20 stratified split and return metrics, y_test, and y_pred."""
    x_train, x_test, y_train, y_test = train_test_split(
        x_raw, y_target, test_size=0.2, stratify=y_target, random_state=42
    )
    eval_pipe = _build_text_pipeline(c_reg=c_reg)
    eval_pipe.fit(x_train, y_train)
    preds = eval_pipe.predict(x_test)
    probs = eval_pipe.predict_proba(x_test)
    eval_metrics = compute_classification_metrics(
        y_test, preds, probs, labels=list(eval_pipe.classes_)
    )
    return eval_metrics, y_test, preds


def train_nlp_models(
    tickets_csv: Path = TICKETS_CSV,
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any]:
    """Train and persist Intent, Sentiment, and Query Risk NLP models with honest metrics."""
    models_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(tickets_csv)

    # 1. Intent Classifier evaluation (strict split on raw tickets before domain anchors)
    x_raw = df["query_text"].astype(str)
    y_intent = df["category"].astype(str)
    groups = df["sub_category"].astype(str)

    intent_eval, y_test, intent_preds = _evaluate_holdout_split(x_raw, y_intent, c_reg=3.0)

    # Group-aware 5-fold CV (unseen sub_category templates per fold)
    sgkf = StratifiedGroupKFold(n_splits=5)
    group_cv_scores: list[float] = []
    for train_idx, val_idx in sgkf.split(x_raw, y_intent, groups):
        fold_pipe = _build_text_pipeline(c_reg=3.0)
        fold_pipe.fit(x_raw.iloc[train_idx], y_intent.iloc[train_idx])
        fold_preds = fold_pipe.predict(x_raw.iloc[val_idx])
        group_cv_scores.append(float(accuracy_score(y_intent.iloc[val_idx], fold_preds)))

    # Standard stratified 5-fold CV
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    strat_cv_scores: list[float] = []
    for train_idx, val_idx in skf.split(x_raw, y_intent):
        fold_pipe = _build_text_pipeline(c_reg=3.0)
        fold_pipe.fit(x_raw.iloc[train_idx], y_intent.iloc[train_idx])
        fold_preds = fold_pipe.predict(x_raw.iloc[val_idx])
        strat_cv_scores.append(float(accuracy_score(y_intent.iloc[val_idx], fold_preds)))

    # Final production intent model trained on full tickets + domain anchors
    full_x, full_y = _augment_training_examples(df)
    intent_model = _build_text_pipeline(c_reg=3.0)
    intent_model.fit(full_x, full_y)
    joblib.dump(intent_model, INTENT_MODEL_PATH)

    # 2. Query Risk Classifier (High / Medium / Low)
    y_risk = df["risk_level"].astype(str)
    risk_eval, _, _ = _evaluate_holdout_split(x_raw, y_risk, c_reg=2.5)

    risk_model = _build_text_pipeline(c_reg=2.5)
    risk_model.fit(x_raw, y_risk)
    joblib.dump(risk_model, RISK_NLP_MODEL_PATH)

    # 3. Sentiment Classifier
    y_sent = df["sentiment"].astype(str)
    sent_eval, _, _ = _evaluate_holdout_split(x_raw, y_sent, c_reg=1.0)

    sent_model = _build_text_pipeline(c_reg=1.0)
    sent_model.fit(x_raw, y_sent)
    joblib.dump(sent_model, SENTIMENT_MODEL_PATH)

    metrics = {
        "intent": {
            **intent_eval,
            "holdout_accuracy": intent_eval["accuracy"],
            "holdout_f1_macro": intent_eval["f1"],
            "stratified_cv_accuracy_mean": round(float(np.mean(strat_cv_scores)), 4),
            "unseen_template_group_cv_accuracy_mean": round(float(np.mean(group_cv_scores)), 4),
            "classification_report": classification_report(y_test, intent_preds, output_dict=True),
        },
        "risk_nlp": {
            **risk_eval,
            "holdout_accuracy": risk_eval["accuracy"],
            "holdout_f1_macro": risk_eval["f1"],
        },
        "sentiment": {
            **sent_eval,
            "holdout_accuracy": sent_eval["accuracy"],
            "note": "Dataset ticket sentiments are near-uniformly distributed across templates; runtime urgency combines ML probabilities with urgency/frustration lexical cues.",
        },
    }
    metrics_path = models_dir / NLP_METRICS_PATH.name
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


class BankingNLPAnalyzer:
    """Loads trained NLP models and performs intent, sentiment, and risk inference."""

    def __init__(
        self,
        intent_model_path: Path = INTENT_MODEL_PATH,
        risk_model_path: Path = RISK_NLP_MODEL_PATH,
        sentiment_model_path: Path = SENTIMENT_MODEL_PATH,
        metrics_path: Path = NLP_METRICS_PATH,
    ) -> None:
        if not (
            intent_model_path.exists()
            and risk_model_path.exists()
            and sentiment_model_path.exists()
            and metrics_path.exists()
        ):
            logger.info("NLP model artifacts missing; training from raw tickets...")
            train_nlp_models()
        self.intent_model: Pipeline = joblib.load(intent_model_path)
        self.risk_model: Pipeline = joblib.load(risk_model_path)
        self.sentiment_model: Pipeline = joblib.load(sentiment_model_path)
        self.metrics: dict[str, Any] = json.loads(metrics_path.read_text(encoding="utf-8"))

    def _detect_sentiment_and_urgency(
        self, query_text: str, intent: str
    ) -> tuple[str, float]:
        """Combine ML sentiment prediction with lexical urgency/frustration signals."""
        lower = query_text.lower()
        probs = self.sentiment_model.predict_proba([query_text])[0]
        classes = list(self.sentiment_model.classes_)
        ml_sent = classes[int(np.argmax(probs))]
        base_urgency = SENTIMENT_URGENCY_WEIGHTS.get(ml_sent, 0.3)

        urgent_hits = sum(1 for kw in URGENT_KEYWORDS if kw in lower)
        frustrated_hits = sum(1 for kw in FRUSTRATED_KEYWORDS if kw in lower)
        exclamations = query_text.count("!")

        if urgent_hits >= 1 or (intent == "Fraud/Unauthorized" and "didn't" in lower):
            sentiment = "Urgent"
            urgency_score = min(1.0, max(0.85, base_urgency + 0.1 * urgent_hits))
        elif "angry" in lower or exclamations >= 2:
            sentiment = "Angry"
            urgency_score = 0.90
        elif frustrated_hits >= 1:
            sentiment = "Frustrated"
            urgency_score = max(0.75, base_urgency)
        elif "?" in query_text and urgent_hits == 0:
            sentiment = "Neutral" if len(query_text.split()) > 6 else "Confused"
            urgency_score = 0.30 if sentiment == "Neutral" else 0.45
        else:
            sentiment = ml_sent
            urgency_score = base_urgency

        return sentiment, round(float(urgency_score), 3)

    def _assess_risk(
        self,
        query_text: str,
        intent: str,
        amount_inr: float | None,
        tx_fraud_prob: float | None = None,
    ) -> tuple[str, float, list[str]]:
        """Assess risk level using ML risk classifier + banking policy thresholds."""
        probs = self.risk_model.predict_proba([query_text])[0]
        classes = list(self.risk_model.classes_)
        ml_idx = int(np.argmax(probs))
        ml_risk = classes[ml_idx]
        ml_conf = float(probs[ml_idx])

        lower = query_text.lower()
        reasons: list[str] = []
        rule_risk: str | None = None

        # High-risk policy rules (Fraud Handling Policy §5 + KYC/Loan high-risk cases)
        high_triggers = [
            ("didn't make", "Unauthorized debit reported"),
            ("did not make", "Unauthorized debit reported"),
            ("unauthorized", "Unauthorized transaction reported"),
            ("otp", "Unrequested/compromised OTP indicator"),
            ("cvv", "Credential/vishing solicitation (CVV)"),
            ("sim swap", "Suspected SIM swap attack"),
            ("phishing", "Suspected phishing/vishing attack"),
            ("multiple small", "Multiple micro-transactions (card skimming pattern)"),
            ("lost my job", "Financial distress / EMI moratorium restructuring"),
            ("withdrawal", "Suspicious location/ATM withdrawal"),
        ]
        for kw, reason in high_triggers:
            if kw in lower:
                rule_risk = "High"
                reasons.append(reason)

        if amount_inr is not None:
            if amount_inr > HIGH_RISK_AMOUNT_INR:
                rule_risk = "High"
                reasons.append(f"Transaction amount ₹{amount_inr:,.0f} exceeds ₹50,000 threshold")
            elif amount_inr >= MEDIUM_RISK_AMOUNT_INR and intent == "Fraud/Unauthorized":
                if rule_risk != "High":
                    rule_risk = "High" if "didn't" in lower or "unauthorized" in lower else "Medium"
                reasons.append(f"Fraud-related amount ₹{amount_inr:,.0f} in ₹10k–₹50k+ band")

        if tx_fraud_prob is not None and tx_fraud_prob >= 0.70:
            rule_risk = "High"
            reasons.append(f"Linked transaction ML fraud probability {tx_fraud_prob:.0%}")

        medium_triggers = [
            ("frozen", "Account restriction / KYC freeze"),
            ("restricted", "Account restriction reported"),
            ("mismatch", "KYC identity mismatch"),
            ("unknown merchant", "Unrecognized merchant charge dispute"),
            ("debited", "Unexpected account debit"),
            ("rejected", "Loan rejection inquiry"),
        ]
        if rule_risk is None:
            for kw, reason in medium_triggers:
                if kw in lower:
                    rule_risk = "Medium"
                    reasons.append(reason)

        # Combine ML prediction and policy rules conservatively (never downgrade High rule)
        order = {"Low": 0, "Medium": 1, "High": 2}
        final_risk = ml_risk
        if rule_risk is not None and order[rule_risk] > order[ml_risk]:
            final_risk = rule_risk
        elif not reasons:
            reasons.append(f"NLP query risk classifier ({ml_risk}, conf={ml_conf:.2f})")

        final_conf = max(ml_conf, 0.88 if rule_risk == "High" else 0.78 if rule_risk == "Medium" else ml_conf)
        return final_risk, round(float(final_conf), 4), reasons

    def analyze(
        self,
        query_text: str,
        tx_fraud_prob: float | None = None,
    ) -> NLPAnalysisResult:
        """Run full NLP analysis on a banking customer query."""
        if not query_text or not query_text.strip():
            raise ValueError("Customer query text cannot be empty.")

        cleaned = query_text.strip()
        probs = self.intent_model.predict_proba([cleaned])[0]
        classes = list(self.intent_model.classes_)
        intent_probs = {cls: round(float(p), 4) for cls, p in zip(classes, probs)}
        best_idx = int(np.argmax(probs))
        intent = classes[best_idx]
        intent_conf = round(float(probs[best_idx]), 4)

        amount_inr = extract_amount_inr(cleaned)
        sentiment, urgency_score = self._detect_sentiment_and_urgency(cleaned, intent)
        risk_level, risk_conf, risk_reasons = self._assess_risk(
            cleaned, intent, amount_inr, tx_fraud_prob=tx_fraud_prob
        )

        return NLPAnalysisResult(
            intent=intent,
            intent_confidence=intent_conf,
            intent_probabilities=intent_probs,
            sentiment=sentiment,
            urgency_score=urgency_score,
            risk_level=risk_level,
            risk_confidence=risk_conf,
            extracted_amount_inr=amount_inr,
            risk_reasons=risk_reasons,
        )
