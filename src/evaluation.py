"""End-to-end evaluation suite for NLP, Fraud ML, FAISS RAG retrieval, and Response Groundedness."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from src.action_engine import recommend_actions
from src.config import EVAL_REPORT_PATH, QA_PAIRS_JSON
from src.fraud_model import FraudRiskScorer
from src.nlp_models import BankingNLPAnalyzer, normalize_intent_label
from src.rag_pipeline import BankingRAGPipeline
from src.response_generator import generate_grounded_response

_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "your", "will", "you",
    "are", "can", "have", "has", "been", "not", "may", "per", "within", "under",
    "please", "into", "also", "more", "than", "when", "they", "their", "what",
}


def _extract_key_terms(text: str) -> set[str]:
    """Extract meaningful domain tokens (numbers, acronyms, nouns) for overlap checks."""
    tokens = re.findall(r"[a-z0-9₹]+", text.lower())
    return {t for t in tokens if (len(t) >= 4 or any(ch.isdigit() for ch in t)) and t not in _STOPWORDS}


def _policy_ref_matches(policy_ref: str, retrieved_title: str, retrieved_category: str) -> bool:
    """Check whether a retrieved policy chunk aligns with the QA pair's expected policy_ref."""
    ref_low = policy_ref.lower()
    title_low = retrieved_title.lower()
    if "fraud" in ref_low and "fraud" in title_low:
        return True
    if "kyc" in ref_low and "kyc" in title_low:
        return True
    if "loan" in ref_low and "loan" in title_low:
        return True
    if ("refund" in ref_low or "account" in ref_low) and (
        "refund" in title_low or "fraud" in title_low or "kyc" in title_low
    ):
        return True
    if retrieved_category.lower() in ref_low:
        return True
    return False


def evaluate_end_to_end(
    qa_json_path: Path = QA_PAIRS_JSON,
    save_path: Path = EVAL_REPORT_PATH,
    nlp_metrics: dict[str, Any] | None = None,
    fraud_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate NLP, FAISS RAG retrieval, and grounded responses on 04_qa_pairs.json."""
    qa_pairs = json.loads(qa_json_path.read_text(encoding="utf-8"))
    analyzer = BankingNLPAnalyzer()
    rag = BankingRAGPipeline()
    rag.load_or_build()
    fraud_scorer = FraudRiskScorer()

    true_intents: list[str] = []
    pred_intents: list[str] = []
    true_risks: list[str] = []
    pred_risks: list[str] = []
    hit_at_1: list[int] = []
    hit_at_3: list[int] = []
    mrr_scores: list[float] = []
    retrieval_scores: list[float] = []
    groundedness_scores: list[float] = []
    answer_coverage_scores: list[float] = []
    sample_results: list[dict[str, Any]] = []

    for item in qa_pairs:
        question = item["question"]
        expected_intent = normalize_intent_label(item["category"])
        expected_risk = item["risk_level"]
        expected_answer = item["answer"]
        policy_ref = item["policy_ref"]

        nlp_res = analyzer.analyze(question)
        rag_res = rag.retrieve(question, intent_hint=nlp_res.intent, top_k_policies=5, top_k_tickets=3)
        action = recommend_actions(
            question, nlp_res.intent, nlp_res.risk_level, nlp_res.sentiment
        )
        gen = generate_grounded_response(
            question, nlp_res, rag_res["policies"], rag_res["tickets"], action
        )

        true_intents.append(expected_intent)
        pred_intents.append(nlp_res.intent)
        true_risks.append(expected_risk)
        pred_risks.append(nlp_res.risk_level)
        retrieval_scores.append(rag_res["retrieval_relevance_score"])

        # Retrieval Hit@1, Hit@3, MRR against policy_ref
        policies = rag_res["policies"]
        matched_ranks = [
            rank + 1
            for rank, doc in enumerate(policies)
            if _policy_ref_matches(policy_ref, doc.title, doc.category)
        ]
        hit_at_1.append(1 if matched_ranks and matched_ranks[0] == 1 else 0)
        hit_at_3.append(1 if matched_ranks and matched_ranks[0] <= 3 else 0)
        mrr_scores.append(1.0 / matched_ranks[0] if matched_ranks else 0.0)

        # Groundedness: fraction of response key terms supported by retrieved context
        ctx_text = " ".join(p.text for p in policies[:3]) + " " + " ".join(
            t.text for t in rag_res["tickets"][:2]
        )
        ctx_terms = _extract_key_terms(ctx_text)
        resp_terms = _extract_key_terms(gen["response"])
        groundedness = len(resp_terms & ctx_terms) / max(1, len(resp_terms))
        groundedness_scores.append(groundedness)

        # Reference answer factual coverage
        ref_terms = _extract_key_terms(expected_answer)
        coverage = len(ref_terms & ctx_terms) / max(1, len(ref_terms))
        answer_coverage_scores.append(coverage)

        sample_results.append(
            {
                "id": item["id"],
                "question": question,
                "expected_intent": expected_intent,
                "predicted_intent": nlp_res.intent,
                "expected_risk": expected_risk,
                "predicted_risk": nlp_res.risk_level,
                "retrieval_score": rag_res["retrieval_relevance_score"],
                "top_policy": f"{policies[0].title} ({policies[0].section})" if policies else "None",
                "primary_action": action.primary_action,
            }
        )

    report: dict[str, Any] = {
        "qa_eval_count": len(qa_pairs),
        "qa_intent_accuracy": round(float(accuracy_score(true_intents, pred_intents)), 4),
        "qa_intent_f1_macro": round(
            float(f1_score(true_intents, pred_intents, average="macro")), 4
        ),
        "qa_risk_accuracy": round(float(accuracy_score(true_risks, pred_risks)), 4),
        "retrieval_hit_at_1": round(float(np.mean(hit_at_1)), 4),
        "retrieval_hit_at_3": round(float(np.mean(hit_at_3)), 4),
        "retrieval_mrr": round(float(np.mean(mrr_scores)), 4),
        "avg_retrieval_relevance_score": round(float(np.mean(retrieval_scores)), 4),
        "avg_response_groundedness": round(float(np.mean(groundedness_scores)), 4),
        "avg_context_answer_coverage": round(float(np.mean(answer_coverage_scores)), 4),
        "embedding_backend": rag.backend_type,
        "nlp_training_metrics": nlp_metrics or {},
        "fraud_ml_metrics": fraud_metrics or fraud_scorer.metrics,
        "qa_predictions": sample_results,
    }

    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
