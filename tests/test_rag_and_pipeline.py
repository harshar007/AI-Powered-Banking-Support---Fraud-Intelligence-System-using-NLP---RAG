"""Automated tests for FAISS RAG retrieval, action layer, and end-to-end pipeline."""

from __future__ import annotations

from pathlib import Path

from src.evaluation import evaluate_end_to_end, export_metrics_to_excel
from src.pipeline import BankingIntelligencePipeline


def test_end_to_end_sample_workflow() -> None:
    pipeline = BankingIntelligencePipeline(prefer_transformer=True)
    res = pipeline.process_query(
        "I see a transaction of ₹10,000 I didn't make",
        log_to_db=False,
    )
    assert res.nlp.intent == "Fraud/Unauthorized"
    assert res.nlp.risk_level == "High"
    assert len(res.policies) >= 3
    assert len(res.tickets) >= 1
    assert res.retrieval_relevance_score > 0.3
    assert "Block card" in res.action.primary_action or "block" in res.action.primary_action.lower()
    assert "OTP, PIN, or CVV" in res.suggested_response


def test_qa_evaluation_thresholds(tmp_path: Path) -> None:
    report = evaluate_end_to_end()
    assert report["qa_eval_count"] == 20
    assert report["qa_intent_accuracy"] >= 0.85
    assert report["retrieval_hit_at_3"] >= 0.85
    assert report["avg_retrieval_relevance_score"] >= 0.40

    excel_out = export_metrics_to_excel(report=report, excel_path=tmp_path / "metrics.xlsx")
    assert excel_out.exists()
    assert excel_out.stat().st_size > 0
