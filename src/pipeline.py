"""Unified end-to-end orchestration pipeline for Banking Support & Fraud Intelligence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from src.action_engine import ActionRecommendation, recommend_actions
from src.database import (
    fetch_related_transactions,
    ingest_raw_datasets,
    log_query_interaction,
)
from src.fraud_model import FraudRiskScorer
from src.nlp_models import BankingNLPAnalyzer, NLPAnalysisResult
from src.rag_pipeline import BankingRAGPipeline, RetrievedDocument
from src.response_generator import generate_grounded_response


@dataclass
class TriageOutput:
    """Complete result returned by the end-to-end banking intelligence pipeline."""

    query_text: str
    nlp: NLPAnalysisResult
    policies: list[RetrievedDocument]
    tickets: list[RetrievedDocument]
    related_transactions: pd.DataFrame
    linked_tx_risk: dict[str, Any] | None
    retrieval_relevance_score: float
    action: ActionRecommendation
    suggested_response: str
    generator_mode: str
    backend_type: str
    audit_log_id: int | None


class BankingIntelligencePipeline:
    """Coordinates SQLite, NLP, ML Fraud Scorer, FAISS RAG, Action Layer & Response Gen."""

    def __init__(self, prefer_transformer: bool = True) -> None:
        ingest_raw_datasets()
        self.nlp = BankingNLPAnalyzer()
        self.fraud_scorer = FraudRiskScorer()
        self.rag = BankingRAGPipeline(prefer_transformer=prefer_transformer)
        self.rag.load_or_build()

    def process_query(
        self,
        query_text: str,
        account_id: str | None = None,
        log_to_db: bool = True,
        llm_provider: str = "Local Grounded RAG",
        api_key: str | None = None,
    ) -> TriageOutput:
        """Process a customer support query through all 6 system stages."""
        # Initial NLP pass to detect intent & extract amount
        initial_nlp = self.nlp.analyze(query_text)

        # Fetch related transactions from SQLite & score top transaction if relevant
        related_tx = pd.DataFrame()
        linked_tx_risk: dict[str, Any] | None = None
        tx_fraud_prob: float | None = None

        if account_id or initial_nlp.intent == "Fraud/Unauthorized":
            related_tx = fetch_related_transactions(
                account_id=account_id,
                amount_inr=initial_nlp.extracted_amount_inr,
                limit=5,
            )
            if account_id and not related_tx.empty:
                top_tx = related_tx.iloc[0].to_dict()
                # Re-query full flags for scoring if account matched
                linked_tx_risk = {
                    "transaction_id": top_tx["transaction_id"],
                    "amount_inr": float(top_tx["amount_inr"]),
                    "merchant_name": top_tx["merchant_name"],
                    "fraud_label": int(top_tx["fraud_label"]),
                    "fraud_reason": top_tx.get("fraud_reason") or "None",
                }
                if int(top_tx["fraud_label"]) == 1:
                    tx_fraud_prob = 0.95

        # Re-run NLP risk assessment incorporating linked account transaction risk if applicable
        nlp_result = (
            self.nlp.analyze(query_text, tx_fraud_prob=tx_fraud_prob)
            if tx_fraud_prob is not None
            else initial_nlp
        )

        # FAISS RAG retrieval
        rag_out = self.rag.retrieve(
            query=query_text,
            intent_hint=nlp_result.intent,
            top_k_policies=5,
            top_k_tickets=3,
        )

        # Action Layer
        action = recommend_actions(
            query_text=query_text,
            intent=nlp_result.intent,
            risk_level=nlp_result.risk_level,
            sentiment=nlp_result.sentiment,
            tx_fraud_prob=tx_fraud_prob,
        )

        # Response Generation
        gen = generate_grounded_response(
            query=query_text,
            nlp_result=nlp_result,
            policies=rag_out["policies"],
            tickets=rag_out["tickets"],
            action=action,
            llm_provider=llm_provider,
            api_key=api_key,
        )

        audit_id: int | None = None
        if log_to_db:
            audit_id = log_query_interaction(
                query_text=query_text,
                predicted_intent=nlp_result.intent,
                intent_confidence=nlp_result.intent_confidence,
                predicted_sentiment=nlp_result.sentiment,
                urgency_score=nlp_result.urgency_score,
                risk_level=nlp_result.risk_level,
                suggested_action=action.primary_action,
                retrieval_score=rag_out["retrieval_relevance_score"],
                response_text=gen["response"],
            )

        return TriageOutput(
            query_text=query_text,
            nlp=nlp_result,
            policies=rag_out["policies"],
            tickets=rag_out["tickets"],
            related_transactions=related_tx,
            linked_tx_risk=linked_tx_risk,
            retrieval_relevance_score=rag_out["retrieval_relevance_score"],
            action=action,
            suggested_response=gen["response"],
            generator_mode=gen["generator_mode"],
            backend_type=rag_out["backend_type"],
            audit_log_id=audit_id,
        )
