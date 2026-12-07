"""Streamlit Dashboard for the AI-Powered Banking Support & Fraud Intelligence System."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import EVAL_REPORT_PATH, POLICY_DIR
from src.database import (
    DatabaseError,
    backup_database,
    fetch_audit_logs,
    fetch_tickets,
    fetch_transactions,
    get_database_summary,
)
from src.evaluation import evaluate_end_to_end
from src.pipeline import BankingIntelligencePipeline

st.set_page_config(
    page_title="Banking Support & Fraud Intelligence AI",
    page_icon="🛡️",
    layout="wide",
)

SAMPLE_QUERIES = [
    "I see a transaction of ₹10,000 I didn't make",
    "Someone used my OTP to transfer money. Can I get a refund?",
    "Multiple small transactions are showing up that I didn't make",
    "I lost my job. Can I pause my loan EMIs?",
    "Why is my account restricted? I submitted KYC documents last week.",
    "I'm locked out of my net banking. How do I regain access?",
]


@st.cache_resource(show_spinner="Initializing NLP, Fraud ML, and FAISS RAG models...")
def load_pipeline() -> BankingIntelligencePipeline:
    """Load and cache the end-to-end banking intelligence pipeline."""
    return BankingIntelligencePipeline(prefer_transformer=True)


def _risk_badge(risk_level: str) -> str:
    """Return a clean color-coded label for risk level."""
    mapping = {
        "High": "🔴 HIGH RISK",
        "Medium": "🟠 MEDIUM RISK",
        "Low": "🟢 LOW RISK",
    }
    return mapping.get(risk_level, risk_level)


def _load_eval_report() -> dict:
    """Load cached evaluation report or compute it if missing."""
    if EVAL_REPORT_PATH.exists():
        return json.loads(EVAL_REPORT_PATH.read_text(encoding="utf-8"))
    return evaluate_end_to_end()


def render_sidebar(pipeline: BankingIntelligencePipeline) -> str:
    """Render sidebar controls and system health metrics."""
    st.sidebar.title("System Controls")
    st.sidebar.caption("NLP + FAISS RAG + XGBoost Fraud Engine")
    st.sidebar.caption("Response Engine: `Local Grounded RAG (Offline)`")

    account_id = st.sidebar.text_input(
        "Link Account ID (optional)",
        placeholder="e.g., ACC103642",
        help="Cross-check customer query against SQLite transaction history.",
    )

    st.sidebar.divider()
    st.sidebar.subheader("Database & Backups")
    try:
        summary = get_database_summary()
        st.sidebar.metric("Support Tickets", summary["tickets_count"])
        st.sidebar.metric("Transactions", summary["transactions_count"])
        st.sidebar.metric("Historical Fraud Rate", f"{summary['fraud_rate']:.1%}")
        if st.sidebar.button("Create SQLite Backup", use_container_width=True):
            backup_path = backup_database()
            st.sidebar.success(f"Backup saved: {backup_path.name}")
    except DatabaseError as exc:
        st.sidebar.error(f"Database error: {exc}")

    st.sidebar.caption(f"Vector Backend: `{pipeline.rag.backend_type}`")
    return account_id.strip()


def render_triage_tab(
    pipeline: BankingIntelligencePipeline,
    account_id: str,
) -> None:
    """Render Tab 1: Customer Support & Fraud Triage Console."""
    st.subheader("AI Customer Support & Fraud Triage")
    st.caption(
        "Enter a customer query to detect intent, urgency, risk level, retrieve banking policies via FAISS, and generate grounded responses & next actions."
    )

    selected_sample = st.selectbox(
        "Quick Sample Queries",
        ["(Custom query)"] + SAMPLE_QUERIES,
    )
    default_text = "" if selected_sample == "(Custom query)" else selected_sample
    query_text = st.text_area(
        "Customer Query",
        value=default_text,
        height=90,
        placeholder="e.g., I see a transaction of ₹10,000 I didn't make",
    )

    run_clicked = st.button("Analyze Query", type="primary")
    if run_clicked:
        if not query_text.strip():
            st.warning("Please enter a customer query before running analysis.")
            return
        try:
            with st.spinner("Running NLP + FAISS RAG + Risk & Action Pipeline..."):
                result = pipeline.process_query(
                    query_text=query_text,
                    account_id=account_id or None,
                    log_to_db=True,
                )
            st.session_state["last_triage"] = result
        except Exception as exc:
            st.error(f"Pipeline execution error: {exc}")
            return

    result = st.session_state.get("last_triage")
    if result is None:
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Detected Intent", result.nlp.intent, f"Conf: {result.nlp.intent_confidence:.0%}")
    c2.metric("Sentiment", result.nlp.sentiment, f"Urgency: {result.nlp.urgency_score:.2f}")
    c3.metric("Risk Level", _risk_badge(result.nlp.risk_level), f"Conf: {result.nlp.risk_confidence:.0%}")
    c4.metric("Retrieval Relevance", f"{result.retrieval_relevance_score:.3f}", result.generator_mode)

    if result.nlp.risk_level == "High":
        st.error(
            f"**High-Risk Alert — {result.action.primary_action}** | "
            f"Assigned: {result.action.assigned_team} | SLA: {result.action.sla_target}"
        )
    elif result.nlp.risk_level == "Medium":
        st.warning(
            f"**Medium-Risk Review — {result.action.primary_action}** | "
            f"Assigned: {result.action.assigned_team} | SLA: {result.action.sla_target}"
        )
    else:
        st.info(
            f"**Recommended Action — {result.action.primary_action}** | "
            f"Assigned: {result.action.assigned_team} | SLA: {result.action.sla_target}"
        )

    left_col, right_col = st.columns([3, 2])
    with left_col:
        st.markdown("#### Suggested Grounded Response")
        st.markdown(result.suggested_response)

    with right_col:
        st.markdown("#### Action Layer Checklist")
        for idx, step in enumerate(result.action.recommended_actions, start=1):
            st.markdown(f"{idx}. {step}")

        st.markdown("#### Risk Drivers")
        for reason in result.nlp.risk_reasons:
            st.markdown(f"- {reason}")

    with st.expander("Retrieved Policy Clauses (FAISS)", expanded=True):
        for doc in result.policies[:3]:
            st.markdown(
                f"**{doc.title} — {doc.section}** "
                f"(Score: `{doc.score:.3f}` | Semantic: `{doc.semantic_score:.3f}` | Lexical: `{doc.lexical_score:.3f}`)"
            )
            st.text(doc.text)

    with st.expander("Similar Historical Support Tickets"):
        for t in result.tickets:
            st.markdown(
                f"**{t.doc_id}** ({t.category} | Risk: `{t.metadata.get('risk_level')}` | Score: `{t.score:.3f}`)"
            )
            st.write(f"Query: {t.metadata.get('query_text')}")
            st.write(f"Resolution: {t.metadata.get('resolution_text')}")

    if not result.related_transactions.empty:
        with st.expander("Related Transaction Patterns (SQLite)"):
            st.dataframe(result.related_transactions, use_container_width=True, hide_index=True)


def render_fraud_tab(pipeline: BankingIntelligencePipeline) -> None:
    """Render Tab 2: ML Transaction Fraud Intelligence & Paginated Explorer."""
    st.subheader("Transaction Fraud Intelligence (XGBoost & Random Forest)")

    metrics = pipeline.fraud_scorer.metrics
    op = metrics.get("operational_xgb", {})
    beh = metrics.get("behavioral_xgb", {})
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Operational XGB ROC-AUC", f"{op.get('roc_auc', 0):.3f}")
    m2.metric("Behavioral XGB F1", f"{beh.get('f1', 0):.3f}")
    m3.metric("Behavioral XGB Recall", f"{beh.get('recall', 0):.3f}")
    m4.metric("Behavioral XGB Precision", f"{beh.get('precision', 0):.3f}")

    st.markdown("#### Live Transaction Risk Simulator")
    with st.form("tx_fraud_form"):
        col1, col2, col3, col4 = st.columns(4)
        amount = col1.number_input("Amount (INR)", min_value=1.0, max_value=500000.0, value=32500.0)
        tx_type = col2.selectbox(
            "Transaction Type",
            ["UPI", "Debit Card", "Credit Card", "Net Banking", "Card-Not-Present", "ATM", "NEFT"],
        )
        merchant_cat = col3.selectbox(
            "Merchant Category",
            [
                "E-commerce", "Food Delivery", "Subscription", "Transport",
                "Travel", "Grocery", "Unknown", "Digital", "International", "Crypto",
            ],
            index=6,
        )
        city = col4.selectbox(
            "City",
            ["Mumbai", "Delhi", "Bangalore", "Hyderabad", "Chennai", "Pune", "Dubai", "London", "Kuala Lumpur"],
            index=6,
        )

        col5, col6, col7, col8 = st.columns(4)
        hour = col5.slider("Hour of Day", 0, 23, 2)
        day_of_week = col6.selectbox(
            "Day of Week",
            ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
            index=6,
        )
        is_intl = col7.checkbox("International Transaction", value=True)
        vel_flag = col7.checkbox("Velocity Anomaly Flag", value=True)
        geo_flag = col8.checkbox("Geo Anomaly Flag", value=True)
        high_amt = col8.checkbox("High Amount Flag", value=amount >= 25000)
        score_btn = st.form_submit_button("Score Transaction Risk", type="primary")

    if score_btn:
        sample_tx = {
            "amount_inr": amount,
            "transaction_type": tx_type,
            "merchant_category": merchant_cat,
            "city": city,
            "hour_of_day": hour,
            "day_of_week": day_of_week,
            "is_international": "Yes" if is_intl else "No",
            "velocity_flag": "Yes" if vel_flag else "No",
            "geo_anomaly_flag": "Yes" if geo_flag else "No",
            "high_amount_flag": "Yes" if high_amt else "No",
        }
        scored = pipeline.fraud_scorer.score_transaction(sample_tx, use_flags=True)
        s1, s2, s3 = st.columns(3)
        s1.metric("Fraud Probability (Operational)", f"{scored['fraud_probability']:.1%}")
        s2.metric("Behavioral Probability (No Flags)", f"{scored['behavioral_probability']:.1%}")
        s3.metric("Predicted Risk Tier", _risk_badge(scored["risk_tier"]))
        st.write("**Top Risk Drivers:** " + " | ".join(scored["risk_drivers"]))

    top_feats = metrics.get("top_behavioral_features", [])
    if top_feats:
        feat_df = pd.DataFrame(top_feats)
        fig = px.bar(
            feat_df.sort_values("importance"),
            x="importance",
            y="feature",
            orientation="h",
            title="Top Behavioral Fraud Indicators (XGBoost Feature Importance)",
        )
        fig.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Paginated Transaction Explorer (SQLite)")
    f1, f2, f3, f4 = st.columns(4)
    fraud_filter = f1.selectbox("Fraud Status", ["All", "Fraud Only", "Legitimate Only"])
    tx_type_filter = f2.selectbox(
        "Type Filter",
        ["All", "UPI", "Debit Card", "Credit Card", "Net Banking", "Card-Not-Present", "ATM", "NEFT"],
    )
    min_amt = f3.number_input("Min Amount (INR)", min_value=0.0, value=0.0, step=500.0)
    page_size = f4.selectbox("Rows per Page", [15, 25, 50], index=0)

    fraud_bool = True if fraud_filter == "Fraud Only" else False if fraud_filter == "Legitimate Only" else None
    _, total_rows = fetch_transactions(
        fraud_only=fraud_bool, transaction_type=tx_type_filter, min_amount=min_amt, limit=1, offset=0
    )
    max_page = max(1, (total_rows + page_size - 1) // page_size)
    page = st.number_input("Transaction Page", min_value=1, max_value=max_page, value=1)
    tx_df, _ = fetch_transactions(
        fraud_only=fraud_bool,
        transaction_type=tx_type_filter,
        min_amount=min_amt,
        limit=page_size,
        offset=(page - 1) * page_size,
    )
    st.caption(f"Showing page {page} of {max_page} ({total_rows} matching transactions)")
    st.dataframe(tx_df, use_container_width=True, hide_index=True)


def render_eval_tab() -> None:
    """Render Tab 3: NLP & RAG Evaluation Metrics."""
    st.subheader("Model & RAG Pipeline Evaluation Metrics")
    if st.button("Re-run Full Evaluation Suite"):
        with st.spinner("Evaluating NLP, Fraud ML, and FAISS RAG against 04_qa_pairs.json..."):
            report = evaluate_end_to_end()
    else:
        report = _load_eval_report()

    nlp_intent = report.get("nlp_training_metrics", {}).get("intent", {})
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Holdout Intent Acc", f"{nlp_intent.get('holdout_accuracy', 0):.1%}")
    c2.metric("Unseen QA Intent Acc", f"{report.get('qa_intent_accuracy', 0):.1%}")
    c3.metric("RAG Hit@3", f"{report.get('retrieval_hit_at_3', 0):.1%}")
    c4.metric("Retrieval Relevance", f"{report.get('avg_retrieval_relevance_score', 0):.3f}")
    c5.metric("Response Groundedness", f"{report.get('avg_response_groundedness', 0):.1%}")

    st.caption(
        f"Evaluated on {report.get('qa_eval_count', 20)} ground-truth QA pairs | "
        f"MRR: `{report.get('retrieval_mrr', 0):.3f}` | "
        f"QA Risk Accuracy: `{report.get('qa_risk_accuracy', 0):.1%}` | "
        f"Backend: `{report.get('embedding_backend', 'N/A')}`"
    )

    nlp_all = report.get("nlp_training_metrics", {})
    fraud_all = report.get("fraud_ml_metrics", {})
    model_entries = [
        ("NLP Intent Classifier", nlp_all.get("intent", {})),
        ("NLP Query Risk Classifier", nlp_all.get("risk_nlp", {})),
        ("NLP Sentiment Classifier", nlp_all.get("sentiment", {})),
        ("Fraud Operational XGBoost", fraud_all.get("operational_xgb", {})),
        ("Fraud Behavioral XGBoost", fraud_all.get("behavioral_xgb", {})),
        ("Fraud Behavioral Random Forest", fraud_all.get("behavioral_rf", {})),
    ]
    model_rows = [
        {
            "Model": name,
            "Accuracy": m.get("accuracy"),
            "Precision": m.get("precision"),
            "Recall": m.get("recall"),
            "F1 Score": m.get("f1"),
            "ROC-AUC": m.get("roc_auc"),
        }
        for name, m in model_entries
        if m
    ]
    if model_rows:
        st.markdown("#### Per-Model Classification Metrics")
        st.dataframe(pd.DataFrame(model_rows), use_container_width=True, hide_index=True)

        with st.expander("Confusion Matrices (All Models)"):
            for name, m in model_entries:
                cm = m.get("confusion_matrix")
                if not cm:
                    continue
                labels = m.get("labels") or [f"Class {i}" for i in range(len(cm))]
                st.markdown(f"**{name}**")
                cm_df = pd.DataFrame(
                    cm,
                    index=[f"True: {lbl}" for lbl in labels],
                    columns=[f"Pred: {lbl}" for lbl in labels],
                )
                st.dataframe(cm_df, use_container_width=True)

    preds = report.get("qa_predictions", [])
    if preds:
        st.dataframe(pd.DataFrame(preds), use_container_width=True, hide_index=True)


def render_kb_tab() -> None:
    """Render Tab 4: Paginated Tickets, Policy Documents & Query Audit Logs."""
    st.subheader("Support Tickets, Policy Knowledge Base & Audit Logs")

    subtab1, subtab2, subtab3 = st.tabs(["Support Tickets (SQLite)", "Policy Documents", "Query Audit Logs"])

    with subtab1:
        c1, c2, c3 = st.columns(3)
        cat = c1.selectbox("Category", ["All", "Fraud/Unauthorized", "Loan", "KYC", "Account Access"])
        risk = c2.selectbox("Risk", ["All", "High", "Medium", "Low"])
        search = c3.text_input("Search Query/Resolution")
        page_size = 20
        _, total = fetch_tickets(category=cat, risk_level=risk, search_text=search, limit=1, offset=0)
        max_page = max(1, (total + page_size - 1) // page_size)
        page = st.number_input("Ticket Page", min_value=1, max_value=max_page, value=1)
        df, _ = fetch_tickets(
            category=cat,
            risk_level=risk,
            search_text=search,
            limit=page_size,
            offset=(page - 1) * page_size,
        )
        st.caption(f"Page {page} of {max_page} ({total} tickets)")
        st.dataframe(df, use_container_width=True, hide_index=True)

    with subtab2:
        policy_files = sorted(Path(POLICY_DIR).glob("*.txt"))
        if policy_files:
            selected_policy = st.selectbox("Select Policy Document", [p.name for p in policy_files])
            content = (Path(POLICY_DIR) / selected_policy).read_text(encoding="utf-8")
            st.text_area("Policy Content", value=content, height=420)

    with subtab3:
        logs_df = fetch_audit_logs(limit=50)
        st.dataframe(logs_df, use_container_width=True, hide_index=True)


def main() -> None:
    """Entry point for the Streamlit dashboard."""
    st.title("AI-Powered Banking Support & Fraud Intelligence System")
    pipeline = load_pipeline()
    account_id = render_sidebar(pipeline)

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Support & Fraud Triage",
            "Transaction Fraud ML",
            "Evaluation Metrics",
            "Tickets, Policies & Audit",
        ]
    )
    with tab1:
        render_triage_tab(pipeline, account_id)
    with tab2:
        render_fraud_tab(pipeline)
    with tab3:
        render_eval_tab()
    with tab4:
        render_kb_tab()


if __name__ == "__main__":
    main()
