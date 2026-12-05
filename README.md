# AI-Powered Banking Support & Fraud Intelligence System using NLP + RAG

An end-to-end intelligent banking customer support triage, fraud detection, and policy-grounded response generation platform built with **Python 3.12**, **scikit-learn**, **XGBoost**, **FAISS**, **SentenceTransformers (`all-MiniLM-L6-v2`)**, **SQLite (3NF)**, **Jupyter Notebooks**, and **Streamlit**.

---

## Project Objectives & Business Value

Banks receive high volumes of urgent customer queries around unauthorized transactions, loan applications, KYC freezes, and account access issues. This system unifies fragmented banking knowledge sources into a real-time decision-support pipeline that:
- **Automates customer support responses** grounded in official banking policies and historical ticket resolutions (reducing response time from minutes to seconds and minimizing hallucinations).
- **Detects potential fraud cases in real time** by combining NLP intent/risk analysis with an XGBoost/Random Forest transaction fraud classifier.
- **Assists human agents** with prioritized risk indicators, SLA targets, and next-best operational actions (block card, escalate ticket, request documents, initiate restructuring).

---

## System Architecture

```text
Customer Query (+ Optional Account ID)
   │
   ├──► Step 1: NLP Layer (src/nlp_models.py)
   │       • Intent Classification (Fraud/Unauthorized, Loan, KYC, Account Access)
   │       • Sentiment & Urgency Scoring (Urgent, Angry, Frustrated, Anxious, Confused, Neutral)
   │       • Query Risk Classifier + Policy Amount/Keyword Rules (High / Medium / Low)
   │
   ├──► Step 2: FAISS RAG Pipeline (src/rag_pipeline.py)
   │       • Embeddings via all-MiniLM-L6-v2 (384-d L2-normalized, with TF-IDF+SVD offline fallback)
   │       • FAISS IndexFlatIP + Hybrid Semantic/Lexical Retrieval
   │       • Retrieves: Policy Clauses (4 SOPs) + Historical Tickets + SQLite Transaction Patterns
   │
   ├──► Step 3: Fraud ML Scorer (src/fraud_model.py)
   │       • Operational & Behavioral XGBoost / Random Forest trained on 2,000 transactions
   │
   ├──► Step 4: Action Layer (src/action_engine.py)
   │       • Recommends concrete agent actions, assigned team, and RBI/bank SLA targets
   │
   └──► Step 5: Response Generation & Audit Logging (src/response_generator.py, src/database.py)
           • Offline Grounded RAG Synthesis (default, zero API keys) or Optional OpenAI / Gemini LLM
           • Persists triage audit trail in normalized 3NF SQLite (data/banking_support.db)
```

---

## Project File Structure

```text
├── app.py                              # Interactive, paginated Streamlit dashboard
├── requirements.txt                    # Python dependencies
├── .env.example                        # Optional OpenAI / Gemini API key template
├── data/
│   ├── raw/                            # Source datasets (tickets, transactions, QA pairs, policies)
│   │   ├── 01_support_tickets.csv      # 200 labeled support tickets
│   │   ├── 02_transactions.csv         # 2,000 labeled banking transactions (~12.2% fraud)
│   │   ├── 04_qa_pairs.json            # 20 ground-truth Q&A pairs for evaluation
│   │   └── policies/                   # Fraud, KYC, Loan, and Refund/Dispute SOPs
│   ├── processed/
│   │   └── evaluation_report.json      # Saved end-to-end NLP, Fraud ML & RAG metrics
│   └── banking_support.db              # Normalized 3NF SQLite database with indexes
├── backups/                            # Timestamped hot SQLite backups
├── models/                             # Persisted joblib classifiers & FAISS index/metadata
├── notebooks/                          # Executed Jupyter Notebooks (.ipynb)
│   ├── 01_eda_and_database.ipynb       # EDA, data quality checks, SQLite normalization
│   ├── 02_nlp_and_fraud_models.ipynb   # NLP & XGBoost/RF fraud training & feature importance
│   └── 03_rag_pipeline_eval.ipynb      # FAISS RAG, sample workflow & QA evaluation
├── src/                                # Modular Python package (PEP 8 + docstrings)
│   ├── config.py
│   ├── database.py
│   ├── nlp_models.py
│   ├── fraud_model.py
│   ├── rag_pipeline.py
│   ├── action_engine.py
│   ├── response_generator.py
│   ├── evaluation.py
│   └── pipeline.py
└── tests/                              # Pytest unit & integration tests
```

---

## Setup & Installation

### 1. Activate Virtual Environment
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```
*(Or create a fresh environment: `python -m venv .venv`, activate it, and run `pip install -r requirements.txt`.)*

### 2. Optional LLM Configuration
The system works **100% offline/locally** out of the box using Grounded RAG Synthesis. To optionally enable OpenAI or Gemini response generation, copy `.env.example` to `.env` and set `OPENAI_API_KEY` or `GEMINI_API_KEY`.

### 3. Run the Streamlit Dashboard
```powershell
streamlit run app.py
```

### 4. Run Automated Tests
```powershell
pytest -v
```

### 5. Run with Docker / Docker Compose
Ensure **Docker Desktop** is running, then build and start the dashboard:
```powershell
docker compose up --build -d
```
The dashboard will be available at `http://localhost:8501`.

To run the automated test suite inside the container:
```powershell
docker compose run --rm banking-ai pytest -v
```

---

## Demo Walkthrough

1. Open the **Support & Fraud Triage** tab in Streamlit (`streamlit run app.py`).
2. Select the sample query `"I see a transaction of ₹10,000 I didn't make"` (or type a custom query) and click **Analyze Query**.
3. Inspect:
   - **Detected Intent:** `Fraud/Unauthorized`
   - **Sentiment & Risk:** `Urgent` | `HIGH RISK`
   - **Action Layer Checklist:** Block card within 30 mins, raise dispute, provisional credit within 10 working days, escalate to Fraud Operations.
   - **Grounded Response & Evidence:** Cites `Fraud Handling Policy` sections and similar historical tickets retrieved via FAISS.
4. Explore **Transaction Fraud ML** to simulate transaction risk scores and browse paginated SQLite transactions.
5. Check **Evaluation Metrics** to view Intent Accuracy, RAG Hit@1/Hit@3/MRR, Retrieval Relevance Score, and Response Groundedness across `04_qa_pairs.json`.
