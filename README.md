<div align="center">

# 🛡️ AI-Powered Banking Support & Fraud Intelligence System

### **Multi-Signal NLP · Hybrid FAISS RAG · Dual-Mode XGBoost Fraud ML · 3NF SQLite Audit Engine**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![FAISS](https://img.shields.io/badge/Vector%20Store-FAISS%20IndexFlatIP-009688?style=for-the-badge)](https://github.com/facebookresearch/faiss)
[![XGBoost](https://img.shields.io/badge/Fraud%20ML-XGBoost%20%2B%20RF-EB5424?style=for-the-badge&logo=xgboost&logoColor=white)](https://xgboost.readthedocs.io/)
[![SentenceTransformers](https://img.shields.io/badge/Embeddings-all--MiniLM--L6--v2-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
[![SQLite](https://img.shields.io/badge/Database-SQLite%203NF-003B57?style=for-the-badge&logo=sqlite&logoColor=white)](https://www.sqlite.org/)
[![Docker](https://img.shields.io/badge/Docker-Compose%20Ready-2496ED?style=for-the-badge&logo=docker&logoColor=white)](./docker-compose.yml)

<p align="center">
  <strong>Turn urgent banking tickets and suspicious transactions into policy-cited, SLA-routed, zero-hallucination decisions — 100% offline-first with optional OpenAI & Gemini LLM synthesis.</strong>
</p>

[Architecture](#architecture) •
[Benchmarks](#benchmarks) •
[Core Engines](#core-engines) •
[Dashboard Tour](#dashboard-tour) •
[Database Schema](#database-schema) •
[Quick Start](#quick-start) •
[Project Structure](#project-structure)

</div>

---

## 🎯 Why This System?

Retail banking operations handle thousands of time-critical customer queries daily — unauthorized card debits, OTP phishing, frozen KYC accounts, stalled salary credits, and loan hardship requests. Generic chatbots hallucinate compliance timelines, while standalone fraud models lack customer context.

This platform unifies **NLP triage**, **hybrid vector retrieval**, **tabular transaction fraud ML**, **RBI-aligned SLA routing**, and **3NF SQLite audit persistence** into a single production-structured decision engine:

- **Zero-Hallucination Policy Grounding**: Retrieves exact clauses from 4 official banking SOPs (`Fraud`, `KYC & AML`, `Retail Loans`, `Refund & Dispute`) plus 200 historical ticket resolutions via FAISS before generating a single word.
- **Leakage-Free Dual Fraud Scoring**: Ships both an **Operational XGBoost** scorer (using anomaly flags) and **Behavioral-only XGBoost / Random Forest** models (trained strictly without rule flags to prevent target leakage).
- **Offline-First Resilience**: Runs 100% locally with zero API keys via `all-MiniLM-L6-v2` (plus an automatic `TF-IDF + TruncatedSVD` fallback) and deterministic Grounded RAG Synthesis — with seamless opt-in upgrades to **OpenAI (`gpt-4o-mini`)** or **Google Gemini (`gemini-2.0-flash`)**.
- **Full Auditability & Compliance**: Every analyzed query is logged to a 3NF SQLite database with predicted intent, urgency score, risk drivers, retrieval relevance, and generated response, plus one-click hot database backups.

---

<a id="benchmarks"></a>
## 📊 Verified Benchmark Scorecard

Measured directly on the repository's held-out evaluation sets ([`data/processed/evaluation_report.json`](data/processed/evaluation_report.json) & [`models/knowledge_metadata.json`](models/knowledge_metadata.json)):

| Subsystem | Metric | Verified Score | Evaluation Scope |
| :--- | :--- | :---: | :--- |
| **NLP Intent Engine** | Unseen QA Intent Accuracy | **100.0%** (`1.000` Macro F1) | 20 ground-truth Q&A pairs (`04_qa_pairs.json`) |
| **NLP Risk Engine** | Unseen QA Risk Accuracy | **90.0%** | Hybrid ML + INR amount & policy rule floor |
| **FAISS RAG Retrieval** | Hit@3 / Hit@1 / MRR | **100.0%** / **95.0%** / **0.975** | `229` vectors (`29` policy chunks + `200` tickets), `384-d` |
| **RAG Grounding** | Response Groundedness / Relevance | **69.1%** / **0.479** | Key-term overlap vs. retrieved policy & ticket context |
| **Fraud ML (Operational)** | ROC-AUC / F1 / Accuracy | **1.000** / **1.000** / **1.000** | 2,000 transactions (`400` stratified test, `49` fraud) |
| **Fraud ML (Behavioral)** | XGBoost & Random Forest ROC-AUC | **1.000** / **1.000** | Trained *without* rule flags (`velocity`, `geo`, `high_amount`) |

> [!TIP]
> **Top Behavioral Fraud Signals (XGBoost without flags):** `amount_inr` (`14.04%`), `city_London` (`13.36%`), `Card-Not-Present` (`10.53%`), `NEFT` (`8.04%`), and `E-commerce` (`5.60%`).

---

<a id="architecture"></a>
## 🏗️ End-to-End System Architecture

Orchestrated by `BankingIntelligencePipeline.process_query()` in [`src/pipeline.py`](src/pipeline.py):

```mermaid
flowchart TB
    Q["📩 Customer Query + Optional Account ID"] --> NLP["🧠 Stage 1: BankingNLPAnalyzer<br/>Word(1,2) + Char(3,5) TF-IDF + LogisticRegression<br/>INR/Lakh Amount Extractor & Urgency Scoring"]

    NLP -->|Intent + Amount| DBX["🗄️ Stage 2: SQLite 3NF Cross-Check<br/>fetch_related_transactions() & Fraud Flag Context"]
    DBX -->|tx_fraud_prob >= 0.70| NLP_R["⚖️ Risk Escalation Floor<br/>ML Risk + Policy Thresholds + Linked Tx Risk"]
    NLP --> NLP_R

    NLP_R -->|Intent Hint + Query| RAG["🔍 Stage 3: Hybrid FAISS RAG (229 Vectors)<br/>all-MiniLM-L6-v2 (384-d) / TF-IDF+SVD Fallback<br/>Score = 0.72·Semantic + 0.28·Lexical + 0.08·IntentBonus"]

    RAG -->|Top 5 Policies + Top 3 Diverse Tickets| ACT["⚡ Stage 4: SLA Action Engine<br/>Team Assignment · Escalation Flag · RBI SLA Targets"]
    NLP_R --> ACT

    RAG --> GEN["✍️ Stage 5: Grounded Response Generator<br/>Offline Deterministic Synthesis (Default)<br/>or OpenAI (gpt-4o-mini) / Gemini (gemini-2.0-flash)"]
    ACT --> GEN

    GEN --> AUDIT["🧾 Stage 6: Audit & Persistence<br/>INSERT INTO query_audit_logs (banking_support.db)"]
```

---

<a id="core-engines"></a>
## 🔬 Deep Dive: The 5 Intelligence Engines

<details open>
<summary><b>1. Multi-Signal NLP Triage (<code>src/nlp_models.py</code>)</b></summary>

* **Dual-Granularity Text Representation**: Combines a `FeatureUnion` of word n-grams `(1, 2)` and character boundary n-grams `char_wb (3, 5)` (`max_features=5000` each, sublinear TF) fed into class-balanced `LogisticRegression`.
* **Validation Rigor**: Evaluated with standard `StratifiedKFold`, holdout splits, and `StratifiedGroupKFold` grouped by `sub_category` to test generalization on unseen ticket phrasing templates.
* **Monetary Entity Extraction**: Regex parser extracts Indian currency expressions (`₹10,000`, `Rs. 55,500`, `INR 12000`, `40 lakh` → `₹4,000,000`) to trigger policy risk bands (`₹10,000` Medium band, `> ₹50,000` High band).
* **Conservative Risk Floor**: Combines ML risk probabilities with domain triggers (`unauthorized`, `otp`, `cvv`, `sim swap`, `phishing`, `multiple small`, `lost my job`, `tx_fraud_prob >= 0.70`) and **never downgrades** a High-risk rule match.

</details>

<details>
<summary><b>2. Hybrid FAISS RAG Pipeline (<code>src/rag_pipeline.py</code>)</b></summary>

* **Section-Aware Chunking**: Automatically splits the 4 banking SOP documents into `29` structured policy sections (preserving policy title & section header) alongside `200` historical support ticket case documents (`229` total indexed chunks).
* **Dense + Fallback Embeddings**: Encodes vectors into `384-d` L2-normalized embeddings with `SentenceTransformer("all-MiniLM-L6-v2")` on CPU and indexes them in `faiss.IndexFlatIP`. If transformer weights are unavailable, it automatically builds/loads a `TfidfVectorizer + TruncatedSVD (256-d)` fallback.
* **Hybrid Re-Ranking & Diversity**: Combines dense similarity with lexical token recall and an intent-category boost, then deduplicates historical tickets across `sub_category` in Top-K results so agents see diverse resolutions:
  ```text
  Hybrid Score = min(1.0, 0.72 * Semantic + 0.28 * Lexical + 0.08 * IntentMatch)
  ```

</details>

<details>
<summary><b>3. Dual-Mode Transaction Fraud ML (<code>src/fraud_model.py</code>)</b></summary>

* **Feature Engineering**: Derives `log_amount = log1p(amount_inr)`, `is_night` (`23:00–05:00`), `is_weekend`, standardized numeric features, and one-hot encoded `transaction_type`, `merchant_category`, `city`, and `day_of_week`.
* **Operational vs. Behavioral Models**:
  * `operational_xgb`: Uses full behavioral features + upstream rule flags (`is_international`, `velocity_flag`, `geo_anomaly_flag`, `high_amount_flag`).
  * `behavioral_xgb` & `behavioral_rf`: Strip out rule flags completely and apply class-imbalance weighting (`scale_pos_weight` / `class_weight="balanced"`) to detect intrinsic behavioral fraud patterns without flag leakage.
* **Explainable Risk Tiers**: Outputs both probabilities, maps `>= 0.75` → `High`, `>= 0.35` → `Medium`, `< 0.35` → `Low`, and surfaces human-readable risk drivers.

</details>

<details>
<summary><b>4. SLA-Aware Action Routing Matrix (<code>src/action_engine.py</code>)</b></summary>

| Intent / Trigger Pattern | Primary Recommended Action | Assigned Team | SLA Target |
| :--- | :--- | :--- | :--- |
| **Fraud** (`OTP`, `CVV`, `SIM swap`, `phishing`) | Suspend net/mobile access & block cards | Fraud Risk & Cyber Security Team | Block `< 30 mins`; Team alert `< 1 hr` |
| **Fraud** (`skimming`, `multiple small`, `High risk`) | Block card, raise dispute & chargeback | Fraud Operations & Chargeback Desk | Ack `< 1 hr`; Provisional credit `<= 10 working days` |
| **Fraud** (General merchant dispute) | Verify recurring charges & chargeback | Dispute Resolution Desk | Ack `< 1 hr`; Resolution `30–45 working days` |
| **KYC** (`frozen`, `restricted`, `Medium/High`) | Check OVD queue & priority unfreeze | KYC & AML Compliance Desk | Verification `<= 48 hrs`; Name update `<= 5 working days` |
| **KYC** (`Video KYC` / `V-CIP`) | Re-send V-CIP link & live checklist | Digital Onboarding & V-CIP Support | Immediate link re-issue; same-day completion |
| **Loan** (`lost my job`, `pause`, `moratorium`) | Initiate RBI hardship / EMI restructuring | Retail Credit & Relationship Mgmt | RM outreach `<= 24 hours` |
| **Loan** (`rejected`) | Issue formal reasons & CIBIL improvement plan | Retail Loan Advisory | Rejection reason notice `<= 3 working days` |
| **Account Access** (`salary`, `NEFT`, `RTGS`, `UPI`) | Trace UTR/settlement & RBI auto-reversal | Payments & Clearing Operations | Trace `< 4 hrs`; UPI/IMPS `T+1`, ATM `T+5` (`₹100/day`) |
| **Account Access** (Credential / IPIN lock) | Guide secure IPIN reset (zero OTP/CVV ask) | Digital Banking Support | Immediate self-service or `< 15 min` helpline |

</details>

<details>
<summary><b>5. Zero-Hallucination Response Synthesis (<code>src/response_generator.py</code>)</b></summary>

* **Local Grounded RAG (Default)**: Extracts query-overlapping clauses directly from Top-2 retrieved policy sections, blends high-confidence (`score >= 0.42`) historical ticket guidance, appends the exact SLA action, enforces a mandatory anti-phishing security reminder on fraud queries (*never ask for OTP, PIN, or CVV*), and attaches explicit policy section citations.
* **Optional Cloud LLM Backend**: [`src/response_generator.py`](src/response_generator.py) also supports programmatic `OpenAI` / `Gemini` generation (via `.env` or function parameters), automatically falling back to Local Grounded RAG if the API call fails or times out, while the Streamlit dashboard runs 100% locally via `Local Grounded RAG`.

</details>

---

<a id="dashboard-tour"></a>
## 🖥️ 4-Tab Streamlit Command Center

Launch `app.py` to access a paginated operational dashboard with live sidebar controls (`Local Grounded RAG` offline mode, optional `Link Account ID` SQLite cross-check, Vector Backend status, and one-click hot SQLite backup):

| Tab | What You Can Do |
| :--- | :--- |
| **1. Support & Fraud Triage** | Test sample or custom customer queries, inspect intent/sentiment/risk badges, view risk drivers, review the SLA action checklist, read the policy-cited response, and expand FAISS policy & ticket evidence + SQLite account matches. |
| **2. Transaction Fraud ML** | Simulate live transactions across amount, type, merchant, city, hour, and anomaly flags; compare Operational vs. Behavioral probabilities; inspect Plotly XGBoost feature importances; and browse all `2,000` SQLite transactions with pagination & filters. |
| **3. Evaluation Metrics** | Inspect holdout & unseen QA accuracy, RAG Hit@3, MRR, retrieval relevance, and response groundedness across all 20 ground-truth Q&A pairs — or trigger a live re-evaluation run. |
| **4. Tickets, Policies & Audit** | Search and paginate the `200` normalized support tickets, inspect the full text of all 4 banking policy SOPs, and audit the latest 50 rows persisted in `query_audit_logs`. |

### ⚡ Sample Triage Walkthrough

```text
Input Query:  "I see a transaction of ₹10,000 I didn't make"
──────────────────────────────────────────────────────────────────────────
Intent:       Fraud/Unauthorized     | Sentiment: Urgent (Urgency: 0.95)
Risk Level:   🔴 HIGH RISK           | Trigger:   Unauthorized debit + ₹10k–₹50k fraud band
Primary Act:  Block card immediately, raise dispute & escalate
Team & SLA:   Fraud Operations & Chargeback Desk | Block < 30 mins; Credit <= 10 working days
Top Policy:   Fraud Handling Policy (5. RISK CLASSIFICATION / 4. BANK RESPONSE SLA)
Audit Trail:  Persisted to SQLite `query_audit_logs`
```

---

<a id="database-schema"></a>
## 🗄️ Normalized 3NF SQLite Schema

Managed by [`src/database.py`](src/database.py) with foreign-key enforcement (`PRAGMA foreign_keys = ON`), **7 normalized tables**, **12 B-tree indexes**, idempotent CSV ingestion, server-side `LIMIT/OFFSET` pagination, and timestamped hot backups (`sqlite3.Connection.backup`) into [`backups/`](backups/).

```mermaid
erDiagram
    customers ||--o{ support_tickets : raises
    channels ||--o{ support_tickets : receives
    accounts ||--o{ transactions : owns
    merchants ||--o{ transactions : processes

    customers {
        TEXT customer_id PK
        TEXT created_at
    }
    channels {
        INTEGER channel_id PK
        TEXT channel_name UK
    }
    support_tickets {
        TEXT ticket_id PK
        TEXT customer_id FK
        INTEGER channel_id FK
        TEXT category
        TEXT sub_category
        TEXT query_text
        TEXT sentiment
        TEXT risk_level
        TEXT resolution_text
        INTEGER resolution_time_minutes
        INTEGER customer_satisfaction
        TEXT escalated
    }
    accounts {
        TEXT account_id PK
        TEXT created_at
    }
    merchants {
        INTEGER merchant_id PK
        TEXT merchant_name
        TEXT merchant_category
    }
    transactions {
        TEXT transaction_id PK
        TEXT account_id FK
        INTEGER merchant_id FK
        REAL amount_inr
        TEXT transaction_type
        TEXT city
        INTEGER hour_of_day
        INTEGER is_international
        INTEGER velocity_flag
        INTEGER geo_anomaly_flag
        INTEGER high_amount_flag
        INTEGER fraud_label
    }
    query_audit_logs {
        INTEGER log_id PK
        TEXT created_at
        TEXT query_text
        TEXT predicted_intent
        REAL intent_confidence
        REAL urgency_score
        TEXT risk_level
        TEXT suggested_action
        REAL retrieval_score
        TEXT response_text
    }
```

---

<a id="quick-start"></a>
## 🚀 Quick Start

### Option A — Local Python Environment (Windows PowerShell)

```powershell
# 1. Create & activate virtual environment (skip creation if .venv already exists)
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Enable OpenAI or Gemini LLM generation
Copy-Item .env.example .env
# Edit .env to add OPENAI_API_KEY or GEMINI_API_KEY (leave blank for 100% offline mode)

# 4. Launch the Streamlit Command Center
streamlit run app.py
```

<details>
<summary><b>Linux / macOS Setup Commands</b></summary>

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # optional
streamlit run app.py
```

</details>

### Option B — Docker & Docker Compose (Zero Local Setup)

The [`Dockerfile`](Dockerfile) uses `python:3.12-slim` with CPU-only PyTorch and pre-downloads `all-MiniLM-L6-v2` at build time so the container runs cleanly offline with persistent volume mounts for `./data`, `./models`, and `./backups`.

```powershell
# Build & start on http://localhost:8501
docker compose up --build -d

# Check container health or stop
docker compose ps
docker compose down
```

### 🧪 Run Automated Test Suite

Covers 3NF SQLite ingestion/pagination/backups ([`tests/test_database.py`](tests/test_database.py)), INR regex extraction, NLP triage & Fraud ML scoring ([`tests/test_nlp_and_fraud.py`](tests/test_nlp_and_fraud.py)), and end-to-end RAG + QA threshold checks ([`tests/test_rag_and_pipeline.py`](tests/test_rag_and_pipeline.py)):

```powershell
# Local
pytest -v

# Inside Docker
docker compose run --rm banking-ai pytest -v
```

---

<a id="project-structure"></a>
## 📂 Project Structure

```text
├── app.py                                  # 4-tab Streamlit dashboard (Triage, Fraud ML, Eval, KB & Audit)
├── Dockerfile                              # python:3.12-slim + CPU PyTorch + pre-cached MiniLM-L6-v2
├── docker-compose.yml                      # Port 8501 + persistent ./data, ./models, ./backups volumes
├── pyproject.toml                          # Package metadata & pytest configuration
├── requirements.txt                        # Pinned minimum dependency versions
├── .env.example                            # Optional OpenAI / Gemini API key template
├── data/
│   ├── banking_support.db                  # Normalized 3NF SQLite database (7 tables, 12 indexes)
│   ├── processed/
│   │   └── evaluation_report.json          # Saved NLP, Fraud ML & RAG QA benchmark report
│   └── raw/
│       ├── 01_support_tickets.csv          # 200 labeled support tickets (4 categories)
│       ├── 02_transactions.csv             # 2,000 labeled transactions (244 fraud / ~12.2%)
│       ├── 04_qa_pairs.json                # 20 ground-truth Q&A pairs with expected policy_ref & actions
│       └── policies/                       # 4 official banking SOPs (29 indexed policy sections)
│           ├── fraud_handling_policy.txt
│           ├── kyc_policy.txt
│           ├── loan_processing_policy.txt
│           └── refund_dispute_policy.txt
├── models/                                 # Persisted ML & vector artifacts
│   ├── intent_classifier.joblib            # Word+Char TF-IDF + LogisticRegression
│   ├── sentiment_classifier.joblib         # Sentiment & urgency model
│   ├── query_risk_classifier.joblib        # Query risk classifier
│   ├── fraud_classifier.joblib             # Operational XGB + Behavioral XGB & RF bundle
│   ├── knowledge_base.faiss                # FAISS IndexFlatIP (229 × 384-d vectors)
│   └── knowledge_metadata.json             # Chunk text, section metadata & backend signature
├── notebooks/                              # Executed research & training notebooks
│   ├── 01_eda_and_database.ipynb           # EDA, data quality checks & 3NF SQLite normalization
│   ├── 02_nlp_and_fraud_models.ipynb       # NLP & XGBoost/RF fraud training + feature importance
│   └── 03_rag_pipeline_eval.ipynb          # FAISS RAG workflow & 20-pair QA evaluation
├── src/                                    # Modular production Python package
│   ├── config.py                           # Central paths, risk thresholds & urgency weights
│   ├── database.py                         # 3NF SQLite schema, ingestion, pagination & hot backups
│   ├── nlp_models.py                       # Intent, sentiment/urgency, INR extraction & risk engine
│   ├── fraud_model.py                      # Feature engineering & dual-mode XGBoost/RF fraud scorer
│   ├── rag_pipeline.py                     # Section chunker, MiniLM/SVD embedder & hybrid FAISS retriever
│   ├── action_engine.py                    # Team routing & RBI/bank SLA recommendation engine
│   ├── response_generator.py               # Offline Grounded RAG synthesis + optional OpenAI/Gemini
│   ├── evaluation.py                       # End-to-end Hit@K, MRR, Groundedness & Accuracy suite
│   └── pipeline.py                         # Unified BankingIntelligencePipeline orchestrator
├── tests/                                  # Pytest unit & integration test suite (8 tests)
└── backups/                                # Timestamped hot SQLite backups
```

---

## 📓 Research & Experimentation Notebooks

All three notebooks in [`notebooks/`](notebooks/) are executed end-to-end and mirror the production `src/` modules:
1. [`01_eda_and_database.ipynb`](notebooks/01_eda_and_database.ipynb) — Exploratory analysis of tickets & transactions, class balance checks, and 3NF SQLite schema normalization.
2. [`02_nlp_and_fraud_models.ipynb`](notebooks/02_nlp_and_fraud_models.ipynb) — Word/char TF-IDF NLP training, leakage-free behavioral vs. operational XGBoost/RF training, and feature importance plots.
3. [`03_rag_pipeline_eval.ipynb`](notebooks/03_rag_pipeline_eval.ipynb) — FAISS `IndexFlatIP` indexing, hybrid retrieval demonstrations, and full 20-pair QA evaluation.

---

<div align="center">
  <sub>Built with synthetic Indian banking datasets (INR, RBI/PMLA/FEMA policy simulations) — zero real PII.</sub>
</div>
