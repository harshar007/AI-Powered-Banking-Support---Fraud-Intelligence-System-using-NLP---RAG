"""Central configuration constants and filesystem paths."""

from pathlib import Path

BASE_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = BASE_DIR / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
POLICY_DIR: Path = RAW_DATA_DIR / "policies"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
MODELS_DIR: Path = BASE_DIR / "models"
BACKUPS_DIR: Path = BASE_DIR / "backups"
NOTEBOOKS_DIR: Path = BASE_DIR / "notebooks"

DB_PATH: Path = DATA_DIR / "banking_support.db"
TICKETS_CSV: Path = RAW_DATA_DIR / "01_support_tickets.csv"
TRANSACTIONS_CSV: Path = RAW_DATA_DIR / "02_transactions.csv"
QA_PAIRS_JSON: Path = RAW_DATA_DIR / "04_qa_pairs.json"

INTENT_CATEGORIES = [
    "Fraud/Unauthorized",
    "Loan",
    "KYC",
    "Account Access",
]

INTENT_NORMALIZATION_MAP = {
    "fraud": "Fraud/Unauthorized",
    "fraud/unauthorized": "Fraud/Unauthorized",
    "loan": "Loan",
    "kyc": "KYC",
    "account access": "Account Access",
    "general": "Account Access",
}

URGENCY_SENTIMENTS = {"Urgent", "Angry", "Frustrated", "Anxious"}
SENTIMENT_URGENCY_WEIGHTS = {
    "Urgent": 0.95,
    "Angry": 0.90,
    "Frustrated": 0.80,
    "Anxious": 0.70,
    "Confused": 0.45,
    "Neutral": 0.20,
}

RISK_LEVELS = ["Low", "Medium", "High"]

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
INTENT_MODEL_PATH = MODELS_DIR / "intent_classifier.joblib"
RISK_NLP_MODEL_PATH = MODELS_DIR / "query_risk_classifier.joblib"
SENTIMENT_MODEL_PATH = MODELS_DIR / "sentiment_classifier.joblib"
NLP_METRICS_PATH = MODELS_DIR / "nlp_metrics.json"
FRAUD_MODEL_PATH = MODELS_DIR / "fraud_classifier.joblib"
FAISS_INDEX_PATH = MODELS_DIR / "knowledge_base.faiss"
FAISS_METADATA_PATH = MODELS_DIR / "knowledge_metadata.json"
EVAL_REPORT_PATH = PROCESSED_DATA_DIR / "evaluation_report.json"
EVAL_EXCEL_PATH = PROCESSED_DATA_DIR / "model_evaluation_metrics.xlsx"

DEFAULT_TOP_K = 5
HIGH_RISK_AMOUNT_INR = 50000.0
MEDIUM_RISK_AMOUNT_INR = 10000.0
