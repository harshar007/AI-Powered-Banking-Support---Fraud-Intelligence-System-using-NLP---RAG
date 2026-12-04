"""FAISS-backed RAG pipeline over banking policy documents and past support tickets."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import faiss
import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from src.config import (
    DEFAULT_TOP_K,
    EMBEDDING_MODEL_NAME,
    FAISS_INDEX_PATH,
    FAISS_METADATA_PATH,
    MODELS_DIR,
    POLICY_DIR,
    TICKETS_CSV,
)

logger = logging.getLogger(__name__)

_SECTION_RE = re.compile(r"^(\d+\.\s+[A-Z0-9\s\-\(\)/&]+)$")
_TOKEN_RE = re.compile(r"[a-z0-9₹]+")

POLICY_TITLE_MAP = {
    "fraud_handling_policy.txt": "Fraud Handling Policy",
    "kyc_policy.txt": "KYC & AML Policy",
    "loan_processing_policy.txt": "Retail Loan Processing Policy",
    "refund_dispute_policy.txt": "Refund & Dispute Resolution Policy",
}


@dataclass
class RetrievedDocument:
    """Single retrieved knowledge chunk from FAISS."""

    doc_id: str
    source_type: str  # "policy" or "ticket"
    title: str
    section: str
    category: str
    text: str
    metadata: dict[str, Any]
    semantic_score: float
    lexical_score: float
    score: float


class EmbeddingBackend:
    """Encodes text into L2-normalized vectors using SentenceTransformer with TF-IDF+SVD fallback."""

    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL_NAME,
        prefer_transformer: bool = True,
        svd_bundle_path: Path | None = None,
    ) -> None:
        self.model_name = model_name
        self.backend_type = "tfidf_svd"
        self._st_model: Any = None
        self._vectorizer: TfidfVectorizer | None = None
        self._svd: TruncatedSVD | None = None
        self.svd_bundle_path = svd_bundle_path or (MODELS_DIR / "rag_tfidf_svd.joblib")

        if prefer_transformer:
            try:
                from sentence_transformers import SentenceTransformer

                try:
                    self._st_model = SentenceTransformer(
                        model_name, device="cpu", local_files_only=True
                    )
                except Exception:
                    self._st_model = SentenceTransformer(model_name, device="cpu")
                self.backend_type = f"sentence_transformer:{model_name}"
                logger.info("Loaded SentenceTransformer backend: %s", model_name)
            except Exception as exc:
                logger.warning(
                    "Falling back to local TF-IDF+SVD embeddings (%s): %s",
                    model_name,
                    exc,
                )

    def fit(self, corpus: list[str]) -> None:
        """Fit fallback TF-IDF+SVD embedder when transformer backend is unavailable."""
        if self._st_model is not None:
            return
        self._vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), max_features=6000, sublinear_tf=True
        )
        tfidf_matrix = self._vectorizer.fit_transform(corpus)
        n_components = min(256, max(2, min(tfidf_matrix.shape) - 1))
        self._svd = TruncatedSVD(n_components=n_components, random_state=42)
        self._svd.fit(tfidf_matrix)
        self.svd_bundle_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"vectorizer": self._vectorizer, "svd": self._svd}, self.svd_bundle_path)

    def load_fallback_if_needed(self) -> None:
        """Load persisted TF-IDF+SVD embedder if using fallback mode."""
        if self._st_model is not None:
            return
        if self._vectorizer is None and self.svd_bundle_path.exists():
            bundle = joblib.load(self.svd_bundle_path)
            self._vectorizer = bundle["vectorizer"]
            self._svd = bundle["svd"]

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode texts to float32 L2-normalized embeddings."""
        if self._st_model is not None:
            vecs = self._st_model.encode(
                texts, normalize_embeddings=True, show_progress_bar=False
            )
            return np.asarray(vecs, dtype=np.float32)

        self.load_fallback_if_needed()
        if self._vectorizer is None or self._svd is None:
            raise RuntimeError("Fallback embedding backend is not fitted.")
        tfidf = self._vectorizer.transform(texts)
        dense = self._svd.transform(tfidf)
        normed = normalize(dense, norm="l2")
        return np.asarray(normed, dtype=np.float32)


def chunk_policy_documents(policy_dir: Path = POLICY_DIR) -> list[dict[str, Any]]:
    """Split banking policy documents into section-level chunks preserving context."""
    chunks: list[dict[str, Any]] = []
    for path in sorted(policy_dir.glob("*.txt")):
        raw_text = path.read_text(encoding="utf-8")
        lines = [line.rstrip() for line in raw_text.splitlines()]
        doc_title = POLICY_TITLE_MAP.get(path.name, path.stem.replace("_", " ").title())
        category = (
            "Fraud/Unauthorized"
            if "fraud" in path.name or "refund" in path.name
            else "KYC"
            if "kyc" in path.name
            else "Loan"
        )

        header_lines: list[str] = []
        current_section = "Overview"
        current_lines: list[str] = []

        for line in lines:
            stripped = line.strip()
            if _SECTION_RE.match(stripped):
                if current_lines:
                    body = "\n".join(current_lines).strip()
                    if body:
                        chunks.append(
                            {
                                "doc_id": f"{path.stem}::sec_{len(chunks) + 1}",
                                "source_type": "policy",
                                "title": doc_title,
                                "section": current_section,
                                "category": category,
                                "text": f"{doc_title} — {current_section}\n{body}",
                                "metadata": {
                                    "filename": path.name,
                                    "header": " | ".join(header_lines[:2]),
                                },
                            }
                        )
                current_section = stripped
                current_lines = []
            elif not current_lines and len(header_lines) < 3 and stripped:
                header_lines.append(stripped)
            else:
                current_lines.append(line)

        if current_lines:
            body = "\n".join(current_lines).strip()
            if body:
                chunks.append(
                    {
                        "doc_id": f"{path.stem}::sec_{len(chunks) + 1}",
                        "source_type": "policy",
                        "title": doc_title,
                        "section": current_section,
                        "category": category,
                        "text": f"{doc_title} — {current_section}\n{body}",
                        "metadata": {
                            "filename": path.name,
                            "header": " | ".join(header_lines[:2]),
                        },
                    }
                )
    return chunks


def build_ticket_chunks(tickets_csv: Path = TICKETS_CSV) -> list[dict[str, Any]]:
    """Convert historical support tickets into searchable RAG case documents."""
    df = pd.read_csv(tickets_csv)
    chunks: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        text = (
            f"Category: {row['category']} | Issue: {row['query_text']} | "
            f"Risk: {row['risk_level']} | Resolution: {row['resolution_text']}"
        )
        chunks.append(
            {
                "doc_id": str(row["ticket_id"]),
                "source_type": "ticket",
                "title": f"Ticket {row['ticket_id']} ({row['category']})",
                "section": str(row["sub_category"]),
                "category": str(row["category"]),
                "text": text,
                "metadata": {
                    "ticket_id": str(row["ticket_id"]),
                    "query_text": str(row["query_text"]),
                    "resolution_text": str(row["resolution_text"]),
                    "risk_level": str(row["risk_level"]),
                    "sentiment": str(row["sentiment"]),
                    "channel": str(row["channel"]),
                    "escalated": str(row["escalated"]),
                    "resolution_time_minutes": int(row["resolution_time_minutes"]),
                },
            }
        )
    return chunks


def _lexical_overlap_score(query: str, document: str) -> float:
    """Compute normalized token overlap (Jaccard-like recall over query tokens)."""
    q_tokens = {tok for tok in _TOKEN_RE.findall(query.lower()) if len(tok) > 2}
    if not q_tokens:
        return 0.0
    d_tokens = set(_TOKEN_RE.findall(document.lower()))
    hits = len(q_tokens & d_tokens)
    return float(hits / len(q_tokens))


class BankingRAGPipeline:
    """FAISS vector store + hybrid retriever for banking policies and ticket histories."""

    def __init__(
        self,
        index_path: Path = FAISS_INDEX_PATH,
        metadata_path: Path = FAISS_METADATA_PATH,
        prefer_transformer: bool = True,
    ) -> None:
        self.index_path = index_path
        self.metadata_path = metadata_path
        self.prefer_transformer = prefer_transformer
        self.embedder: EmbeddingBackend | None = None
        self.index: faiss.Index | None = None
        self.documents: list[dict[str, Any]] = []
        self.backend_type: str = "uninitialized"

    def build_and_save(
        self,
        policy_dir: Path = POLICY_DIR,
        tickets_csv: Path = TICKETS_CSV,
    ) -> dict[str, Any]:
        """Chunk documents, compute embeddings, build FAISS IndexFlatIP, and persist."""
        policy_chunks = chunk_policy_documents(policy_dir)
        ticket_chunks = build_ticket_chunks(tickets_csv)
        self.documents = policy_chunks + ticket_chunks

        self.embedder = EmbeddingBackend(prefer_transformer=self.prefer_transformer)
        corpus = [doc["text"] for doc in self.documents]
        self.embedder.fit(corpus)
        embeddings = self.embedder.encode(corpus)
        self.backend_type = self.embedder.backend_type

        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)

        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(self.index_path))
        payload = {
            "backend_type": self.backend_type,
            "embedding_dim": int(dim),
            "documents": self.documents,
        }
        self.metadata_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        return {
            "total_documents": len(self.documents),
            "policy_chunks": len(policy_chunks),
            "ticket_chunks": len(ticket_chunks),
            "embedding_dim": int(dim),
            "backend_type": self.backend_type,
        }

    def load_or_build(self) -> None:
        """Load persisted FAISS index and metadata, or build if missing."""
        if self.index_path.exists() and self.metadata_path.exists():
            payload = json.loads(self.metadata_path.read_text(encoding="utf-8"))
            self.documents = payload["documents"]
            saved_backend = payload.get("backend_type", "")
            use_st = self.prefer_transformer and saved_backend.startswith("sentence_transformer")
            self.embedder = EmbeddingBackend(prefer_transformer=use_st)
            if self.embedder.backend_type != saved_backend:
                logger.info(
                    "Embedding backend changed (%s -> %s); rebuilding FAISS index.",
                    saved_backend,
                    self.embedder.backend_type,
                )
                self.build_and_save()
                return
            self.backend_type = self.embedder.backend_type
            self.index = faiss.read_index(str(self.index_path))
        else:
            self.build_and_save()

    def retrieve(
        self,
        query: str,
        intent_hint: str | None = None,
        top_k_policies: int = DEFAULT_TOP_K,
        top_k_tickets: int = 3,
    ) -> dict[str, Any]:
        """Retrieve ranked policies and similar past tickets using hybrid FAISS + lexical score."""
        if self.index is None or self.embedder is None:
            self.load_or_build()
        assert self.index is not None and self.embedder is not None

        q_vec = self.embedder.encode([query])
        search_k = len(self.documents)
        scores, indices = self.index.search(q_vec, search_k)

        candidates: list[RetrievedDocument] = []
        for raw_score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.documents):
                continue
            doc = self.documents[int(idx)]
            sem_score = max(0.0, min(1.0, float(raw_score)))
            lex_score = _lexical_overlap_score(query, doc["text"])
            intent_bonus = (
                0.08
                if intent_hint and doc["category"].lower() == intent_hint.lower()
                else 0.0
            )
            hybrid_score = round(min(1.0, 0.72 * sem_score + 0.28 * lex_score + intent_bonus), 4)
            candidates.append(
                RetrievedDocument(
                    doc_id=doc["doc_id"],
                    source_type=doc["source_type"],
                    title=doc["title"],
                    section=doc["section"],
                    category=doc["category"],
                    text=doc["text"],
                    metadata=doc["metadata"],
                    semantic_score=round(sem_score, 4),
                    lexical_score=round(lex_score, 4),
                    score=hybrid_score,
                )
            )

        policies = sorted(
            [c for c in candidates if c.source_type == "policy"],
            key=lambda x: x.score,
            reverse=True,
        )[:top_k_policies]

        # Deduplicate near-identical ticket templates in top-K results for richer diversity
        ticket_candidates = sorted(
            [c for c in candidates if c.source_type == "ticket"],
            key=lambda x: x.score,
            reverse=True,
        )
        tickets: list[RetrievedDocument] = []
        seen_subcats: set[str] = set()
        for t in ticket_candidates:
            if t.section not in seen_subcats:
                tickets.append(t)
                seen_subcats.add(t.section)
            if len(tickets) >= top_k_tickets:
                break

        top_scores = [p.score for p in policies[:3]] + [t.score for t in tickets[:2]]
        relevance_score = round(float(np.mean(top_scores)) if top_scores else 0.0, 4)

        return {
            "policies": policies,
            "tickets": tickets,
            "retrieval_relevance_score": relevance_score,
            "backend_type": self.backend_type,
        }
