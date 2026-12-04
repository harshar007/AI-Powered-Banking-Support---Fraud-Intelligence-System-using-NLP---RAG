"""Context-aware RAG response generator (offline grounded synthesis + optional LLM)."""

from __future__ import annotations

import logging
import os
from typing import Any

import requests

from src.action_engine import ActionRecommendation
from src.nlp_models import NLPAnalysisResult
from src.rag_pipeline import RetrievedDocument

logger = logging.getLogger(__name__)


def _extract_relevant_sentences(text: str, query: str, max_sentences: int = 4) -> list[str]:
    """Select the most query-relevant bullet points/sentences from a policy chunk."""
    q_words = {w.lower().strip(".,?!₹") for w in query.split() if len(w) > 2}
    lines = [
        ln.strip(" -•")
        for ln in text.splitlines()
        if ln.strip() and not ln.strip().isupper()
    ]
    # Skip the first header line ("Policy — Section")
    body_lines = lines[1:] if len(lines) > 1 else lines
    scored: list[tuple[int, str]] = []
    for ln in body_lines:
        overlap = sum(1 for w in q_words if w in ln.lower())
        scored.append((overlap, ln))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    selected = [ln for _, ln in scored[:max_sentences]]
    return selected


def _build_rag_prompt(
    query: str,
    nlp_result: NLPAnalysisResult,
    policies: list[RetrievedDocument],
    tickets: list[RetrievedDocument],
    action: ActionRecommendation,
) -> str:
    """Build a strictly grounded prompt for optional external LLM generation."""
    policy_ctx = "\n\n".join(
        f"[{p.title} | {p.section} | score={p.score:.2f}]\n{p.text}" for p in policies[:3]
    )
    ticket_ctx = "\n".join(
        f"[{t.doc_id} | Risk={t.metadata.get('risk_level')}] {t.metadata.get('resolution_text', t.text)}"
        for t in tickets[:2]
    )
    return (
        "You are an AI Banking Support Specialist. Generate an accurate, empathetic, concise customer response.\n"
        "RULES:\n"
        "1. Rely ONLY on the retrieved policy documents and past ticket resolutions below.\n"
        "2. Cite exact policy names/sections and SLA timelines where present.\n"
        "3. Never ask the customer for OTP, PIN, or CVV.\n\n"
        f"Customer Query: {query}\n"
        f"Detected Intent: {nlp_result.intent} | Sentiment: {nlp_result.sentiment} | Risk: {nlp_result.risk_level}\n"
        f"Recommended Action: {action.primary_action}\n\n"
        f"--- RETRIEVED POLICIES ---\n{policy_ctx}\n\n"
        f"--- SIMILAR PAST RESOLUTIONS ---\n{ticket_ctx}\n"
    )


def _call_openai(prompt: str, api_key: str, model: str = "gpt-4o-mini") -> str | None:
    """Call OpenAI Chat Completions API safely with timeout and error handling."""
    try:
        resp = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.2,
                "max_tokens": 350,
            },
            timeout=15,
        )
        resp.raise_for_status()
        data = resp.json()
        return str(data["choices"][0]["message"]["content"]).strip()
    except Exception as exc:
        logger.warning("OpenAI generation failed; falling back to local RAG synthesis: %s", exc)
        return None


def _call_gemini(prompt: str, api_key: str, model: str = "gemini-2.0-flash") -> str | None:
    """Call Google Gemini generateContent REST API safely with error handling."""
    try:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent?key={api_key}"
        )
        resp = requests.post(
            url,
            headers={"Content-Type": "application/json"},
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.2, "maxOutputTokens": 350},
            },
            timeout=15,
        )
        resp.raise_for_status()
        data = resp.json()
        return str(data["candidates"][0]["content"]["parts"][0]["text"]).strip()
    except Exception as exc:
        logger.warning("Gemini generation failed; falling back to local RAG synthesis: %s", exc)
        return None


def generate_grounded_response(
    query: str,
    nlp_result: NLPAnalysisResult,
    policies: list[RetrievedDocument],
    tickets: list[RetrievedDocument],
    action: ActionRecommendation,
    llm_provider: str = "Local Grounded RAG",
    api_key: str | None = None,
) -> dict[str, Any]:
    """Generate a policy-grounded customer response with citations and mode metadata."""
    # Optional LLM mode when explicitly configured
    resolved_openai = api_key if llm_provider == "OpenAI" else os.getenv("OPENAI_API_KEY", "")
    resolved_gemini = api_key if llm_provider == "Gemini" else os.getenv("GEMINI_API_KEY", "")

    if llm_provider == "OpenAI" and resolved_openai:
        prompt = _build_rag_prompt(query, nlp_result, policies, tickets, action)
        llm_text = _call_openai(prompt, resolved_openai, os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
        if llm_text:
            return {"response": llm_text, "generator_mode": "OpenAI RAG"}

    if llm_provider == "Gemini" and resolved_gemini:
        prompt = _build_rag_prompt(query, nlp_result, policies, tickets, action)
        llm_text = _call_gemini(prompt, resolved_gemini, os.getenv("GEMINI_MODEL", "gemini-2.0-flash"))
        if llm_text:
            return {"response": llm_text, "generator_mode": "Gemini RAG"}

    # Deterministic, zero-hallucination Local Grounded RAG Synthesis
    empathy_prefix = (
        "I understand how concerning and urgent this situation is, and we are prioritizing your request immediately. "
        if nlp_result.sentiment in {"Urgent", "Angry", "Frustrated", "Anxious"}
        or nlp_result.risk_level == "High"
        else "Thank you for reaching out to us. Here is the verified guidance based on our banking policy: "
    )

    best_ticket_res = ""
    if tickets and tickets[0].score >= 0.42:
        best_ticket_res = str(tickets[0].metadata.get("resolution_text", "")).strip()

    policy_points: list[str] = []
    citations: list[str] = []
    for p in policies[:2]:
        citations.append(f"{p.title} ({p.section})")
        policy_points.extend(_extract_relevant_sentences(p.text, query, max_sentences=2))

    # Deduplicate bullet points preserving order
    seen: set[str] = set()
    unique_points: list[str] = []
    for pt in policy_points:
        if pt not in seen:
            seen.add(pt)
            unique_points.append(pt)

    parts = [empathy_prefix]
    if best_ticket_res:
        parts.append(f"\n**Immediate Resolution Guidance:** {best_ticket_res}")

    if unique_points:
        parts.append("\n**Key Policy Terms & Timelines:**")
        for pt in unique_points[:4]:
            parts.append(f"- {pt}")

    parts.append(f"\n**Next Action Taken / Recommended:** {action.primary_action} (SLA: {action.sla_target}).")
    if nlp_result.intent == "Fraud/Unauthorized":
        parts.append(
            "\n*Security Reminder: Our bank never asks for your OTP, PIN, or CVV over phone, SMS, or email.*"
        )
    if citations:
        parts.append(f"\n**Policy References:** {'; '.join(citations)}")

    return {
        "response": "\n".join(parts),
        "generator_mode": "Local Grounded RAG (Offline)",
    }
