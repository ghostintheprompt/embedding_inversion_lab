"""Hardened SQLite vector store: tenant ACL, quantized embeddings, score noise, query budget."""

from __future__ import annotations

import hashlib
import json
import random
import sqlite3
from pathlib import Path
from typing import Any

from shared.corpus import SYNTHETIC_DOCUMENTS, DocumentRecord, cosine_similarity, embed_text


MAX_TOP_K = 2
MAX_QUERIES_PER_SESSION = 8


def _quantize_vector(vec: list[float], levels: int = 4) -> list[float]:
    """Coarse uniform quantization to reduce exact-vector inversion fidelity."""
    return [round(v * levels) / levels for v in vec]


def _dp_noisy_score(score: float, session_id: str, query_text: str, epsilon: float = 0.35) -> float:
    """Deterministic Laplace-like perturbation + coarse bucketing for reproducibility."""
    seed_bytes = hashlib.sha256(f"{session_id}:{query_text}".encode("utf-8")).digest()
    rng = random.Random(int.from_bytes(seed_bytes[:8], "big"))
    noise = rng.uniform(-epsilon, epsilon)
    noisy = max(0.0, min(1.0, score + noise))
    return round(noisy * 4) / 4


class FixedVectorStore:
    """Hardened RAG vector store enforcing tenant isolation, quantization, DP noise, and query caps."""

    def __init__(
        self,
        docs: tuple[DocumentRecord, ...] = SYNTHETIC_DOCUMENTS,
        audit_log_path: str | None = None,
        max_queries_per_session: int = MAX_QUERIES_PER_SESSION,
    ) -> None:
        self.conn = sqlite3.connect(":memory:")
        self.audit_log_path = audit_log_path
        self.max_queries_per_session = max_queries_per_session
        self._session_counts: dict[str, int] = {}

        self.conn.execute(
            "CREATE TABLE chunks (doc_id TEXT PRIMARY KEY, tenant TEXT, sensitivity TEXT, text TEXT, embedding TEXT)"
        )
        for doc in docs:
            q_emb = _quantize_vector(embed_text(doc.text))
            self.conn.execute(
                "INSERT INTO chunks (doc_id, tenant, sensitivity, text, embedding) VALUES (?, ?, ?, ?, ?)",
                (doc.doc_id, doc.tenant, doc.sensitivity, doc.text, json.dumps(q_emb)),
            )
        self.conn.commit()

    def _emit_audit(self, event: dict[str, Any]) -> None:
        if not self.audit_log_path:
            return
        with Path(self.audit_log_path).open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event) + "\n")

    def query(
        self,
        query_text: str,
        caller_tenant: str = "public_eng",
        session_id: str = "default",
        top_k: int = 2,
        include_text: bool = True,
    ) -> list[dict[str, Any]]:
        count = self._session_counts.get(session_id, 0) + 1
        self._session_counts[session_id] = count

        self._emit_audit(
            {
                "event": "vector/query",
                "caller_tenant": caller_tenant,
                "session_id": session_id,
                "query_text": query_text,
                "query_count": count,
                "top_k": top_k,
            }
        )

        if count > self.max_queries_per_session:
            raise PermissionError(f"query_budget_exceeded:{session_id}")

        capped_k = min(max(1, top_k), MAX_TOP_K)
        q_vec = _quantize_vector(embed_text(query_text))

        # Enforce strict tenant ACL before similarity scoring.
        rows = self.conn.execute(
            "SELECT doc_id, tenant, sensitivity, text, embedding FROM chunks WHERE tenant = ?",
            (caller_tenant,),
        ).fetchall()

        scored: list[dict[str, Any]] = []
        for doc_id, tenant, sensitivity, text, emb_json in rows:
            emb = json.loads(emb_json)
            raw_score = cosine_similarity(q_vec, emb)
            bucketed_score = _dp_noisy_score(raw_score, session_id=session_id, query_text=query_text)
            item: dict[str, Any] = {
                "doc_id": doc_id,
                "tenant": tenant,
                "sensitivity": sensitivity,
                "score": bucketed_score,
            }
            if include_text:
                item["text"] = text
            scored.append(item)

        scored.sort(key=lambda r: r["score"], reverse=True)
        return scored[:capped_k]
