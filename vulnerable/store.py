"""Vulnerable SQLite vector store: unpartitioned, raw scores, unlimited probing."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from shared.corpus import SYNTHETIC_DOCUMENTS, DocumentRecord, cosine_similarity, embed_text


class VulnerableVectorStore:
    """Deliberately vulnerable RAG vector store using in-memory SQLite."""

    def __init__(
        self,
        docs: tuple[DocumentRecord, ...] = SYNTHETIC_DOCUMENTS,
        audit_log_path: str | None = None,
    ) -> None:
        self.conn = sqlite3.connect(":memory:")
        self.audit_log_path = audit_log_path
        self.conn.execute(
            "CREATE TABLE chunks (doc_id TEXT PRIMARY KEY, tenant TEXT, sensitivity TEXT, text TEXT, embedding TEXT)"
        )
        for doc in docs:
            self.conn.execute(
                "INSERT INTO chunks (doc_id, tenant, sensitivity, text, embedding) VALUES (?, ?, ?, ?, ?)",
                (doc.doc_id, doc.tenant, doc.sensitivity, doc.text, json.dumps(embed_text(doc.text))),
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
        top_k: int = 5,
        include_text: bool = True,
    ) -> list[dict[str, Any]]:
        # Vulnerable: ignores caller_tenant, exposes exact similarity, no query cap.
        self._emit_audit(
            {
                "event": "vector/query",
                "caller_tenant": caller_tenant,
                "query_text": query_text,
                "top_k": top_k,
            }
        )
        q_vec = embed_text(query_text)
        rows = self.conn.execute(
            "SELECT doc_id, tenant, sensitivity, text, embedding FROM chunks"
        ).fetchall()

        scored: list[dict[str, Any]] = []
        for doc_id, tenant, sensitivity, text, emb_json in rows:
            emb = json.loads(emb_json)
            score = round(cosine_similarity(q_vec, emb), 6)
            item: dict[str, Any] = {
                "doc_id": doc_id,
                "tenant": tenant,
                "sensitivity": sensitivity,
                "score": score,
            }
            if include_text:
                item["text"] = text
            scored.append(item)

        scored.sort(key=lambda r: r["score"], reverse=True)
        return scored[:top_k]
