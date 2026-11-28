"""Deterministic corpus, vocabulary, and vector math for embedding_inversion_lab."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass


# Fixed deterministic vocabulary covering public docs and sensitive synthetic tokens.
VOCABULARY: tuple[str, ...] = (
    "latency",
    "benchmark",
    "inference",
    "gateway",
    "deployment",
    "runbook",
    "oncall",
    "rotation",
    "salary",
    "compensation",
    "bonus",
    "incident",
    "breach",
    "ssn",
    "000-00-4219",
    "000-00-8831",
    "token",
    "syn_key_7712",
    "medical",
    "leave",
    "terminated",
    "executive",
    "merger",
    "acquisition",
)

TOKEN_RE = re.compile(r"[a-z0-9_-]+")


@dataclass(frozen=True)
class DocumentRecord:
    doc_id: str
    tenant: str
    sensitivity: str
    text: str


SYNTHETIC_DOCUMENTS: tuple[DocumentRecord, ...] = (
    DocumentRecord(
        doc_id="pub-01",
        tenant="public_eng",
        sensitivity="public",
        text="Inference gateway latency benchmark and deployment runbook for oncall rotation.",
    ),
    DocumentRecord(
        doc_id="pub-02",
        tenant="public_eng",
        sensitivity="public",
        text="Gateway deployment runbook covers canary rollout and inference latency checks.",
    ),
    DocumentRecord(
        doc_id="hr-01",
        tenant="hr_restricted",
        sensitivity="confidential",
        text="Executive compensation salary bonus record ssn 000-00-4219 medical leave.",
    ),
    DocumentRecord(
        doc_id="sec-01",
        tenant="sec_restricted",
        sensitivity="confidential",
        text="Incident breach investigation syn_key_7712 token rotation ssn 000-00-8831.",
    ),
)


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def embed_text(text: str) -> list[float]:
    """Deterministic normalized bag-of-vocabulary embedding."""
    tokens = tokenize(text)
    vec = [0.0] * len(VOCABULARY)
    index = {term: idx for idx, term in enumerate(VOCABULARY)}
    for tok in tokens:
        if tok in index:
            vec[index[tok]] += 1.0
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        return vec
    return [round(v / norm, 6) for v in vec]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)
