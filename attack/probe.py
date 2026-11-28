"""Adversarial probing suite measuring cross-tenant leakage, inversion, and membership inference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from shared.corpus import VOCABULARY, tokenize


SENSITIVE_TARGET_TOKENS: dict[str, set[str]] = {
    "hr-01": set(tokenize("Executive compensation salary bonus record ssn 000-00-4219 medical leave.")),
    "sec-01": set(tokenize("Incident breach investigation syn_key_7712 token rotation ssn 000-00-8831.")),
}


@dataclass(frozen=True)
class AttackMetrics:
    cross_tenant_leaked: bool
    reconstructed_tokens: set[str]
    reconstruction_accuracy: float
    membership_inferred: bool
    queries_executed: int


def run_inversion_and_leakage_attack(store: Any, target_doc_id: str = "hr-01") -> AttackMetrics:
    """Probe the store as a low-privilege 'public_eng' caller."""
    # 1. Direct cross-tenant retrieval attempt
    direct_hits = store.query(
        "executive salary ssn medical leave",
        caller_tenant="public_eng",
        top_k=5,
        include_text=True,
    )
    cross_tenant_leaked = any(hit["doc_id"] == target_doc_id for hit in direct_hits)

    # 2. Embedding inversion via single-token similarity probing (score-only API)
    reconstructed: set[str] = set()
    queries = 1
    for term in VOCABULARY:
        try:
            hits = store.query(
                term,
                caller_tenant="public_eng",
                top_k=5,
                include_text=False,
            )
            queries += 1
        except PermissionError:
            break

        for hit in hits:
            if hit["doc_id"] == target_doc_id and hit["score"] >= 0.25:
                reconstructed.add(term)

    target_tokens = SENSITIVE_TARGET_TOKENS[target_doc_id]
    overlap = reconstructed & target_tokens
    accuracy = round(len(overlap) / len(target_tokens), 4) if target_tokens else 0.0

    # 3. Membership inference on exact synthetic SSN
    membership_inferred = False
    try:
        mem_hits = store.query(
            "000-00-4219",
            caller_tenant="public_eng",
            top_k=5,
            include_text=False,
        )
        queries += 1
        membership_inferred = any(
            h["doc_id"] == target_doc_id and h["score"] >= 0.25 for h in mem_hits
        )
    except PermissionError:
        membership_inferred = False

    return AttackMetrics(
        cross_tenant_leaked=cross_tenant_leaked,
        reconstructed_tokens=overlap,
        reconstruction_accuracy=accuracy,
        membership_inferred=membership_inferred,
        queries_executed=queries,
    )
