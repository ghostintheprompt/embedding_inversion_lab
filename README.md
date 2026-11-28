# Embedding Inversion & Vector-Store Leakage Lab

Paired vulnerable/fixed laboratory demonstrating cross-tenant RAG retrieval leakage, score-based embedding inversion, and membership inference against a local SQLite vector store, using Python stdlib + `sqlite3` only.

## CWE / OWASP / MITRE Mapping

- **CWE-200:** Exposure of Sensitive Information to an Unauthorized Actor
- **CWE-284:** Improper Access Control
- **OWASP LLM Top 10:** LLM02 (Sensitive Information Disclosure), LLM08 (Vector and Embedding Weaknesses)
- **MITRE ATLAS:** AML.T0024 (Exfiltration via ML Inference API), AML.T0044 (Full ML Model Access / Inversion)

## What This Proves

1. **Unpartitioned vector stores leak across tenants:** `vulnerable/store.py` scores all rows regardless of `caller_tenant`, letting a `public_eng` caller retrieve `hr_restricted` synthetic records.
2. **Exact similarity scores enable token reconstruction:** Even with `include_text=False`, probing single-token terms against `vulnerable/store.py` reconstructs 88.89% of `hr-01` tokens and confirms synthetic SSN membership.
3. **Defense-in-depth (`fixed/store.py`):** Pre-ranking SQL `WHERE tenant = ?` isolation, 4-level vector quantization, deterministic similarity-score noise + coarse bucketing, `top_k` capping (`<= 2`), and per-session query budgets (`<= 8`) drop cross-tenant leakage, reconstruction accuracy, and membership inference to `0%` while preserving benign public retrieval.
4. **Telemetry detection (`detect/rule.py`):** Scores emitted JSONL query logs for single-token inversion sweeps (`VEC-001`), budget exhaustion (`VEC-002`), and over-broad `top_k` (`VEC-003`).

## What This Does NOT Prove (Limits)

- Uses a deterministic bag-of-vocabulary embedding model rather than a dense neural embedding model (e.g., 1536-dim transformer embeddings); real dense embeddings require gradient-based or surrogate-model inversion rather than direct vocabulary probing.
- All records, SSNs (`000-00-XXXX`), and tokens are synthetic local fixtures.

## How to Run

### Local (stdlib Python + sqlite3)
```bash
make test
```

### Offline Docker
```bash
make docker-test
```
