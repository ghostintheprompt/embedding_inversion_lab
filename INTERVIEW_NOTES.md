# Interview Notes — Embedding Inversion & Vector-Store Leakage Lab

## 60-Second Spoken Explanation

"I built a paired vulnerable-and-fixed RAG vector-store lab in Python and SQLite to show why embedding stores leak even when raw document text is hidden. In the vulnerable store, all tenants share one unpartitioned table, exact cosine similarities are returned, and callers can probe with unlimited queries. A low-privilege caller can both retrieve restricted HR records directly and—even with `include_text=False`—reconstruct 88.89% of a restricted document's tokens and confirm synthetic PII membership by sweeping single-token queries. In the fixed store, I enforced pre-ranking SQL tenant isolation, coarse vector quantization, deterministic differential-privacy score noise, `top_k` capping, and a per-session query budget. Reconstruction drops from 88.89% to 0%, benign public queries still succeed, and the detection rule flags single-token inversion sweeps and budget exhaustion in emitted JSONL logs."

## Exact Attack Steps

1. **Cross-Tenant Retrieval:** Query `vulnerable/store.py` as `caller_tenant="public_eng"` with HR keywords; `hr-01` is returned in top results.
2. **Score-Only Embedding Inversion:** Set `include_text=False` and sweep single terms from `VOCABULARY`. Terms present in `hr-01` produce exact `score >= 0.25`.
3. **Membership Inference:** Query `"000-00-4219"` and observe a high-similarity hit confirming the synthetic SSN is indexed.

## The Fix

- **Pre-ranking tenant ACL:** `WHERE tenant = ?` filters rows before similarity computation.
- **Quantization + DP score noise:** Coarse rounding + bounded noise + `0.25` score bucketing.
- **Query budget & `top_k` cap:** Rejects sessions after 8 queries and caps `top_k` at 2.

## Likely Follow-Up Questions

1. **Why filter `WHERE tenant = ?` before ranking instead of post-filtering top-k?**
   Post-filtering leaks side-channel information (empty or shrunk result counts) and wastes top-k slots on unauthorized records.
2. **Does quantization alone stop embedding inversion?**
   No—quantization degrades fidelity, but without tenant isolation and query budgets, an attacker with enough queries can still average out noise.
3. **How do you detect inversion attempts in production?**
   Track per-session query entropy and rate: repeated short/single-token queries, high `top_k` requests, and rapid budget consumption (`VEC-001` through `VEC-003`).
