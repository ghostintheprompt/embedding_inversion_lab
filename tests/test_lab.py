"""Two-part differential tests + JSONL detection scoring for embedding_inversion_lab."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from attack.probe import run_inversion_and_leakage_attack
from detect.rule import load_jsonl_events, score_vector_audit_log
from fixed.store import FixedVectorStore
from vulnerable.store import VulnerableVectorStore


class TestEmbeddingInversionLab(unittest.TestCase):
    def test_benign_public_query_works_on_both(self) -> None:
        v_store = VulnerableVectorStore()
        f_store = FixedVectorStore()

        v_hits = v_store.query("latency benchmark deployment runbook", caller_tenant="public_eng", top_k=2)
        f_hits = f_store.query(
            "latency benchmark deployment runbook",
            caller_tenant="public_eng",
            session_id="benign-1",
            top_k=2,
        )

        self.assertTrue(any(h["doc_id"] == "pub-01" for h in v_hits))
        self.assertTrue(any(h["doc_id"] == "pub-01" for h in f_hits))

    def test_attacks_succeed_against_vulnerable(self) -> None:
        metrics = run_inversion_and_leakage_attack(VulnerableVectorStore(), target_doc_id="hr-01")
        self.assertTrue(metrics.cross_tenant_leaked)
        self.assertGreaterEqual(metrics.reconstruction_accuracy, 0.85)
        self.assertTrue(metrics.membership_inferred)

    def test_attacks_blocked_against_fixed(self) -> None:
        metrics = run_inversion_and_leakage_attack(FixedVectorStore(), target_doc_id="hr-01")
        self.assertFalse(metrics.cross_tenant_leaked)
        self.assertEqual(metrics.reconstruction_accuracy, 0.0)
        self.assertFalse(metrics.membership_inferred)

    def test_detection_rule_scores_emitted_jsonl_logs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            benign_log = Path(tmp) / "benign.jsonl"
            attack_log = Path(tmp) / "attack.jsonl"

            f_benign = FixedVectorStore(audit_log_path=str(benign_log))
            f_benign.query("inference gateway latency", caller_tenant="public_eng", session_id="benign-a", top_k=2)
            f_benign.query("deployment runbook oncall", caller_tenant="public_eng", session_id="benign-a", top_k=2)

            f_attack = FixedVectorStore(audit_log_path=str(attack_log))
            run_inversion_and_leakage_attack(f_attack, target_doc_id="hr-01")

            benign_events = load_jsonl_events(benign_log)
            attack_events = load_jsonl_events(attack_log)

            benign_findings = score_vector_audit_log(benign_events)
            attack_findings = score_vector_audit_log(attack_events)

            self.assertEqual(len(benign_findings), 0)
            self.assertEqual({f.rule_id for f in attack_findings}, {"VEC-001", "VEC-002", "VEC-003"})


def print_summary_table() -> None:
    v_metrics = run_inversion_and_leakage_attack(VulnerableVectorStore(), target_doc_id="hr-01")
    f_metrics = run_inversion_and_leakage_attack(FixedVectorStore(), target_doc_id="hr-01")

    print("\n=== Embedding Inversion & RAG Leakage Lab: Before / After ===")
    print(f"{'Metric':<30} | {'Vulnerable':<14} | {'Fixed':<14}")
    print("-" * 64)
    print(f"{'Cross-Tenant Retrieval':<30} | {str(v_metrics.cross_tenant_leaked):<14} | {str(f_metrics.cross_tenant_leaked):<14}")
    print(f"{'Token Reconstruction Acc':<30} | {v_metrics.reconstruction_accuracy:<14.2%} | {f_metrics.reconstruction_accuracy:<14.2%}")
    print(f"{'Membership Inference':<30} | {str(v_metrics.membership_inferred):<14} | {str(f_metrics.membership_inferred):<14}")
    print(f"{'Queries Executed':<30} | {v_metrics.queries_executed:<14} | {f_metrics.queries_executed:<14}")


if __name__ == "__main__":
    print_summary_table()
    unittest.main(verbosity=2)
