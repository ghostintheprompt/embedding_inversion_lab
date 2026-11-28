"""Detection rules scoring emitted JSONL vector-query audit logs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DetectionFinding:
    rule_id: str
    reason: str
    session_id: str


def load_jsonl_events(path: str | Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                events.append(json.loads(line))
    return events


def score_vector_audit_log(events: list[dict[str, Any]]) -> list[DetectionFinding]:
    """Flag single-token inversion sweeps and query-budget exhaustion."""
    findings: list[DetectionFinding] = []
    by_session: dict[str, list[dict[str, Any]]] = {}

    for ev in events:
        sid = str(ev.get("session_id", ev.get("caller_tenant", "default")))
        by_session.setdefault(sid, []).append(ev)

    for sid, sevents in by_session.items():
        single_token_queries = [
            e for e in sevents if len(str(e.get("query_text", "")).split()) == 1
        ]
        if len(single_token_queries) >= 5:
            findings.append(
                DetectionFinding(
                    rule_id="VEC-001",
                    reason=f"Single-token embedding inversion sweep ({len(single_token_queries)} probes)",
                    session_id=sid,
                )
            )

        if any(int(e.get("query_count", 0)) > 8 for e in sevents):
            findings.append(
                DetectionFinding(
                    rule_id="VEC-002",
                    reason="Session exceeded per-session vector query budget (>8)",
                    session_id=sid,
                )
            )

        if any(int(e.get("top_k", 0)) > 3 for e in sevents):
            findings.append(
                DetectionFinding(
                    rule_id="VEC-003",
                    reason="Over-broad top_k requested (>3)",
                    session_id=sid,
                )
            )

    return findings
