from __future__ import annotations
import json
from pathlib import Path
from src.schema import ReviewQueueItem

_OUTPUT_DIR = Path("output")


def _ensure() -> None:
    _OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def write(item: ReviewQueueItem) -> None:
    _ensure()
    filename = "review_queue.jsonl" if item.queue == "REVIEW_QUEUE" else "batch_queue.jsonl"
    with open(_OUTPUT_DIR / filename, "a", encoding="utf-8") as f:
        f.write(json.dumps(_serialize(item), ensure_ascii=False) + "\n")


def clear() -> None:
    _ensure()
    for name in ("review_queue.jsonl", "batch_queue.jsonl"):
        p = _OUTPUT_DIR / name
        if p.exists():
            p.unlink()


def _serialize(item: ReviewQueueItem) -> dict:
    return {
        "system_id": item.intake.system_id,
        "system_name": item.intake.system_name,
        "regime_id": item.classification.regime_id,
        "tier": item.classification.tier,
        "tier_display": item.classification.tier_display,
        "queue": item.queue,
        "routing_reason": item.routing_reason,
        "agent_confidence_note": item.agent_confidence_note,
        "triggering_rules": item.classification.triggering_rules,
        "triggered_articles": item.classification.triggered_articles,
        "required_docs": item.classification.required_doc_sections,
        "gap_analysis": [
            {
                "section_key": g.section_key,
                "status": g.status,
                "priority": g.priority,
                "description": g.description,
                "deadline_note": g.deadline_note,
            }
            for g in item.governance_file.gap_analysis
        ],
        "sections_drafted": [s.section_key for s in item.governance_file.sections],
        "language": item.governance_file.language,
        "audit_timestamp": item.audit_timestamp,
    }
