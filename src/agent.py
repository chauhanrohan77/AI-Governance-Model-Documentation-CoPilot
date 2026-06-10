from __future__ import annotations
from datetime import datetime, timezone
from src.schema import AISystemIntake, ReviewQueueItem
from src import classifier, drafting, routing
from src import queue as q
from src.translation import merge_bilingual
from src.aggregation import build_aggregation_matrix


def process_system(
    intake: AISystemIntake,
    regime_ids: list[str],
) -> list[ReviewQueueItem]:
    """
    Run one AISystemIntake through the full pipeline for each requested regime.

    Steps per regime:
    1. classify()  — deterministic rule-tree (no LLM)
    2. route()     — confidence × tier × rights matrix (no LLM)
    3. draft()     — LLM documentation drafting (English)
    4. If bilingual regime: draft() again in Arabic, then merge_bilingual()
    5. queue.write() — JSONL persistence

    Returns list of ReviewQueueItem (one per regime).
    """
    results: list[ReviewQueueItem] = []

    for regime_id in regime_ids:
        classification = classifier.classify(intake, regime_id)
        queue_name, routing_reason = routing.route(intake, classification)

        gov_file = drafting.draft(intake, classification, language="en")

        config = classifier.load_regime(regime_id)
        if config.get("bilingual") and "ar" in config.get("languages", []):
            gov_file_ar = drafting.draft(intake, classification, language="ar")
            gov_file = merge_bilingual(gov_file, gov_file_ar)

        agent_note = (
            f"Classifier confidence: {classification.confidence}. "
            f"Triggering rules: {', '.join(classification.triggering_rules) or 'none (default tier)'}."
        )

        item = ReviewQueueItem(
            intake=intake,
            classification=classification,
            governance_file=gov_file,
            queue=queue_name,
            routing_reason=routing_reason,
            agent_confidence_note=agent_note,
            audit_timestamp=datetime.now(timezone.utc).isoformat(),
        )

        q.write(item)
        results.append(item)

    return results


def process_multi_regime(
    intake: AISystemIntake,
    regime_ids: list[str],
) -> dict:
    """
    Process across multiple regimes and produce cross-jurisdiction aggregation matrix.
    Returns {"results": list[ReviewQueueItem], "matrix": dict}
    """
    results = process_system(intake, regime_ids)
    matrix = build_aggregation_matrix(results)
    return {"results": results, "matrix": matrix}
