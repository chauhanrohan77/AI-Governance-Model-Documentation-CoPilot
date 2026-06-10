from __future__ import annotations
import os
from dotenv import load_dotenv
from src.schema import AISystemIntake, ClassificationResult
from src.classifier import load_regime

load_dotenv()

REVIEW_QUEUE = "REVIEW_QUEUE"
BATCH_QUEUE = "BATCH_QUEUE"

# Confidence ranking: higher = more certain
_CONFIDENCE_RANK = {"certain": 2, "probable": 1, "borderline": 0}

# Route to REVIEW if confidence rank is at or below this level
_LOW_CONFIDENCE_CUTOFF = int(os.getenv("GOV_CONFIDENCE_CUTOFF", "1"))


def route(
    intake: AISystemIntake,
    classification: ClassificationResult,
) -> tuple[str, str]:
    """
    Return (queue_name, routing_reason). Pure function — no LLM.

    Priority:
    1. Tier is in always_human_review_tiers  → REVIEW (high_risk_tier)
    2. rights_sensitive = True               → REVIEW (rights_sensitive)
    3. estimated_scale national/cross_border → REVIEW (population_scale)
    4. Low confidence (probable/borderline)  → REVIEW (low_confidence)
    5. Otherwise                             → BATCH  (low_risk_confirmed)
    """
    config = load_regime(classification.regime_id)
    always_review = config["routing_overrides"].get("always_human_review_tiers", [])

    if classification.tier in always_review:
        return REVIEW_QUEUE, "high_risk_tier"

    if intake.rights_sensitive:
        return REVIEW_QUEUE, "rights_sensitive"

    if intake.estimated_scale in ("national", "cross_border"):
        return REVIEW_QUEUE, "population_scale"

    if _CONFIDENCE_RANK.get(classification.confidence, 0) <= _LOW_CONFIDENCE_CUTOFF:
        return REVIEW_QUEUE, "low_confidence"

    return BATCH_QUEUE, "low_risk_confirmed"
