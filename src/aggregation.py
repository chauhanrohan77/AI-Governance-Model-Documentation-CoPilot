from __future__ import annotations
from src.schema import ReviewQueueItem

# Numeric severity scores for cross-regime comparison.
# Tier names vary per regime; shared severity allows comparison.
_TIER_SEVERITY: dict[str, int] = {
    "prohibited": 4,
    "high_risk": 3,
    "limited_risk": 2,
    "minimal_risk": 1,
    "high_impact": 3,
    "significant": 2,
    "low_impact": 1,
    "high": 3,
    "medium": 2,
    "low": 1,
}

_RECOMMENDED_ACTION: dict[int, str] = {
    4: "HALT_DEPLOYMENT",
    3: "FULL_GOVERNANCE_FILE_REQUIRED",
    2: "LIMITED_COMPLIANCE_REQUIRED",
    1: "REGISTER_AND_MONITOR",
}


def build_aggregation_matrix(results: list[ReviewQueueItem]) -> dict:
    """
    Build a cross-jurisdiction aggregation matrix from a list of ReviewQueueItems
    (one per regime for the same AISystemIntake).

    Governance recommendations default to the most restrictive applicable framework;
    cross-regime divergence is logged rather than silently resolved.
    """
    if not results:
        return {}

    per_regime: dict[str, dict] = {}
    most_restrictive_regime: str | None = None
    most_restrictive_severity = 0

    for item in results:
        rid = item.classification.regime_id
        tier = item.classification.tier
        severity = _TIER_SEVERITY.get(tier, 1)
        per_regime[rid] = {
            "tier": tier,
            "tier_display": item.classification.tier_display,
            "queue": item.queue,
            "confidence": item.classification.confidence,
            "triggered_articles": item.classification.triggered_articles,
            "severity": severity,
        }
        if severity > most_restrictive_severity:
            most_restrictive_severity = severity
            most_restrictive_regime = rid

    most_restrictive_tier = per_regime[most_restrictive_regime]["tier"]
    any_prohibited = any(r["tier"] == "prohibited" for r in per_regime.values())
    all_high = all(_TIER_SEVERITY.get(r["tier"], 1) >= 3 for r in per_regime.values())

    # Detect cross-regime divergence (tiers that differ in severity)
    severities = {rid: d["severity"] for rid, d in per_regime.items()}
    has_divergence = len(set(severities.values())) > 1

    effective_severity = 4 if any_prohibited else most_restrictive_severity
    recommended_action = _RECOMMENDED_ACTION.get(effective_severity, "REGISTER_AND_MONITOR")

    return {
        "system_id": results[0].intake.system_id,
        "per_regime": per_regime,
        "most_restrictive_regime": most_restrictive_regime,
        "most_restrictive_tier": most_restrictive_tier,
        "recommended_action": recommended_action,
        "all_high_risk": all_high,
        "any_prohibited": any_prohibited,
        "cross_regime_divergence": has_divergence,
        "divergence_note": (
            "Tiers differ across regimes — governance requirements follow the most restrictive applicable framework."
            if has_divergence else "All regimes agree on tier severity."
        ),
    }
