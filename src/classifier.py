from __future__ import annotations
import json
from pathlib import Path
from src.schema import AISystemIntake, ClassificationResult

_REGIME_DIR = Path(__file__).parent.parent / "regimes"
_REGIME_CACHE: dict[str, dict] = {}

# Cross-regime sector inference table. Centralised here to avoid duplication across JSON files.
# Maps sector name → {regime_id: tier}
_SECTOR_TO_TIER: dict[str, dict[str, str]] = {
    "healthcare":               {"eu_ai_act": "high_risk",     "uae": "high_impact",  "ksa": "high"},
    "law_enforcement":          {"eu_ai_act": "high_risk",     "uae": "high_impact",  "ksa": "high"},
    "finance":                  {"eu_ai_act": "high_risk",     "uae": "high_impact",  "ksa": "high"},
    "critical_infrastructure":  {"eu_ai_act": "high_risk",     "uae": "high_impact",  "ksa": "high"},
    "hr_recruitment":           {"eu_ai_act": "high_risk",     "uae": "significant",  "ksa": "medium"},
    "education":                {"eu_ai_act": "high_risk",     "uae": "significant",  "ksa": "medium"},
    "insurance":                {"eu_ai_act": "high_risk",     "uae": "significant",  "ksa": "medium"},
    "government":               {"eu_ai_act": "high_risk",     "uae": "high_impact",  "ksa": "high"},
    "entertainment":            {"eu_ai_act": "minimal_risk",  "uae": "low_impact",   "ksa": "low"},
    "gaming":                   {"eu_ai_act": "minimal_risk",  "uae": "low_impact",   "ksa": "low"},
}


def load_regime(regime_id: str) -> dict:
    if regime_id not in _REGIME_CACHE:
        path = _REGIME_DIR / f"{regime_id}.json"
        if not path.exists():
            available = [p.stem for p in _REGIME_DIR.glob("*.json")]
            raise ValueError(f"Unknown regime '{regime_id}'. Available: {available}")
        _REGIME_CACHE[regime_id] = json.loads(path.read_text())
    return _REGIME_CACHE[regime_id]


def classify(intake: AISystemIntake, regime_id: str) -> ClassificationResult:
    """
    Deterministically classify one AISystemIntake against one regime.
    Rule tree priority: exact tag match → sector inference → rights/scale escalation → default.
    The LLM never calls this function.
    """
    config = load_regime(regime_id)
    tiers: list[str] = config["tiers"]  # ordered most → least restrictive
    tier_defs: dict = config["tier_definitions"]

    triggering_rules: list[str] = []
    matched_tier: str | None = None
    confidence = "certain"

    # Pass 1: exact use_case_tag match (most → least restrictive)
    for tier in tiers[:-1]:
        tier_triggers = (
            tier_defs[tier].get("triggers", []) +
            tier_defs[tier].get("annex_iii_use_cases", [])
        )
        matches = [tag for tag in intake.use_case_tags if tag in tier_triggers]
        if matches:
            matched_tier = tier
            triggering_rules = matches
            confidence = "certain"
            break

    # Pass 2: sector inference when no tag matched
    if matched_tier is None:
        matched_tier, triggering_rules, confidence = _infer_from_sectors(intake, config, tiers)

    # Pass 3: rights/scale escalation — bump up from default if applicable
    default_tier = tiers[-1]
    if matched_tier == default_tier and (
        intake.rights_sensitive or intake.estimated_scale in ("national", "cross_border")
    ) and len(tiers) > 1:
        matched_tier = tiers[-2]
        triggering_rules.append("rights_sensitive_flag")
        confidence = "probable"

    # Fallback
    if matched_tier is None:
        matched_tier = default_tier
        confidence = "certain"

    required_docs = config["required_docs"].get(matched_tier, [])
    articles = config["applicable_articles"].get(matched_tier, [])

    return ClassificationResult(
        regime_id=regime_id,
        tier=matched_tier,
        tier_display=tier_defs[matched_tier]["label"],
        triggering_rules=triggering_rules,
        triggered_articles=articles,
        required_doc_sections=required_docs,
        confidence=confidence,
        classifier_notes=_build_notes(intake, matched_tier, triggering_rules, confidence),
    )


def _infer_from_sectors(
    intake: AISystemIntake, config: dict, tiers: list[str]
) -> tuple[str, list[str], str]:
    regime_id = config["regime_id"]
    best_tier_idx = len(tiers) - 1
    matched_rules: list[str] = []

    for sector in intake.deployment_sectors:
        mapping = _SECTOR_TO_TIER.get(sector.lower(), {})
        inferred = mapping.get(regime_id)
        if inferred and inferred in tiers:
            inferred_idx = tiers.index(inferred)
            if inferred_idx < best_tier_idx:
                best_tier_idx = inferred_idx
                matched_rules = [f"sector_inference:{sector}"]

    tier = tiers[best_tier_idx]
    confidence = "probable" if matched_rules else "certain"
    return tier, matched_rules, confidence


def _build_notes(
    intake: AISystemIntake,
    tier: str,
    triggering_rules: list[str],
    confidence: str,
) -> str:
    if not triggering_rules:
        return f"No trigger matched; assigned default tier '{tier}' (confidence: {confidence})."
    rules_str = ", ".join(triggering_rules)
    return (
        f"Tier '{tier}' assigned with confidence '{confidence}' "
        f"based on: {rules_str}. "
        f"Rights-sensitive: {intake.rights_sensitive}. "
        f"Scale: {intake.estimated_scale}."
    )


def get_triggering_flags(intake: AISystemIntake, regime_id: str) -> dict:
    result = classify(intake, regime_id)
    return {
        "regime": regime_id,
        "tier": result.tier,
        "confidence": result.confidence,
        "triggering_rules": result.triggering_rules,
        "triggered_articles": result.triggered_articles,
        "required_doc_sections": result.required_doc_sections,
        "rights_sensitive": intake.rights_sensitive,
        "autonomy_level": intake.autonomy_level,
        "override_capability": intake.override_capability,
        "estimated_scale": intake.estimated_scale,
    }
