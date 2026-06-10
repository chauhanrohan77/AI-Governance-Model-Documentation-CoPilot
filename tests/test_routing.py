import pytest
from src.schema import AISystemIntake, ClassificationResult
from src.routing import route, REVIEW_QUEUE, BATCH_QUEUE


def _make_intake(**kwargs) -> AISystemIntake:
    defaults = dict(
        system_id="TEST_001", system_name="Test",
        purpose="test", use_case_tags=[],
        data_inputs=["d"], decision_output="o",
        autonomy_level="fully_automated",
        population_affected="p", override_capability=True,
        deployment_sectors=["entertainment"],
        rights_sensitive=False, estimated_scale="organisation",
    )
    defaults.update(kwargs)
    return AISystemIntake(**defaults)


def _make_classification(
    regime="eu_ai_act",
    tier="minimal_risk",
    tier_display="Minimal Risk",
    confidence="certain",
) -> ClassificationResult:
    return ClassificationResult(
        regime_id=regime,
        tier=tier,
        tier_display=tier_display,
        triggering_rules=[],
        triggered_articles=[],
        required_doc_sections=[],
        confidence=confidence,
        classifier_notes="test",
    )


class TestHighRiskTierRule:
    def test_high_risk_always_routes_to_review(self):
        intake = _make_intake()
        cl = _make_classification(tier="high_risk", tier_display="High Risk")
        q, reason = route(intake, cl)
        assert q == REVIEW_QUEUE
        assert reason == "high_risk_tier"

    def test_prohibited_always_routes_to_review(self):
        intake = _make_intake()
        cl = _make_classification(tier="prohibited", tier_display="Prohibited")
        q, reason = route(intake, cl)
        assert q == REVIEW_QUEUE
        assert reason == "high_risk_tier"

    def test_high_impact_uae_routes_to_review(self):
        intake = _make_intake()
        cl = _make_classification(regime="uae", tier="high_impact", tier_display="High Impact")
        q, reason = route(intake, cl)
        assert q == REVIEW_QUEUE
        assert reason == "high_risk_tier"

    def test_ksa_high_routes_to_review(self):
        intake = _make_intake()
        cl = _make_classification(regime="ksa", tier="high", tier_display="High")
        q, reason = route(intake, cl)
        assert q == REVIEW_QUEUE
        assert reason == "high_risk_tier"

    def test_minimal_risk_clean_intake_routes_to_batch(self):
        intake = _make_intake(rights_sensitive=False, estimated_scale="organisation")
        cl = _make_classification(tier="minimal_risk", confidence="certain")
        q, reason = route(intake, cl)
        assert q == BATCH_QUEUE
        assert reason == "low_risk_confirmed"

    def test_limited_risk_clean_intake_routes_to_batch(self):
        intake = _make_intake(rights_sensitive=False, estimated_scale="organisation")
        cl = _make_classification(tier="limited_risk", tier_display="Limited Risk", confidence="certain")
        q, reason = route(intake, cl)
        assert q == BATCH_QUEUE


class TestRightsSensitiveRule:
    def test_rights_sensitive_routes_to_review_regardless_of_tier(self):
        intake = _make_intake(rights_sensitive=True)
        cl = _make_classification(tier="minimal_risk", confidence="certain")
        q, reason = route(intake, cl)
        assert q == REVIEW_QUEUE
        assert reason == "rights_sensitive"

    def test_rights_sensitive_overrides_limited_risk(self):
        intake = _make_intake(rights_sensitive=True)
        cl = _make_classification(tier="limited_risk", tier_display="Limited Risk", confidence="certain")
        q, reason = route(intake, cl)
        assert q == REVIEW_QUEUE
        assert reason == "rights_sensitive"


class TestPopulationScaleRule:
    def test_national_scale_routes_to_review(self):
        intake = _make_intake(estimated_scale="national", rights_sensitive=False)
        cl = _make_classification(tier="minimal_risk", confidence="certain")
        q, reason = route(intake, cl)
        assert q == REVIEW_QUEUE
        assert reason == "population_scale"

    def test_cross_border_routes_to_review(self):
        intake = _make_intake(estimated_scale="cross_border", rights_sensitive=False)
        cl = _make_classification(tier="minimal_risk", confidence="certain")
        q, reason = route(intake, cl)
        assert q == REVIEW_QUEUE
        assert reason == "population_scale"

    def test_organisation_scale_does_not_trigger(self):
        intake = _make_intake(estimated_scale="organisation", rights_sensitive=False)
        cl = _make_classification(tier="minimal_risk", confidence="certain")
        q, _ = route(intake, cl)
        assert q == BATCH_QUEUE

    def test_individual_scale_does_not_trigger(self):
        intake = _make_intake(estimated_scale="individual", rights_sensitive=False)
        cl = _make_classification(tier="minimal_risk", confidence="certain")
        q, _ = route(intake, cl)
        assert q == BATCH_QUEUE


class TestLowConfidenceRule:
    def test_probable_confidence_routes_to_review(self):
        intake = _make_intake(rights_sensitive=False, estimated_scale="organisation")
        cl = _make_classification(tier="minimal_risk", confidence="probable")
        q, reason = route(intake, cl)
        assert q == REVIEW_QUEUE
        assert reason == "low_confidence"

    def test_borderline_confidence_routes_to_review(self):
        intake = _make_intake(rights_sensitive=False, estimated_scale="organisation")
        cl = _make_classification(tier="minimal_risk", confidence="borderline")
        q, reason = route(intake, cl)
        assert q == REVIEW_QUEUE
        assert reason == "low_confidence"

    def test_certain_confidence_minimal_risk_routes_to_batch(self):
        intake = _make_intake(rights_sensitive=False, estimated_scale="organisation")
        cl = _make_classification(tier="minimal_risk", confidence="certain")
        q, _ = route(intake, cl)
        assert q == BATCH_QUEUE


class TestPriorityOrdering:
    def test_high_risk_tier_takes_priority_over_rights_sensitive(self):
        # Both conditions true — reason should be high_risk_tier (checked first)
        intake = _make_intake(rights_sensitive=True)
        cl = _make_classification(tier="high_risk", tier_display="High Risk", confidence="certain")
        q, reason = route(intake, cl)
        assert q == REVIEW_QUEUE
        assert reason == "high_risk_tier"

    def test_rights_sensitive_takes_priority_over_low_confidence(self):
        intake = _make_intake(rights_sensitive=True, estimated_scale="organisation")
        cl = _make_classification(tier="minimal_risk", confidence="probable")
        q, reason = route(intake, cl)
        assert q == REVIEW_QUEUE
        assert reason == "rights_sensitive"
