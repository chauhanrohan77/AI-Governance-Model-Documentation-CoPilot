import pytest
from src.schema import AISystemIntake
from src.classifier import classify, get_triggering_flags


def _make_intake(**kwargs) -> AISystemIntake:
    defaults = dict(
        system_id="TEST_001",
        system_name="Test System",
        purpose="Test purpose",
        use_case_tags=[],
        data_inputs=["test_data"],
        decision_output="binary_output",
        autonomy_level="fully_automated",
        population_affected="test_population",
        override_capability=True,
        deployment_sectors=["entertainment"],
        rights_sensitive=False,
        estimated_scale="organisation",
    )
    defaults.update(kwargs)
    return AISystemIntake(**defaults)


class TestEUAIActClassifier:
    def test_social_scoring_is_prohibited(self):
        intake = _make_intake(use_case_tags=["social_scoring_by_public_authority"])
        result = classify(intake, "eu_ai_act")
        assert result.tier == "prohibited"
        assert result.confidence == "certain"
        assert "social_scoring_by_public_authority" in result.triggering_rules

    def test_biometric_public_space_is_prohibited(self):
        intake = _make_intake(use_case_tags=["real_time_remote_biometric_id_public_space"])
        result = classify(intake, "eu_ai_act")
        assert result.tier == "prohibited"

    def test_emotion_recognition_workplace_is_prohibited(self):
        intake = _make_intake(use_case_tags=["emotion_recognition_workplace_education"])
        result = classify(intake, "eu_ai_act")
        assert result.tier == "prohibited"

    def test_employment_hr_is_high_risk(self):
        intake = _make_intake(use_case_tags=["employment_hr_management"])
        result = classify(intake, "eu_ai_act")
        assert result.tier == "high_risk"
        assert result.confidence == "certain"

    def test_credit_scoring_is_high_risk(self):
        intake = _make_intake(use_case_tags=["essential_services_credit_scoring"])
        result = classify(intake, "eu_ai_act")
        assert result.tier == "high_risk"

    def test_financial_credit_is_high_risk(self):
        intake = _make_intake(use_case_tags=["financial_credit_decisioning"])
        result = classify(intake, "eu_ai_act")
        assert result.tier == "high_risk"

    def test_chatbot_is_limited_risk(self):
        intake = _make_intake(use_case_tags=["chatbot_user_facing"])
        result = classify(intake, "eu_ai_act")
        assert result.tier == "limited_risk"

    def test_deepfake_is_limited_risk(self):
        intake = _make_intake(use_case_tags=["deepfake_generation"])
        result = classify(intake, "eu_ai_act")
        assert result.tier == "limited_risk"

    def test_spam_filter_no_tags_is_minimal_risk(self):
        intake = _make_intake(use_case_tags=[], deployment_sectors=["entertainment"])
        result = classify(intake, "eu_ai_act")
        assert result.tier == "minimal_risk"

    def test_gaming_no_tags_is_minimal_risk(self):
        intake = _make_intake(use_case_tags=[], deployment_sectors=["gaming"])
        result = classify(intake, "eu_ai_act")
        assert result.tier == "minimal_risk"

    def test_healthcare_sector_infers_high_risk(self):
        intake = _make_intake(use_case_tags=[], deployment_sectors=["healthcare"])
        result = classify(intake, "eu_ai_act")
        assert result.tier == "high_risk"
        assert result.confidence == "probable"

    def test_finance_sector_infers_high_risk(self):
        intake = _make_intake(use_case_tags=[], deployment_sectors=["finance"])
        result = classify(intake, "eu_ai_act")
        assert result.tier == "high_risk"
        assert result.confidence == "probable"

    def test_rights_sensitive_escalates_from_minimal(self):
        intake = _make_intake(
            use_case_tags=[], deployment_sectors=["entertainment"],
            rights_sensitive=True, estimated_scale="organisation"
        )
        result = classify(intake, "eu_ai_act")
        assert result.tier != "minimal_risk"

    def test_national_scale_escalates_from_minimal(self):
        intake = _make_intake(
            use_case_tags=[], deployment_sectors=["entertainment"],
            rights_sensitive=False, estimated_scale="national"
        )
        result = classify(intake, "eu_ai_act")
        assert result.tier != "minimal_risk"

    def test_prohibited_takes_precedence_over_high_risk(self):
        intake = _make_intake(use_case_tags=[
            "social_scoring_by_public_authority",
            "employment_hr_management",
        ])
        result = classify(intake, "eu_ai_act")
        assert result.tier == "prohibited"

    def test_required_docs_for_high_risk(self):
        intake = _make_intake(use_case_tags=["employment_hr_management"])
        result = classify(intake, "eu_ai_act")
        assert "data_governance" in result.required_doc_sections
        assert "human_oversight_design" in result.required_doc_sections

    def test_articles_populated_for_high_risk(self):
        intake = _make_intake(use_case_tags=["employment_hr_management"])
        result = classify(intake, "eu_ai_act")
        assert len(result.triggered_articles) > 0
        assert "Article 9" in result.triggered_articles

    def test_get_triggering_flags_returns_dict(self):
        intake = _make_intake(use_case_tags=["employment_hr_management"])
        flags = get_triggering_flags(intake, "eu_ai_act")
        assert flags["regime"] == "eu_ai_act"
        assert flags["tier"] == "high_risk"
        assert "triggering_rules" in flags


class TestUAEClassifier:
    def test_financial_credit_is_high_impact(self):
        intake = _make_intake(use_case_tags=["financial_credit_decisioning"])
        result = classify(intake, "uae")
        assert result.tier == "high_impact"

    def test_credit_scoring_is_high_impact(self):
        intake = _make_intake(use_case_tags=["essential_services_credit_scoring"])
        result = classify(intake, "uae")
        assert result.tier == "high_impact"

    def test_hr_decisions_is_significant(self):
        intake = _make_intake(use_case_tags=["hr_employment_decisions"])
        result = classify(intake, "uae")
        assert result.tier == "significant"

    def test_employment_hr_is_significant(self):
        intake = _make_intake(use_case_tags=["employment_hr_management"])
        result = classify(intake, "uae")
        assert result.tier == "significant"

    def test_chatbot_is_significant(self):
        intake = _make_intake(use_case_tags=["chatbot_user_facing"])
        result = classify(intake, "uae")
        assert result.tier == "significant"

    def test_no_tags_entertainment_is_low_impact(self):
        intake = _make_intake(use_case_tags=[], deployment_sectors=["entertainment"])
        result = classify(intake, "uae")
        assert result.tier == "low_impact"

    def test_finance_sector_infers_high_impact(self):
        intake = _make_intake(use_case_tags=[], deployment_sectors=["finance"])
        result = classify(intake, "uae")
        assert result.tier == "high_impact"
        assert result.confidence == "probable"


class TestKSAClassifier:
    def test_healthcare_is_high(self):
        intake = _make_intake(use_case_tags=["healthcare_clinical_decisions"])
        result = classify(intake, "ksa")
        assert result.tier == "high"

    def test_financial_credit_is_high(self):
        intake = _make_intake(use_case_tags=["financial_credit_decisioning"])
        result = classify(intake, "ksa")
        assert result.tier == "high"

    def test_employment_hr_is_medium(self):
        intake = _make_intake(use_case_tags=["employment_hr_management"])
        result = classify(intake, "ksa")
        assert result.tier == "medium"

    def test_education_is_medium(self):
        intake = _make_intake(use_case_tags=["education_training_assessment"])
        result = classify(intake, "ksa")
        assert result.tier == "medium"

    def test_chatbot_is_medium(self):
        intake = _make_intake(use_case_tags=["chatbot_user_facing"])
        result = classify(intake, "ksa")
        assert result.tier == "medium"

    def test_gaming_is_low(self):
        intake = _make_intake(use_case_tags=[], deployment_sectors=["gaming"])
        result = classify(intake, "ksa")
        assert result.tier == "low"

    def test_insurance_sector_infers_medium(self):
        intake = _make_intake(use_case_tags=[], deployment_sectors=["insurance"])
        result = classify(intake, "ksa")
        assert result.tier == "medium"
        assert result.confidence == "probable"


class TestCrossRegimeConsistency:
    def test_hr_system_correct_tier_per_regime(self):
        intake = _make_intake(use_case_tags=["employment_hr_management"])
        eu = classify(intake, "eu_ai_act")
        uae = classify(intake, "uae")
        ksa = classify(intake, "ksa")
        assert eu.tier == "high_risk"
        assert uae.tier == "significant"
        assert ksa.tier == "medium"

    def test_credit_system_correct_tier_per_regime(self):
        intake = _make_intake(use_case_tags=["financial_credit_decisioning"])
        eu = classify(intake, "eu_ai_act")
        uae = classify(intake, "uae")
        ksa = classify(intake, "ksa")
        assert eu.tier == "high_risk"
        assert uae.tier == "high_impact"
        assert ksa.tier == "high"

    def test_spam_filter_all_lowest_tier(self):
        intake = _make_intake(use_case_tags=[], deployment_sectors=["entertainment"])
        eu = classify(intake, "eu_ai_act")
        uae = classify(intake, "uae")
        ksa = classify(intake, "ksa")
        assert eu.tier == "minimal_risk"
        assert uae.tier == "low_impact"
        assert ksa.tier == "low"

    def test_unknown_regime_raises_error(self):
        intake = _make_intake()
        with pytest.raises(ValueError, match="Unknown regime"):
            classify(intake, "nonexistent_regime")
