from __future__ import annotations
import json
import os
import time
from datetime import datetime, timezone
from dotenv import load_dotenv
import groq
from src.schema import (
    AISystemIntake,
    ClassificationResult,
    DocumentSection,
    GapAnalysisItem,
    GovernanceFile,
)

load_dotenv()

MODEL = "llama-3.3-70b-versatile"
_CLIENT: groq.Groq | None = None

_SECTION_TITLES = {
    "system_description":             "System Description and Intended Purpose",
    "data_governance":                "Data Governance",
    "human_oversight_design":         "Human Oversight Design",
    "accuracy_robustness_limitations":"Accuracy, Robustness, and Known Limitations",
    "post_market_monitoring":         "Post-Market Monitoring Plan",
    "transparency_disclosure":        "Transparency and Disclosure",
    "bias_fairness_assessment":       "Bias and Fairness Assessment",
    "data_localisation_compliance":   "Data Localisation Compliance",
    "societal_impact_assessment":     "Societal Impact Assessment",
    "arabic_language_compliance":     "Arabic Language Compliance",
}

_SYSTEM_PROMPT = """\
You are a senior AI governance consultant drafting regulatory documentation.

ROLE: You draft governance documentation prose only. You do NOT determine the risk tier — \
that has already been determined by a deterministic rule engine before you are called.

FIXED REGULATORY ANCHORS (do not restate, contradict, or reframe):
- Regime: {regime_display}
- Assigned Tier: {tier_display}
- Triggering Regulatory Articles: {triggered_articles}
- Required Documentation Sections: {required_sections}

DRAFTING PRINCIPLES:
1. Every section must cite at least one specific regulatory article from the anchors above.
2. Write in precise regulatory language appropriate for a compliance submission.
3. For "present" sections: draft full prose based on the intake data provided.
4. For "missing" sections: draft a placeholder stub noting what evidence is needed.
5. The accuracy/limitations section must always include a "Known Limitations" subsection, \
   flagged as requiring input from the technical team if details are absent.
6. The human oversight section must address the stated override_capability value specifically.
7. Do not invent technical facts not present in the intake record.
8. This is decision-support only — not a conformity assessment or legal certification.
"""

_DRAFT_TOOL = {
    "type": "function",
    "function": {
        "name": "draft_governance_sections",
        "description": "Draft structured governance documentation sections and gap analysis.",
        "parameters": {
            "type": "object",
            "properties": {
                "sections": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "section_key":   {"type": "string"},
                            "section_title": {"type": "string"},
                            "content_en":    {
                                "type": "string",
                                "description": "Full prose for this section in the requested language.",
                            },
                            "present":       {
                                "type": "boolean",
                                "description": "True if the intake record contains sufficient evidence.",
                            },
                            "gap_notes":     {
                                "type": "string",
                                "description": "What is missing or needs supplementing from the deployer.",
                            },
                        },
                        "required": ["section_key", "section_title", "content_en", "present", "gap_notes"],
                    },
                },
                "gap_analysis": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "section_key":   {"type": "string"},
                            "status":        {
                                "type": "string",
                                "enum": ["present", "missing", "partial"],
                            },
                            "priority":      {
                                "type": "string",
                                "enum": ["critical", "high", "medium", "low"],
                            },
                            "description":   {"type": "string"},
                            "deadline_note": {"type": "string"},
                        },
                        "required": ["section_key", "status", "priority", "description", "deadline_note"],
                    },
                },
            },
            "required": ["sections", "gap_analysis"],
        },
    },
}


def _get_client() -> groq.Groq:
    global _CLIENT
    if _CLIENT is None:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise EnvironmentError("GROQ_API_KEY is not set in environment or .env file.")
        _CLIENT = groq.Groq(api_key=api_key)
    return _CLIENT


def draft(
    intake: AISystemIntake,
    classification: ClassificationResult,
    language: str = "en",
) -> GovernanceFile:
    """
    Call Groq LLM to draft governance documentation sections and gap analysis.
    language: "en" for all regimes; "ar" for bilingual UAE/KSA (called separately, then merged).
    Retries 3 times on RateLimitError with back-off.
    """
    system_prompt = _SYSTEM_PROMPT.format(
        regime_display=classification.regime_id,
        tier_display=classification.tier_display,
        triggered_articles=", ".join(classification.triggered_articles) or "none",
        required_sections=", ".join(classification.required_doc_sections),
    )

    if language == "ar":
        system_prompt += (
            "\n\nIMPORTANT: Draft all section content (content_en field) in Arabic "
            "(Modern Standard Arabic / فصحى). Section keys and metadata fields remain in English."
        )

    section_titles_hint = "\n".join(
        f"- {k}: {_SECTION_TITLES.get(k, k)}"
        for k in classification.required_doc_sections
    )

    user_message = (
        f"## AI System Intake Record\n\n{intake.as_context_block()}\n\n"
        f"## Deterministic Classification Result\n"
        f"- Regime: {classification.regime_id}\n"
        f"- Risk Tier: {classification.tier} ({classification.tier_display})\n"
        f"- Triggering rules: {', '.join(classification.triggering_rules) or 'none (default tier)'}\n"
        f"- Triggered articles: {', '.join(classification.triggered_articles) or 'none'}\n"
        f"- Classifier confidence: {classification.confidence}\n"
        f"- Classifier notes: {classification.classifier_notes}\n\n"
        f"## Required Documentation Sections\n{section_titles_hint}\n\n"
        "Please draft all required sections and produce the gap analysis."
    )

    last_error: Exception | None = None
    for attempt in range(3):
        try:
            response = _get_client().chat.completions.create(
                model=MODEL,
                max_tokens=4096,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message},
                ],
                tools=[_DRAFT_TOOL],
                tool_choice={"type": "function", "function": {"name": "draft_governance_sections"}},
            )
            break
        except groq.RateLimitError as e:
            last_error = e
            if attempt < 2:
                time.sleep(30 * (attempt + 1))
    else:
        raise last_error  # type: ignore[misc]

    tool_call = response.choices[0].message.tool_calls[0]
    args = json.loads(tool_call.function.arguments)

    sections = [
        DocumentSection(
            section_key=s["section_key"],
            section_title=s["section_title"],
            content_en=s["content_en"] if language == "en" else "",
            content_ar=s["content_en"] if language == "ar" else None,
            present=s["present"],
            gap_notes=s["gap_notes"],
        )
        for s in args["sections"]
    ]

    gap_analysis = [
        GapAnalysisItem(
            section_key=g["section_key"],
            status=g["status"],
            priority=g["priority"],
            description=g["description"],
            deadline_note=g["deadline_note"],
        )
        for g in args["gap_analysis"]
    ]

    return GovernanceFile(
        system_id=intake.system_id,
        regime_id=classification.regime_id,
        tier=classification.tier,
        sections=sections,
        gap_analysis=gap_analysis,
        triggering_articles=classification.triggered_articles,
        audit_timestamp=datetime.now(timezone.utc).isoformat(),
        language=language,
    )
