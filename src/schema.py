from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class AISystemIntake:
    system_id: str
    system_name: str
    purpose: str
    use_case_tags: list[str]
    data_inputs: list[str]
    decision_output: str
    autonomy_level: str           # fully_automated | human_in_loop | human_on_loop | advisory
    population_affected: str
    override_capability: bool
    deployment_sectors: list[str]
    rights_sensitive: bool
    estimated_scale: str          # individual | organisation | national | cross_border
    ground_truth_tier: Optional[str] = None  # eval only; None in production

    def as_context_block(self) -> str:
        return (
            f"System: {self.system_name} (ID: {self.system_id})\n"
            f"Purpose: {self.purpose}\n"
            f"Use-case tags: {', '.join(self.use_case_tags) or 'none'}\n"
            f"Data inputs: {', '.join(self.data_inputs)}\n"
            f"Decision output: {self.decision_output}\n"
            f"Autonomy level: {self.autonomy_level}\n"
            f"Population affected: {self.population_affected}\n"
            f"Override capability: {self.override_capability}\n"
            f"Deployment sectors: {', '.join(self.deployment_sectors)}\n"
            f"Rights-sensitive: {self.rights_sensitive}\n"
            f"Scale: {self.estimated_scale}"
        )


@dataclass
class ClassificationResult:
    regime_id: str
    tier: str
    tier_display: str
    triggering_rules: list[str]
    triggered_articles: list[str]
    required_doc_sections: list[str]
    confidence: str               # certain | probable | borderline
    classifier_notes: str


@dataclass
class GapAnalysisItem:
    section_key: str
    status: str          # present | missing | partial
    priority: str        # critical | high | medium | low
    description: str
    deadline_note: str


@dataclass
class DocumentSection:
    section_key: str
    section_title: str
    content_en: str
    content_ar: Optional[str] = None
    present: bool = True
    gap_notes: str = ""


@dataclass
class GovernanceFile:
    system_id: str
    regime_id: str
    tier: str
    sections: list[DocumentSection]
    gap_analysis: list[GapAnalysisItem]
    triggering_articles: list[str]
    audit_timestamp: str
    language: str = "en"


@dataclass
class ReviewQueueItem:
    intake: AISystemIntake
    classification: ClassificationResult
    governance_file: GovernanceFile
    queue: str                    # REVIEW_QUEUE | BATCH_QUEUE
    routing_reason: str
    agent_confidence_note: str
    audit_timestamp: str
