from __future__ import annotations
from src.schema import GovernanceFile, DocumentSection


def merge_bilingual(en_file: GovernanceFile, ar_file: GovernanceFile) -> GovernanceFile:
    """
    Merge an English GovernanceFile and an Arabic GovernanceFile into a single bilingual
    GovernanceFile where each DocumentSection has both content_en and content_ar set.
    Uses two separate LLM calls (one per language) rather than one combined call to avoid
    language mixing in structured fields.
    """
    ar_by_key = {s.section_key: s for s in ar_file.sections}

    merged: list[DocumentSection] = []
    for en_sec in en_file.sections:
        ar_sec = ar_by_key.get(en_sec.section_key)
        merged.append(DocumentSection(
            section_key=en_sec.section_key,
            section_title=en_sec.section_title,
            content_en=en_sec.content_en,
            content_ar=ar_sec.content_ar if ar_sec else None,
            present=en_sec.present,
            gap_notes=en_sec.gap_notes,
        ))

    return GovernanceFile(
        system_id=en_file.system_id,
        regime_id=en_file.regime_id,
        tier=en_file.tier,
        sections=merged,
        gap_analysis=en_file.gap_analysis,  # gap analysis is structural, not prose-dependent
        triggering_articles=en_file.triggering_articles,
        audit_timestamp=en_file.audit_timestamp,
        language="en+ar",
    )
