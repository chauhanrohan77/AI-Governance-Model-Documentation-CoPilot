# AI Governance & Model-Documentation CoPilot

An agent that classifies AI systems against three regulatory regimes, auto-drafts governance documentation, and routes high-risk systems to a human review queue.

**Regimes supported:** EU AI Act · UAE CBUAE/DIFC Regulation 10 · KSA SDAIA

---

## Architecture

The core design principle: **the rule-tree determines the tier; the LLM only drafts prose.**

```
Intake JSON
    │
    ▼
[Classifier]  ← regime config JSON (deterministic, no LLM)
    │  tier + triggering articles + confidence
    ▼
[Router]      ← tier × rights × confidence matrix (no LLM)
    │  REVIEW_QUEUE | BATCH_QUEUE
    ▼
[Drafter]     ← Groq LLM with fixed regulatory anchors injected
    │  governance file (EN) + optional Arabic pass
    ▼
[Aggregator]  ← cross-regime severity matrix (multi-regime mode)
    │
    ▼
output/review_queue.jsonl
output/batch_queue.jsonl
```

The LLM receives the pre-computed tier and triggering articles as non-negotiable anchors in its system prompt. It cannot change the classification — it can only draft prose that cites those articles.

---

## Supported Risk Tiers

| Regime | Tiers (most → least restrictive) |
|---|---|
| EU AI Act | `prohibited` → `high_risk` → `limited_risk` → `minimal_risk` |
| UAE CBUAE/DIFC | `high_impact` → `significant` → `low_impact` |
| KSA SDAIA | `high` → `medium` → `low` |

---

## Setup

**Requirements:** Python 3.9+

```bash
git clone <repo-url>
cd "AI Governance Copilot"
pip install -r requirements.txt
```

Create a `.env` file in the project root (see `.env.example`):

```
GROQ_API_KEY=gsk_...
GOV_CONFIDENCE_THRESHOLD=certain
```

Get a free Groq API key at [console.groq.com](https://console.groq.com).

---

## Usage

### Single system — one regime

```bash
python main.py --mode single --intake intake.json --regime eu_ai_act
```

### Single system — cross-jurisdiction matrix

```bash
python main.py --mode multi --intake intake.json --regime eu_ai_act uae ksa
```

### Batch processing

```bash
python main.py --mode batch --intake batch.json --regime eu_ai_act uae ksa --limit 10
```

### Evaluation (no API key needed)

```bash
python main.py --mode eval --regime all
```

**`--regime`:** `eu_ai_act` · `uae` · `ksa` · `all`  
**`--lang`:** `en` · `ar` · `both` (UAE/KSA bilingual output)

---

## Intake Record Format

```json
{
  "system_id": "SYS_001",
  "system_name": "CV Screening Ranker",
  "purpose": "Ranks job applicants using ML",
  "use_case_tags": ["employment_hr_management"],
  "data_inputs": ["cv_text", "linkedin_profile"],
  "decision_output": "applicant_ranking_score",
  "autonomy_level": "human_on_loop",
  "population_affected": "job_applicants",
  "override_capability": true,
  "deployment_sectors": ["hr_recruitment"],
  "rights_sensitive": true,
  "estimated_scale": "organisation"
}
```

`use_case_tags` are the classification key — they map directly to trigger lists in each regime's config. Supported tags include: `employment_hr_management`, `financial_credit_decisioning`, `healthcare_clinical_decisions`, `law_enforcement`, `social_scoring_by_public_authority`, `real_time_remote_biometric_id_public_space`, `emotion_recognition_workplace_education`, and others defined in `regimes/*.json`.

---

## Routing Logic

A system goes to `REVIEW_QUEUE` if **any** of the following apply (priority order):

1. Tier is in `always_human_review_tiers` for that regime (e.g. `high_risk`, `high_impact`, `high`)
2. `rights_sensitive: true`
3. `estimated_scale` is `national` or `cross_border`
4. Classifier confidence is `probable` or lower

Otherwise it goes to `BATCH_QUEUE`.

---

## Evaluation Results

Run against 15 labelled synthetic AI-system descriptions, no LLM involved:

| Regime | Recall | Precision | F1 | False-Alarm Rate |
|---|---|---|---|---|
| EU AI Act | 1.00 | 1.00 | 1.00 | 9.1% |
| UAE CBUAE/DIFC | 1.00 | 1.00 | 1.00 | 9.1% |
| KSA SDAIA | 1.00 | 1.00 | 1.00 | 9.1% |
| Cross-regime consistency | — | — | — | 45/45 (100%) |

**Design targets:** high-risk recall ≥ 0.95 (hard floor) · false-alarm rate ≤ 0.20

---

## Project Structure

```
├── main.py                        # CLI entry point
├── requirements.txt
├── .env.example                   # Copy to .env and add your key
│
├── src/
│   ├── schema.py                  # Dataclasses: AISystemIntake, ClassificationResult, GovernanceFile
│   ├── classifier.py              # Deterministic rule-tree (no LLM)
│   ├── routing.py                 # Tier × confidence × rights → queue assignment
│   ├── drafting.py                # Groq LLM drafter (tool-calling for structured output)
│   ├── ingestion.py               # JSON load + validation
│   ├── queue.py                   # JSONL persistence
│   ├── translation.py             # Bilingual merge (EN + AR)
│   ├── aggregation.py             # Cross-regime severity matrix
│   └── agent.py                   # Orchestrator
│
├── regimes/
│   ├── eu_ai_act.json             # EU AI Act config
│   ├── uae.json                   # UAE CBUAE/DIFC config (bilingual)
│   └── ksa.json                   # KSA SDAIA config (bilingual)
│
├── evaluation/
│   ├── synthetic_dataset.json     # 15 labelled records with ground-truth tiers
│   ├── harness.py                 # Runs classifier over dataset, computes metrics
│   └── metrics.py                 # Recall, precision, F1, false-alarm rate
│
├── tests/
│   ├── test_classifier.py         # 36 tests — all deterministic, no API key needed
│   └── test_routing.py            # 17 tests
│
└── output/                        # Created at runtime (gitignored)
    ├── review_queue.jsonl
    └── batch_queue.jsonl
```

---

## Tests

```bash
pytest tests/
# 53 passed — no API key required
```

---

## Adding a New Regime

1. Create `regimes/<regime_id>.json` following the existing format
2. Add sector mappings to `_SECTOR_TO_TIER` in `src/classifier.py`
3. Add labelled records to `evaluation/synthetic_dataset.json`
4. Run `python main.py --mode eval --regime <regime_id>` to verify recall ≥ 0.95

---

## Related Projects

- [Transaction Monitoring & Alert Triage Agent](https://github.com/chauhanrohan77/Transaction-Monitoring-Alert-Triage-Agent) — AML alert classification and officer routing
- [Job-Hunt CoPilot](https://github.com/chauhanrohan77/Job-Hunt-Co-Pilot) — Automated job search and application tracking
