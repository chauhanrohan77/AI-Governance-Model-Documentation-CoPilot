from __future__ import annotations
import json
from pathlib import Path
from src.schema import AISystemIntake
from src.classifier import classify
from src.routing import route, REVIEW_QUEUE
from evaluation.metrics import compute_metrics, print_metrics

_DATASET_PATH = Path(__file__).parent / "synthetic_dataset.json"

# High-tier names per regime (both top two tiers counted as "high-risk" for recall)
_HIGH_TIERS: dict[str, set[str]] = {
    "eu_ai_act": {"prohibited", "high_risk"},
    "uae":       {"high_impact"},
    "ksa":       {"high"},
}


def load_dataset(path: Path = _DATASET_PATH) -> list[dict]:
    return json.loads(path.read_text())


def _record_to_intake(record: dict) -> AISystemIntake:
    fields = {k: v for k, v in record.items() if k != "ground_truth_labels"}
    return AISystemIntake(**fields)


def run_evaluation(regime_id: str = "eu_ai_act", dataset_path: Path = _DATASET_PATH) -> dict:
    dataset = load_dataset(dataset_path)
    labeled = [r for r in dataset if regime_id in r.get("ground_truth_labels", {})]
    print(f"\nEvaluating regime: {regime_id}  ({len(labeled)} labelled systems)")

    y_true_high: list[bool] = []
    y_pred_high: list[bool] = []
    y_true_review: list[bool] = []
    y_pred_review: list[bool] = []
    tier_confusion: dict[str, dict[str, int]] = {}

    for record in labeled:
        true_tier: str = record["ground_truth_labels"][regime_id]
        intake = _record_to_intake(record)
        classification = classify(intake, regime_id)
        pred_tier = classification.tier
        queue_name, _ = route(intake, classification)

        true_is_high = true_tier in _HIGH_TIERS.get(regime_id, set())
        pred_is_high = pred_tier in _HIGH_TIERS.get(regime_id, set())
        y_true_high.append(true_is_high)
        y_pred_high.append(pred_is_high)

        # True positive for escalation: high-tier OR rights-sensitive OR population-affecting.
        # Mirrors the routing rules — rights-sensitive significant systems are legitimately escalated,
        # not false alarms; they would not be "confirmed low-risk" by a human reviewer.
        true_needs_review = (
            true_is_high
            or intake.rights_sensitive
            or intake.estimated_scale in ("national", "cross_border")
        )
        pred_needs_review = queue_name == REVIEW_QUEUE
        y_true_review.append(true_needs_review)
        y_pred_review.append(pred_needs_review)

        tier_confusion.setdefault(true_tier, {})
        tier_confusion[true_tier][pred_tier] = tier_confusion[true_tier].get(pred_tier, 0) + 1

    metrics = compute_metrics(y_true_high, y_pred_high, y_true_review, y_pred_review, regime_id)
    print_metrics(metrics)

    print("\n  Tier confusion matrix:")
    for true_t, pred_map in sorted(tier_confusion.items()):
        for pred_t, count in sorted(pred_map.items()):
            match = "✓" if true_t == pred_t else "✗"
            print(f"    {match} true={true_t:<20} pred={pred_t:<20} n={count}")

    out = {
        "metrics": metrics,
        "tier_confusion": tier_confusion,
    }
    return out


def run_cross_regime_consistency(dataset_path: Path = _DATASET_PATH) -> dict[str, dict]:
    dataset = load_dataset(dataset_path)
    results: dict[str, dict] = {}
    all_pass = True

    print("\n" + "=" * 60)
    print("Cross-Regime Consistency Check")
    print("=" * 60)

    for record in dataset:
        labels: dict = record.get("ground_truth_labels", {})
        sid = record.get("system_id", "?")
        intake = _record_to_intake(record)
        results[sid] = {}

        for regime_id, expected_tier in labels.items():
            classification = classify(intake, regime_id)
            got_tier = classification.tier
            passed = got_tier == expected_tier
            if not passed:
                all_pass = False
            results[sid][regime_id] = {
                "expected": expected_tier,
                "got": got_tier,
                "pass": passed,
            }
            status = "✓" if passed else "✗ MISMATCH"
            print(f"  {status}  {sid}  [{regime_id}]  expected={expected_tier:<20} got={got_tier}")

    print(f"\n  Overall: {'ALL PASS ✓' if all_pass else 'FAILURES DETECTED ✗'}")
    print("=" * 60)
    return results


def run_all(dataset_path: Path = _DATASET_PATH) -> dict:
    results = {}
    for regime_id in ("eu_ai_act", "uae", "ksa"):
        results[regime_id] = run_evaluation(regime_id, dataset_path)

    consistency = run_cross_regime_consistency(dataset_path)
    results["cross_regime_consistency"] = consistency

    out_path = Path(__file__).parent / "results_all.json"
    out_path.write_text(json.dumps(results, indent=2, default=str))
    print(f"\nFull results written to {out_path}")
    return results
