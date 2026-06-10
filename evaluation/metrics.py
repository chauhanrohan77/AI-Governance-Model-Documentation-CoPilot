from __future__ import annotations


def compute_metrics(
    y_true_high: list[bool],
    y_pred_high: list[bool],
    y_true_review: list[bool],
    y_pred_review: list[bool],
    regime_id: str,
) -> dict:
    """
    Compute AI governance classification metrics.

    Primary: high-risk recall (hard floor ≥ 0.95 — must not miss a high-risk system).
    Secondary: precision (reported transparently, optimised within recall floor).
    Operational: escalation false-alarm rate (≤ 0.20 target).
    """
    tp = sum(1 for t, p in zip(y_true_high, y_pred_high) if t and p)
    fp = sum(1 for t, p in zip(y_true_high, y_pred_high) if not t and p)
    tn = sum(1 for t, p in zip(y_true_high, y_pred_high) if not t and not p)
    fn = sum(1 for t, p in zip(y_true_high, y_pred_high) if t and not p)

    n_high = sum(y_true_high)
    n_pred_high = sum(y_pred_high)
    recall = tp / n_high if n_high > 0 else 0.0
    precision = tp / n_pred_high if n_pred_high > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) > 0 else 0.0)

    false_alarms = sum(1 for t, p in zip(y_true_review, y_pred_review) if not t and p)
    total_escalated = sum(y_pred_review)
    false_alarm_rate = false_alarms / total_escalated if total_escalated > 0 else 0.0

    return {
        "regime": regime_id,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "n_high_risk_true": n_high,
        "n_high_risk_pred": n_pred_high,
        "recall": round(recall, 4),
        "precision": round(precision, 4),
        "f1": round(f1, 4),
        "false_alarm_rate": round(false_alarm_rate, 4),
        "recall_meets_floor": recall >= 0.95,
        "false_alarm_within_limit": false_alarm_rate <= 0.20,
    }


def print_metrics(m: dict) -> None:
    recall_flag = "PASS" if m["recall_meets_floor"] else "FAIL — below 0.95 floor"
    alarm_flag = "PASS" if m["false_alarm_within_limit"] else "FAIL — above 0.20 limit"
    print("=" * 60)
    print(f"Evaluation Results — {m['regime']}")
    print("=" * 60)
    print(f"  High-risk recall      : {m['recall']:.4f}  [{recall_flag}]")
    print(f"  Precision             : {m['precision']:.4f}")
    print(f"  F1                    : {m['f1']:.4f}")
    print(f"  False-alarm rate      : {m['false_alarm_rate']:.4f}  [{alarm_flag}]")
    print(f"  Confusion (high-risk) : TP={m['tp']}  FP={m['fp']}  TN={m['tn']}  FN={m['fn']}")
    print(f"  True high-risk count  : {m['n_high_risk_true']}")
    print("=" * 60)
