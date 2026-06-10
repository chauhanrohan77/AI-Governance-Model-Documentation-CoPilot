"""
AI Governance & Model-Documentation CoPilot
Usage:
  python main.py --mode single  --intake <path.json> --regime eu_ai_act [--lang en|ar|both]
  python main.py --mode batch   --intake <path.json> --regime eu_ai_act [uae ksa] [--limit N]
  python main.py --mode multi   --intake <path.json> --regime eu_ai_act uae ksa
  python main.py --mode eval    [--regime eu_ai_act|uae|ksa|all] [--dataset <path.json>]
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path


# ── helpers ──────────────────────────────────────────────────────────────────

def _print_result(item, verbose: bool = True) -> None:
    from src.routing import REVIEW_QUEUE
    queue_label = "REVIEW QUEUE" if item.queue == REVIEW_QUEUE else "BATCH QUEUE"
    print("=" * 65)
    print(f"System : {item.intake.system_name} ({item.intake.system_id})  [{queue_label}]")
    print(f"  Regime       : {item.classification.regime_id}")
    print(f"  Tier         : {item.classification.tier} ({item.classification.tier_display})")
    print(f"  Confidence   : {item.classification.confidence}")
    rules_str = ", ".join(item.classification.triggering_rules) or "none (default)"
    print(f"  Triggering   : {rules_str}")
    articles_str = ", ".join(item.classification.triggered_articles) or "none"
    print(f"  Articles     : {articles_str}")
    print(f"  Routing      : {item.routing_reason}")
    print(f"  Language     : {item.governance_file.language}")
    print("-" * 65)
    print("  Gap Analysis:")
    for g in item.governance_file.gap_analysis:
        status_icon = {"present": "[PRESENT ]", "missing": "[MISSING ]", "partial": "[PARTIAL ]"}.get(
            g.status, f"[{g.status.upper():<8}]"
        )
        print(f"    {status_icon} {g.section_key:<40} (Priority: {g.priority})")
        if g.status != "present" and verbose:
            print(f"              {g.description}")

    if verbose:
        print("-" * 65)
        print("  Governance File Sections:")
        for s in item.governance_file.sections:
            present_mark = "✓" if s.present else "△"
            print(f"    {present_mark} [{s.section_key}]")
            if s.content_en:
                preview = s.content_en[:200].replace("\n", " ")
                print(f"      EN: {preview}{'...' if len(s.content_en) > 200 else ''}")
            if s.content_ar:
                preview_ar = s.content_ar[:100].replace("\n", " ")
                print(f"      AR: {preview_ar}{'...' if len(s.content_ar) > 100 else ''}")
    print("=" * 65)


def _print_matrix(matrix: dict) -> None:
    print("\n" + "=" * 65)
    print(f"Cross-Jurisdiction Matrix — {matrix.get('system_id', '?')}")
    print("-" * 65)
    print(f"  {'Regime':<20} {'Tier':<22} {'Confidence':<12} {'Queue'}")
    print(f"  {'-'*18} {'-'*20} {'-'*10} {'-'*14}")
    for rid, info in matrix.get("per_regime", {}).items():
        queue_short = "REVIEW" if info["queue"] == "REVIEW_QUEUE" else "BATCH"
        print(f"  {rid:<20} {info['tier']:<22} {info['confidence']:<12} {queue_short}")
    print("-" * 65)
    print(f"  Most restrictive   : {matrix.get('most_restrictive_regime')} ({matrix.get('most_restrictive_tier')})")
    print(f"  Recommended action : {matrix.get('recommended_action')}")
    print(f"  Any prohibited     : {matrix.get('any_prohibited')}")
    print(f"  All high risk      : {matrix.get('all_high_risk')}")
    if matrix.get("cross_regime_divergence"):
        print(f"  ⚠ Divergence       : {matrix.get('divergence_note')}")
    print("=" * 65)


# ── commands ─────────────────────────────────────────────────────────────────

def cmd_single(args: argparse.Namespace) -> None:
    from src.ingestion import load_from_json, validate
    from src import agent

    intake = load_from_json(args.intake)
    errors = validate(intake)
    if errors:
        print("Validation errors:")
        for e in errors:
            print(f"  - {e}")
        sys.exit(1)

    regime_ids = args.regime
    results = agent.process_system(intake, regime_ids)
    for item in results:
        _print_result(item, verbose=True)
    print(f"\nOutput written to output/")


def cmd_batch(args: argparse.Namespace) -> None:
    from src.ingestion import load_batch_from_json, validate
    from src import agent

    records = load_batch_from_json(args.intake)
    limit = getattr(args, "limit", 0)
    if limit and limit > 0:
        records = records[:limit]

    regime_ids = args.regime
    print(f"Processing {len(records)} systems across regimes: {regime_ids}")

    for intake in records:
        errors = validate(intake)
        if errors:
            print(f"  Skipping {intake.system_id} — validation errors: {errors}")
            continue
        results = agent.process_system(intake, regime_ids)
        for item in results:
            _print_result(item, verbose=False)

    print(f"\nDone. Output written to output/")


def cmd_multi(args: argparse.Namespace) -> None:
    from src.ingestion import load_from_json, validate
    from src import agent

    intake = load_from_json(args.intake)
    errors = validate(intake)
    if errors:
        print("Validation errors:")
        for e in errors:
            print(f"  - {e}")
        sys.exit(1)

    regime_ids = args.regime
    out = agent.process_multi_regime(intake, regime_ids)

    for item in out["results"]:
        _print_result(item, verbose=False)

    _print_matrix(out["matrix"])
    print(f"\nOutput written to output/")


def cmd_eval(args: argparse.Namespace) -> None:
    from pathlib import Path
    from evaluation.harness import run_all, run_evaluation

    dataset_path = Path(args.dataset) if args.dataset else None

    regimes = args.regime
    if "all" in regimes:
        if dataset_path:
            run_all(dataset_path)
        else:
            run_all()
    else:
        for r in regimes:
            if dataset_path:
                run_evaluation(r, dataset_path)
            else:
                run_evaluation(r)


# ── CLI entry point ───────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="AI Governance & Model-Documentation CoPilot",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--mode", required=True, choices=["single", "batch", "multi", "eval"])
    parser.add_argument("--intake", help="Path to intake JSON file (single record or array)")
    parser.add_argument(
        "--regime",
        nargs="+",
        default=["eu_ai_act"],
        choices=["eu_ai_act", "uae", "ksa", "all"],
        help="One or more regime IDs (default: eu_ai_act)",
    )
    parser.add_argument(
        "--lang",
        default="en",
        choices=["en", "ar", "both"],
        help="Output language for bilingual regimes (default: en)",
    )
    parser.add_argument("--limit", type=int, default=0, help="Batch mode: max records (0=all)")
    parser.add_argument("--dataset", help="Eval mode: path to labelled dataset JSON")

    args = parser.parse_args()

    if args.mode in ("single", "batch", "multi") and not args.intake:
        parser.error(f"--intake is required for --mode {args.mode}")

    if args.mode == "single":
        cmd_single(args)
    elif args.mode == "batch":
        cmd_batch(args)
    elif args.mode == "multi":
        cmd_multi(args)
    elif args.mode == "eval":
        cmd_eval(args)


if __name__ == "__main__":
    main()
