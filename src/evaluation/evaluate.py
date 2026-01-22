"""
Evaluation script for P&ID extraction quality.

Usage:
    python -m src.evaluation.evaluate <extraction_path> <ground_truth_path>
"""

import argparse
import json
import sys
from pathlib import Path

from src.config import get_config

from .metrics import connection_key, evaluate_extraction


def load_json(path: str) -> dict:
    """Load JSON file."""
    with open(path) as f:
        return json.load(f)


def print_detailed_comparison(extraction: dict, ground_truth: dict):
    """Print detailed comparison of extraction vs ground truth."""

    print("\n" + "=" * 70)
    print("DETAILED COMPARISON")
    print("=" * 70)

    # Equipment comparison
    print("\n## Equipment")
    print("-" * 50)

    ext_tags = {e["tag"].upper() for e in extraction.get("equipment", [])}
    gt_tags = {e["tag"].upper() for e in ground_truth.get("equipment", [])}

    print(f"Extracted: {len(ext_tags)} | Ground Truth: {len(gt_tags)}")

    matched = ext_tags & gt_tags
    extra = ext_tags - gt_tags
    missing = gt_tags - ext_tags

    if matched:
        print(f"\n✓ Matched ({len(matched)}):")
        for tag in sorted(matched):
            print(f"    {tag}")

    if extra:
        print(f"\n✗ Extra (false positives: {len(extra)}):")
        for tag in sorted(extra):
            # Find the extracted equipment
            for e in extraction.get("equipment", []):
                if e["tag"].upper() == tag:
                    conf = e.get("confidence", "N/A")
                    print(f"    {tag} (confidence: {conf})")
                    break

    if missing:
        print(f"\n✗ Missing (false negatives: {len(missing)}):")
        for tag in sorted(missing):
            print(f"    {tag}")

    # Connection comparison
    print("\n## Connections")
    print("-" * 50)

    # Use same normalization as metrics
    def conn_key_normalized(c):
        return connection_key(c, bidirectional=False)

    ext_conns = {conn_key_normalized(c): c for c in extraction.get("connections", [])}
    gt_conns = {conn_key_normalized(c): c for c in ground_truth.get("connections", [])}

    print(f"Extracted: {len(ext_conns)} | Ground Truth: {len(gt_conns)}")

    matched_conns = set(ext_conns.keys()) & set(gt_conns.keys())
    extra_conns = set(ext_conns.keys()) - set(gt_conns.keys())
    missing_conns = set(gt_conns.keys()) - set(ext_conns.keys())

    if matched_conns:
        print(f"\n✓ Matched ({len(matched_conns)}):")
        for key in sorted(matched_conns):
            ext_c = ext_conns[key]
            gt_c = gt_conns[key]
            type_match = "✓" if ext_c.get("type", "").lower() == gt_c.get("type", "").lower() else "✗"
            rel_match = "✓" if ext_c.get("relation", "").lower() == gt_c.get("relation", "").lower() else "✗"
            print(f"    {key[0]} → {key[1]}  [type:{type_match} rel:{rel_match}]")

    if extra_conns:
        print(f"\n✗ Extra (false positives: {len(extra_conns)}):")
        for key in sorted(extra_conns):
            c = ext_conns[key]
            conf = c.get("confidence", "N/A")
            print(f"    {key[0]} → {key[1]} ({c.get('type', '?')}) [confidence: {conf}]")

    if missing_conns:
        print(f"\n✗ Missing (false negatives: {len(missing_conns)}):")
        for key in sorted(missing_conns):
            c = gt_conns[key]
            print(f"    {key[0]} → {key[1]} ({c.get('type', '?')})")


def main():
    parser = argparse.ArgumentParser(description="Evaluate P&ID extraction quality")
    parser.add_argument("extraction", help="Path to extraction JSON")
    parser.add_argument("ground_truth", help="Path to ground truth JSON")
    parser.add_argument("-v", "--verbose", action="store_true", help="Show detailed comparison")
    parser.add_argument("-o", "--output", help="Save metrics to JSON file")

    args = parser.parse_args()

    # Load data
    print(f"Loading extraction: {args.extraction}")
    extraction = load_json(args.extraction)

    print(f"Loading ground truth: {args.ground_truth}")
    ground_truth = load_json(args.ground_truth)

    # Evaluate
    print("\nEvaluating...")
    metrics = evaluate_extraction(extraction, ground_truth)

    # Print report
    metrics.print_report()

    # Detailed comparison
    if args.verbose:
        print_detailed_comparison(extraction, ground_truth)

    # Save metrics
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(metrics.to_dict(), f, indent=2)
        print(f"\nMetrics saved to: {args.output}")

    # Report quality status
    config = get_config()
    if metrics.weighted_score >= config.metrics.threshold_excellent:
        print(f"\n✓ EXCELLENT: Production-ready (>={config.metrics.threshold_excellent:.0%})")
    elif metrics.weighted_score >= config.metrics.threshold_good:
        print(f"\n✓ GOOD: Meets quality threshold (>={config.metrics.threshold_good:.0%})")
    elif metrics.weighted_score >= config.metrics.threshold_acceptable:
        print(f"\n○ ACCEPTABLE: MVP quality ({metrics.weighted_score:.1%})")
    else:
        print(
            f"\n✗ NEEDS IMPROVEMENT: Below MVP threshold ({metrics.weighted_score:.1%} < {config.metrics.threshold_acceptable:.0%})"
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
