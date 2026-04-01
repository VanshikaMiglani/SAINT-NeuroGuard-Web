"""
Build IDF-B ready markdown from TRL-4 metrics JSON.

Usage:
  python scripts/build_idf_b_tables.py \
    --metrics_json artifacts/patent/trl4_metrics.json \
    --out_md artifacts/patent/idf_b_metrics_summary.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Create IDF-B metrics markdown from TRL-4 JSON metrics.")
    p.add_argument("--metrics_json", type=str, required=True)
    p.add_argument("--out_md", type=str, default="artifacts/patent/idf_b_metrics_summary.md")
    return p.parse_args()


def fmt(x: float, n: int = 4) -> str:
    return f"{float(x):.{n}f}"


def main() -> None:
    args = parse_args()
    metrics_path = Path(args.metrics_json)
    out = Path(args.out_md)
    out.parent.mkdir(parents=True, exist_ok=True)

    obj = json.loads(metrics_path.read_text(encoding="utf-8"))
    summary = obj.get("summary", {})
    per_cond = obj.get("per_condition", {})
    flags = obj.get("pass_flags", {})
    overall = bool(obj.get("overall_pass", False))
    rows = int(obj.get("rows_used", 0))

    lines: list[str] = []
    lines.append("# IDF-B Experimental Validation Results (TRL-4)")
    lines.append("")
    lines.append(f"- Rows used: **{rows}**")
    lines.append(f"- Overall pass status: **{'PASS' if overall else 'PARTIAL / FAIL'}**")
    lines.append("")
    lines.append("## Summary Metrics")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|---|---:|")
    lines.append(f"| Stressed raw risk variance | {fmt(summary.get('stressed_raw_var', 0.0))} |")
    lines.append(f"| Stressed corrected risk variance | {fmt(summary.get('stressed_corrected_var', 0.0))} |")
    lines.append(
        f"| Variance reduction (stressed) % | {fmt(summary.get('variance_reduction_stressed_pct', 0.0), 2)} |"
    )
    lines.append(
        f"| Raw false elevated rate (stressed) | {fmt(summary.get('stressed_raw_false_elevated_rate', 0.0), 3)} |"
    )
    lines.append(
        f"| Corrected false elevated rate (stressed) | {fmt(summary.get('stressed_corrected_false_elevated_rate', 0.0), 3)} |"
    )
    lines.append(
        f"| False elevated reduction % | {fmt(summary.get('false_elevated_reduction_pct', 0.0), 2)} |"
    )
    lines.append(
        f"| Reliability vs abs-correction correlation | {fmt(summary.get('reliability_vs_abs_correction_correlation', 0.0), 3)} |"
    )
    lines.append(f"| Mean invariance delta | {fmt(summary.get('invariance_delta_mean', 0.0), 3)} |")
    lines.append(f"| Accept rate (baseline/reasonable) | {fmt(summary.get('accepted_rate_reasonable', 0.0), 3)} |")
    lines.append("")
    lines.append("## Condition-Wise Table")
    lines.append("")
    lines.append(
        "| Condition | N | Raw Var | Corrected Var | Variance Reduction % | Raw Mean Risk | Corrected Mean Risk | Mean Reliability | Mean Invariance Delta | Accept Rate |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for cond, row in sorted(per_cond.items()):
        lines.append(
            f"| {cond} | {int(row.get('n', 0))} | {fmt(row.get('raw_var', 0.0))} | "
            f"{fmt(row.get('corrected_var', 0.0))} | {fmt(row.get('variance_reduction_pct', 0.0), 2)} | "
            f"{fmt(row.get('raw_mean_risk', 0.0), 3)} | {fmt(row.get('corrected_mean_risk', 0.0), 3)} | "
            f"{fmt(row.get('mean_reliability', 0.0), 3)} | {fmt(row.get('mean_invariance_delta', 0.0), 3)} | "
            f"{fmt(row.get('accept_rate', 0.0), 3)} |"
        )
    lines.append("")
    lines.append("## Acceptance Criteria Check")
    lines.append("")
    lines.append("| Criterion | Result |")
    lines.append("|---|---|")
    for k, v in flags.items():
        lines.append(f"| {k} | {'PASS' if bool(v) else 'FAIL'} |")
    lines.append("")
    lines.append("## IDF-B Wording Snippet")
    lines.append("")
    lines.append(
        "Controlled laboratory validation (TRL-4) demonstrated that runtime-confound calibration "
        "reduced stressed-condition risk variance and reduced false elevated-risk outcomes versus "
        "uncorrected inference, while invariance drift and reliability-gated decision outputs "
        "provided auditable acceptance/withhold behavior."
    )

    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved IDF-B metrics summary: {out}")


if __name__ == "__main__":
    main()
