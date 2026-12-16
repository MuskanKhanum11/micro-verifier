"""Merges results/summary_*.json into results/summary.md."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    rows = []
    for task in ["arithmetic", "commonsense"]:
        p = ROOT / "results" / f"summary_{task}.json"
        if p.exists():
            rows.append(json.loads(p.read_text()))
    if not rows:
        raise SystemExit("No results/summary_*.json found. Run src/run_eval.py first.")

    lines = ["| Task | n | Baseline accuracy | With verifier | Change (points) | Change (relative) | Fixed | Broken | Sign-test p | LLM calls / question |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        rel = f"{r['change_relative_percent']:+.1f}%" if r["change_relative_percent"] is not None else "-"
        lines.append(f"| {r['task']} | {r['n']} | {r['base_accuracy']:.3f} | {r['verifier_accuracy']:.3f} | "
                     f"{r['change_points']:+.1f} | {rel} | {r['fixed']} | {r['broken']} | {r['sign_test_p']:.3f} | "
                     f"{r['avg_llm_calls_per_question']:.2f} |")
    notes = [f"\nModel: {rows[0]['model']}; seed {rows[0]['seed']}; data source: {rows[0]['source']}.",
             "Baseline = the same model's first answer (zero-shot step-by-step, greedy). "
             "Fixed = wrong before, right after verification. Broken = right before, wrong after."]
    text = "\n".join(lines + notes) + "\n"
    (ROOT / "results" / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
