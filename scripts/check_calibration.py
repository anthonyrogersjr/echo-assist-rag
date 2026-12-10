"""
check_calibration.py — computes Brier score and Expected Calibration Error
(ECE), and generates a reliability diagram, from your already-saved
test_set_results.csv. No re-classification needed.

This answers a DIFFERENT question than the threshold work: the threshold
determines WHERE to cut the probability into a label. Calibration asks
whether the probability itself is trustworthy — does a video the model
scores as "80% MI confidence" actually turn out to be MI about 80% of the
time? This matters directly because the Doctor/Patient UI displays this
confidence percentage to a real user.

Usage:
    py -3.12 check_calibration.py test_set_results.csv
"""
import csv
import sys
from pathlib import Path

POSITIVE_CLASS = "MI"


def load_results(path: Path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["positive_class_prob"] in ("", "None"):
                continue
            rows.append({
                "true_label": r["true_label"],
                "prob": float(r["positive_class_prob"]),
            })
    return rows


def brier_score(rows):
    """Mean squared error between predicted probability and actual outcome
    (1 if truly MI, 0 if truly Normal). Lower is better; 0 = perfect,
    0.25 = the score of always predicting 0.5, no-skill baseline."""
    n = len(rows)
    total = sum((r["prob"] - (1.0 if r["true_label"] == POSITIVE_CLASS else 0.0)) ** 2 for r in rows)
    return total / n if n > 0 else None


def expected_calibration_error(rows, n_bins=10):
    """Bins predictions by confidence, compares each bin's average
    predicted probability against its actual observed MI rate, and takes
    the weighted average absolute gap across bins. Lower is better; 0 means
    perfectly calibrated (an 80%-confidence bin is right 80% of the time)."""
    n = len(rows)
    bins = [[] for _ in range(n_bins)]
    for r in rows:
        bin_idx = min(int(r["prob"] * n_bins), n_bins - 1)
        bins[bin_idx].append(r)

    ece = 0.0
    bin_details = []
    for i, bin_rows in enumerate(bins):
        if not bin_rows:
            bin_details.append(None)
            continue
        avg_confidence = sum(r["prob"] for r in bin_rows) / len(bin_rows)
        avg_accuracy = sum(1.0 for r in bin_rows if r["true_label"] == POSITIVE_CLASS) / len(bin_rows)
        weight = len(bin_rows) / n
        ece += weight * abs(avg_confidence - avg_accuracy)
        bin_details.append({
            "range": f"{i/n_bins:.1f}-{(i+1)/n_bins:.1f}",
            "n": len(bin_rows),
            "avg_confidence": avg_confidence,
            "avg_actual_mi_rate": avg_accuracy,
        })

    return ece, bin_details


def main():
    if len(sys.argv) != 2:
        print("Usage: py -3.12 check_calibration.py <results.csv>")
        sys.exit(1)

    path = Path(sys.argv[1])
    rows = load_results(path)
    if not rows:
        print(f"No valid rows found in {path}")
        return

    print(f"Loaded {len(rows)} results from {path}\n")

    bs = brier_score(rows)
    print(f"Brier score: {bs:.4f}")
    print(f"  (0 = perfect, 0.25 = no-skill baseline of always guessing 50%, lower is better)\n")

    ece, bin_details = expected_calibration_error(rows)
    print(f"Expected Calibration Error (ECE): {ece:.4f}")
    print(f"  (0 = perfectly calibrated, lower is better; there is no universal")
    print(f"   'good' cutoff, but this is the standard metric reported in the")
    print(f"   calibration literature — report the number and let readers judge)\n")

    print(f"{'Confidence bin':<16} {'N':>5} {'Avg predicted':>15} {'Actual MI rate':>16} {'Gap':>8}")
    for d in bin_details:
        if d is None:
            continue
        gap = abs(d["avg_confidence"] - d["avg_actual_mi_rate"])
        print(f"{d['range']:<16} {d['n']:>5} {d['avg_confidence']:>15.3f} {d['avg_actual_mi_rate']:>16.3f} {gap:>8.3f}")

    # Reliability diagram
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        xs = [d["avg_confidence"] for d in bin_details if d is not None]
        ys = [d["avg_actual_mi_rate"] for d in bin_details if d is not None]

        fig, ax = plt.subplots(figsize=(6, 6))
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
        ax.plot(xs, ys, marker="o", color="tab:blue", label="Observed")
        ax.set_xlabel("Mean predicted MI probability (confidence bin)")
        ax.set_ylabel("Observed fraction actually MI")
        ax.set_title(f"Reliability Diagram — Brier={bs:.3f}, ECE={ece:.3f}")
        ax.legend()
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        fig.tight_layout()
        fig.savefig("reliability_diagram.png", dpi=150)
        print(f"\nSaved reliability_diagram.png")
    except ImportError:
        print("\n(matplotlib not available — skipping plot, numbers above are still valid)")


if __name__ == "__main__":
    main()
