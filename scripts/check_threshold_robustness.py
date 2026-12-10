"""
check_threshold_robustness.py — splits your EXISTING held-out test set
(test_set_results.csv) into two random halves, and reports the same
metrics suite on each half separately, to check whether the locked-in
threshold's result is stable across different subsets of patients, or
whether it's sensitive to which specific patients happen to be in the
sample.

HONEST SCOPE NOTE: this is NOT a genuinely new, never-touched sample —
your entire dataset is already allocated across train/val/test, so there
is no unused data left to draw a truly fresh sample from without sourcing
new external videos or redoing the whole split (which would mean
retraining). Splitting the existing test set in half is the practical
alternative: if both halves show similar performance to each other and to
the full 471-video result, that's real evidence the result isn't a fluke
of a handful of unusual patients — not as strong as brand-new data, but a
legitimate robustness check given what's actually available.

Usage:
    py -3.12 check_threshold_robustness.py
"""
import csv
import random
from pathlib import Path

RESULTS_CSV = Path("test_set_results.csv")
POSITIVE_CLASS = "MI"
THRESHOLD = 0.60  # locked in from the validation-set sweep (see 3.18.4) — NOT the
                   # earlier test-set-tuned 0.50/0.10 values from before that fix
SEED = 42


def load_results(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["positive_class_prob"] in ("", "None"):
                continue
            rows.append({
                "true_label": r["true_label"],
                "positive_class_prob": float(r["positive_class_prob"]),
            })
    return rows


def compute_metrics(rows, threshold):
    tp = fp = tn = fn = 0
    for r in rows:
        predicted_positive = r["positive_class_prob"] >= threshold
        actually_positive = r["true_label"] == POSITIVE_CLASS
        if predicted_positive and actually_positive:
            tp += 1
        elif predicted_positive and not actually_positive:
            fp += 1
        elif not predicted_positive and actually_positive:
            fn += 1
        else:
            tn += 1

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    mi_precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    normal_precision = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0.0

    return {
        "n": len(rows), "n_mi": tp + fn, "n_normal": tn + fp,
        "sensitivity": sensitivity, "specificity": specificity,
        "mi_precision": mi_precision, "normal_precision": normal_precision,
        "accuracy": accuracy,
    }


def compute_auroc(rows):
    scored = [(r["positive_class_prob"], r["true_label"] == POSITIVE_CLASS) for r in rows]
    n_pos = sum(1 for _, is_pos in scored if is_pos)
    n_neg = sum(1 for _, is_pos in scored if not is_pos)
    if n_pos == 0 or n_neg == 0:
        return None

    thresholds = sorted(set(s for s, _ in scored), reverse=True)
    thresholds = [thresholds[0] + 1e-9] + thresholds + [thresholds[-1] - 1e-9]
    roc_points = []
    for thresh in thresholds:
        tp = sum(1 for s, is_pos in scored if is_pos and s >= thresh)
        fp = sum(1 for s, is_pos in scored if not is_pos and s >= thresh)
        roc_points.append((fp / n_neg, tp / n_pos))
    roc_sorted = sorted(roc_points)
    auroc = 0.0
    for i in range(1, len(roc_sorted)):
        x1, y1 = roc_sorted[i - 1]
        x2, y2 = roc_sorted[i]
        auroc += (x2 - x1) * (y1 + y2) / 2.0
    return auroc


def print_row(label, m, auroc):
    print(f"{label:<12} n={m['n']:>4} (MI={m['n_mi']}, Normal={m['n_normal']})  "
          f"sens={m['sensitivity']:.3f}  spec={m['specificity']:.3f}  "
          f"MI-prec={m['mi_precision']:.3f}  Normal-prec={m['normal_precision']:.3f}  "
          f"acc={m['accuracy']:.3f}  AUROC={auroc:.3f}" if auroc is not None else "AUROC=N/A")


def main():
    if not RESULTS_CSV.exists():
        print(f"Not found: {RESULTS_CSV}. Run evaluate_test_set.py first.")
        return

    rows = load_results(RESULTS_CSV)
    print(f"Loaded {len(rows)} results from the full held-out test set\n")

    # Split into two random halves, stratified by class so each half keeps
    # roughly the same MI:Normal ratio as the full set (otherwise an unlucky
    # split could dump most Normal cases into one half, confounding the
    # comparison with class imbalance rather than genuine robustness).
    random.seed(SEED)
    mi_rows = [r for r in rows if r["true_label"] == POSITIVE_CLASS]
    normal_rows = [r for r in rows if r["true_label"] != POSITIVE_CLASS]
    random.shuffle(mi_rows)
    random.shuffle(normal_rows)

    mi_mid = len(mi_rows) // 2
    normal_mid = len(normal_rows) // 2
    half_a = mi_rows[:mi_mid] + normal_rows[:normal_mid]
    half_b = mi_rows[mi_mid:] + normal_rows[normal_mid:]

    full_metrics = compute_metrics(rows, THRESHOLD)
    a_metrics = compute_metrics(half_a, THRESHOLD)
    b_metrics = compute_metrics(half_b, THRESHOLD)

    full_auroc = compute_auroc(rows)
    a_auroc = compute_auroc(half_a)
    b_auroc = compute_auroc(half_b)

    print(f"{'Split':<12} {'N':>4}  {'Sens':>6} {'Spec':>6} {'MI-P':>6} {'Nrm-P':>6} {'Acc':>6} {'AUROC':>6}")
    for label, m, auroc in [("Full (471)", full_metrics, full_auroc),
                             ("Half A", a_metrics, a_auroc),
                             ("Half B", b_metrics, b_auroc)]:
        auroc_str = f"{auroc:.3f}" if auroc is not None else "N/A"
        print(f"{label:<12} {m['n']:>4}  {m['sensitivity']:>6.3f} {m['specificity']:>6.3f} "
              f"{m['mi_precision']:>6.3f} {m['normal_precision']:>6.3f} {m['accuracy']:>6.3f} {auroc_str:>6}")

    # Flag if either half deviates meaningfully from the full-set result —
    # a rough, honest threshold for "this looks stable" vs "worth a closer look"
    print("\n--- Stability check ---")
    max_sens_gap = max(abs(a_metrics["sensitivity"] - full_metrics["sensitivity"]),
                        abs(b_metrics["sensitivity"] - full_metrics["sensitivity"]))
    max_spec_gap = max(abs(a_metrics["specificity"] - full_metrics["specificity"]),
                        abs(b_metrics["specificity"] - full_metrics["specificity"]))
    print(f"Largest sensitivity deviation from full-set result: {max_sens_gap:.3f}")
    print(f"Largest specificity deviation from full-set result: {max_spec_gap:.3f}")
    if max_sens_gap < 0.10 and max_spec_gap < 0.10:
        print("Both halves stay within 0.10 of the full-set result on sensitivity and "
              "specificity — reasonably stable, not obviously a fluke of a few patients.")
    else:
        print("At least one half deviates by more than 0.10 from the full-set result — "
              "worth reporting this honestly as a sign the result may be sensitive to "
              "which specific patients are included, given the modest sample size.")


if __name__ == "__main__":
    main()
