"""
patient_level_bootstrap_ci.py — computes 95% confidence intervals for
sensitivity, specificity, PPV, NPV, and balanced accuracy using
PATIENT-LEVEL bootstrap resampling, not video-level resampling.

Why this matters: multiple videos in the test set can come from the same
patient. Resampling individual VIDEOS with replacement treats them as
independent observations, which understates the true uncertainty --
if a patient's videos are unusually easy or hard for the classifier,
that patient's influence should be resampled as a single unit, not
diluted across several "independent" video draws. This script resamples
PATIENTS with replacement instead, then pools all of that patient's
videos into each bootstrap sample. This is the change requested to
replace the split-half check as evidence of robustness.

Usage:
    py -3.12 -m pip install numpy --break-system-packages
    py -3.12 patient_level_bootstrap_ci.py test_set_results.csv
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

POSITIVE_CLASS = "MI"
THRESHOLD = 0.60
N_BOOTSTRAP = 2000
SEED = 42


def get_patient_id(filename: str) -> str:
    """Same convention used throughout the project: the first
    underscore-delimited token of the filename."""
    return filename.split("_")[0]


def load_results(path: Path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["positive_class_prob"] in ("", "None"):
                continue
            rows.append({
                "patient_id": get_patient_id(r["filename"]),
                "true_label": r["true_label"],
                "prob": float(r["positive_class_prob"]),
            })
    return rows


def compute_metrics(rows, threshold=THRESHOLD):
    tp = fp = tn = fn = 0
    for r in rows:
        predicted_positive = r["prob"] >= threshold
        actually_positive = r["true_label"] == POSITIVE_CLASS
        if predicted_positive and actually_positive:
            tp += 1
        elif predicted_positive and not actually_positive:
            fp += 1
        elif not predicted_positive and actually_positive:
            fn += 1
        else:
            tn += 1

    sens = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    spec = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    ppv = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    npv = tn / (tn + fn) if (tn + fn) > 0 else float("nan")
    balanced_acc = (sens + spec) / 2 if not (sens != sens or spec != spec) else float("nan")

    return {"sensitivity": sens, "specificity": spec, "ppv": ppv, "npv": npv, "balanced_accuracy": balanced_acc}


def main():
    if len(sys.argv) != 2:
        print("Usage: py -3.12 patient_level_bootstrap_ci.py <test_set_results.csv>")
        sys.exit(1)

    import random
    import numpy as np

    path = Path(sys.argv[1])
    rows = load_results(path)
    print(f"Loaded {len(rows)} video-level results from {path}")

    by_patient = defaultdict(list)
    for r in rows:
        by_patient[r["patient_id"]].append(r)
    patient_ids = list(by_patient.keys())
    print(f"Grouped into {len(patient_ids)} unique patients")

    point_estimate = compute_metrics(rows)
    print("\nPoint estimate (full test set, video-level pooling):")
    for k, v in point_estimate.items():
        print(f"  {k}: {v:.3f}")

    rng = random.Random(SEED)
    bootstrap_results = {k: [] for k in point_estimate}

    print(f"\nRunning {N_BOOTSTRAP} patient-level bootstrap resamples...")
    for i in range(N_BOOTSTRAP):
        resampled_patients = rng.choices(patient_ids, k=len(patient_ids))
        resampled_rows = []
        for pid in resampled_patients:
            resampled_rows.extend(by_patient[pid])
        m = compute_metrics(resampled_rows)
        for k, v in m.items():
            if v == v:  # skip NaN (can happen if a resample has no positive or no negative cases)
                bootstrap_results[k].append(v)

    print("\n" + "=" * 70)
    print(f"95% CONFIDENCE INTERVALS (patient-level bootstrap, n={N_BOOTSTRAP} resamples)")
    print("=" * 70)
    print(f"{'Metric':<20} {'Point estimate':>15} {'95% CI lower':>15} {'95% CI upper':>15}")
    for k in point_estimate:
        values = np.array(bootstrap_results[k])
        lower, upper = np.percentile(values, [2.5, 97.5])
        print(f"{k:<20} {point_estimate[k]:>15.3f} {lower:>15.3f} {upper:>15.3f}")

    print("\nNote: these intervals reflect uncertainty from patient-level sampling variability,")
    print("not from any single held-out sample being unusually easy or hard -- this replaces")
    print("the split-half check as the primary evidence of result stability.")


if __name__ == "__main__":
    main()
