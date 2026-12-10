"""
evaluate_test_set.py — run your REAL classifier (video_classifier.classify_video,
the same function /diagnose uses) on the held-out test files listed in
test_manifest.csv (written by preprocess_echo_3way.py), and report a full
standard metrics suite: accuracy, precision, recall/sensitivity,
specificity, F1, AUROC, ROC curve data, and a confusion matrix.

These test files come from patients that were part of the fresh 3-way
split done by preprocess_echo_3way.py — verified to have zero overlap with
whichever patients' frames ended up in train/ or val/. This is a genuinely
held-out test set, not a guess.

This deliberately reuses your existing classify_video() function rather
than reimplementing frame extraction/aggregation — so this evaluates the
exact same code path your app uses in production.

No scikit-learn or extra dependencies needed — AUROC and all metrics are
computed from scratch so this runs with just what your project already has
installed.

IMPORTANT: video_classifier.py needs to be loading the RETRAINED model
(the one you trained on processed_v2/train, saved to mi_classifier.pt) —
not your old model — for this to actually test the new split. If you
trained with a different --out filename, make sure video_classifier.py
points at that file before running this.

Usage (run from your barebones_rag folder, so it can import
video_classifier.py):
    py -3.12 evaluate_test_set.py

Reads:
    processed_v2/test_manifest.csv   (from preprocess_echo_3way.py)

Writes:
    test_set_results.csv    — one row per file: prediction, truth, per-class probabilities
    roc_curve_data.csv      — FPR/TPR pairs at every threshold, for plotting
    roc_curve.png           — ROC curve plot (only if matplotlib is installed; skipped otherwise)
"""
import csv
from pathlib import Path

from video_classifier import classify_video

# ── EDIT THIS IF YOUR PATH DIFFERS ──────────────────────────────────────
TEST_MANIFEST_CSV = Path("processed_v2/test_manifest.csv")
OUTPUT_CSV = Path("test_set_results.csv")
ROC_CSV = Path("roc_curve_data.csv")
ROC_PNG = Path("roc_curve.png")

# Which class counts as "positive" for AUROC/sensitivity/specificity.
# MI is the clinically meaningful positive case (detecting MI is the goal).
POSITIVE_CLASS = "MI"
# ─────────────────────────────────────────────────────────────────────


def load_manifest(path: Path) -> list:
    """Returns a list of (filepath, true_label) tuples from the manifest CSV."""
    if not path.exists():
        print(f"  ERROR: manifest not found: {path}")
        return []
    rows = []
    with open(path) as f:
        for row in csv.DictReader(f):
            rows.append((Path(row["filepath"]), row["label"]))
    return rows


def compute_metrics(rows):
    """rows: list of dicts with 'true_label' and 'predicted_label'."""
    classes = sorted(set(r["true_label"] for r in rows) | set(r["predicted_label"] for r in rows))

    # Confusion matrix: confusion[true][predicted] = count
    confusion = {t: {p: 0 for p in classes} for t in classes}
    for r in rows:
        confusion[r["true_label"]][r["predicted_label"]] += 1

    metrics = {}
    for c in classes:
        tp = confusion[c][c]
        fp = sum(confusion[t][c] for t in classes if t != c)
        fn = sum(confusion[c][p] for p in classes if p != c)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        metrics[c] = {"precision": precision, "recall": recall, "f1": f1, "support": sum(confusion[c].values())}

    total_correct = sum(confusion[c][c] for c in classes)
    total = sum(sum(confusion[t].values()) for t in classes)
    accuracy = total_correct / total if total > 0 else 0.0
    macro_f1 = sum(metrics[c]["f1"] for c in classes) / len(classes) if classes else 0.0

    return classes, confusion, metrics, accuracy, macro_f1


def compute_roc_and_auroc(rows, positive_class):
    """
    Computes the ROC curve (list of (threshold, FPR, TPR) points) and AUROC
    from scratch — no scikit-learn required.

    rows: list of dicts with 'true_label' and 'positive_class_prob' (the
    model's predicted probability that this sample belongs to positive_class).

    Method: threshold sweep across every distinct probability value present
    in the data (standard approach — this produces the exact/correct
    empirical ROC curve, not an approximation).
    """
    scored = [(r["positive_class_prob"], r["true_label"] == positive_class)
              for r in rows if r["positive_class_prob"] is not None]

    n_pos = sum(1 for _, is_pos in scored if is_pos)
    n_neg = sum(1 for _, is_pos in scored if not is_pos)

    if n_pos == 0 or n_neg == 0:
        return None, None  # AUROC undefined without both classes present

    thresholds = sorted(set(s for s, _ in scored), reverse=True)
    # Add a threshold above the max and below the min so the curve starts
    # at (0,0) and ends at (1,1)
    thresholds = [thresholds[0] + 1e-9] + thresholds + [thresholds[-1] - 1e-9]

    roc_points = []
    for thresh in thresholds:
        tp = sum(1 for s, is_pos in scored if is_pos and s >= thresh)
        fp = sum(1 for s, is_pos in scored if not is_pos and s >= thresh)
        tpr = tp / n_pos
        fpr = fp / n_neg
        roc_points.append((thresh, fpr, tpr))

    # AUROC via trapezoidal rule over the ROC points (sorted by FPR ascending)
    roc_sorted = sorted(roc_points, key=lambda x: (x[1], x[2]))
    auroc = 0.0
    for i in range(1, len(roc_sorted)):
        x1, y1 = roc_sorted[i - 1][1], roc_sorted[i - 1][2]
        x2, y2 = roc_sorted[i][1], roc_sorted[i][2]
        auroc += (x2 - x1) * (y1 + y2) / 2.0

    return auroc, roc_points


def main():
    manifest_rows = load_manifest(TEST_MANIFEST_CSV)
    if not manifest_rows:
        print("No test files found in manifest — check TEST_MANIFEST_CSV path "
              "and that preprocess_echo_3way.py completed successfully.")
        return

    n_normal = sum(1 for _, label in manifest_rows if label == "Normal")
    n_mi = sum(1 for _, label in manifest_rows if label == "MI")
    print(f"Test manifest: {len(manifest_rows)} files ({n_normal} Normal, {n_mi} MI)")

    all_files = manifest_rows

    rows = []
    for i, (filepath, true_label) in enumerate(all_files, start=1):
        print(f"[{i}/{len(all_files)}] Classifying {filepath.name} (true: {true_label})...")
        try:
            with open(filepath, "rb") as f:
                content = f.read()
            result = classify_video(content)
            predicted_label = result["label"]
            confidence = result["confidence"]
            per_class = result.get("per_class", {})
            positive_prob = per_class.get(POSITIVE_CLASS, None)
            print(f"    -> predicted: {predicted_label} ({confidence:.1%} confidence)")
            rows.append({
                "filename": filepath.name,
                "true_label": true_label,
                "predicted_label": predicted_label,
                "confidence": confidence,
                "positive_class_prob": positive_prob,
                "correct": predicted_label == true_label,
            })
        except Exception as e:
            print(f"    !! FAILED to classify {filepath.name}: {e}")
            rows.append({
                "filename": filepath.name,
                "true_label": true_label,
                "predicted_label": "ERROR",
                "confidence": None,
                "positive_class_prob": None,
                "correct": False,
            })

    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "true_label", "predicted_label", "confidence", "positive_class_prob", "correct"])
        writer.writeheader()
        writer.writerows(rows)

    valid_rows = [r for r in rows if r["predicted_label"] != "ERROR"]
    n_errors = len(rows) - len(valid_rows)
    if n_errors:
        print(f"\n{n_errors} file(s) failed to classify — excluded from metrics below. Check the CSV for details.")

    if not valid_rows:
        print("No successfully classified files — cannot compute metrics.")
        return

    classes, confusion, metrics, accuracy, macro_f1 = compute_metrics(valid_rows)

    print("\n" + "=" * 60)
    print("TEST SET RESULTS (fresh 3-way split — genuinely held out, verified no patient overlap)")
    print("=" * 60)
    print(f"\n{'Class':<10} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}")
    for c in classes:
        m = metrics[c]
        print(f"{c:<10} {m['precision']:>10.3f} {m['recall']:>10.3f} {m['f1']:>10.3f} {m['support']:>10}")

    print(f"\nOverall accuracy: {accuracy:.3f}")
    print(f"Macro F1: {macro_f1:.3f}")

    # Sensitivity/specificity — standard clinical terminology, binary case only.
    # Sensitivity = recall of the positive class (MI): of all true MI cases,
    # how many did we catch? Specificity = recall of the negative class
    # (Normal): of all true Normal cases, how many did we correctly clear?
    if POSITIVE_CLASS in metrics:
        negative_classes = [c for c in classes if c != POSITIVE_CLASS]
        sensitivity = metrics[POSITIVE_CLASS]["recall"]
        print(f"\nSensitivity (recall for {POSITIVE_CLASS}): {sensitivity:.3f}")
        for neg in negative_classes:
            specificity = metrics[neg]["recall"]
            print(f"Specificity (recall for {neg}): {specificity:.3f}")

    print(f"\nConfusion matrix (rows = true label, columns = predicted label):")
    header = "".ljust(10) + "".join(c.ljust(10) for c in classes)
    print(header)
    for t in classes:
        row = t.ljust(10) + "".join(str(confusion[t][p]).ljust(10) for p in classes)
        print(row)

    # AUROC + ROC curve
    auroc, roc_points = compute_roc_and_auroc(valid_rows, POSITIVE_CLASS)
    if auroc is None:
        print(f"\nAUROC: could not be computed — need at least one {POSITIVE_CLASS} "
              f"and one non-{POSITIVE_CLASS} sample with a valid probability score.")
    else:
        print(f"\nAUROC ({POSITIVE_CLASS} vs. rest): {auroc:.3f}")
        with open(ROC_CSV, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["threshold", "false_positive_rate", "true_positive_rate"])
            for thresh, fpr, tpr in sorted(roc_points, key=lambda x: x[1]):
                writer.writerow([thresh, fpr, tpr])
        print(f"ROC curve data saved to {ROC_CSV} (plot it yourself, or see below)")

        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            sorted_points = sorted(roc_points, key=lambda x: x[1])
            fprs = [p[1] for p in sorted_points]
            tprs = [p[2] for p in sorted_points]

            plt.figure(figsize=(6, 6))
            plt.plot(fprs, tprs, label=f"ROC curve (AUROC = {auroc:.3f})")
            plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random chance")
            plt.xlabel("False Positive Rate")
            plt.ylabel("True Positive Rate")
            plt.title(f"ROC Curve — {POSITIVE_CLASS} vs. rest (held-out test set)")
            plt.legend()
            plt.tight_layout()
            plt.savefig(ROC_PNG, dpi=150)
            print(f"ROC curve plot saved to {ROC_PNG}")
        except ImportError:
            print(f"(matplotlib not installed — skipped generating {ROC_PNG}. "
                  f"Run 'py -3.12 -m pip install matplotlib' if you want the plot image; "
                  f"the raw data is already in {ROC_CSV} either way.)")

    print(f"\nFull per-file results saved to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
