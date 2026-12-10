"""
evaluate_on_manifest.py — generalized version of evaluate_test_set.py that
accepts any manifest CSV (test_manifest.csv OR val_manifest.csv), reusing
the exact same classify_video()-based evaluation logic. Used here to run
the classifier on the VALIDATION set specifically, so the threshold can be
tuned there instead of on the test set.

Usage:
    py -3.12 evaluate_on_manifest.py val_manifest.csv val_set_results.csv
    py -3.12 evaluate_on_manifest.py processed_v2/test_manifest.csv test_set_results.csv
"""
import csv
import sys
from pathlib import Path

from video_classifier import classify_video

POSITIVE_CLASS = "MI"


def load_manifest(path: Path) -> list:
    if not path.exists():
        print(f"  ERROR: manifest not found: {path}")
        return []
    rows = []
    with open(path) as f:
        for row in csv.DictReader(f):
            rows.append((Path(row["filepath"]), row["label"]))
    return rows


def main():
    if len(sys.argv) != 3:
        print("Usage: py -3.12 evaluate_on_manifest.py <manifest.csv> <output_results.csv>")
        sys.exit(1)

    manifest_path = Path(sys.argv[1])
    output_path = Path(sys.argv[2])

    manifest_rows = load_manifest(manifest_path)
    if not manifest_rows:
        print("No files found in manifest.")
        return

    n_normal = sum(1 for _, label in manifest_rows if label == "Normal")
    n_mi = sum(1 for _, label in manifest_rows if label == "MI")
    print(f"Manifest ({manifest_path}): {len(manifest_rows)} files ({n_normal} Normal, {n_mi} MI)")

    rows = []
    for i, (filepath, true_label) in enumerate(manifest_rows, start=1):
        print(f"[{i}/{len(manifest_rows)}] Classifying {filepath.name} (true: {true_label})...")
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

    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "true_label", "predicted_label", "confidence", "positive_class_prob", "correct"])
        writer.writeheader()
        writer.writerows(rows)

    n_errors = sum(1 for r in rows if r["predicted_label"] == "ERROR")
    print(f"\nDone. {len(rows) - n_errors}/{len(rows)} classified successfully.")
    print(f"Results saved to {output_path}")
    print(f"\nNext step: py -3.12 tune_threshold_flexible.py {output_path}")


if __name__ == "__main__":
    main()
