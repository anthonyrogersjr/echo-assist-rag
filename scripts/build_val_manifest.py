"""
build_val_manifest.py — reconstructs which raw DICOM files belong to the
VALIDATION-split patients (not train, not test), using the exact same
deterministic split logic as preprocess_echo_3way.py, WITHOUT re-running
any frame extraction — just replaying the patient-assignment logic against
the raw file listing.

CRITICAL DETAIL this replicates exactly: preprocess_echo_3way.py seeds
random ONCE before processing classes, then processes Normal then MI in
sequence — the RNG state carries across both classes. Re-seeding separately
per class would produce a DIFFERENT (wrong) split. This script processes
classes in the same order with a single seed call, matching that exactly.

SELF-VERIFICATION: after reconstructing the split, this script compares the
reconstructed TEST patient set against your existing, already-trusted
test_manifest.csv. If they match exactly, that's strong evidence the
reconstruction is faithful — and therefore the validation set derived
alongside it (by the same deterministic process) can be trusted too. If
they don't match, STOP — something is wrong and the validation set
shouldn't be used until this is resolved.

Usage:
    py -3.12 build_val_manifest.py "C:\\cvd_chatbot\\echo_data\\Normal" "C:\\cvd_chatbot\\echo_data\\MI"
"""
import argparse
import csv
import random
import sys
from collections import defaultdict
from pathlib import Path


def get_patient_id(filename: str) -> str:
    return filename.split("_")[0]


def reconstruct_split(normal_dir, mi_dir, val_split=0.2, test_split=0.15, seed=42):
    """Exactly mirrors preprocess_echo_3way.py's split logic. Returns
    {"Normal": {"train": [...], "val": [...], "test": [...]}, "MI": {...}}
    where each list contains (filepath, patient_id) tuples."""
    random.seed(seed)  # seeded ONCE, before the class loop -- matches original

    class_configs = [("Normal", normal_dir), ("MI", mi_dir)]  # same order as original
    result = {}

    for label, folder in class_configs:
        files = sorted(Path(folder).glob("*.dcm"))
        if not files:
            files = sorted(f for f in Path(folder).iterdir() if f.is_file())

        by_patient = defaultdict(list)
        for f in files:
            by_patient[get_patient_id(f.name)].append(f)

        patients = list(by_patient.keys())
        random.shuffle(patients)  # SAME rng object, state carries from previous class

        n_val = max(1, int(len(patients) * val_split))
        n_test = max(1, int(len(patients) * test_split))
        val_patients = set(patients[:n_val])
        test_patients = set(patients[n_val:n_val + n_test])

        split_result = {"train": [], "val": [], "test": []}
        for patient, patient_files in by_patient.items():
            if patient in val_patients:
                split = "val"
            elif patient in test_patients:
                split = "test"
            else:
                split = "train"
            for f in patient_files:
                split_result[split].append((f, patient))

        result[label] = split_result

    return result


def load_existing_test_manifest(path: Path):
    """Returns the set of patient IDs present in the existing, trusted
    test_manifest.csv, for cross-verification."""
    if not path.exists():
        return None
    patients = set()
    with open(path) as f:
        for row in csv.DictReader(f):
            patients.add(row["patient_id"])
    return patients


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("normal_dir")
    ap.add_argument("mi_dir")
    ap.add_argument("--val-split", type=float, default=0.2)
    ap.add_argument("--test-split", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--existing-test-manifest", default="processed_v2/test_manifest.csv",
                     help="Path to your EXISTING, already-trusted test manifest, for verification")
    ap.add_argument("--out", default="val_manifest.csv")
    args = ap.parse_args()

    split = reconstruct_split(args.normal_dir, args.mi_dir, args.val_split, args.test_split, args.seed)

    # ── Self-verification against the existing trusted test manifest ──
    reconstructed_test_patients = set()
    for label in ("Normal", "MI"):
        for f, patient in split[label]["test"]:
            reconstructed_test_patients.add(patient)

    existing_test_patients = load_existing_test_manifest(Path(args.existing_test_manifest))

    print(f"Reconstructed test-set patient count: {len(reconstructed_test_patients)}")
    if existing_test_patients is None:
        print(f"WARNING: could not find existing manifest at {args.existing_test_manifest} "
              f"to verify against. Proceed with caution.")
    else:
        print(f"Existing trusted test-set patient count: {len(existing_test_patients)}")
        if reconstructed_test_patients == existing_test_patients:
            print("\n*** MATCH CONFIRMED *** — reconstructed test patients exactly match")
            print("your existing trusted test_manifest.csv. The validation set derived")
            print("alongside it can be trusted.")
        else:
            missing = existing_test_patients - reconstructed_test_patients
            extra = reconstructed_test_patients - existing_test_patients
            print("\n*** MISMATCH — DO NOT PROCEED ***")
            print(f"Patients in existing manifest but not reconstructed: {len(missing)}")
            print(f"Patients reconstructed but not in existing manifest: {len(extra)}")
            print("Something differs between this script's split logic and the original")
            print("run. Do not trust the validation set until this is resolved.")
            sys.exit(1)

    # Write val_manifest.csv (only reached if verification passed or was skipped with a warning)
    rows = []
    for label in ("Normal", "MI"):
        for f, patient in split[label]["val"]:
            rows.append({"filepath": str(f.resolve()), "label": label, "patient_id": patient})

    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["filepath", "label", "patient_id"])
        writer.writeheader()
        writer.writerows(rows)

    n_normal = sum(1 for r in rows if r["label"] == "Normal")
    n_mi = sum(1 for r in rows if r["label"] == "MI")
    print(f"\nWrote {args.out}: {len(rows)} files ({n_mi} MI, {n_normal} Normal) "
          f"across {len(set(r['patient_id'] for r in rows))} validation patients")


if __name__ == "__main__":
    main()
