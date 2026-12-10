"""
identify_test_patients.py — find patients NEVER used in training or
validation, so we can build a genuinely held-out test set.

HOW THIS WORKS:
1. Scans your raw DICOM folders (echo_data/Normal, echo_data/MI) and
   extracts every patient ID from the filenames (the part before the
   first underscore, e.g. "p10040025" from
   "p10040025_90761569_0022_674.dcm").
2. Scans your PROCESSED training/validation folders (the .jpg frames
   already extracted for training) and extracts patient IDs from THOSE
   filenames too.
3. Test-set candidates = patients present in the raw data but NOT
   present anywhere in processed train/val.

[VERIFY] This assumes preprocess_echo.py's output filenames still start
with the same "p<patientID>" prefix as the raw DICOM filenames. If your
processed .jpg filenames use a different naming convention, this script
will report 0 (or wrong) train/val patients — check the printed sample
filenames below and adjust PATIENT_ID_PATTERN if needed.

Usage:
    py -3.12 identify_test_patients.py

Reads (edit paths below if yours differ):
    C:\\cvd_chatbot\\echo_data\\Normal
    C:\\cvd_chatbot\\echo_data\\MI
    C:\\cvd_chatbot\\barebones_rag\\processed\\train
    C:\\cvd_chatbot\\barebones_rag\\processed\\val

Writes:
    test_patients.json — the list of held-out patient IDs, split by
    original class folder, for the next script to use.
"""
import json
import re
from pathlib import Path

# ── EDIT THESE IF YOUR PATHS DIFFER ─────────────────────────────────────
RAW_NORMAL_DIR = Path(r"C:\cvd_chatbot\echo_data\Normal")
RAW_MI_DIR = Path(r"C:\cvd_chatbot\echo_data\MI")
PROCESSED_TRAIN_DIR = Path(r"C:\cvd_chatbot\barebones_rag\processed\train")
PROCESSED_VAL_DIR = Path(r"C:\cvd_chatbot\barebones_rag\processed\val")
OUTPUT_JSON = Path("test_patients.json")

# Cap the test set size per class so evaluation doesn't take forever.
# Set to None to use ALL held-out patients instead.
MAX_TEST_PATIENTS_PER_CLASS = 15
# ─────────────────────────────────────────────────────────────────────

PATIENT_ID_PATTERN = re.compile(r"(p\d+)")


def extract_patient_ids(folder: Path):
    if not folder.exists():
        print(f"  WARNING: folder not found: {folder}")
        return set(), []
    ids = set()
    files = [f for f in folder.rglob("*") if f.is_file()]
    for f in files:
        m = PATIENT_ID_PATTERN.search(f.name)
        if m:
            ids.add(m.group(1))
    return ids, files[:3]  # return a few sample filenames for sanity-checking


def main():
    print("=== Scanning raw DICOM folders ===")
    normal_ids, normal_samples = extract_patient_ids(RAW_NORMAL_DIR)
    mi_ids, mi_samples = extract_patient_ids(RAW_MI_DIR)
    print(f"Raw Normal patients found: {len(normal_ids)}")
    print(f"Raw MI patients found: {len(mi_ids)}")
    print(f"Sample raw filenames (Normal): {[f.name for f in normal_samples]}")
    print(f"Sample raw filenames (MI): {[f.name for f in mi_samples]}")

    print("\n=== Scanning processed train/val folders ===")
    train_ids, train_samples = extract_patient_ids(PROCESSED_TRAIN_DIR)
    val_ids, val_samples = extract_patient_ids(PROCESSED_VAL_DIR)
    used_ids = train_ids | val_ids
    print(f"Patients found in processed/train: {len(train_ids)}")
    print(f"Patients found in processed/val: {len(val_ids)}")
    print(f"Sample processed filenames (train): {[f.name for f in train_samples]}")
    print(f"Sample processed filenames (val): {[f.name for f in val_samples]}")

    if not used_ids:
        print("\n*** WARNING: found ZERO patients in processed train/val. ***")
        print("*** This almost certainly means PATIENT_ID_PATTERN doesn't match")
        print("*** your processed filenames — check the sample filenames above")
        print("*** and fix the pattern before trusting this script's output. ***\n")

    print("\n=== Computing held-out test candidates ===")
    test_normal = sorted(normal_ids - used_ids)
    test_mi = sorted(mi_ids - used_ids)
    print(f"Normal patients available for test set: {len(test_normal)}")
    print(f"MI patients available for test set: {len(test_mi)}")

    if MAX_TEST_PATIENTS_PER_CLASS is not None:
        test_normal = test_normal[:MAX_TEST_PATIENTS_PER_CLASS]
        test_mi = test_mi[:MAX_TEST_PATIENTS_PER_CLASS]
        print(f"Capped to {MAX_TEST_PATIENTS_PER_CLASS} per class: "
              f"{len(test_normal)} Normal, {len(test_mi)} MI")

    result = {"Normal": test_normal, "MI": test_mi}
    with open(OUTPUT_JSON, "w") as f:
        json.dump(result, f, indent=2)

    print(f"\nSaved {len(test_normal)} Normal + {len(test_mi)} MI test patient IDs to {OUTPUT_JSON}")
    print("Next step: run evaluate_test_set.py")


if __name__ == "__main__":
    main()
