"""
run_gradcam_batch.py — runs Grad-CAM on a selection of videos picked
automatically from mimic_list.txt, instead of you having to browse and
type filenames one at a time.

The manifest format is: "a4c_{Normal|MI}/<patientID>_<studyID>_<seriesID>_<instance> <frame_count> <label>"
This confirms every file in the dataset is the Apical 4-Chamber (A4C) view.

Usage:
    py -3.12 run_gradcam_batch.py

Edit N_NORMAL / N_MI below to control how many of each to process.
"""
from pathlib import Path

from grad_cam_visualize import process_video

# ── EDIT THESE IF YOUR PATHS DIFFER ─────────────────────────────────────
MANIFEST_PATH = Path("mimic_list.txt")
RAW_NORMAL_DIR = Path(r"C:\cvd_chatbot\echo_data\Normal")
RAW_MI_DIR = Path(r"C:\cvd_chatbot\echo_data\MI")
OUTPUT_ROOT = Path("gradcam_output")

N_NORMAL = 3
N_MI = 3
# ─────────────────────────────────────────────────────────────────────


def parse_manifest(path: Path):
    """Returns (normal_entries, mi_entries) — each a list of bare filenames
    (no extension, no folder prefix), e.g. 'p16068752_97548164_0047_583'."""
    normal, mi = [], []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            rel_path = parts[0]  # e.g. "a4c_Normal/p16068752_97548164_0047_583"
            label = parts[-1]
            filename = rel_path.split("/")[-1]
            if label == "0":
                normal.append(filename)
            elif label == "1":
                mi.append(filename)
    return normal, mi


def main():
    if not MANIFEST_PATH.exists():
        print(f"Not found: {MANIFEST_PATH}. Put mimic_list.txt in this folder, or edit MANIFEST_PATH.")
        return

    normal_files, mi_files = parse_manifest(MANIFEST_PATH)
    print(f"Manifest: {len(normal_files)} Normal entries, {len(mi_files)} MI entries")

    selected = [("Normal", f) for f in normal_files[:N_NORMAL]] + [("MI", f) for f in mi_files[:N_MI]]

    for label, filename in selected:
        folder = RAW_NORMAL_DIR if label == "Normal" else RAW_MI_DIR
        dcm_path = folder / f"{filename}.dcm"

        if not dcm_path.exists():
            print(f"\n[{label}] SKIPPING — file not found: {dcm_path}")
            continue

        output_dir = OUTPUT_ROOT / f"{label}_{filename}"
        print(f"\n[{label}] Processing {dcm_path.name} -> {output_dir}")
        try:
            process_video(str(dcm_path), output_dir)
        except Exception as e:
            print(f"  FAILED: {e}")

    print(f"\nAll done. Check subfolders under {OUTPUT_ROOT.resolve()} — one per video, "
          f"named <Label>_<filename> so you can tell Normal and MI results apart at a glance.")


if __name__ == "__main__":
    main()
