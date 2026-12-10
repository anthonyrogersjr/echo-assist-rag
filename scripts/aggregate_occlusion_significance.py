"""
aggregate_occlusion_significance.py — re-analyzes the occlusion test results
properly, aggregating to VIDEO level and PATIENT level before running
significance tests, instead of treating 8,727 individual frames as
independent observations.

Why this matters: frames within the same video (and videos within the same
patient) are not independent -- they share whatever makes that video/patient
easy or hard for the classifier. Testing 8,727 frames as if independent
inflates the apparent sample size and understates the true uncertainty
(pseudo-replication). The correct fix is to first collapse each video's
frames into ONE summary value (the mean drop across that video's frames),
then run the significance test across videos (or patients) -- which are
genuinely independent units.

This reuses your EXISTING occlusion_test_results.csv -- no re-running of
the expensive model inference needed, since "video" was already tracked
per frame in that file.

Usage:
    py -3.12 -m pip install scipy numpy --break-system-packages
    py -3.12 aggregate_occlusion_significance.py occlusion_test_results.csv
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path


def get_patient_id(video_name: str) -> str:
    """Same convention used throughout the project: first underscore-token."""
    return video_name.split("_")[0]


def load_and_aggregate(path: Path):
    by_video = defaultdict(lambda: {"salient_drops": [], "random_drops": []})

    with open(path) as f:
        for row in csv.DictReader(f):
            video = row["video"]
            by_video[video]["salient_drops"].append(float(row["salient_drop"]))
            by_video[video]["random_drops"].append(float(row["random_drop"]))

    # Collapse each video's frames into ONE mean value per video
    video_level = {}
    for video, d in by_video.items():
        n = len(d["salient_drops"])
        video_level[video] = {
            "salient_mean": sum(d["salient_drops"]) / n,
            "random_mean": sum(d["random_drops"]) / n,
            "n_frames": n,
        }

    # Further collapse to patient level (mean of that patient's video-level means)
    by_patient = defaultdict(lambda: {"salient": [], "random": []})
    for video, v in video_level.items():
        pid = get_patient_id(video)
        by_patient[pid]["salient"].append(v["salient_mean"])
        by_patient[pid]["random"].append(v["random_mean"])

    patient_level = {}
    for pid, d in by_patient.items():
        n = len(d["salient"])
        patient_level[pid] = {
            "salient_mean": sum(d["salient"]) / n,
            "random_mean": sum(d["random"]) / n,
            "n_videos": n,
        }

    return video_level, patient_level


def run_tests(level_dict, level_name):
    from scipy.stats import wilcoxon, ttest_rel
    import numpy as np

    salient = np.array([v["salient_mean"] for v in level_dict.values()])
    random_ = np.array([v["random_mean"] for v in level_dict.values()])
    n = len(salient)

    n_favoring_salient = int((salient > random_).sum())

    print(f"--- {level_name}-level analysis ---")
    print(f"Independent units (n): {n}")
    print(f"Mean salient drop: {salient.mean():.4f}")
    print(f"Mean random drop:  {random_.mean():.4f}")
    print(f"Salient exceeded random in {n_favoring_salient}/{n} {level_name.lower()}s "
          f"({n_favoring_salient/n:.1%})")

    try:
        stat, p_wilcoxon = wilcoxon(salient, random_, alternative="greater")
        print(f"Wilcoxon signed-rank test: p = {p_wilcoxon:.4g}")
    except Exception as e:
        print(f"Wilcoxon test could not be computed: {e}")

    try:
        t_stat, p_ttest = ttest_rel(salient, random_, alternative="greater")
        print(f"Paired t-test:             p = {p_ttest:.4g}")
    except Exception as e:
        print(f"Paired t-test could not be computed: {e}")
    print()


def main():
    if len(sys.argv) != 2:
        print("Usage: py -3.12 aggregate_occlusion_significance.py <occlusion_test_results.csv>")
        sys.exit(1)

    path = Path(sys.argv[1])
    video_level, patient_level = load_and_aggregate(path)

    print(f"Loaded and aggregated: {sum(v['n_frames'] for v in video_level.values())} raw frames "
          f"-> {len(video_level)} videos -> {len(patient_level)} patients\n")

    run_tests(video_level, "Video")
    run_tests(patient_level, "Patient")

    print("These are the properly independent-unit analyses. Compare the video-level and")
    print("patient-level p-values and 'favoring' percentages against the original frame-level")
    print("result (78.9%, p < .001 on 8,727 pseudo-replicated frames) -- if the pattern holds")
    print("at both aggregation levels, that is much stronger evidence than the frame-level")
    print("result alone, since these units are genuinely independent.")


if __name__ == "__main__":
    main()
