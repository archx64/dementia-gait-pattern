"""
Auto-detect and cut the "go" and "back" walking segments out of a raw,
continuous TUG (Timed Up and Go) recording.

A TUG clip is one continuous take: sit -> stand -> walk out ("go") -> turn
-> walk back ("back") -> sit. In a hospital setting there's no video
trimmer available at capture time, so this splits the two walking segments
out automatically, reusing the same multi-view person tracker
pose_estimation.py already uses (MultiviewTriangulator/PersonSelector from
source/utils_floor_align.py) -- just for a raw 3D trajectory, not a
floor-aligned, analysis-ready skeleton.

Usage:
    python -um source.video_autotrim
    (reads input_dir/day/month/p_no/round from config/session.yaml, same as
    every other source/ script -- input_dir should point at the raw "_tug"
    video directory, e.g. synchronized_meeting_tug)

Environment variables (same conventions as pose_estimation.py):
    SESSION_YAML_PATH   override for config/session.yaml (see utils_floor_align.py)
    HEADLESS            skip the interactive person-selection window
    PRESET_TARGET_IDX   skip interactive person click, use this bbox index
    PREVIEW_ONLY        write a trajectory plot + candidate cut-points JSON
                         next to OUTPUT_CSV instead of cutting anything (the
                         web app's review step)
    PRESET_CUTS         "walk_start,turn,walk_end" frame indices (the web
                         app's confirmed/possibly-adjusted cuts) -- skips
                         detection entirely and cuts at these indices
"""

import functools
import json
import os
import subprocess

import cv2
import numpy as np
import torch
from scipy.signal import butter, filtfilt

from mmpose.apis import MMPoseInferencer

from source.utils_floor_align import (
    INFO,
    ERROR,
    SUCCESS,
    WARNING,
    VIDEO_PATHS,
    CONFIG_PATH,
    WEIGHT_PATH,
    OUTPUT_CSV,
    CALIBRATION_FILE,
    FPS_ANALYSIS,
    INPUT_DIR,
    DAY,
    MONTH,
    P_NO,
    ROUND,
    PersonSelector,
    MultiviewTriangulator,
    interpolate_skeleton,
    draw_person_boxes,
)
from source.pose_estimation import MODEL_CONFIG, MODEL_CHECKPOINT, CONFIDENCE_THR

# Left/right hip -- a stable torso reference for gross body translation,
# much less noisy than feet for this purpose (no ground-contact ambiguity).
HIP_L, HIP_R = 11, 12

MIN_SUSTAINED_S = 0.3  # debounce: ignore motion blips shorter than this
MOVING_FRAC_OF_PEAK = 0.18  # "moving" threshold, as a fraction of this trial's peak speed


def _derive_sibling_dir(suffix):
    """synchronized_meeting_tug -> synchronized_meeting_go / _back, the
    naming convention already used throughout this repo. input_dir must end
    in "_tug" -- if your layout differs, rename to match or adjust here."""
    if not INPUT_DIR.endswith("_tug"):
        raise ValueError(
            f"input_dir={INPUT_DIR!r} doesn't end in '_tug' -- can't derive the "
            f"'{suffix}' output directory. Point session.yaml's input_dir at the "
            f"raw tug video directory."
        )
    return INPUT_DIR[: -len("_tug")] + suffix


def track_hip_trajectory(video_paths, calibration_file, preset_target_idx=None):
    """Runs the same multi-view person-tracking loop as pose_estimation.py's
    main() (person-select, centroid tracking, robust triangulation) but only
    keeps the hip-center trajectory for cut-point detection, not a full
    floor-aligned skeleton -- so no alignment/smoothing/CSV writing here."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(INFO + f"Initializing RTMW-x on {device}...")
    torch.load = functools.partial(torch.load, weights_only=False)
    inferencer = MMPoseInferencer(
        pose2d=os.path.join(CONFIG_PATH, MODEL_CONFIG),
        pose2d_weights=os.path.join(WEIGHT_PATH, MODEL_CHECKPOINT),
        device=device,
    )

    caps = [cv2.VideoCapture(v) for v in video_paths]
    if not all(c.isOpened() for c in caps):
        raise RuntimeError(f"Could not open videos: {video_paths}")

    triangulator = MultiviewTriangulator(calibration_file, video_paths)

    frames_0 = []
    for c in caps:
        _, f = c.read()
        frames_0.append(f)
        c.set(cv2.CAP_PROP_POS_FRAMES, 0)

    print(INFO + "Detecting persons for initialization...")
    res_0 = []
    for f in frames_0:
        r = next(inferencer(f, return_vis=False))
        res_0.append(r["predictions"][0])

    annotated, bboxes = draw_person_boxes(frames_0[0], res_0[0])

    selector = PersonSelector()
    if preset_target_idx is not None:
        target_idx = preset_target_idx
        print(INFO + f"Using preset target person index: {target_idx}")
    elif os.environ.get("HEADLESS"):
        raise RuntimeError(
            "Running headless with no PRESET_TARGET_IDX -- the web app must "
            "pick a person first (same as pose_estimation.py's flow)."
        )
    else:
        target_idx = selector.select_person(frames_0[0], res_0[0])

    ref_kpts = res_0[0][target_idx]["keypoints"]
    indices = {0: target_idx}
    prev_centroids = {}
    for i in range(1, len(caps)):
        indices[i] = selector.match_person(ref_kpts, res_0[i], triangulator, 0, i)
    for i in range(len(caps)):
        bbox = res_0[i][indices[i]]["bbox"][0]
        prev_centroids[i] = ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)

    print(INFO + "Starting processing loop")
    hip_history = []
    frame_idx = 0
    while True:
        frames = [c.read()[1] for c in caps]
        if any(f is None for f in frames):
            break

        all_preds = [next(inferencer(f, return_vis=False))["predictions"][0] for f in frames]

        current_indices = {}
        for i, preds in enumerate(all_preds):
            if not preds:
                continue
            last_cx, last_cy = prev_centroids[i]
            best_idx, min_dist = -1, float("inf")
            for p_idx, p in enumerate(preds):
                bbox = p["bbox"][0]
                cx, cy = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
                dist = float(np.hypot(cx - last_cx, cy - last_cy))
                if dist < min_dist:
                    min_dist, best_idx = dist, p_idx
            if best_idx != -1 and min_dist < 200:
                current_indices[i] = best_idx
                bbox = preds[best_idx]["bbox"][0]
                prev_centroids[i] = ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)

        pts = []
        for j in (HIP_L, HIP_R):
            views = []
            for cam_idx, p_idx in current_indices.items():
                pred = all_preds[cam_idx][p_idx]
                if pred["keypoint_scores"][j] > CONFIDENCE_THR:
                    views.append((cam_idx, tuple(pred["keypoints"][j])))
            pts.append(triangulator.triangulate_one_point(views))
        hip_pt = np.nanmean(np.array(pts), axis=0)

        hip_history.append(hip_pt)
        if frame_idx % 25 == 0:
            print(f"tracked frame {frame_idx}...", end="\r")
        frame_idx += 1

    for c in caps:
        c.release()

    print(SUCCESS + f"\ntracked {len(hip_history)} frames")

    hip_arr = np.array(hip_history)
    if len(hip_arr) == 0:
        return hip_arr, bboxes
    # interpolate_skeleton expects (n_frames, n_joints, 3); hip-center is a
    # single "joint" here -- reshape to match, then squeeze back.
    filled = interpolate_skeleton(hip_arr[:, None, :])[:, 0, :]
    return filled, bboxes


def detect_cut_points(hip_xyz, fps):
    """
    hip_xyz: (n_frames, 3) interpolated hip-center trajectory, in whatever
    (unaligned) coordinate frame triangulation produced -- floor alignment
    isn't needed here, only the walking direction, which PCA finds
    regardless of orientation.

    Returns (walk_start, turn, walk_end) frame indices, or None if no clear
    two-phase (away then back) motion was found.
    """
    valid = ~np.isnan(hip_xyz).any(axis=1)
    if valid.sum() < fps:  # need at least ~1s of real tracking
        return None

    centered = hip_xyz[valid] - hip_xyz[valid].mean(axis=0)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    walk_axis = vh[0]  # highest-variance direction = walking direction

    pos = hip_xyz @ walk_axis  # project the full (already-interpolated) trajectory

    b, a = butter(4, 2.0 / (0.5 * fps), btype="low")  # 2 Hz: gross body translation, not joint jitter
    pos_filt = filtfilt(b, a, pos)
    vel = np.gradient(pos_filt) * fps

    peak_speed = float(np.max(np.abs(vel)))
    if peak_speed < 1e-6:
        return None
    moving = np.abs(vel) > (MOVING_FRAC_OF_PEAK * peak_speed)

    min_frames = max(2, int(MIN_SUSTAINED_S * fps))

    def _runs(mask):
        idx = np.flatnonzero(np.diff(np.concatenate(([0], mask.astype(int), [0]))))
        return list(zip(idx[0::2], idx[1::2]))

    runs = [(s, e) for s, e in _runs(moving) if (e - s) >= min_frames]
    if not runs:
        return None

    walk_start = int(runs[0][0])

    turn = walk_start + int(np.argmax(np.abs(pos_filt[walk_start:] - pos_filt[walk_start])))

    after_turn_runs = [(s, e) for s, e in runs if s >= turn - min_frames]
    if not after_turn_runs:
        return None
    walk_end = int(after_turn_runs[-1][1])

    if not (walk_start < turn < walk_end):
        return None

    return walk_start, turn, walk_end


def cut_segment(src_video, start_s, end_s, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", src_video,
            "-ss", f"{start_s:.3f}", "-to", f"{end_s:.3f}",
            "-c", "copy", out_path,
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
    )


def _write_preview(hip_xyz, cuts, confident):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    preview_dir = os.path.dirname(OUTPUT_CSV)
    os.makedirs(preview_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(OUTPUT_CSV))[0]

    if len(hip_xyz) == 0:
        pos = np.array([])
    else:
        valid = ~np.isnan(hip_xyz).any(axis=1)
        centered = hip_xyz[valid] - hip_xyz[valid].mean(axis=0)
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
        pos = hip_xyz @ vh[0]

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(pos, label="walk-axis position")
    labels = ("walk_start", "turn", "walk_end")
    colors = ("g", "orange", "r")
    for label, idx, color in zip(labels, cuts, colors):
        ax.axvline(idx, color=color, linestyle="--", label=label)
    title = "Detected go/back cut points"
    if not confident:
        title += "  (LOW CONFIDENCE -- please verify)"
    ax.set_xlabel("frame")
    ax.set_title(title)
    ax.legend()

    preview_jpg = os.path.join(preview_dir, f"{stem}_trim_preview.jpg")
    cuts_json = os.path.join(preview_dir, f"{stem}_trim_cuts.json")
    fig.savefig(preview_jpg)
    plt.close(fig)
    with open(cuts_json, "w") as f:
        json.dump(
            {
                "walk_start": cuts[0], "turn": cuts[1], "walk_end": cuts[2],
                "fps": FPS_ANALYSIS, "confident": confident,
            },
            f,
        )
    print(SUCCESS + f"Preview written: {preview_jpg}, {cuts_json}")


def main():
    preset_cuts = os.environ.get("PRESET_CUTS")
    preset_idx = os.environ.get("PRESET_TARGET_IDX")
    preset_target_idx = int(preset_idx) if preset_idx is not None else None

    if preset_cuts is not None:
        cuts = tuple(int(x) for x in preset_cuts.split(","))
        confident = True
        hip_xyz = None
    else:
        hip_xyz, _bboxes = track_hip_trajectory(VIDEO_PATHS, CALIBRATION_FILE, preset_target_idx)
        detected = detect_cut_points(hip_xyz, FPS_ANALYSIS)
        if detected is None:
            print(ERROR + "Could not detect a clear go/turn/back pattern in this clip.")
            if not os.environ.get("PREVIEW_ONLY"):
                return False
            n = len(hip_xyz)
            cuts = (0, n // 2, max(n - 1, 1))
            confident = False
        else:
            cuts = detected
            confident = True

    walk_start, turn, walk_end = cuts

    if os.environ.get("PREVIEW_ONLY"):
        if hip_xyz is None:
            print(WARNING + "PREVIEW_ONLY with PRESET_CUTS set -- nothing to preview, exiting.")
            return True
        _write_preview(hip_xyz, cuts, confident)
        return True

    go_dir = _derive_sibling_dir("_go")
    back_dir = _derive_sibling_dir("_back")

    for cam_i, src in enumerate(VIDEO_PATHS, start=1):
        sub = os.path.join(f"{DAY:02d}-{MONTH:02d}", f"p{P_NO}", f"r{ROUND}", f"c{cam_i}.mp4")
        go_out = os.path.join(go_dir, sub)
        back_out = os.path.join(back_dir, sub)
        cut_segment(src, walk_start / FPS_ANALYSIS, turn / FPS_ANALYSIS, go_out)
        cut_segment(src, turn / FPS_ANALYSIS, walk_end / FPS_ANALYSIS, back_out)
        print(SUCCESS + f"cam{cam_i}: go -> {go_out}, back -> {back_out}")

    return True


if __name__ == "__main__":
    import sys
    sys.exit(0 if main() else 1)
