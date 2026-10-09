"""
Small helpers that mirror src/utils_floor_align.py's path-naming conventions
(IMAGES_DIR, VIDEO_PATHS, CALIBRATION_FILE, OUTPUT_CSV format strings).

These are re-implemented here rather than imported from utils_floor_align,
because that module reads config/session.yaml and derives these paths at
*import time*. That's fine for a fresh CLI process per run (today's usage),
but wrong for this long-lived web server: importing it here would freeze
every path to whichever session happened to exist when the server started,
not the session a given request is actually about. All paths below are
relative to WORKSPACE_DIR (the pipeline subprocesses' CWD) -- join with it
before touching the filesystem.
"""
import os

TARGET_PAPER = "A0"  # matches the hardcoded constant in utils_floor_align.py


def images_dir(camera_count, day, month):
    return f"calibration_{camera_count}_cam_{day:02d}_{month:02d}"


def camera_image_dir(camera_count, day, month, cam_index):
    return os.path.join(images_dir(camera_count, day, month), f"cam{cam_index}")


def video_dir(input_dir, day, month, p_no, round_):
    return os.path.join(input_dir, f"{day:02d}-{month:02d}", f"p{p_no}", f"r{round_}")


def video_path(input_dir, day, month, p_no, round_, cam_index):
    return os.path.join(video_dir(input_dir, day, month, p_no, round_), f"c{cam_index}.mp4")


def calibration_file_glob(input_dir, camera_count, day, month):
    return os.path.join(
        input_dir, f"multicam_calibration_{camera_count}_*_{day:02d}_{month:02d}.npz"
    )


def calibration_file_path(input_dir, camera_count, day, month):
    """Concrete (non-glob) path for a session's calibration file -- used when
    *writing* one (calibrate_multiview.py's own output, or a directly
    uploaded .npz), as opposed to calibration_file_glob's job of *finding*
    whatever already exists on disk."""
    return os.path.join(
        input_dir, f"multicam_calibration_{camera_count}_{TARGET_PAPER}_{day:02d}_{month:02d}.npz"
    )


def skeleton_csv_path(output_dir, day, month, subject_name, p_no, round_):
    return os.path.join(
        output_dir, "skeleton",
        f"{day:02d}-{month:02d}_{subject_name}_p{p_no}_r{round_}.csv",
    )


def preview_paths(output_dir, day, month, subject_name, p_no, round_):
    """Returns (frame0_jpg_path, bboxes_json_path) for pose_estimation.py's
    PREVIEW_ONLY mode -- see src/pose_estimation.py's PREVIEW_ONLY handling."""
    stem = f"{day:02d}-{month:02d}_{subject_name}_p{p_no}_r{round_}"
    base = os.path.join(output_dir, "skeleton")
    return (
        os.path.join(base, f"{stem}_frame0_preview.jpg"),
        os.path.join(base, f"{stem}_bboxes.json"),
    )


def gait_csv_path(output_dir, day, month, subject_name, p_no, round_):
    """Matches app/routes/models.py's predict_gait output path."""
    return os.path.join(
        output_dir, "gait",
        f"{day:02d}-{month:02d}_{subject_name}_p{p_no}_r{round_}_gait.csv",
    )


def trim_preview_paths(output_dir, day, month, subject_name, p_no, round_):
    """Returns (trajectory_plot_jpg_path, cuts_json_path) -- matches
    src/video_autotrim.py's _write_preview output paths."""
    stem = f"{day:02d}-{month:02d}_{subject_name}_p{p_no}_r{round_}"
    base = os.path.join(output_dir, "skeleton")
    return (
        os.path.join(base, f"{stem}_trim_preview.jpg"),
        os.path.join(base, f"{stem}_trim_cuts.json"),
    )


def sibling_input_dir(input_dir, suffix):
    """synchronized_meeting_tug -> synchronized_meeting_go / _back. Mirrors
    src/video_autotrim.py's _derive_sibling_dir (duplicated, not imported --
    that module pulls in mmpose/torch at import time, far too heavy for this
    long-lived web server; see this module's own docstring)."""
    if not input_dir.endswith("_tug"):
        raise ValueError(f"input_dir={input_dir!r} doesn't end in '_tug'")
    return input_dir[: -len("_tug")] + suffix


# A _tug session can run pose estimation three ways for the same round: on
# its own raw clip ("tug"), or on either trimmed sibling clip ("go"/"back").
# None behaves exactly like "tug" -- it's the default for every ordinary
# (non-tug) session, where this distinction doesn't exist at all.
POSE_VARIANTS = ("go", "back")


def variant_input_dir(input_dir, variant):
    """Which raw video directory a pose-estimation run should read for this
    variant: the session's own input_dir for None/"tug", the sibling _go/
    _back dir otherwise."""
    if variant in (None, "tug"):
        return input_dir
    return sibling_input_dir(input_dir, f"_{variant}")


def variant_subject_name(subject_name, variant):
    """Suffixes the subject name for go/back variants so their skeleton/
    preview/gait output doesn't collide with the plain tug output under the
    same output_dir -- None/"tug" keeps today's unsuffixed naming so
    non-tug sessions (and a tug session's own "tug" variant) are unaffected."""
    if variant in (None, "tug"):
        return subject_name
    return f"{subject_name}_{variant}"
