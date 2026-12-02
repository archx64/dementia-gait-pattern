"""Inputs for the report classifier ("report_tug_v1" features) from one round's 3D skeleton.

The skeleton is the pipeline's own CSV: frame_idx, then j0_x .. j132_z in COCO-WholeBody order, in metres. The axis
convention doesn't matter, because tug_features.canonicalize finds up, walk direction and floor from the skeleton itself.

round_features() takes the whole TUG take (sit -> walk out -> turn -> walk back -> sit) and returns every feature the
report's code computes for the round (tug_time_s, turn_time_s, out_*, back_*, turn_*), or None with the reason it could
not segment the round. walk_features() takes a Go or Back clip, one straight walk without the turn, and returns only the
three walking inputs. The classifier uses six features, listed in model_numpy.json "features". Take each one's median
over a participant's rounds before calling screening_model.predict.
"""
import io
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor", "scripts"))
import segment_tug  # noqa: E402  (vendored, unmodified: see vendor/VENDORED.md)
import tug_features  # noqa: E402

# COCO-WholeBody index -> the joint names the report's code reads (feet: same indices as gait_model FEET_INDICES)
JOINTS = {5: "left_shoulder", 6: "right_shoulder", 11: "left_hip", 12: "right_hip", 13: "left_knee", 14: "right_knee",
          15: "left_ankle", 16: "right_ankle", 17: "left_big_toe", 19: "left_heel", 20: "right_big_toe", 22: "right_heel"}


def _named(skeleton_csv):
    """The skeleton's columns under the joint names the report's code reads."""
    src = pd.read_csv(skeleton_csv)
    named = pd.DataFrame({"frame_idx": src["frame_idx"]})
    for j, name in JOINTS.items():
        for ax in "xyz":
            named[f"{name}_{ax}"] = src[f"j{j}_{ax}"]
    return named


def round_features(skeleton_csv, fps):
    """skeleton_csv: path or file-like of the round's skeleton; fps: its frame rate (frames are evenly spaced)."""
    row, why = tug_features.extract(io.StringIO(_named(skeleton_csv).to_csv(index=False)), fps)
    return (row, None) if row is not None else (None, why)


def walk_features(skeleton_csv, fps, margin_s=0.3):
    """out_speed_mps, out_cadence_spm and out_step_len_m of a Go or Back clip, measured as round_features measures the
    TUG walk out (same frame, walking-phase detector, trim and gait estimator) on the clip's longest walking phase.
    The report trained on TUG walks out, which start from a chair, so these are a stand-in, not the report's inputs.
    Returns (row, None) or (None, reason)."""
    df = tug_features.canonicalize(_named(skeleton_csv))
    walks = segment_tug.walk_phases(df, fps)
    if not walks:
        return None, "no walking phase found"
    a, b = max(walks, key=lambda w: w[1] - w[0])
    m = int(margin_s * fps)
    gait = tug_features.seg_features(df, a + m, b - m, fps)
    if not gait or not np.isfinite(gait["speed_mps"]):
        return None, "no gait cycles found in the walk"
    return {f"out_{k}": gait[k] for k in ("speed_mps", "cadence_spm", "step_len_m")}, None
