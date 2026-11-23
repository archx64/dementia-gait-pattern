"""
Shared input preprocessing for the feet-keypoint GaitGRU: one function,
prepare_sequence(), that every sequence goes through - synthetic training
windows (src/build_gait_model_dataset.py), the real test set
(prepare_real_dataset.py) and new recordings at inference time
(infer_pytorch_model_v2.predict) - so the model always sees inputs from the
distribution it was trained on.

Why this exists: the first synthetic-trained checkpoint was fed raw lab
coordinates at test time. The real walkway runs z = -7.0 -> -1.6 m in a
mirrored (left foot on -X) frame at 25 fps, while every synthetic walk
started at the origin, left foot on +X, at 30 fps - about 3 standard
deviations outside anything seen in training (see diagnose_domain_gap.py).

Input: (T, 12) feet keypoints, columns LBigToe xyz, LHeel xyz, RBigToe xyz,
RHeel xyz (COCO-WholeBody 17/19/20/22), meters, +Y up.

Steps, in order (see PREPROCESSING):
  1. repair_outliers - replace tracking glitches (a keypoint jumping far off
     its own short-term trajectory) by linear interpolation over time.
  2. resample_sequence - to the model's frame rate (linear interpolation,
     duration preserved).
  3. canonicalize - walk starts at the origin, walking direction is +Z, the
     lowest foot keypoint is on the floor (Y=0), left foot on +X.
  4. model_inputs - what the model actually sees, set by the checkpoint's
     spec:
       "features": "positions" (default) - the canonical positions, plus
           each keypoint's velocity if "velocities": True, (T, 12 or 24);
       "features": "walker" - per frame, each keypoint's position relative
           to the feet centre and its velocity, both expressed as
           (sideways, up, forward) of the direction the walker is moving at
           that moment, (T, 24). Nothing in it depends on where the walk
           starts or which way it goes (even if it curves), so for walker
           inputs step 3 is replaced by floor_and_handedness: only the floor
           height and the left/right convention are fixed - no translation,
           no rotation.

Datasets store the positions from steps 1-3 (their spec is PREPROCESSING).
Velocities and walker features are model-input options:
train_pytorch_model_synthetic.py computes them when loading and records them
in the checkpoint's spec, so inference does the same. Walker features are
identical whether computed from the stored canonical positions or straight
from a raw recording.

numpy/scipy only, so it can be imported both as a sibling module from
gait_model/ scripts and as gait_model.feet_preprocessing from the repo root.
"""

from __future__ import annotations

import json

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import savgol_filter

FEET_KEYPOINTS = ["LBigToe", "LHeel", "RBigToe", "RHeel"]
N_KEYPOINTS = len(FEET_KEYPOINTS)
LEFT_KEYPOINTS, RIGHT_KEYPOINTS = [0, 1], [2, 3]
TOE_KEYPOINTS, HEEL_KEYPOINTS = [0, 2], [1, 3]

# Everything that changes what the model sees. Stored in every dataset .npz
# built for (and every checkpoint trained with) this pipeline, and compared
# before training/testing - see spec_matches().
PREPROCESSING = {
    "version": "canonical_feet_v1",
    "fps": 30.0,
    "repair_outliers": True,
    "canonicalize": True,
}

OUTLIER_THRESHOLD_M = 0.25  # valid foot motion stays within 0.18 m of its own ~0.4 s running median
MIN_TRAVEL_M = 0.3  # below this net displacement the walking direction is too noisy to trust


def resample_sequence(seq: np.ndarray, src_fps: float, dst_fps: float) -> np.ndarray:
    """Linear interpolation to dst_fps, preserving duration - same convention
    as src/resample_npz_fps.py (n_new = floor(duration * dst_fps) + 1)."""
    seq = np.asarray(seq, dtype=np.float64)
    if abs(src_fps - dst_fps) < 1e-9 or len(seq) < 2:
        return seq
    t_src = np.arange(len(seq)) / src_fps
    n_new = int(np.floor(t_src[-1] * dst_fps + 1e-9)) + 1
    t_dst = np.arange(n_new) / dst_fps
    return np.stack([np.interp(t_dst, t_src, seq[:, c]) for c in range(seq.shape[1])], axis=1)


def repair_outliers(seq: np.ndarray, fps: float, threshold_m: float = OUTLIER_THRESHOLD_M):
    """Detect samples where a keypoint is > threshold_m (on any axis) away from
    its own ~0.4 s running median and replace them by linear interpolation
    between the neighbouring good frames of that keypoint. Returns
    (repaired sequence, number of repaired keypoint samples).

    Catches glitch runs up to ~5 frames. On the real dataset it fires on 15
    samples in 5 of 290 trials, all tracking glitches (e.g. trial 77's
    frames 1-3 are 5-12 m off, trial 16 has a toe jumping 0.39 m for one
    frame); valid walking stays under 0.18 m, and Kimodo walks never
    trigger it."""
    P = np.asarray(seq, dtype=np.float64).reshape(len(seq), N_KEYPOINTS, 3).copy()
    T = len(P)
    if T < 3:
        return P.reshape(T, -1), 0
    window = min(2 * int(round(0.2 * fps)) + 1, T if T % 2 else T - 1)
    med = median_filter(P, size=(window, 1, 1), mode="nearest")
    bad = (np.abs(P - med) > threshold_m).any(axis=2)  # (T, 4)

    t = np.arange(T)
    for k in range(N_KEYPOINTS):
        b = bad[:, k]
        if b.any() and (~b).sum() >= 2:
            for axis in range(3):
                P[b, k, axis] = np.interp(t[b], t[~b], P[~b, k, axis])
    return P.reshape(T, -1), int(bad.sum())


def canonicalize(seq: np.ndarray, mirror="auto", edge_frames: int = 10):
    """Remove where/which way the walk happened, keep how it happened.

      - translate: the walk's start (mean feet centre over the first
        `edge_frames` frames) moves to X=Z=0;
      - floor: Y is shifted so the per-frame lowest foot keypoint sits at 0
        (median over frames - one foot is on the ground at every frame);
      - heading: rotate about +Y so the net start->end displacement points
        along +Z (falls back to the mean heel->toe direction if the sequence
        barely moves);
      - lateral convention: mirror X so the left foot is on +X (Kimodo's
        convention). mirror="auto" decides from the data (left keypoints'
        mean X below the right's after the rotation -> mirror); "yes"/"no"
        forces it.

    The rotation is proper (no reflection), so left/right only changes via
    the explicit mirror step. Returns (sequence (T, 12), info dict)."""
    P = np.asarray(seq, dtype=np.float64).reshape(len(seq), N_KEYPOINTS, 3).copy()
    T = len(P)
    k = max(1, min(edge_frames, T // 4))
    # Means, not medians: a per-axis median depends on which way the axes
    # point, which would make the result depend on the walking direction.
    # Tracking glitches that would skew a mean are removed by
    # repair_outliers first (see prepare_sequence).
    centre = P[:, :, [0, 2]].mean(axis=1)  # (T, 2): per-frame feet centre (x, z)
    start = centre[:k].mean(axis=0)
    end = centre[-k:].mean(axis=0)

    P[:, :, 0] -= start[0]
    P[:, :, 2] -= start[1]
    floor = float(np.median(P[:, :, 1].min(axis=1)))
    P[:, :, 1] -= floor

    travel = end - start
    if np.hypot(*travel) >= MIN_TRAVEL_M:
        heading = float(np.arctan2(travel[0], travel[1]))
    else:
        foot_dir = (P[:, TOE_KEYPOINTS] - P[:, HEEL_KEYPOINTS])[:, :, [0, 2]].reshape(-1, 2).mean(axis=0)
        heading = float(np.arctan2(foot_dir[0], foot_dir[1])) if np.hypot(*foot_dir) > 1e-6 else 0.0
    c, s = np.cos(heading), np.sin(heading)
    x, z = P[:, :, 0].copy(), P[:, :, 2].copy()
    P[:, :, 0] = x * c - z * s
    P[:, :, 2] = x * s + z * c

    lateral = float(P[:, LEFT_KEYPOINTS, 0].mean() - P[:, RIGHT_KEYPOINTS, 0].mean())
    do_mirror = lateral < 0 if mirror == "auto" else mirror == "yes"
    if do_mirror:
        P[:, :, 0] *= -1

    info = {
        "start_x": float(start[0]), "start_z": float(start[1]), "floor_y": floor,
        "heading_deg": float(np.degrees(heading)), "mirrored": bool(do_mirror),
    }
    return P.reshape(T, -1), info


def add_velocities(seq: np.ndarray, fps: float) -> np.ndarray:
    """(T, 12) positions -> (T, 24): positions followed by their velocities
    in m/s. A Savitzky-Golay derivative (7 frames, ~0.2 s at 30 fps) rather
    than a raw frame difference, so keypoint jitter isn't amplified."""
    pos = np.asarray(seq, dtype=np.float64)
    window = min(7, len(pos) if len(pos) % 2 else len(pos) - 1)
    if window < 3:
        vel = np.gradient(pos, axis=0) * fps if len(pos) > 1 else np.zeros_like(pos)
    else:
        vel = savgol_filter(pos, window_length=window, polyorder=2, deriv=1, delta=1.0 / fps, axis=0, mode="interp")
    return np.concatenate([pos, vel], axis=1).astype(np.float32)


WALKER_SMOOTH_S = 1.0  # the walking direction is the feet centre's velocity averaged over ~1 stride
WALKER_MIN_SPEED = 0.2  # m/s; below this (standing) the feet's heel->toe direction is used instead


def walker_frame(seq: np.ndarray, fps: float) -> np.ndarray:
    """(T, 2) unit forward direction in the (x, z) floor plane, per frame: the
    feet centre's velocity averaged over WALKER_SMOOTH_S, or - where the
    walker is (nearly) still - the direction the feet point (heel -> toe).
    Measured from the motion itself, so it needs no reference axis."""
    P = np.asarray(seq, dtype=np.float64).reshape(len(seq), N_KEYPOINTS, 3)
    centre = P[:, :, [0, 2]].mean(axis=1)
    smooth = uniform_filter1d(centre, size=max(1, int(round(WALKER_SMOOTH_S * fps))), axis=0, mode="nearest")
    velocity = np.gradient(smooth, axis=0) * fps if len(P) > 1 else np.zeros_like(smooth)
    feet_dir = (P[:, TOE_KEYPOINTS] - P[:, HEEL_KEYPOINTS])[:, :, [0, 2]].mean(axis=1)
    moving = np.linalg.norm(velocity, axis=1, keepdims=True) > WALKER_MIN_SPEED
    forward = np.where(moving, velocity, feet_dir)
    return forward / np.linalg.norm(forward, axis=1, keepdims=True).clip(min=1e-9)


def _to_walker(vectors: np.ndarray, forward: np.ndarray) -> np.ndarray:
    """(T, 4, 3) world vectors -> (T, 4, 3) as (sideways, up, forward); sideways
    points to the walker's left (+X when walking +Z, Kimodo's convention)."""
    side = np.stack([forward[:, 1], -forward[:, 0]], axis=1)
    h = vectors[:, :, [0, 2]]
    return np.stack([(h * side[:, None]).sum(-1), vectors[:, :, 1], (h * forward[:, None]).sum(-1)], axis=-1)


def walker_features(seq: np.ndarray, fps: float) -> np.ndarray:
    """(T, 12) positions -> (T, 24) walker features: each keypoint's position
    relative to the feet centre, then its velocity (m/s), both as (sideways,
    up, forward) of the current walking direction (walker_frame). Exactly the
    same for the same walk wherever it starts and whichever way it goes."""
    P = np.asarray(seq, dtype=np.float64).reshape(len(seq), N_KEYPOINTS, 3)
    forward = walker_frame(seq, fps)
    relative = P.copy()
    relative[:, :, [0, 2]] -= P[:, :, [0, 2]].mean(axis=1, keepdims=True)
    velocity = add_velocities(seq, fps)[:, 12:].reshape(len(seq), N_KEYPOINTS, 3).astype(np.float64)
    T = len(seq)
    return np.concatenate([_to_walker(relative, forward).reshape(T, 12),
                           _to_walker(velocity, forward).reshape(T, 12)], axis=1).astype(np.float32)


def floor_and_handedness(seq: np.ndarray, fps: float, mirror="auto"):
    """The only normalisation walker features need: floor at Y=0 (median over
    frames of the lowest foot keypoint) and the left foot on the walker's left.
    mirror is a property of the recording setup (a mirrored lab coordinate
    system puts the left foot on the walker's right): "yes" / "no" set it;
    "auto" decides per clip from the data (mean sideways position of the left
    keypoints minus the right ones) - fine as a check, but a per-setup value
    is more robust for odd clips. No translation, no rotation."""
    P = np.asarray(seq, dtype=np.float64).reshape(len(seq), N_KEYPOINTS, 3).copy()
    floor = float(np.median(P[:, :, 1].min(axis=1)))
    P[:, :, 1] -= floor
    side = _to_walker(P - P.mean(axis=1, keepdims=True), walker_frame(P.reshape(len(P), -1), fps))[:, :, 0]
    lateral = float(side[:, LEFT_KEYPOINTS].mean() - side[:, RIGHT_KEYPOINTS].mean())
    do_mirror = lateral < 0 if mirror == "auto" else mirror == "yes"
    if do_mirror:
        P[:, :, 0] *= -1
    return P.reshape(len(P), -1), {"floor_y": floor, "mirrored": bool(do_mirror), "lateral_m": lateral}


def model_inputs(positions: np.ndarray, spec: dict) -> np.ndarray:
    """What the model sees, from (T, 12) positions, as set by a checkpoint's
    spec (see module docstring, step 4)."""
    fps = float(spec.get("fps") or 30.0)
    if spec.get("features", "positions") == "walker":
        return walker_features(positions, fps)
    if spec.get("velocities"):
        return add_velocities(positions, fps)
    return np.asarray(positions, dtype=np.float32)


def prepare_sequence(seq: np.ndarray, src_fps: float, spec: dict = PREPROCESSING, mirror="auto"):
    """Apply `spec`'s steps (see module docstring) to one raw (T, 12)
    sequence recorded at src_fps. Returns (float32 (T', 12 or 24), info dict).
    mirror: the recording setup's left/right convention - "yes" (mirrored) / "no", or
    "auto" to decide per clip."""
    out = np.asarray(seq, dtype=np.float64)
    info = {"n_repaired": 0}
    if spec.get("repair_outliers"):
        out, info["n_repaired"] = repair_outliers(out, src_fps)
    if spec.get("fps"):
        out = resample_sequence(out, src_fps, float(spec["fps"]))
    fps = float(spec.get("fps") or src_fps)
    if spec.get("features", "positions") == "walker":
        out, norm_info = floor_and_handedness(out, fps, mirror=mirror)
        info.update(norm_info)
    elif spec.get("canonicalize"):
        out, canon_info = canonicalize(out, mirror=mirror)
        info.update(canon_info)
    if "features" in spec or spec.get("velocities"):
        out = model_inputs(out, {**spec, "fps": fps})
    return np.asarray(out, dtype=np.float32), info


def spec_to_npz_value(spec: dict) -> np.ndarray:
    """Store a spec inside an .npz as a plain string array (no pickle needed)."""
    return np.array(json.dumps(spec, sort_keys=True))


def spec_from_npz(npz) -> dict | None:
    """The preprocessing spec a dataset .npz was built with, or None for
    datasets built before this pipeline existed (raw coordinates)."""
    if "preprocessing" not in npz.files:
        return None
    return json.loads(str(npz["preprocessing"]))


def spec_matches(a: dict | None, b: dict | None) -> bool:
    """Same model-input distribution? Compares only the keys in PREPROCESSING."""
    if a is None or b is None:
        return a is None and b is None
    return all(a.get(key) == b.get(key) for key in PREPROCESSING)
