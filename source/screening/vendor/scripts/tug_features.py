"""
Hospital-mode TUG feature extraction: one classifier-ready row per TUG round,
from a skeleton CSV alone -- no VICON, no lab alignment.

The extracted skeleton lives in RealSense camera coordinates, but the shared
gait estimator (gait_params.py) and the phase segmenter (segment_tug.py)
assume a lab-like frame (z up, floor near z=0). This script closes that gap
with a self-contained canonicalization estimated from the recording itself:

  up axis    = median torso direction (mid-shoulder minus mid-hip) -- people
               stand and walk upright, so this needs no external reference
  walk axis  = principal horizontal direction of pelvis travel
  floor      = 5th percentile of heel height along the up axis

then segments sit -> walk-out -> turn -> walk-back -> sit (segment_tug) and
runs the estimator on each straight segment separately. Walk-out and
walk-back are kept as SEPARATE feature groups: the MU TUG validation showed
walk-out matches straight-walk fidelity while walk-back is ~2x worse with a
systematic cadence bias, so pooling directions would mix two error regimes.

Output row: id, label, tug_time_s, turn_time_s, then out_*/back_* for
cadence, step/stride time, step/stride length, step width, speed, n_cycles.

Usage:
  tug_features.py --csv fuse.csv --id subj01_round2 --fps 25
                  [--label normal] [--out tug_features.csv]
                  [--margin-s 0.3] [--canonical-out canon.csv]
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))   # repo root: gait_params needs gait_lab
import gait_params  # noqa: E402
import segment_tug  # noqa: E402

PARAMS = ["cadence_spm", "step_time_s", "stride_time_s",
          "step_len_m", "stride_len_m", "step_width_m"]

# Variability, as a coefficient of variation over the individual gait cycles.
#
# The parameters above are medians, which describe how someone walks on
# average and throw away how CONSISTENTLY they walk. For cognitive impairment
# that is the wrong half to keep: irregularity is the more widely reported
# marker, and it appears before slowing does. gait_params.estimate already
# computes the per-cycle values and the median discards them, so this costs
# one flag and no new reconstruction.
#
# Read these with the cycle count beside them. A CV over three cycles is a
# weak estimate, and these rounds carry a median of four.
CV_OF = ["step_time_s", "stride_time_s", "step_len_m", "step_width_m"]


def canonicalize(df):
    """Rotate/translate a skeleton CSV into a lab-like frame (z up, floor at
    z=0, walk axis in the horizontal plane). Frame-agnostic: a CSV already in
    lab coordinates comes out essentially unchanged."""
    def pt(name):
        return df[[f"{name}_x", f"{name}_y", f"{name}_z"]].to_numpy(float)

    hips = (pt("left_hip") + pt("right_hip")) / 2
    sho = (pt("left_shoulder") + pt("right_shoulder")) / 2
    torso = sho - hips
    ok = np.isfinite(torso).all(1)
    if ok.sum() < 10 or np.isfinite(hips).all(1).sum() < 10:
        raise ValueError("too few finite torso/pelvis samples to canonicalize")
    up = np.median(torso[ok] / np.linalg.norm(torso[ok], axis=1, keepdims=True), 0)
    e_z = up / np.linalg.norm(up)

    pel = hips[np.isfinite(hips).all(1)]
    horiz = pel - np.outer(pel @ e_z, e_z)
    e_y = np.linalg.svd(horiz - horiz.mean(0), full_matrices=False)[2][0]
    e_y = e_y - (e_y @ e_z) * e_z
    e_y /= np.linalg.norm(e_y)
    e_x = np.cross(e_y, e_z)
    R = np.vstack([e_x, e_y, e_z])

    out = df.copy()
    origin = pel.mean(0)
    joints = sorted({c[:-2] for c in df.columns if c.endswith("_x")
                     and f"{c[:-2]}_y" in df and f"{c[:-2]}_z" in df})
    for j in joints:
        p = (pt(j) - origin) @ R.T
        out[f"{j}_x"], out[f"{j}_y"], out[f"{j}_z"] = p[:, 0], p[:, 1], p[:, 2]
    heels = np.concatenate([out[f"{s}_heel_z"].to_numpy(float)
                            for s in ("left", "right")
                            if f"{s}_heel_z" in out])
    heels = heels[np.isfinite(heels)]
    if len(heels):
        floor = np.percentile(heels, 5)
        for j in joints:
            out[f"{j}_z"] -= floor
    return out


def seg_features(df, a, b, fps):
    """Gait parameters on frames [a, b) of the canonical CSV."""
    sl = df.iloc[a:b].reset_index(drop=True)
    J = {}
    for c in sl.columns:
        if c.endswith("_x"):
            j = c[:-2]
            J[j] = sl[[f"{j}_x", f"{j}_y", f"{j}_z"]].to_numpy(float)
    if "pelvis" not in J and "left_hip" in J:
        J["pelvis"] = (J["left_hip"] + J["right_hip"]) / 2
    if "pelvis" not in J or np.isfinite(J["pelvis"]).all(1).sum() < 4:
        return None      # a segment lying wholly in a coverage gap: abstain
    r = gait_params.estimate(J, fps, detail=True)
    if not isinstance(r, dict):
        return None
    m = {}
    for k in PARAMS:
        vals = [v for v in (r.get(f"L_{k}"), r.get(f"R_{k}"))
                if isinstance(v, (int, float)) and np.isfinite(v)]
        m[k] = float(np.mean(vals)) if vals else np.nan
    cyc = r.get("_cycles") or {}
    for k in CV_OF:
        pooled = [v for side in "LR"
                  for v in (cyc.get(f"{side}_{k}") or [])
                  if isinstance(v, (int, float)) and np.isfinite(v)]
        # fewer than three cycles cannot describe a spread; abstain rather
        # than report the scatter of two numbers as variability
        if len(pooled) >= 3 and abs(np.mean(pooled)) > 1e-9:
            m[f"{k}_cv"] = float(100.0 * np.std(pooled, ddof=1) / abs(np.mean(pooled)))
        else:
            m[f"{k}_cv"] = np.nan
        m[f"{k}_n"] = len(pooled)
    m["speed_mps"] = r.get("walking_speed_mps", np.nan)
    m["n_cycles"] = sum(r.get(f"{p}_n_cycles", 0) or 0 for p in "LR")
    return m


def _pt(df, name):
    return df[[f"{name}_x", f"{name}_y", f"{name}_z"]].to_numpy(float)


def turn_transition_features(df, seg, fps):
    """Turn and sit-to-stand features (advisor review item 7). All are either
    event-free (pelvis/torso geometry) or use the direction-free ground-
    variant event detector, so none inherit Zeni's straight-path assumption.
    Works on the canonical frame (z up, floor ~0) that extract() establishes."""
    out = {}
    a, b = seg["turn"]
    pel_all = (( _pt(df, "left_hip") + _pt(df, "right_hip")) / 2)
    pel_all = pd.DataFrame(pel_all).interpolate(limit_direction="both").to_numpy()

    # --- steps in the turn: heel-height (ground) events, direction-free ---
    sl = df.iloc[a:b].reset_index(drop=True)
    J = {}
    for c in sl.columns:
        if c.endswith("_x"):
            j = c[:-2]
            J[j] = sl[[f"{j}_x", f"{j}_y", f"{j}_z"]].to_numpy(float)
    J.setdefault("pelvis", (J["left_hip"] + J["right_hip"]) / 2)
    try:
        ev, _ = gait_params._events_ground(J, fps)
        n = int(sum(len(ev[s]["hs"]) for s in ("left", "right")))
    except Exception:
        n = np.nan
    out["turn_n_steps"] = n
    dur = (b - a) / fps
    out["turn_cadence_spm"] = round(60.0 * n / dur, 2) \
        if dur > 0 and np.isfinite(n) and n > 0 else np.nan

    # --- turn stability: pelvis-path irregularity + trunk-lean variability ---
    xy = pel_all[a:b, :2]
    k = max(int(0.5 * fps), 3)
    sm = pd.DataFrame(xy).rolling(k, center=True, min_periods=1).mean().to_numpy()
    out["turn_sway_m"] = round(float(np.nanstd(
        np.linalg.norm(xy - sm, axis=1))), 4)
    torso = ((_pt(df, "left_shoulder") + _pt(df, "right_shoulder")) / 2
             - (_pt(df, "left_hip") + _pt(df, "right_hip")) / 2)[a:b]
    nrm = np.linalg.norm(torso, axis=1)
    ok = np.isfinite(nrm) & (nrm > 1e-6)
    lean = np.degrees(np.arccos(np.clip(torso[ok, 2] / nrm[ok], -1, 1)))
    out["turn_lean_std_deg"] = round(float(np.nanstd(lean)), 2) if ok.sum() > 5 else np.nan

    # --- sit-to-stand: pelvis vertical rise before the first walk ---
    w0 = seg["walk_out"][0]
    z = pd.Series(pel_all[:, 2]).rolling(k, center=True, min_periods=1).mean().to_numpy()
    # the rise can complete right at walk onset, so the search window extends
    # slightly past it; recordings clipped to start mid-rise yield NaN honestly
    end = min(len(z), w0 + int(0.5 * fps))
    pre = z[:max(end, 1)]
    if w0 >= int(0.5 * fps):
        z_seat = float(np.nanpercentile(z[:w0], 5))
        z_stand = float(np.nanmedian(z[seg["walk_out"][0]:seg["walk_out"][1]]))
        rise = z_stand - z_seat
        if rise > 0.15:      # a real chair rise; otherwise no seated phase captured
            lo, hi = z_seat + 0.1 * rise, z_seat + 0.9 * rise
            below = np.where(pre < lo)[0]
            t10 = below[-1] if len(below) else 0
            above = np.where(pre[t10:] > hi)[0]
            if len(above):
                t90 = t10 + above[0]
                out["sts_time_s"] = round((t90 - t10) / fps, 3)
                vel = np.gradient(pre[t10:t90 + 1]) * fps if t90 > t10 else []
                out["sts_peak_vel_mps"] = round(float(np.nanmax(vel)), 3) \
                    if len(vel) else np.nan
    out.setdefault("sts_time_s", np.nan)
    out.setdefault("sts_peak_vel_mps", np.nan)
    return out


def _multilap(df, walks, fps, margin_s):
    """Some deployment sites administer several consecutive out-and-back
    laps in one round. Single-lap out/back labelling is then meaningless,
    so gait parameters are computed per walking phase and aggregated by
    median across phases into the out_* block; TUG/turn quantities that
    presuppose one lap are abstained (NaN)."""
    m = int(margin_s * fps)
    per = []
    for a, b in walks:
        if (b - m) - (a + m) < fps:
            continue
        f = seg_features(df, a + m, b - m, fps)
        if f and np.isfinite(f.get("speed_mps", np.nan)):
            per.append(f)
    if len(per) < 2:
        return None
    row = dict(tug_time_s=np.nan, turn_time_s=np.nan, n_frames=int(len(df)))
    for k in PARAMS + [f"{c}_cv" for c in CV_OF] + ["speed_mps", "n_cycles"]:
        vals = [p[k] for p in per if np.isfinite(p.get(k, np.nan))]
        row[f"out_{k}"] = round(float(np.median(vals)), 5) if vals else np.nan
        row[f"back_{k}"] = np.nan
    for k in ("turn_n_steps", "turn_cadence_spm", "turn_sway_m",
              "turn_lean_std_deg", "sts_time_s", "sts_peak_vel_mps"):
        row[k] = np.nan
    row["protocol"] = f"multilap:{len(walks)} laps, {len(per)} measured"
    return row


def extract(csv, fps, margin_s=0.3, canonical_out=None):
    df = canonicalize(pd.read_csv(csv))
    if canonical_out:
        df.to_csv(canonical_out, index=False)
    walks = segment_tug.walk_phases(df, fps)
    # multilap only when >=3 phases are comparable to the second-longest —
    # a short blip beside two real walks is a standard TUG (turn shuffle,
    # sit-to-stand overshoot), and the two-longest rule handles it
    durs = sorted(((b - a) / fps for a, b in walks), reverse=True)
    n_laps = sum(d >= 0.6 * durs[1] for d in durs) if len(durs) >= 2 else 0
    if n_laps >= 3:
        row = _multilap(df, walks, fps, margin_s)
        if row is not None:
            return row, None
        return None, (f"multilap round ({len(walks)} walking phases) but "
                      "fewer than two phases yielded gait cycles")
    seg = segment_tug.segment(df, fps, margin_s)
    if seg is None:
        return None, "fewer than two walking phases found"
    row = dict(tug_time_s=seg["tug_time_s"], turn_time_s=seg["turn_time_s"],
               n_frames=int(len(df)), protocol="standard")
    for pref, key in (("out", "walk_out"), ("back", "walk_back")):
        m = seg_features(df, *seg[key], fps)
        for k in PARAMS + [f"{c}_cv" for c in CV_OF] + ["speed_mps", "n_cycles"]:
            row[f"{pref}_{k}"] = (m or {}).get(k, np.nan)
    row.update(turn_transition_features(df, seg, fps))
    return row, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="skeleton CSV (camera or lab frame)")
    ap.add_argument("--id", required=True, help="trial id, e.g. subj01_round2")
    ap.add_argument("--fps", type=float, default=25.0,
                    help="capture rate (hospital RealSense 25, MU bags 30)")
    ap.add_argument("--label", default="", help="class label (normal/mci/dementia)")
    ap.add_argument("--out", default=None, help="features CSV to append/update")
    ap.add_argument("--margin-s", type=float, default=0.3)
    ap.add_argument("--canonical-out", default=None)
    args = ap.parse_args()

    try:
        row, err = extract(args.csv, args.fps, args.margin_s, args.canonical_out)
    except (ValueError, IndexError, np.linalg.LinAlgError) as e:
        row, err = None, f"canonicalization failed: {e}" 
    if err:
        print(json.dumps({"id": args.id, "error": err}))
        sys.exit(1)
    row = {"id": args.id, "label": args.label, "fps": args.fps, **row}
    print(json.dumps(row, indent=2, default=float))
    if args.out:
        new = pd.DataFrame([row])
        if os.path.exists(args.out):
            old = pd.read_csv(args.out)
            new = pd.concat([old[old["id"] != args.id], new], ignore_index=True)
        new.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
