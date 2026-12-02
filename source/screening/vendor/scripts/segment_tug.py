"""
Segment a TUG recording into phases from the pelvis trajectory alone:

    sit -> walk-out -> turn -> walk-back -> sit

Works on any lab-frame skeleton CSV (proposed_lab.csv, vicon_lab.csv), because
it uses only the pelvis -- the most robust point in every system measured in
this project -- and never the limbs, which are exactly what goes noisy during
turns and sit-to-stand. Method: project the pelvis path onto its principal
horizontal axis; walking phases are sustained intervals of signed projected
velocity (hysteresis thresholds), the turn is the gap between the positive and
negative runs, and everything before/after is chair time. Straight segments
are trimmed by a margin on both ends so turn/transition frames never enter
gait-parameter extraction.

Usage: segment_tug.py --csv <lab csv> [--fps 30] [--margin-s 0.3] [--json out]
Prints (and optionally writes) segment frame ranges.
"""
import argparse
import json

import numpy as np
import pandas as pd

WALK_ON = 0.35    # m/s projected speed to enter a walking phase
WALK_OFF = 0.15   # m/s to leave it (hysteresis); floor for the adaptive value
MIN_WALK_S = 1.0  # a walking phase must last at least this long

# The speed at which a walk ends is judged relative to how fast that subject
# actually walked, not against one absolute number. A fixed 0.15 m/s assumes
# every subject pauses to the same stillness at the turn; a brisk walker who
# swings through it never dips that low and their two walks merge into one.
# Across 78 TUG rounds the ratio of turn-minimum speed to walking speed has a
# median of 0.020 and a maximum of 0.172, so a cutoff at 0.20 of walking speed
# separates every real turn while staying well clear of the walking phases.
OFF_FRACTION = 0.20
REF_PCTILE = 75   # "walking speed" for the round, robust to the turn and stops


def walk_phases(df, fps=30.0):
    """All sustained walking phases (untrimmed frame ranges), for rounds
    where the site protocol ran several consecutive out-and-back laps."""
    return _walks(df, fps)[0]


def _walks(df, fps):
    pel = np.c_[(df["left_hip_x"] + df["right_hip_x"]) / 2,
                (df["left_hip_y"] + df["right_hip_y"]) / 2,
                (df["left_hip_z"] + df["right_hip_z"]) / 2]
    ok = np.isfinite(pel).all(1)
    # horizontal principal axis of the travelled path
    P = pel[ok][:, :2] if np.nanstd(pel[ok][:, 1]) > np.nanstd(pel[ok][:, 2]) \
        else pel[ok][:, [0, 2]]
    axis = np.linalg.svd(P - P.mean(0), full_matrices=False)[2][0]
    proj = np.full(len(pel), np.nan)
    proj[ok] = (P - P.mean(0)) @ axis
    proj = pd.Series(proj).interpolate(limit_direction="both").to_numpy()
    v = pd.Series(np.gradient(proj) * fps).rolling(
        int(fps // 3) or 1, center=True, min_periods=1).median().to_numpy()

    def detect(walk_off):
        phases, state, start = [], "still", 0
        for i in range(len(v)):
            s = abs(v[i])
            if state == "still" and s > WALK_ON:
                phases.append(("still", start, i)); state, start = "walk", i
            elif state == "walk" and s < walk_off:
                phases.append(("walk", start, i)); state, start = "still", i
        phases.append((state, start, len(v)))
        return [(a, b) for k, a, b in phases
                if k == "walk" and (b - a) / fps >= MIN_WALK_S]

    walks = detect(WALK_OFF)
    # Fallback, engaged only when the fixed cutoff failed to find the turn. A
    # brisk subject can swing through the turn without ever dipping to 0.15 m/s,
    # which merges the two walks into one; judging the cutoff against their own
    # walking speed recovers it. Applying the relative cutoff unconditionally
    # was tried and rejected: it shifted phase boundaries on 49 of 79 rounds and
    # wrongly split two of them, so it stays a repair and not the default.
    if len(walks) < 2:
        ref = float(np.nanpercentile(np.abs(v), REF_PCTILE))
        if np.isfinite(ref):
            alt = detect(max(WALK_OFF, OFF_FRACTION * ref))
            if len(alt) > len(walks):
                walks = alt
    return walks, axis, len(v)


def segment(df, fps=30.0, margin_s=0.3):
    walks, axis, n_frames = _walks(df, fps)
    if len(walks) < 2:
        return None
    # the two longest walks, in temporal order = out and back
    walks = sorted(sorted(walks, key=lambda w: w[0] - w[1])[:2])
    m = int(margin_s * fps)
    out = dict(
        axis=[round(float(x), 4) for x in axis],
        walk_out=[int(walks[0][0] + m), int(walks[0][1] - m)],
        turn=[int(walks[0][1]), int(walks[1][0])],
        walk_back=[int(walks[1][0] + m), int(walks[1][1] - m)],
        sit_to_stand_end=int(walks[0][0]),
        total_frames=int(n_frames),
        tug_time_s=round((walks[1][1] - walks[0][0]) / fps, 2),
        turn_time_s=round((walks[1][0] - walks[0][1]) / fps, 2),
    )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--margin-s", type=float, default=0.3)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    df = pd.read_csv(args.csv)
    seg = segment(df, args.fps, args.margin_s)
    if seg is None:
        print(json.dumps({"error": "fewer than two walking phases found"}))
        return
    s = json.dumps(seg, indent=2)
    print(s)
    if args.json:
        open(args.json, "w").write(s)


if __name__ == "__main__":
    main()
