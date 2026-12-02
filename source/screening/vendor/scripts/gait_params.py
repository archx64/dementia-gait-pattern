"""
Gait parameter estimation from any skeleton time series -- ONE algorithm for
every input source, so that differences between systems are attributable to
the INPUT (sensor + skeleton extraction), never to the parameter code.

Sources it accepts:
  * VICON .c3d (marker proxies via align_vicon.VICON_JOINTS, native rate)
  * any of this project's lab-frame skeleton CSVs (30 Hz): proposed, polish,
    Alisa's, v2 -- same columns, same code path

Events (Zeni et al. 2008, coordinate-based):
  heel strike  = peaks of (heel  - pelvis) . walk_axis
  toe off      = peaks of (pelvis - toe)  . walk_axis
Walk axis = principal direction of pelvis travel (lab y in this dataset);
events are per side, cycles built from consecutive same-side heel strikes.

Parameters per side (median over cycles, n_cycles reported):
  cadence (steps/min), walking speed (m/s), stride/step time (s),
  stride/step length (m), step width (m), foot off (% of gait cycle)

Comparability note: MU's official export computes the same quantities but
with unknown events (force plates present in their setup); our c3d numbers
vs MU's on the SAME .c3d isolate exactly that algorithmic difference.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))


def _joints_from_csv(path):
    df = pd.read_csv(path)
    J = {}
    for c in df.columns:
        if c.endswith("_x"):
            j = c[:-2]
            J[j] = df[[f"{j}_x", f"{j}_y", f"{j}_z"]].to_numpy(float)
    J["pelvis"] = (J["left_hip"] + J["right_hip"]) / 2.0
    return J


def _joints_from_c3d(path):
    from align_vicon import read_c3d
    J, t, rate = read_c3d(path)
    return J, rate


def _events(J, fps):
    """Heel strikes and toe offs per side, Zeni coordinate method."""
    from scipy.signal import find_peaks
    pel = J["pelvis"]
    ok = np.isfinite(pel).all(1)
    axis3 = np.zeros(3)
    c = pel[ok] - np.nanmean(pel[ok], 0)
    axis3[:2] = np.linalg.svd(c[:, :2], full_matrices=False)[2][0]
    disp = (pel[ok][-1] - pel[ok][0]) @ axis3
    axis3 *= np.sign(disp if disp != 0 else 1.0)

    ev = {}
    for side in ("left", "right"):
        heel = J.get(f"{side}_heel", J[f"{side}_ankle"])
        toe = J.get(f"{side}_big_toe", heel)
        rel_h = pd.Series((heel - pel) @ axis3).rolling(
            max(3, int(fps / 6)), center=True, min_periods=1).median().to_numpy()
        rel_t = pd.Series((pel - toe) @ axis3).rolling(
            max(3, int(fps / 6)), center=True, min_periods=1).median().to_numpy()
        hs, _ = find_peaks(rel_h, distance=int(0.7 * fps))
        to, _ = find_peaks(rel_t, distance=int(0.7 * fps))
        ev[side] = dict(hs=hs / fps, to=to / fps)
    return ev, axis3


def _events_ground(J, fps):
    """
    Contact-based events via the research plan's ML detector
    (gait_lab.foot_events): stance/swing HMM on foot clearance above the
    floor + foot speed, Viterbi decoding, sub-frame hinge refinement.

    Frame: aligned lab coordinates, z up, VICON floor at z=0. Marker/keypoint
    height offsets are self-calibrated per foot point: floor reference = the
    5th percentile of that point's own height, so a heel marker sitting 3 cm
    above the floor at stance does not read as airborne.

    Heel strikes come from the HEEL's swing->stance transitions; toe offs
    from the TOE's stance->swing transitions -- each event from the foot
    point that physically defines it.
    """
    from gait_lab.foot_events import FootOffDetector, foot_kinematics
    pel = J["pelvis"]
    ok = np.isfinite(pel).all(1)
    axis3 = np.zeros(3)
    c = pel[ok] - np.nanmean(pel[ok], 0)
    axis3[:2] = np.linalg.svd(c[:, :2], full_matrices=False)[2][0]
    disp = (pel[ok][-1] - pel[ok][0]) @ axis3
    axis3 *= np.sign(disp if disp != 0 else 1.0)

    det = FootOffDetector(fps=fps)
    ev = {}
    for side in ("left", "right"):
        ev[side] = {}
        for key, point in (("hs", J.get(f"{side}_heel", J[f"{side}_ankle"])),
                           ("to", J.get(f"{side}_big_toe",
                                        J.get(f"{side}_heel",
                                              J[f"{side}_ankle"])))):
            P = pd.DataFrame(point).interpolate(limit_direction="both").to_numpy()
            if not np.isfinite(P).all():
                ev[side][key] = np.array([])
                continue
            floor = float(np.nanpercentile(P[:, 2], 5))
            clr, spd = foot_kinematics(P, fps, floor_z=floor, up_axis=2)
            r = det.detect(clr, spd)
            ev[side][key] = r["heel_strike_time"] if key == "hs" \
                else r["toe_off_time"]
    return ev, axis3


def estimate(J, fps, events="zeni", detail=False):
    """detail=True additionally returns the per-cycle raw values (lists) under
    key "_cycles" -- for step-level plots and distributions, not just trial
    medians."""
    if events == "ground":
        ev, axis = _events_ground(J, fps)
    else:
        ev, axis = _events(J, fps)
    pel = J["pelvis"]
    out = {}
    hs_all = np.sort(np.concatenate([ev["left"]["hs"], ev["right"]["hs"]]))
    if len(hs_all) < 4:
        return None
    t0, t1 = hs_all[0], hs_all[-1]
    i0, i1 = int(t0 * fps), int(t1 * fps)
    seg = pel[i0:i1 + 1]
    fin = np.isfinite(seg).all(1)
    speed = float(abs((seg[fin][-1] - seg[fin][0]) @ axis) / (t1 - t0)) \
        if fin.sum() > 2 and t1 > t0 else np.nan

    cycles = {}
    for side, other in (("left", "right"), ("right", "left")):
        hs = ev[side]["hs"]
        hs_o = ev[other]["hs"]
        to = ev[side]["to"]
        heel = J.get(f"{side}_heel", J[f"{side}_ankle"])
        heel_o = J.get(f"{other}_heel", J[f"{other}_ankle"])

        stride_t = np.diff(hs)
        stride_t = stride_t[(stride_t > 0.6) & (stride_t < 2.5)]
        # step time: this side's HS minus the preceding opposite HS
        step_t = []
        for t in hs:
            prev = hs_o[hs_o < t]
            # 0.25 s floor: sub-physiological intervals are duplicate/noisy
            # strike detections (240 spm exceeds any real cadence)
            if len(prev) and 0.25 < t - prev[-1] < 1.5:
                step_t.append(t - prev[-1])
        # stride length: same-side heel travel between consecutive HS
        stride_len = []
        for a, b in zip(hs[:-1], hs[1:]):
            pa, pb = heel[int(a * fps)], heel[int(b * fps)]
            if np.isfinite(pa).all() and np.isfinite(pb).all():
                stride_len.append(abs((pb - pa) @ axis))
        # step length and width from SUCCESSIVE FOOT PLACEMENTS: this side's
        # heel at its contact vs the other side's heel at ITS OWN preceding
        # contact. Measuring both heels at the same instant under-reads (the
        # trailing foot has begun to move) and broke the internal identity
        # step_L + step_R = stride -- caught by MU's numbers satisfying it
        # while ours did not.
        step_len, width = [], []
        for t in hs:
            prev = hs_o[hs_o < t]
            if not len(prev) or not 0.25 < t - prev[-1] < 1.5:
                continue
            k, ko = int(t * fps), int(prev[-1] * fps)
            if k < len(heel) and ko < len(heel_o) \
                    and np.isfinite(heel[k]).all() \
                    and np.isfinite(heel_o[ko]).all():
                d = heel[k] - heel_o[ko]
                step_len.append(abs(d @ axis))
                lat = d - (d @ axis) * axis
                width.append(np.linalg.norm(lat[:2]))
        # foot off %: first TO after each HS, as % of that stride
        fo = []
        for a, b in zip(hs[:-1], hs[1:]):
            cand = to[(to > a) & (to < b)]
            if len(cand):
                fo.append(100 * (cand[0] - a) / (b - a))

        pre = side[0].upper()
        cycles[f"{pre}_step_time_s"] = list(map(float, step_t))
        cycles[f"{pre}_stride_time_s"] = list(map(float, stride_t))
        cycles[f"{pre}_step_len_m"] = list(map(float, step_len))
        cycles[f"{pre}_stride_len_m"] = list(map(float, stride_len))
        cycles[f"{pre}_step_width_m"] = list(map(float, width))
        cycles[f"{pre}_foot_off_pct"] = list(map(float, fo))
        med = lambda v: round(float(np.median(v)), 4) if len(v) else np.nan
        out[f"{pre}_stride_time_s"] = med(stride_t)
        out[f"{pre}_step_time_s"] = med(step_t)
        out[f"{pre}_cadence_spm"] = round(60.0 / np.median(step_t), 2) \
            if len(step_t) else np.nan
        out[f"{pre}_stride_len_m"] = med(stride_len)
        out[f"{pre}_step_len_m"] = med(step_len)
        out[f"{pre}_step_width_m"] = med(width)
        out[f"{pre}_foot_off_pct"] = med(fo)
        out[f"{pre}_n_cycles"] = len(stride_t)
    out["walking_speed_mps"] = round(speed, 4)
    if detail:
        out["_cycles"] = cycles
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="lab-frame skeleton CSV")
    ap.add_argument("--c3d", help="VICON c3d file")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--events", choices=["zeni", "ground"], default="zeni")
    args = ap.parse_args()
    if args.c3d:
        J, rate = _joints_from_c3d(args.c3d)
        r = estimate(J, rate, events=args.events)
    else:
        r = estimate(_joints_from_csv(args.csv), args.fps, events=args.events)
    import json
    print(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
