"""
Gait analysis v3: gait events and phases as in Seifallahi et al. 2024, "Detection of mild cognitive
impairment using various types of gait tests and machine learning" (Front. Neurol. 15:1354092), with
the heel and big-toe keypoints in place of Kinect's single foot joint.

  1. 6th-order Butterworth low-pass at 3 Hz on the foot trajectories.
  2. A foot's derivative ~ 0 means it is on the ground (stance); non-zero means swing. With two points
     per foot, the foot is on the ground while its heel OR its toe is still, so
       heel strike = the heel stops (swing -> stance), toe off = the toe starts moving (stance -> swing).
  3. Both feet on the ground = double support, exactly one = single support.
  4. Per gait cycle (heel strike to the next heel strike of the same foot): stride, step, stance, swing,
     single and double support time, stride and step length, step width, velocity, cadence. Summarised
     per foot and for both feet as mean, median and variability (std / mean * 100, the paper's Eq. 1).

Reads pose_estimation.py (RTMW, 133 keypoints) and pose_estimation_halpe26.py CSVs (floor-aligned, Y up).
Usage: python -um source.gait_analysis_v3
"""
import os, numpy as np, pandas as pd
from scipy.ndimage import median_filter
from scipy.signal import butter, filtfilt
from source.utils_floor_align import FPS_ANALYSIS, SUBJECT_NAME, ROUND, INFO, OUTPUT_CSV, OUTPUT_DIR, DAY, MONTH, P_NO

FEET = {  # (heel, big toe) keypoint per foot
    "rtmw":    {"L": (19, 17), "R": (22, 20)},
    "halpe26": {"L": (24, 20), "R": (25, 21)},
}
STILL = 0.2       # a point is still below this fraction of the trial's swing speed (95th percentile)
MIN_PHASE = 0.2   # s; no stance or swing in walking is shorter, so shorter runs are keypoint jitter

PARAMS = [  # key, unit
    ("StrideTime", "s"), ("StepTime", "s"), ("StanceTime", "s"), ("SwingTime", "s"),
    ("SingleSupport", "s"), ("DoubleSupport", "s"), ("StrideLength", "m"), ("StepLength", "m"),
    ("StepWidth", "m"), ("StrideVelocity", "m/s"), ("StepVelocity", "m/s"), ("Cadence", "steps/min"),
]


def load_feet(csv_path, fps):
    """Filtered (heel, toe) trajectories, (frames, 3) each, per side."""
    df = pd.read_csv(csv_path).interpolate(limit_direction="both")
    feet = FEET["rtmw" if "j26_x" in df.columns else "halpe26"]
    b, a = butter(6, 3 / (fps / 2))
    track = lambda j: filtfilt(b, a, df[[f"j{j}_x", f"j{j}_y", f"j{j}_z"]].values, axis=0)
    return {side: (track(heel), track(toe)) for side, (heel, toe) in feet.items()}


def detect_contact(feet, fps):
    """Per side, a boolean per frame: the foot is on the ground (its heel or toe is still)."""
    speed = {side: [np.linalg.norm(np.gradient(p, axis=0), axis=1) * fps for p in pts] for side, pts in feet.items()}
    still = STILL * np.percentile(np.concatenate([v for vs in speed.values() for v in vs]), 95)
    size = int(2 * MIN_PHASE * fps) | 1  # odd window; the median drops runs shorter than half of it
    return {side: median_filter((vh < still) | (vt < still), size=size, mode="nearest") for side, (vh, vt) in speed.items()}


def events(on):
    """Heel strikes (first stance frame) and toe offs (first swing frame)."""
    return np.flatnonzero(on[1:] & ~on[:-1]) + 1, np.flatnonzero(~on[1:] & on[:-1]) + 1


def gait_cycles(feet, contact, side, fps):
    """One dict per complete gait cycle of `side`: heel strike to its next heel strike, with exactly one toe off
    of this foot and one heel strike and toe off of the other foot in between (pauses and shuffles are skipped)."""
    other = "R" if side == "L" else "L"
    hs, to = events(contact[side])
    hs_o, to_o = events(contact[other])
    heel, heel_o = feet[side][0][:, [0, 2]], feet[other][0][:, [0, 2]]  # on the floor plane (x, z)
    inside = lambda ev, a, b: ev[(ev > a) & (ev < b)]
    cycles = []
    for a, b in zip(hs[:-1], hs[1:]):
        o = inside(hs_o, a, b)
        if not len(inside(to, a, b)) == len(o) == len(inside(to_o, a, b)) == 1:
            continue
        on, on_o = contact[side][a:b], contact[other][a:b]
        stride, step = heel[b] - heel[a], heel[b] - heel_o[o[0]]  # step: other heel's strike to this heel's strike
        walk = stride / np.linalg.norm(stride)  # step length and width are along / across the stride
        stride_time, step_time = (b - a) / fps, (b - o[0]) / fps
        stride_len, step_len = np.linalg.norm(stride), step @ walk
        cycles.append({
            "Frame": a, "StrideTime": stride_time, "StepTime": step_time,
            "StanceTime": on.sum() / fps, "SwingTime": (~on).sum() / fps,
            "SingleSupport": (on & ~on_o).sum() / fps, "DoubleSupport": (on & on_o).sum() / fps,
            "StrideLength": stride_len, "StepLength": step_len, "StepWidth": abs(walk[0] * step[1] - walk[1] * step[0]),
            "StrideVelocity": stride_len / stride_time, "StepVelocity": step_len / step_time,
            "Cadence": 120 / stride_time,
        })
    return pd.DataFrame(cycles, columns=["Frame"] + [key for key, _ in PARAMS])


def summarise(cycles):
    """Mean, median and variability (std / mean * 100, the paper's Eq. 1) of each parameter per context."""
    return pd.DataFrame([{"Subject": SUBJECT_NAME, "Context": context, "Name": key, "Units": unit,
                          "Mean": c[key].mean(), "Median": c[key].median(), "Var (%)": c[key].std() / c[key].mean() * 100}
                         for context, c in cycles.items() for key, unit in PARAMS])


def main():
    feet = load_feet(OUTPUT_CSV, FPS_ANALYSIS)
    contact = detect_contact(feet, FPS_ANALYSIS)
    for side in contact:
        hs, to = events(contact[side])
        print(INFO + f"{side}: heel strikes {hs.tolist()}\n{side}: toe offs     {to.tolist()}")

    left, right = (gait_cycles(feet, contact, side, FPS_ANALYSIS) for side in ("L", "R"))
    print(INFO + f"Gait cycles: L {len(left)}  R {len(right)}")
    print(pd.concat({"Left": left, "Right": right}).round(3).to_markdown())

    summary = summarise({"Left": left, "Right": right, "Both": pd.concat([left, right])})
    print("\n# Gait Parameters")
    print(summary.round(3).to_markdown(index=False))

    gait_out = os.path.join(os.path.dirname(OUTPUT_DIR), "gait")
    os.makedirs(gait_out, exist_ok=True)
    save_path = os.path.join(gait_out, f"{DAY:02d}-{MONTH:02d}_{SUBJECT_NAME}_p{P_NO}_r{ROUND}_gait_v3.csv")
    summary.to_csv(save_path, index=False)
    print(f"Saved: {save_path}")


if __name__ == "__main__":
    main()
