"""
3D skeleton playback for CSVs from pose_estimation_halpe26.py (native Halpe26 indices).

Usage: python -um source.motion_playback_halpe26
"""
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import os
from source.utils_floor_align import OUTPUT_CSV, FPS_ANALYSIS, X_LIMITS, Y_LIMITS, Z_LIMITS

# ================= CONFIGURATION =================
# adjust playback speed (interval in milliseconds)
FRAME_INTERVAL = 1000 / FPS_ANALYSIS  # 40ms = approx 25 FPS

# skeletal connections (Halpe26 topology; face points 0-4 aren't triangulated)
BONES = [
    # head, spine
    (17, 18), (18, 19),
    # torso
    (5, 6), (5, 11), (6, 12), (11, 12),
    # arms
    (5, 7), (7, 9), (6, 8), (8, 10),
    # legs
    (11, 13), (13, 15), (12, 14), (14, 16),
    # feet: ankle - heel - big toe - small toe - ankle
    (15, 24), (24, 20), (20, 22), (22, 15),
    (16, 25), (25, 21), (21, 23), (23, 16),
]
# =================================================


def load_data(csv_path):
    print(f"Loading {csv_path}...")
    df = pd.read_csv(csv_path)

    # extract columns that start with 'j'
    joint_cols = [c for c in df.columns if c.startswith('j')]

    # reshape: (Frames, Joints, 3)
    n_frames = len(df)
    n_joints = len(joint_cols) // 3
    data = df[joint_cols].values.reshape(n_frames, n_joints, 3)

    return data


def update(frame_idx, data, scat, lines, title_text):
    """
    Update function for animation
    """
    current_frame = data[frame_idx]

    # coordinate mapping for plotting:
    # CSV Data: X=Width, Y=Height (up), Z=Depth
    # matplotlib 3D: X=Width, Y=Depth, Z=Height (up)
    xs = current_frame[:, 0]
    ys = current_frame[:, 2]  # Z from CSV becomes Y in Plot (Depth)
    zs = current_frame[:, 1]  # Y from CSV becomes Z in Plot (Height)

    # filter out NaNs for scatter
    valid_mask = ~np.isnan(xs)
    if np.any(valid_mask):
        scat._offsets3d = (xs[valid_mask], ys[valid_mask], zs[valid_mask])

    # draw lines (bones)
    for line, (start, end) in zip(lines, BONES):
        if start < len(current_frame) and end < len(current_frame):
            p1 = current_frame[start]
            p2 = current_frame[end]

            # check for NaNs
            if np.isnan(p1).any() or np.isnan(p2).any():
                line.set_data([], [])
                line.set_3d_properties([])
                continue

            line.set_data([p1[0], p2[0]], [p1[2], p2[2]])  # X and Depth
            line.set_3d_properties([p1[1], p2[1]])         # height

    title_text.set_text(f"Frame: {frame_idx}")
    return scat, lines, title_text


def wall_clock_frames(n_frames, fps):
    """
    Yields frame indices paced by wall-clock time instead of one index per
    callback, so total playback stays locked to real time even when a frame
    takes longer to draw than 1/fps (frames are skipped instead).
    """
    while True:
        t_start = time.perf_counter()
        while True:
            idx = int((time.perf_counter() - t_start) * fps)
            if idx >= n_frames:
                break
            yield idx


def main():
    if not os.path.exists(OUTPUT_CSV):
        print(f"Error: File {OUTPUT_CSV} not found.")
        return

    data = load_data(OUTPUT_CSV)
    n_frames = len(data)
    print(f"Loaded {n_frames} frames.")

    # setup plot
    fig = plt.figure(figsize=(16, 9))
    ax = fig.add_subplot(111, projection='3d')

    # initialize scatter (Points)
    scat = ax.scatter([], [], [], c='red', s=3)

    # initialize lines (Bones)
    lines = [ax.plot([], [], [], 'black', linewidth=1)[0] for _ in BONES]

    # axis setup
    ax.set_xlim(X_LIMITS)
    ax.set_ylim(Y_LIMITS)
    ax.set_zlim(Z_LIMITS)

    ax.set_xlabel('X (Width)')
    ax.set_ylabel('Y (Depth)')
    ax.set_zlabel('Z (Height)')

    # initial view angle
    ax.view_init(elev=20, azim=45)

    title_text = ax.set_title("Initializing...")

    # create animation
    anim = FuncAnimation(
        fig,
        update,
        frames=wall_clock_frames(n_frames, FPS_ANALYSIS),
        fargs=(data, scat, lines, title_text),
        interval=FRAME_INTERVAL,
        blit=False,
        cache_frame_data=False,
    )

    plt.show()


if __name__ == "__main__":
    main()
