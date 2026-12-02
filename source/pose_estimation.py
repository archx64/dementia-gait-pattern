import cv2, os, sys, csv, json, torch, functools
import mmpose
import numpy as np
from matplotlib import pyplot as plt
from mmpose.apis import MMPoseInferencer

# configuration
from source.utils_floor_align import (
    INFO,
    DEBUG,
    ERROR,
    SUCCESS,
    WARNING,
    VIDEO_PATHS,
    CONFIG_PATH,
    WEIGHT_PATH,
    OUTPUT_CSV,
    CALIBRATION_FILE,
    FPS_ANALYSIS,
    K_SCALE,
    SKELETON_SMOOTHING,
    INTERPOLATE_MISSING,
    ALIGNMENT_METHOD,
    X_LIMITS,
    Y_LIMITS,
    Z_LIMITS,
    # TILT_CORRECTION_ANGLE,
    SkeletonSmoother,
    PersonSelector,
    MultiviewTriangulator,
    interpolate_skeleton,
    draw_person_boxes,
)

# Models, picked by the POSE_MODE environment variable (each Docker image sets its own):
#   desktop (default): RTMW-x whole body, with MMPose's default person detector (RTMDet-m at 640 px)
#   edge: RTMPose-l Halpe26 (body and feet) with RTMDet-tiny at 640 px (NVIDIA Jetson). RTMPose-m lost the hips of
#         a participant sitting in the TUG chair, which broke the TUG segmentation for the screening classifier.
#         RTMDet-nano at 320 px flickered on people half hidden behind furniture and find_walker chose one of them.
# Both write COCO-WholeBody's 133 keypoints: KEYPOINTS[j] is the model's keypoint for joint j (None: left empty).
MMPOSE = os.path.join(os.path.dirname(mmpose.__file__), ".mim")
RTMPOSE_URL = "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/"
MODEL, KEYPOINTS = {
    "desktop": (dict(pose2d=os.path.join(CONFIG_PATH, "rtmw-x_8xb320-270e_cocktail14-384x288.py"),
                     pose2d_weights=os.path.join(WEIGHT_PATH, "rtmw-x_simcc-cocktail14_pt-ucoco_270e-384x288-f840f204_20231122.pth")),
                list(range(133))),
    "edge": (dict(pose2d=os.path.join(MMPOSE, "configs/body_2d_keypoint/rtmpose/body8/rtmpose-l_8xb512-700e_body8-halpe26-384x288.py"),
                  pose2d_weights=RTMPOSE_URL + "rtmpose-l_simcc-body7_pt-body7-halpe26_700e-384x288-734182ce_20230605.pth",
                  det_model=os.path.join(MMPOSE, "demo/mmdetection_cfg/rtmdet_tiny_8xb32-300e_coco.py"),
                  det_weights="https://download.openmmlab.com/mmdetection/v3.0/rtmdet/rtmdet_tiny_8xb32-300e_coco/"
                              "rtmdet_tiny_8xb32-300e_coco_20220902_112414-78e30dcc.pth",
                  det_cat_ids=(0,)),
             # Halpe26: COCO's 17 body keypoints, head, neck, hip, then big toes, small toes and heels (left, right)
             list(range(17)) + [20, 22, 24, 21, 23, 25] + [None] * 110),
}[os.environ.get("POSE_MODE", "desktop")]

# CONFIDENCE_THR = 0.4

CONFIDENCE_THR = 0.6


def compute_floor_rotation(foot_pts_camera_space: np.ndarray):
    """
    Robust two-step floor alignment for camera-space Y-down data.
    NO SVD — avoids sign-ambiguity instability entirely.

    Step 1: diag(1, -1, -1) — guaranteed Y-flip (Y-down to Y-up).
    Step 2: measure floor tilt (dY/dZ in camera space) and apply a
            small corrective rotation around the X axis to flatten it.

    Parameters
    ----------
    foot_pts_camera_space : (N, 3) ndarray
        Raw camera-space foot keypoints (Y positive downward, OpenCV).

    Returns
    -------
    R_fix        : (3, 3) rotation matrix.  Apply as: pts = raw @ R_fix.T
    floor_offset : float.  Apply as: pts[:, 1] -= floor_offset
    """
    if len(foot_pts_camera_space) < 6:
        print(WARNING + "compute_floor_rotation: too few points — returning identity.")
        return np.eye(3), 0.0

    R1 = np.diag([1., -1., -1.])   # Step 1: guaranteed Y-flip

    y_cam = foot_pts_camera_space[:, 1]   # positive = downward in world
    z_cam = foot_pts_camera_space[:, 2]   # positive = depth / forward

    # Estimate floor level at two depth regions.
    # Floor in camera space = maximum Y (most downward = floor contact).
    z30 = np.percentile(z_cam, 30)
    z70 = np.percentile(z_cam, 70)
    near_y = y_cam[z_cam <= z30]
    far_y  = y_cam[z_cam >= z70]

    if len(near_y) < 3 or len(far_y) < 3:
        rot = foot_pts_camera_space @ R1.T
        return R1, float(np.percentile(rot[:, 1], 5))

    y_floor_near  = np.percentile(near_y, 90)
    y_floor_far   = np.percentile(far_y,  90)
    z_center_near = float(np.median(z_cam[z_cam <= z30]))
    z_center_far  = float(np.median(z_cam[z_cam >= z70]))

    # Camera-space floor slope: dY_cam / dZ_cam
    dz        = z_center_far - z_center_near
    slope_cam = (y_floor_far - y_floor_near) / dz if abs(dz) > 0.1 else 0.0

    # After R1 the floor in Y-up space satisfies  d(y_up)/d(z_up) = slope_cam.
    # R_x(theta) with tan(theta) = slope_cam flattens the floor completely.
    theta = float(np.arctan(slope_cam))
    ct, st = np.cos(theta), np.sin(theta)
    R2 = np.array([[1, 0, 0],
                   [0, ct, -st],
                   [0, st,  ct]])
    R_fix = R2 @ R1

    rotated      = foot_pts_camera_space @ R_fix.T
    floor_offset = float(np.percentile(rotated[:, 1], 5))

    print(INFO + f"Floor rotation: slope={slope_cam:.4f}  "
                 f"theta={np.degrees(theta):.2f}  "
                 f"R_fix_diag={np.diag(R_fix).round(3).tolist()}  "
                 f"offset={floor_offset:.3f} m")
    return R_fix, floor_offset


def find_walker(cap, inferencer, bboxes):
    """Index of the person (numbered as in the first frame's boxes) who moves the most during the video. Every 0.25 s
    each person takes the detected box closest to theirs (closest pairs first, a box to one person only, and only
    within half their height, counting a change of size too, so a nearer walker passing in front does not take a
    bystander's place); their steps are summed in their own box heights, so near and far people compare. Summing
    steps, not start-to-end distance, also finds a TUG participant, who ends where they began."""
    boxes = np.array(bboxes, dtype=float)  # x1, y1, x2, y2 per person
    travelled = np.zeros(len(boxes))
    step = max(1, round(cap.get(cv2.CAP_PROP_FPS) / 4))
    i = 0
    while cap.grab():
        i += 1
        if i % step:
            continue
        found = np.array([p["bbox"][0] for p in next(inferencer(cap.retrieve()[1], return_vis=False))["predictions"][0]],
                         dtype=float).reshape(-1, 4)
        heights = boxes[:, 3] - boxes[:, 1]
        cost = (np.linalg.norm((boxes[:, None, :2] + boxes[:, None, 2:] - found[None, :, :2] - found[None, :, 2:]) / 2, axis=2)
                + np.abs(heights[:, None] - (found[None, :, 3] - found[None, :, 1]))) / heights[:, None]
        people, taken = set(), set()
        for person, box in zip(*np.unravel_index(np.argsort(cost, axis=None), cost.shape)):
            if cost[person, box] > 0.5:
                break
            if person in people or box in taken:
                continue
            people.add(person)
            taken.add(box)
            # the step of the feet (the box's bottom centre): it shows walking towards or away from the camera
            # too, as the feet moving down or up the image, and not bending or sitting down
            feet = np.array([(found[box, 0] + found[box, 2]) / 2, found[box, 3]])
            travelled[person] += np.linalg.norm(feet - [(boxes[person, 0] + boxes[person, 2]) / 2, boxes[person, 3]]) / heights[person]
            boxes[person] = found[box]
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    print(INFO + "Movement per person (box heights): " + ", ".join(f"P{k} {d:.1f}" for k, d in enumerate(travelled)))
    return int(travelled.argmax())


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(INFO + f"Initializing {os.path.basename(MODEL['pose2d'])} on {device}...")

    torch.load = functools.partial(torch.load, weights_only=False)
    inferencer = MMPoseInferencer(**MODEL, device=device)

    caps = [cv2.VideoCapture(v) for v in VIDEO_PATHS]

    print(DEBUG + "video parths...")
    for v in VIDEO_PATHS:
        print(DEBUG + v)
    print()
    
    if not all(c.isOpened() for c in caps):
        print(ERROR + "could not open videos.")
        return False

    try:
        triangulator = MultiviewTriangulator(CALIBRATION_FILE, VIDEO_PATHS, k_scale=K_SCALE)
        if K_SCALE != 1.0:
            print(INFO + f"Intrinsics K scaled by k_scale={K_SCALE} (session.yaml)")
    except Exception as exc:
        print(ERROR + f"Could not load calibration file {CALIBRATION_FILE}: {exc}")
        return False

    # initialization
    frames_0 = []
    for c in caps:
        ret, f = c.read()
        frames_0.append(f)
        c.set(cv2.CAP_PROP_POS_FRAMES, 0)

    print(INFO + "Detecting persons for initialization...")
    res_0 = []
    for f in frames_0:
        r = next(inferencer(f, return_vis=False))
        res_0.append(r["predictions"][0])

    if os.environ.get("PREVIEW_ONLY"):
        preview_dir = os.path.dirname(OUTPUT_CSV)
        os.makedirs(preview_dir, exist_ok=True)
        preview_stem = os.path.splitext(os.path.basename(OUTPUT_CSV))[0]
        annotated, bboxes = draw_person_boxes(frames_0[0], res_0[0])
        preview_jpg = os.path.join(preview_dir, f"{preview_stem}_frame0_preview.jpg")
        preview_json = os.path.join(preview_dir, f"{preview_stem}_bboxes.json")
        cv2.imwrite(preview_jpg, annotated)
        with open(preview_json, "w") as f:
            json.dump({"bboxes": bboxes, "walker": find_walker(caps[0], inferencer, bboxes)}, f)
        print(SUCCESS + f"Preview written: {preview_jpg}, {preview_json}")
        return True

    selector = PersonSelector()
    preset_idx = os.environ.get("PRESET_TARGET_IDX")
    if preset_idx is not None:
        target_idx = int(preset_idx)
        print(INFO + f"Using preset target person index: {target_idx}")
    else:
        target_idx = selector.select_person(frames_0[0], res_0[0])

    # store ALL keypoints for matching
    ref_kpts = res_0[0][target_idx]["keypoints"]
    num_joints = len(KEYPOINTS)
    print(INFO + f"Detected {len(ref_kpts)} keypoints from model.")

    indices = {0: target_idx}
    prev_centroids = {}

    # auto-match other views
    for i in range(1, len(caps)):
        idx = selector.match_person(ref_kpts, res_0[i], triangulator, 0, i)
        indices[i] = idx
        j = i + 1
        print(f"Cam {j}: Matched Person {idx}")

    # init Centroids
    for i in range(len(caps)):
        bbox = res_0[i][indices[i]]["bbox"][0]
        prev_centroids[i] = ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)

    # processing loop start
    print(INFO + "Starting processing loop")
    raw_3d_history = []

    frame_idx = 0

    headless = bool(os.environ.get("HEADLESS"))

    # Setup Visualization (skipped when running headless, e.g. as a web-app job)
    if not headless:
        plt.ion()
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection="3d")

        # View initialization (Looking from side/top)
        ax.view_init(elev=20, azim=45)

    while True:
        frames = [c.read()[1] for c in caps]
        if any(f is None for f in frames):
            break

        # inference
        all_preds = []
        for f in frames:
            r = next(inferencer(f, return_vis=False))
            all_preds.append(r["predictions"][0])

        current_indices = {}
        pts_3d_frame = np.full((num_joints, 3), np.nan)

        # tracking centroid distance
        for i, preds in enumerate(all_preds):
            if not preds:
                continue
            last_cx, last_cy = prev_centroids[i]
            best_idx, min_dist = -1, float("inf")

            for p_idx, p in enumerate(preds):
                bbox = p["bbox"][0]
                cx, cy = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
                dist = np.sqrt((cx - last_cx) ** 2 + (cy - last_cy) ** 2)
                if dist < min_dist:
                    min_dist = dist
                    best_idx = p_idx

            if best_idx != -1 and min_dist < 200:
                current_indices[i] = best_idx
                bbox = preds[best_idx]["bbox"][0]
                prev_centroids[i] = ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)

        # robust triangulation
        for j, k in enumerate(KEYPOINTS):
            if k is None:
                continue
            views = []
            for cam_idx in range(len(caps)):
                if cam_idx not in current_indices:
                    continue
                p_idx = current_indices[cam_idx]
                pred = all_preds[cam_idx][p_idx]

                score = pred["keypoint_scores"][k]
                if score > CONFIDENCE_THR:
                    u, v = pred["keypoints"][k]
                    views.append((cam_idx, (u, v)))

            pts_3d_frame[j] = triangulator.triangulate_one_point(views)

        raw_3d_history.append(pts_3d_frame)

        if frame_idx % 10 == 0:
            print(f"captured frame {frame_idx}...", end="\r")

        frame_idx += 1

    print(SUCCESS + f"\ncaptured {len(raw_3d_history)} frames")
    print(INFO + "start post-processing...")

    # interpolation
    if INTERPOLATE_MISSING:
        print(INFO + "applying linear interpolation for missing points...")
        raw_data = np.array(raw_3d_history)
        processed_data = interpolate_skeleton(raw_data)
    else:
        print(WARNING + "skipping interpolation, using raw data...")
        processed_data = np.array(raw_3d_history)

    # --- ALIGNMENT PHASE ---
    # PCA stance-phase alignment runs UNCONDITIONALLY — it works on every trial
    # without needing a ChArUco board and is independent of ALIGNMENT_METHOD.
    # ChArUco can optionally override it below if the NPZ has a valid R_align.
    R_fix        = np.eye(3)
    floor_offset = 0.0

    feet_indices = [17, 19, 20, 22]   # L_BigToe, L_Heel, R_BigToe, R_Heel

    all_foot_pts = []
    for f in range(len(processed_data)):
        for j in feet_indices:
            pt = processed_data[f, j]
            if not np.isnan(pt[0]):
                all_foot_pts.append(pt)

    if len(all_foot_pts) < 10:
        print(WARNING + "Not enough valid foot points — floor alignment skipped.")
    else:
        all_foot_pts = np.array(all_foot_pts)
        # Pass ALL foot points — the new compute_floor_rotation uses the 90th-percentile
        # floor level at each depth bin internally, so no pre-filtering needed here.
        print(INFO + f"Floor alignment: {len(all_foot_pts)} foot points across "
                     f"{len(processed_data)} frames.")
        R_fix, floor_offset = compute_floor_rotation(all_foot_pts)

    # Optional ChArUco override — only used if the NPZ has a valid R_align.
    if ALIGNMENT_METHOD.lower() == 'charuco':
        try:
            npz = np.load(CALIBRATION_FILE)
            if 'R_align' in npz:
                R_fix        = npz['R_align'].astype(float)
                floor_offset = float(npz['floor_offset']) if 'floor_offset' in npz else 0.0
                print(SUCCESS + f"ChArUco R_align loaded from NPZ (overrides PCA).  "
                                f"Offset: {floor_offset:.3f} m")
            else:
                print(WARNING + "'R_align' not in calibration NPZ — keeping PCA result.")
        except Exception as exc:
            print(WARNING + f"Could not load calibration NPZ ({exc}) — keeping PCA result.")

    # ------------------------------------------------------------------
    # Diagnostic: verify the alignment produced correct Y-up output.
    # Good alignment shows:
    #   L_Heel aligned_Y ≈ 0.00–0.05 m  (near floor)  throughout all frames
    #   Head   aligned_Y ≈ 1.50–1.80 m  (standing person height)
    #   No steady trend in heel Y across frames (flat floor, no ramp)
    # ------------------------------------------------------------------
    print(INFO + "── Alignment check ──────────────────────────────────────")
    print(INFO + "   (L_Heel j19 and Nose j0 aligned Y — both frames near/far)")
    near_frames = [f for f in range(min(4, len(processed_data)))
                   if not np.isnan(processed_data[f, 19, 0])]
    far_frames  = [f for f in range(len(processed_data)-1, max(-1, len(processed_data)-5), -1)
                   if not np.isnan(processed_data[f, 19, 0])]
    for f in near_frames + far_frames:
        h  = processed_data[f, 19]   # L Heel
        n  = processed_data[f,  0]   # Nose
        h_al = float((h @ R_fix.T)[1]) - floor_offset
        n_al = float((n @ R_fix.T)[1]) - floor_offset
        print(f"    frame {f:4d}   heel_Y = {h_al:.3f} m  (target 0.00)   "
              f"nose_Y = {n_al:.3f} m  (target 1.5–1.8)")
    print(INFO + "────────────────────────────────────────────────────────")

    smoother   = SkeletonSmoother(num_joints=num_joints, fps=FPS_ANALYSIS)
    final_data = []

    print(INFO + "aligning and smoothing...")

    for i, frame in enumerate(processed_data):
        # Apply rotation and floor offset DIRECTLY — no aligner.align() call
        aligned        = frame @ R_fix.T       # rotate to Y-up
        aligned[:, 1] -= floor_offset          # translate floor to Y = 0
        aligned[:, 0]  = -aligned[:, 0]        # flip skeleton left-right

        if SKELETON_SMOOTHING:
            smoothed = smoother.update(aligned)
        else:
            smoothed = aligned

        final_data.append(smoothed)

        # Visualization (skipped when running headless)
        if not headless and i % 2 == 0:  # Visualize every 2nd frame
            ax.cla()
            valid = smoothed[~np.isnan(smoothed[:, 0])]

            if len(valid) > 0:
                # TRIPOD_HEIGHT = 2.15
                # plot_y = -valid[:, 1] + TRIPOD_HEIGHT

                # --- VISUALIZATION MAPPING (Y-up after align()) ---
                # plot X = col 0  (lateral)
                # plot Y = col 2  (depth / walking direction)
                # plot Z = col 1  (height, floor = 0) — NO minus sign,
                #                  align() already produced Y-up data.

                ax.scatter(valid[:,0], valid[:,2], valid[:,1], c='red', s=1)

                # draw connections for better skeleton visibility (optional)
                # but simple scatter is enough to verify floor

                # axis limits (Adjust based on your room size)
                # assuming calibrated: Y is Up/Down.
                ax.set_xlim(X_LIMITS)
                ax.set_ylim(Y_LIMITS)
                ax.set_zlim(Z_LIMITS)

                # ax.set_xlim(-2, 2)  # side to side (Meters)
                # ax.set_ylim(-1, 5)  # depth (Meters)
                # ax.set_zlim(0, 2)  # height (Meters) - Floor is 0

                ax.set_xlabel("X (Width)")
                ax.set_ylabel("Z (Depth)")
                ax.set_zlabel("Y (Height)")
                ax.set_title(f"Aligned Frame {i}")

            plt.pause(0.001)

    # Save to CSV
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    f_csv = open(OUTPUT_CSV, "w", newline="")
    writer = csv.writer(f_csv)

    header = ["frame_idx"]
    for i in range(num_joints):
        header.extend([f"j{i}_x", f"j{i}_y", f"j{i}_z"])
    writer.writerow(header)

    for idx, frame in enumerate(final_data):
        row = [idx]
        for p in frame:
            if np.isnan(p[0]):
                row.extend(["", "", ""])
            else:
                row.extend([f"{p[0]:.4f}", f"{p[1]:.4f}", f"{p[2]:.4f}"])
        writer.writerow(row)

    f_csv.close()

    # keep plot open for a moment
    print(SUCCESS + f"file saved: {OUTPUT_CSV}")
    if not headless:
        print(INFO + "closing in 3 seconds...")
        plt.pause(3)
        cv2.destroyAllWindows()
        plt.close()

    return True


if __name__ == "__main__":
    sys.exit(0 if main() else 1)