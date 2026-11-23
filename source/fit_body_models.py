"""
Fits the SMPL-X and NVIDIA SOMA body models to a 3D skeleton from pose_estimation.py (RTMW's COCO-WholeBody
keypoints, metres, Y up) and writes each fit as JSON for the web app's 3D viewer: the mesh in its rest pose, its
skeleton and skinning weights, and every frame's joint rotations and root position.

The model files are not in the repo (SMPL-X's license forbids redistributing it); put them in body_models/:
    smplx/SMPLX_NEUTRAL.npz   from https://smpl-x.is.tue.mpg.de
    soma/skin_standard.npz    from https://github.com/nv-tlabs/kimodo (kimodo/assets/skeletons/somaskel77)
A model whose file is missing is skipped.

Run from the repo root:  python -m source.fit_body_models <skeleton.csv> <output dir> --fps 25
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation

BODY_MODELS = Path(__file__).resolve().parent.parent / "body_models"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NOSE, L_EYE, R_EYE, L_SHOULDER, R_SHOULDER, L_HIP, R_HIP = 0, 1, 2, 5, 6, 11, 12  # COCO-WholeBody keypoints
L_BIG_TOE, L_HEEL, R_BIG_TOE, R_HEEL, L_MIDDLE1, R_MIDDLE1 = 17, 19, 20, 22, 100, 121


def landmark_vertices(vertices, joints, neck):
    """Mesh vertices standing in for keypoints that are not joints, picked on the rest mesh (Y up, facing +Z):
    the nose tip, and each foot's heel (rearmost sole vertex) and toe tip (foremost)."""
    def pick(mask, extreme):  # the vertex in mask furthest back (argmin) or forward (argmax)
        return int(np.flatnonzero(mask)[extreme(vertices[mask, 2])])

    sole = vertices[:, 1] < vertices[:, 1].min() + 0.04
    head = (vertices[:, 1] > joints[neck, 1]) & (np.abs(vertices[:, 0]) < 0.08)
    left, right = sole & (vertices[:, 0] > 0), sole & (vertices[:, 0] < 0)
    return {NOSE: pick(head, np.argmax), L_HEEL: pick(left, np.argmin), L_BIG_TOE: pick(left, np.argmax),
            R_HEEL: pick(right, np.argmin), R_BIG_TOE: pick(right, np.argmax)}


def top4(weights_index, weights):
    """Each vertex's 4 strongest joint influences (what three.js skins with), renormalized."""
    order = np.argsort(-weights, axis=1)[:, :4]
    w = np.take_along_axis(weights, order, 1)
    return np.take_along_axis(weights_index, order, 1), w / w.sum(1, keepdims=True)


def smplx():
    m = np.load(BODY_MODELS / "smplx" / "SMPLX_NEUTRAL.npz")
    template = torch.tensor(m["v_template"], dtype=torch.float32, device=DEVICE)
    dirs = torch.tensor(m["shapedirs"][:, :, :10], dtype=torch.float32, device=DEVICE)  # the 10 body-shape components
    regressor = torch.tensor(m["J_regressor"], dtype=torch.float32, device=DEVICE)
    parents = m["kintree_table"][0].astype(np.int64)
    parents[0] = -1
    weights = m["weights"]
    index, weight = top4(np.broadcast_to(np.arange(weights.shape[1]), weights.shape), weights)

    def rest(beta):  # the body shaped by beta, and its joints
        vertices = template + dirs @ beta
        return regressor @ vertices, vertices

    joints = {L_HIP: 1, R_HIP: 2, 13: 4, 14: 5, 15: 7, 16: 8, L_SHOULDER: 16, R_SHOULDER: 17, 7: 18, 8: 19,
              9: 20, 10: 21, L_EYE: 23, R_EYE: 24, L_MIDDLE1: 28, R_MIDDLE1: 43}
    return dict(name="SMPL-X", parents=parents, faces=m["f"].astype(np.int64), skin=(index, weight),
                dominant=weights.argmax(1), animated=list(range(22)), joints=joints, shape=torch.zeros(10, device=DEVICE),
                rest=rest, neck=12,
                prior=lambda beta: (beta ** 2).mean())


def soma():
    m = np.load(BODY_MODELS / "soma" / "skin_standard.npz")
    names = list(m["rig_joint_names"])
    parents = np.full(len(names), -1)
    parents[m["rig_joint_connections"][:, 1]] = m["rig_joint_connections"][:, 0]
    bind_joints = torch.tensor(m["bind_rig_transform"][:, :3, 3], dtype=torch.float32, device=DEVICE)
    bind_vertices = torch.tensor(m["bind_vertices"], dtype=torch.float32, device=DEVICE)
    weights = np.zeros((len(bind_vertices), len(names)))
    np.put_along_axis(weights, m["lbs_indices"], m["lbs_weights"], 1)
    j = names.index
    joints = {L_HIP: j("LeftLeg"), R_HIP: j("RightLeg"), 13: j("LeftShin"), 14: j("RightShin"), 15: j("LeftFoot"),
              16: j("RightFoot"), L_SHOULDER: j("LeftArm"), R_SHOULDER: j("RightArm"), 7: j("LeftForeArm"),
              8: j("RightForeArm"), 9: j("LeftHand"), 10: j("RightHand"), L_EYE: j("LeftEye"), R_EYE: j("RightEye"),
              L_MIDDLE1: j("LeftHandMiddle1"), R_MIDDLE1: j("RightHandMiddle1")}
    return dict(name="SOMA", parents=parents, faces=m["faces"].astype(np.int64),
                skin=top4(m["lbs_indices"], m["lbs_weights"]), dominant=weights.argmax(1),
                animated=[i for i, n in enumerate(names) if not re.search(r"Hand.|End|Jaw|Eye", n)], joints=joints,
                shape=torch.zeros(1, device=DEVICE),  # one fixed body: only its size (log scale) is fitted
                rest=lambda s: (bind_joints * torch.exp(s), bind_vertices * torch.exp(s)),
                neck=j("Neck2"), prior=lambda s: torch.zeros(()))


def rotation_from_6d(x):
    """Rotation matrices from the continuous 6D representation (two columns, Gram-Schmidt)."""
    c1 = F.normalize(x[..., :3], dim=-1)
    c2 = F.normalize(x[..., 3:] - (c1 * x[..., 3:]).sum(-1, keepdim=True) * c1, dim=-1)
    return torch.stack([c1, c2, torch.cross(c1, c2, dim=-1)], dim=-1)


def torso_rotation(keypoints):
    """Per frame, the rotation taking the rest body (left +X, up +Y, facing +Z) to the hips' and shoulders' frame."""
    left = keypoints[:, L_HIP] - keypoints[:, R_HIP]
    up = (keypoints[:, L_SHOULDER] + keypoints[:, R_SHOULDER] - keypoints[:, L_HIP] - keypoints[:, R_HIP]) / 2
    left, up = np.where(np.isnan(left), np.nanmean(left, 0), left), np.where(np.isnan(up), np.nanmean(up, 0), up)
    up /= np.linalg.norm(up, axis=1, keepdims=True)
    left -= (left * up).sum(1, keepdims=True) * up
    left /= np.linalg.norm(left, axis=1, keepdims=True)
    return np.stack([left, up, np.cross(left, up)], axis=-1)


def fit(model, keypoints, iterations=800):
    device, frames, parents, animated = DEVICE, len(keypoints), model["parents"], model["animated"]
    joints0, vertices0 = (x.cpu().numpy() for x in model["rest"](model["shape"]))
    vertex_targets = landmark_vertices(vertices0, joints0, model["neck"])
    targets = {**model["joints"], **vertex_targets}
    kp_ids = list(targets)
    # joints the targets hang from, with their ancestors: forward kinematics needs no others
    needed = set()
    for kp in kp_ids:
        j = targets[kp] if kp in model["joints"] else int(model["dominant"][targets[kp]])
        while j >= 0:
            needed.add(j)
            j = parents[j]
    needed = sorted(needed | set(animated))

    target = torch.tensor(keypoints[:, kp_ids], dtype=torch.float32, device=device)
    seen = ~torch.isnan(target[..., 0])
    target = torch.nan_to_num(target)
    root = torch.tensor(torso_rotation(keypoints), dtype=torch.float32, device=device)
    identity = torch.eye(3, device=device)[:, :2].T.reshape(6)
    rot6d = identity.repeat(frames, len(animated), 1)
    rot6d[:, 0] = root[..., :2].transpose(1, 2).reshape(frames, 6)  # the root joint starts facing the torso's way
    mid_hip = np.nanmean(keypoints[:, [L_HIP, R_HIP]], axis=1)
    mid_hip = np.where(np.isnan(mid_hip), np.nanmean(mid_hip, 0), mid_hip)
    rest_mid_hip = joints0[[model["joints"][L_HIP], model["joints"][R_HIP]]].mean(0)
    translation = torch.tensor(mid_hip - rest_mid_hip, dtype=torch.float32, device=device)
    shape, eye = model["shape"], torch.eye(3, device=device)
    params = [rot6d.requires_grad_(), translation.requires_grad_(), shape.requires_grad_()]
    optimizer = torch.optim.Adam(params, lr=0.02)
    slot = {j: i for i, j in enumerate(animated)}

    def pose():
        local = rotation_from_6d(rot6d)
        rest_joints, rest_vertices = model["rest"](shape)
        world_r, world_x = {}, {}
        for j in needed:
            r = local[:, slot[j]] if j in slot else eye.expand(frames, 3, 3)
            p = parents[j]
            if p < 0:
                world_r[j], world_x[j] = r, rest_joints[j] + translation
            else:
                world_r[j] = world_r[p] @ r
                world_x[j] = world_x[p] + world_r[p] @ (rest_joints[j] - rest_joints[p])
        points = []
        for kp in kp_ids:
            if kp in model["joints"]:
                points.append(world_x[targets[kp]])
            else:  # a landmark vertex moves rigidly with the joint that dominates its skinning
                j = int(model["dominant"][targets[kp]])
                points.append(world_x[j] + world_r[j] @ (rest_vertices[targets[kp]] - rest_joints[j]))
        return local, torch.stack(points, 1)

    for _ in range(iterations):
        local, points = pose()
        error = ((points - target) ** 2).sum(-1)[seen].mean()
        # steady motion: small accelerations, not small velocities (which would hold the walk back)
        smooth = ((local[2:] - 2 * local[1:-1] + local[:-2]) ** 2).mean() + \
            ((translation[2:] - 2 * translation[1:-1] + translation[:-2]) ** 2).mean()
        twist = ((local[:, 1:] - eye) ** 2).mean()  # the least rotation away from the rest pose
        loss = error + 0.1 * smooth + 1e-4 * twist + 1e-4 * model["prior"](shape)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        local, points = pose()
        errors = (points - target).norm(dim=-1)[seen]
        rest_joints, rest_vertices = (x.cpu().numpy() for x in model["rest"](shape))
    quaternions = Rotation.from_matrix(local.reshape(-1, 3, 3).cpu().numpy()).as_quat().reshape(frames, -1, 4)
    print(f"{model['name']}: {frames} frames, mean keypoint error {errors.mean() * 100:.1f} cm "
          f"(95th percentile {errors.quantile(0.95) * 100:.1f} cm)")
    skin_index, skin_weight = model["skin"]
    return {"error_cm": round(float(errors.mean() * 100), 1), "parents": parents.tolist(),
            "rest": rest_joints.round(4).tolist(), "animated": animated,
            "rotations": quaternions.round(4).tolist(),
            "translation": (rest_joints[0] + translation.detach().cpu().numpy()).round(4).tolist(),
            "vertices": rest_vertices.round(4).ravel().tolist(), "faces": model["faces"].ravel().tolist(),
            "skinIndex": skin_index.ravel().tolist(), "skinWeight": skin_weight.round(4).ravel().tolist()}


def main():
    parser = argparse.ArgumentParser(description="Fit SMPL-X and SOMA to a 3D skeleton CSV, for the 3D viewer.")
    parser.add_argument("skeleton_csv")
    parser.add_argument("out_dir")
    parser.add_argument("--fps", type=float, default=25)
    args = parser.parse_args()
    rows = np.genfromtxt(args.skeleton_csv, delimiter=",", skip_header=1)
    keypoints = rows[:, 1:].reshape(len(rows), -1, 3)
    keypoints[..., 0] *= -1  # pose_estimation.py mirrors X; undo it so the body models are not mirror images
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for load, file in ((smplx, "smplx/SMPLX_NEUTRAL.npz"), (soma, "soma/skin_standard.npz")):
        if not (BODY_MODELS / file).exists():
            print(f"skipped: no body_models/{file}")
            continue
        motion = fit(load(), keypoints)
        (out / f"{Path(file).parts[0]}.json").write_text(json.dumps({"fps": args.fps, **motion}))


if __name__ == "__main__":
    main()
