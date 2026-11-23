"""
2D pose estimation on videos with RTMW-x, the 3-D pipeline's model (source/pose_estimation.py): 133 whole-body
keypoints (COCO-WholeBody order) for every person in every frame. For each video, in the output folder (mirroring the
inputs' folders, so the c1.mp4 of two rounds do not overwrite each other):

    <video name>   the video with the skeletons drawn
    <name>.json    per frame, each person's box, keypoints (pixels) and keypoint scores

Run from the repo root (or with run_pose2d.sh):

    python -m source.pose_estimation_2d <video or folder> [...] [--out-dir output/pose2d]
"""
import argparse, functools, os, sys
from pathlib import Path

import cv2, torch
from mmpose.apis import MMPoseInferencer

from source.pose_estimation import MODEL_CHECKPOINT, MODEL_CONFIG
from source.utils_floor_align import CONFIG_PATH, ERROR, INFO, SUCCESS, WEIGHT_PATH

VIDEO_TYPES = {".mp4", ".avi", ".mov", ".mkv"}


def main():
    parser = argparse.ArgumentParser(description="2D pose estimation (RTMW-x) on videos")
    parser.add_argument("inputs", nargs="+", type=Path, help="video files, or folders searched for videos")
    parser.add_argument("--out-dir", type=Path, default=Path("output/pose2d"))
    args = parser.parse_args()

    videos = sorted({v.resolve() for p in args.inputs for v in ([p] if p.is_file() else p.rglob("*"))
                     if v.suffix.lower() in VIDEO_TYPES})
    if not videos:
        print(ERROR + "No videos found in " + ", ".join(map(str, args.inputs)))
        return False
    root = Path(os.path.commonpath([v.parent for v in videos]))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(INFO + f"Initializing RTMW-x on {device}...")
    torch.load = functools.partial(torch.load, weights_only=False)
    inferencer = MMPoseInferencer(pose2d=os.path.join(CONFIG_PATH, MODEL_CONFIG),
                                  pose2d_weights=os.path.join(WEIGHT_PATH, MODEL_CHECKPOINT), device=device)

    for video in videos:
        out = args.out_dir / video.parent.relative_to(root)
        cap = cv2.VideoCapture(str(video))
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        for i, _ in enumerate(inferencer(str(video), vis_out_dir=str(out), pred_out_dir=str(out)), 1):
            print(f"{video.name}: frame {i}/{frames}", end="\r")
        print(SUCCESS + f"\n{video} -> {out / video.name}, {out / video.stem}.json")
    return True


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
