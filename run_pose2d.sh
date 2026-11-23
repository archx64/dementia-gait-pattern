#!/bin/bash
# 2D pose estimation (RTMW-x) on videos: an annotated video and a keypoint JSON per video, in output/pose2d.
# Run from the repo root in the openmmlab environment:
#   ./run_pose2d.sh <video or folder> [...] [--out-dir DIR]

python -um source.pose_estimation_2d $HOME/Videos/fall_detection/elder_fall.mp4 \
    --out-dir $HOME/Videos/fall_detection/
