"""
gait_lab
========

Research pipeline for markerless 3D gait analysis and dementia (MCI/dementia/
normal) screening from TUG recordings.

This package is intentionally **separate** from `pose_pipeline/` (the RealSense
extraction/stabilization code). It consumes 3D skeleton keypoints -- from
stereo triangulation, RealSense, or VICON -- and provides a common, physically
grounded coordinate frame, robust gait-event detection, gait-feature
extraction, a classification training pipeline, and a method-comparison
framework.

Phases
------
1. ground_plane  : ground-plane calibration + camera->world (floor) extrinsics
2. stereo        : uncertainty-aware stereo triangulation + world-frame smoothing
3. foot_events   : maximum-likelihood foot-off / heel-strike detection
4. gait_features : gait parameters; tug: TUG phase segmentation;
                   classifier: MCI/dementia/normal training pipeline
5. comparison    : agreement analysis vs VICON ground truth

Nothing here imports pyrealsense2 / mmpose, so it runs in a lightweight
environment (numpy, scipy, pandas, scikit-learn).
"""

__all__ = [
    "geometry",
    "ground_plane",
    "stereo",
    "foot_events",
    "gait_features",
    "tug",
    "classifier",
    "comparison",
]
