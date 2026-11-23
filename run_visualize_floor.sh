#!/bin/zsh
# Usage: ./run_visualize_floor.sh [calibration.npz]
# Without an argument, uses the calibration file derived from config/session.yaml
# (<input_dir>/multicam_calibration_<camera_count>_A0_<DD>_<MM>.npz).

PYTHON=${HOME}/UV/openmmlab/bin/python

cd "${0:A:h}"  # project root = this script's directory


"$PYTHON" -um source.visualize_floor \
    --calibration-file ~/Pictures/calibration_mu_01_04/calibration_3_cam_01_04.npz

