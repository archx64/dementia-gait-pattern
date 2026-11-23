#!/bin/zsh

PYTHON=${HOME}/UV/openmmlab/bin/python

DAY=21
MONTH=07

LOCATION='meeting'

INPUT=${HOME}/Pictures/calibration_${LOCATION}_${DAY}_${MONTH}
# PROJECT_ROOT=${HOME}/Dev/dementia-gait_pattern
# OUTPUT=${PROJECT_ROOT}/synchronized_admin_home/calibration.npz
OUTPUT=${HOME}/Pictures/calibration_${LOCATION}_${DAY}_${MONTH}/multicam_calibration_3_A0_${DAY}_${MONTH}.npz

cd "$PROJECT_ROOT"
"$PYTHON" -um source.charuco_calibration \
    --input-dir $INPUT \
    --output $OUTPUT \
    --shared-intrinsics
