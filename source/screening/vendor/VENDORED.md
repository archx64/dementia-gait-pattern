Unmodified copies of the report's TUG feature code. Source: dementia/skeleton-extraction at
`ec3a3a49466d52698899b07a83e66d2303ac5ed2` (branch `report/progress-report-2`):

- scripts/segment_tug.py, scripts/tug_features.py, scripts/gait_params.py -> vendor/scripts/
- gait_lab/__init__.py, gait_lab/foot_events.py                          -> vendor/gait_lab/

The folder layout is kept so that tug_features.py's own imports resolve unchanged. Do not edit these files. If the
features need changing, change them upstream, re-copy them, and re-run the parity check in SKILL.md.
gait_params.py also contains a VICON .c3d loader that imports align_vicon. That import only runs if the loader is
called, and the screening path never calls it.
