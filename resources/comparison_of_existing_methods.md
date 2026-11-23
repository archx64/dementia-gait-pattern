# Comparison of existing markerless gait / mocap methods

Code-level comparison of four open systems, written from reading their source on 23 Nov 2026 (no accuracy runs were done). Reference point is our Project 244 pipeline: RTMW-x WholeBody (rtmlib) → ChArUco multi-camera calibration and triangulation → OpenSim IK via opencap-processing → algorithmic gait events (v3), validated against VICON.

**Versions read**

- [FreeMoCap](https://github.com/freemocap/freemocap): main @ 18901a2 (11 Nov 2026), v2.0.0a26. About 250 Python files / 29k lines, plus an Electron/React UI.
- [Pose2Sim](https://github.com/perfanalytics/pose2sim): main @ 88e870e (17 Nov 2026). About 43 files / 20k lines.
- [OpenCap](https://www.opencap.ai/): compared through its two open repos, [opencap-core](https://github.com/stanfordnmbl/opencap-core) @ e5d29f1 (6 Oct 2026, v1.1) and [opencap-processing](https://github.com/stanfordnmbl/opencap-processing) @ 72b5416 (24 Apr 2026). About 19k + 15k lines.
- [SynthGait-19k](https://github.com/TaatiTeam/SynthGait-19k): main @ 9d99a5f (9 Sep 2026). About 25 files / 7.7k lines. Paper: [arXiv 2609.08108](https://arxiv.org/abs/2609.08108).

---

## 1. At a glance

| Aspect | FreeMoCap | Pose2Sim | OpenCap | SynthGait-19k |
|---|---|---|---|---|
| What it is | Desktop mocap app: Python server + Electron/React GUI, realtime and post-hoc pipelines | Python library/CLI (`Pose2Sim.runAll`), hierarchical TOML config, batch processing | Cloud service. Core = Docker worker polling the OpenCap API. Processing = client-side analysis scripts | Dataset + direct RGB→gait regressor (GaitXFormer) + evaluation code. Not a mocap pipeline |
| Input | USB/webcams (skellycam) or recorded videos. Single-camera fallback = planar projection, no depth | Any cameras' videos or images. Also imports 2D output of OpenPose, MediaPipe, AlphaPose, DLC, MMPose | 2+ iPhones/iPads running the OpenCap app | Monocular RGB clip with one full-body walker |
| Main output | 3D keypoints, centre of mass, Blender file | TRC/C3D + OpenSim scaled model + joint angles (.mot) | OpenSim kinematics + gait metrics + optional dynamics | 6 per-clip gait scalars |
| License | AGPL-3.0 (copyleft) | BSD-3 | Apache-2.0 | No LICENSE file in repo. Dataset/model license NOT verified |
| Maturity | v2 alpha, very active | Alpha classifier but stable and active | Production service. Old pinned dependencies (OpenCV 4.5.1, TF 2.9.3, pandas 1.1.5, mmpose 0.x) | Research release. Gait2Vid generator and pose-based baseline not released |

## 2. Stage-by-stage

| Stage | FreeMoCap | Pose2Sim | OpenCap | SynthGait-19k |
|---|---|---|---|---|
| 2D pose model | RTMW-x-l 256x192 default (also 384x288, rtmw-l-m), 133 kpts, ONNX via skellytracker. YOLOX-m detector re-run every 5 s. MediaPipe body+hands+face optional | rtmlib: HALPE-26 default (Body_with_feet), COCO-133 optional. lightweight/balanced/performance modes or custom ONNX (RTMPose, RTMO). Detector every 4 frames. OpenVINO/ONNXRuntime backends | OpenPose BODY_25, or HRNet-w48 COCO-WholeBody 384x288 + Faster R-CNN (mmpose) | No keypoints. V-JEPA2 ViT-L video encoder, fully fine-tuned |
| Multi-person | Single skeleton output | Yes: ray-affinity matrix + SVT matching, per-person TRC. Single mode keeps the lowest-error person | Single subject | Single walker |
| Intrinsics | ChArUco | Chessboard or ChArUco from video frames | Precomputed per iPhone/iPad model | N/A |
| Extrinsics | Moving ChArUco (default letter-size 5x3). Solver: anipose (default) or pyceres bundle adjustment, labelled untested in its config | Click known scene points, or single static chess/ChArUco image (solvePnP). Moving-ChArUco and keypoint extrinsics raise `NotImplementedError`. Can convert calibrations from Caliscope, Qualisys, OptiTrack, Vicon, OpenCap, EasyMocap, BioCV, Anipose, FreeMoCap | One static checkerboard per session (`findChessboardCornersSB` + `solvePnPGeneric`/RANSAC), image upsampling for small boards, exhaustive fallback | N/A |
| Ground plane | Optional alignment to board plane, otherwise feet-on-ground heuristic | Defined by scene/board. Optional `feet_on_floor` in augmentation | Checkerboard frame + vertical offset | N/A |
| Synchronization | skelly_synchronize jobs (needs ffmpeg). Post-hoc requires equal frame counts or a completed sync job | Time-lagged cross-correlation of keypoint vertical speed, optional GUI to pick person/keypoints/window | Arm-raise (hand punch) or gait detection, cross-correlation of keypoint velocity, lag refined by minimising reprojection error | N/A |
| Mixed frame rates | No (one fps per recording) | No (one `frame_rate` for all cameras) | No (single `frameRate`) | Resamples any clip to 16 fps |
| Triangulation | Plain DLT or subset-ensemble (default): drops up to 2 cameras, weights subsets by exp(-5·error/target), target 0.02 normalised units, min 2 cameras. Saves per-camera weights | DLT, removes camera combinations until reprojection error is under 15 px. Likelihood ≥ 0.3, min 2 cameras, optional L/R swap. Interpolates gaps under 20 frames, auto-trims frame range | Confidence-weighted n-view linear triangulation, optional camera-combination search, splines short gaps | N/A |
| Filtering | Interpolation + Butterworth (sampling rate auto-set to the real fps). Realtime: One Euro + point gate + skeleton rigidifier | Hampel outlier rejection, then one of Butterworth (6 Hz default), Kalman, One Euro, GCV spline, Whittaker, LOESS, Gaussian, median, Butterworth-on-speed | Butterworth on 2D keypoints | N/A |
| Marker augmentation | None | OpenCap LSTM converted to ONNX (no TensorFlow) | LSTM v0.3 (TensorFlow) | N/A |
| Musculoskeletal model / IK | None (no OpenSim, TRC or C3D in core). Has segment inertia (Winter / Drillis-Contini), whole-body COM, extrapolated COM, segment-length checks | Pose2Sim model (muscles) or simple model (more than 10x faster IK). Scaling from trimmed-mean segment lengths in the trial itself (no static trial). OpenSim IK, parallel per person | LaiUhlrich2022 (optional ISB shoulder). Scaling from neutral or any pose, OpenSim IK | N/A |
| Gait events | None | Utility `trc_gaitevents.py`: Zeni forward-coordinates, toe height, or toe velocity. Events only | `segment_walking`: heel/toe position relative to PSIS projected on walking heading, peak detection + order check | None (per-clip output) |
| Gait parameters | None | None | Stride and step length, step-length symmetry, gait speed, cadence, treadmill speed, step width, stance/swing, single/double support, midswing dorsiflexion and ankle height, peak angles, ROM; also sit-to-stand and COM analyses | Cadence, walking speed, mean step length, mean step width, mean stoop posture, arm swing (last two dimensionless, normalised by leg length) |
| Dynamics | None | None (forces need external tools) | OpenSimAD (CasADi tracking simulations), Moco examples, force-plate ID | None |
| Exports | npy, csv, parquet, Blender .blend | TRC, C3D, .osim, .mot, BVH, OpenPose JSON. Saved videos blur faces by default | TRC, .osim, .mot, visualizer JSON | JSON/console prediction, Gradio demo |

---

## 3. Notes per system

**FreeMoCap**

- Strengths: same RTMW-x model as ours; robust subset-ensemble triangulation; moving-ChArUco calibration; realtime mode; polished GUI.
- Limits: stops at 3D keypoints (no OpenSim or gait metrics); AGPL is copyleft if we ever ship code built on it; v2 is still alpha; no RTSP/IP-camera support found in the code.

**Pose2Sim**

- Strengths: closest end-to-end analog to our pipeline (rtmlib → triangulation → LSTM augmentation → OpenSim); permissive license; multi-person; many filters; face blurring by default.
- Limits: no moving-board extrinsics or bundle adjustment of its own (relies on clicking scene points, a static board, or importing another tool's calibration); single frame rate; gait events only, no spatiotemporal parameters.

**OpenCap**

- Strengths: the only one with a full validated gait-parameter set plus dynamics; well-tested scaling and IK setups.
- Limits: core is tied to iOS devices with precomputed intrinsics and a cloud worker, so it is not directly usable on fixed CCTV; old dependency stack; static checkerboard calibration.

**SynthGait-19k**

- Dataset: 19,272 videos from 6,427 MoCap sequences, 437 subjects, paired SMPL motion. Frontal, sagittal and random views per walk. About 126 GB of WebDataset shards (101 train + 26 validation); the training cache needs about 350 GB more.
- GaitXFormer: V-JEPA2 ViT-L (via torch.hub) + 6 learnable gait query tokens + 3 cross-attention decoder layers + 6 linear heads. MSE loss, lr 1e-4, 100 epochs, batch 4. Input is 32 frames at 16 fps, cropped to 256 px with YOLO11n; the demo uses the middle 5 s of a clip.
- Evaluation code: per-view validation (all, preferred view, or Fisher-z averaged across views); PD4T leave-one-subject-out classification from pooled encoder features; patient-aware bootstrap clinical analysis.
- Limits: monocular; one value per clip (no per-step events, keypoints or joint angles); generator not released; PD4T download link is still a placeholder; GPJATK cannot be redistributed; license unclear.

---

## 4. Implications for Project 244

1. **Calibration:** Pose2Sim cannot do moving-ChArUco extrinsics, so our own ChArUco calibration remains justified. FreeMoCap (anipose solver) is the best open reference to compare it against.
2. **Triangulation:** FreeMoCap uses the identical RTMW-x detector, so it is a clean 3D baseline. Its subset-ensemble camera dropping is worth testing against our triangulation on the VICON sessions.
3. **Gait events and parameters:** OpenCap-processing is still the only full gait-parameter and dynamics stack; we already depend on it. Its heel/toe-relative-to-PSIS event logic is a useful cross-check for our v3 algorithmic detector.
4. **Frame rates:** none of the three pipelines handles mixed frame rates (our 15 vs 20 fps NVR footage), so our resampling step remains necessary.
5. **CCTV fit:** none targets fixed CCTV/NVR cameras; all assume cameras placed for the capture. This is a gap our project fills.
6. **Synthetic data:** SynthGait is the most relevant comparison for our Kimodo-trained recurrent model. Four targets overlap (cadence, speed, step length, step width). Key differences: motion from real MoCap (437 subjects) versus generated motion; monocular RGB versus triangulated multi-camera keypoints. Possible uses:
   - GaitXFormer as a single-camera baseline on our footage against VICON.
   - Adopting their evaluation protocol.
   - Checking whether the per-view JSON includes camera parameters, which would make multi-view use possible.

   Confirm the license first.
7. **Ethics:** Pose2Sim's default face blurring is a good pattern for our hospital data handling.

## 5. Caveats

- SynthGait license not verified: no LICENSE in the GitHub repo, and the paper page states none.
- FreeMoCap's external packages (skellytracker, skellyforge, skelly_synchronize, skellycam) were not read. Statements about them come from how FreeMoCap calls them.
- This comparison is from code inspection only; no accuracy benchmarks were run.
