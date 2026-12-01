# Two modes (source/pose_estimation.py's POSE_MODE), picked with --build-arg MODE=...:
#   desktop (default): x86 PC with an NVIDIA GPU, RTMW-x + RTMDet-m
#   edge: NVIDIA Jetson Orin on JetPack 6.1/6.2 (L4T r36.4), RTMPose-m Halpe26 + RTMDet-tiny; build it on the Jetson
ARG MODE=desktop

FROM python:3.10-slim AS desktop

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 build-essential git curl ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Same versions as the working openmmlab environment: mmcv 2.1.0's CUDA ops are built for torch 2.1.2 + cu121.
RUN <<EOF
set -e
# the image's pip 23.0 rejects the PyTorch index's typing_extensions wheel (name spelling) and fails
pip install --no-cache-dir --upgrade pip
pip install --no-cache-dir torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
pip install --no-cache-dir mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.1/index.html
pip install --no-cache-dir git+https://github.com/mattloper/chumpy.git --no-build-isolation
# re-stating torch/torchvision stops mmpose's unpinned torchvision from upgrading torch past mmcv's build
pip install --no-cache-dir mmpose==1.3.2 mmdet==3.2.0 torch==2.1.2 torchvision==0.16.2 \
    pandas scipy matplotlib colorama tqdm pyyaml fastapi 'uvicorn[standard]' jinja2 python-multipart
# mmengine pulls opencv-python, which clashes with the contrib build charuco_calibration.py needs
pip uninstall -y opencv-python
pip install --no-cache-dir --force-reinstall --no-deps opencv-contrib-python==4.12.0.88
# torch 2.1 needs numpy<2; rebuild the COCO tools (compiled against numpy 2) for it
pip install --no-cache-dir 'numpy<2' 'setuptools<82'
pip install --no-cache-dir --force-reinstall --no-deps --no-build-isolation \
    --no-binary xtcocotools,pycocotools xtcocotools==1.14.3 pycocotools==2.0.10
EOF

# RTMW-x pose model (configs from the mmpose package) and its person detector, baked in so the image runs offline.
ENV LIB_DIR=/opt/lib TORCH_HOME=/opt/torch
ARG RTMW=rtmw-x_simcc-cocktail14_pt-ucoco_270e-384x288-f840f204_20231122.pth
RUN <<EOF
set -e
mkdir -p $LIB_DIR/mmpose $LIB_DIR/mmpose_weights
ln -s "$(python -c 'import mmpose, os; print(os.path.dirname(mmpose.__file__))')/.mim/configs" $LIB_DIR/mmpose/configs
curl -fsSL -o $LIB_DIR/mmpose_weights/$RTMW https://download.openmmlab.com/mmpose/v1/projects/rtmw/$RTMW
python -c "from mmpose.apis import MMPoseInferencer; MMPoseInferencer(pose2d='$LIB_DIR/mmpose/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-x_8xb320-270e_cocktail14-384x288.py', pose2d_weights='$LIB_DIR/mmpose_weights/$RTMW', device='cpu')"
EOF

FROM nvcr.io/nvidia/l4t-jetpack:r36.4.0 AS edge

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3-pip python3-dev python-is-python3 libopenblas0 libgl1 libglib2.0-0 build-essential git curl ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Same versions as desktop, except PyTorch: NVIDIA's Jetson AI Lab builds for JetPack 6 (CUDA 12.6) start at 2.8.
# mmcv has no Jetson wheel, so its CUDA ops are compiled here for the Orin GPU (sm_87), which takes half an hour or
# more, in a step of its own so its layer is reused; MAX_JOBS compilers run at once, so lower it if the build runs out
# of memory (an 8 GB Orin Nano: 2).
ARG MAX_JOBS=4
RUN <<EOF
set -e
pip install --no-cache-dir --upgrade pip
pip install --no-cache-dir torch==2.8.0 torchvision==0.23.0 --index-url https://pypi.jetson-ai-lab.io/jp6/cu126
# mmcv 2.1.0's setup.py imports pkg_resources, which setuptools 81 removed
pip install --no-cache-dir 'numpy<2' 'setuptools<81' wheel ninja psutil mmengine
MMCV_WITH_OPS=1 FORCE_CUDA=1 TORCH_CUDA_ARCH_LIST=8.7 pip install --no-cache-dir --no-build-isolation mmcv==2.1.0
EOF

RUN <<EOF
set -e
# xtcocotools has no aarch64 wheel and its setup.py imports numpy and Cython, so build it (and pycocotools, whose
# wheel is compiled against numpy 2) here against numpy<2, before mmpose and mmdet ask for them
pip install --no-cache-dir cython
pip install --no-cache-dir --no-build-isolation --no-binary xtcocotools,pycocotools xtcocotools==1.14.3 pycocotools==2.0.10
pip install --no-cache-dir git+https://github.com/mattloper/chumpy.git --no-build-isolation
# re-stating torch/torchvision keeps the Jetson builds (PyPI's aarch64 torch has no CUDA); munkres 1.1.4 is the
# version the desktop environment runs (3.0.0 is a rewrite, with no aarch64 wheel)
pip install --no-cache-dir mmpose==1.3.2 mmdet==3.2.0 torch==2.8.0 torchvision==0.23.0 'numpy<2' munkres==1.1.4 \
    pandas scipy matplotlib colorama tqdm pyyaml fastapi 'uvicorn[standard]' jinja2 python-multipart
pip uninstall -y opencv-python
pip install --no-cache-dir --force-reinstall --no-deps opencv-contrib-python==4.12.0.88
EOF

ENV TORCH_HOME=/opt/torch

FROM ${MODE}
ARG MODE

WORKDIR /srv
# charuco_calibration.py reads it through source/utils_floor_align.py's import
COPY config/session.yaml config/session.yaml
COPY source/ source/
# loads the mode's models once, so their weights are in the image (offline) and the image is known to run them
ENV POSE_MODE=${MODE}
RUN python -c "from mmpose.apis import MMPoseInferencer; from source.pose_estimation import MODEL; MMPoseInferencer(**MODEL, device='cpu')"
COPY gait_model/v5/ gait_model/v5/
COPY webapp/ webapp/

ENV WEBAPP_DATA=/data MPLBACKEND=Agg
EXPOSE 8000
CMD ["uvicorn", "webapp.main:app", "--host", "0.0.0.0", "--port", "8000"]
