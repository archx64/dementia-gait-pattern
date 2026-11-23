FROM python:3.10-slim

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

WORKDIR /srv
# charuco_calibration.py reads it through source/utils_floor_align.py's import
COPY config/session.yaml config/session.yaml
COPY source/ source/
COPY gait_model/v5/ gait_model/v5/
COPY webapp/ webapp/

ENV WEBAPP_DATA=/data MPLBACKEND=Agg
EXPOSE 8000
CMD ["uvicorn", "webapp.main:app", "--host", "0.0.0.0", "--port", "8000"]
