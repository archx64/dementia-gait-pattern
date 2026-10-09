FROM python:3.10-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 ffmpeg build-essential python3-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv

# COPY requirements.txt requirements-web.txt ./

RUN <<EOF
pip install --no-cache-dir torch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2 --index-url https://download.pytorch.org/whl/cu121
pip install --no-cache-dir mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.1/index.html

pip install --no-cache-dir 'opencv-contrib-python==4.12.0.88'
pip install --no-cache-dir wheel tabulate pandas matplotlib scipy colorama

pip install --no-cache-dir git+https://github.com/mattloper/chumpy.git --no-build-isolation

# mmpose's runtime.txt lists `torchvision` with no version pin, and this
# install doesn't use the cu121 index -- left alone, pip resolves the latest
# torchvision from plain PyPI (e.g. 0.29.0), which demands torch==2.14.0 and
# silently upgrades away the pinned torch==2.1.2+cu121 from above. That
# breaks mmcv==2.1.0 at runtime (its compiled CUDA extensions are linked
# against torch 2.1.2's ABI, not 2.14's) even though pip itself reports
# success. Re-stating the already-installed pins here keeps the resolver
# from touching them.
pip install --no-cache-dir 'mmpose==1.3.2' 'mmdet==3.2.0' 'torch==2.1.2' 'torchvision==0.16.2'
pip install --no-cache-dir fastapi uvicorn[standard] jinja2 python-multipart sqlalchemy aiofiles

# Everything above (opencv-contrib-python, and xtcocotools/pycocotools pulled
# in as mmpose's own dependencies) resolves against numpy>=2 on its own --
# their prebuilt wheels are compiled against numpy 2.x's (96-byte) dtype
# struct layout. torch==2.1.2 needs numpy<2's C-API instead, so pin numpy
# down now, LAST. But merely downgrading numpy here doesn't recompile
# xtcocotools/pycocotools' already-installed .so files -- they still expect
# the 96-byte layout, and importing them against the now-downgraded numpy<2
# (88-byte layout) raises "ValueError: numpy.dtype size changed ... Expected
# 96 ... got 88". Force both to rebuild from source against numpy<2 right
# after the pin, with build isolation off so they compile against the numpy
# actually installed here instead of resolving their own isolated build-time
# numpy.
pip install --no-cache-dir 'numpy<2' 'setuptools<82'
pip install --no-cache-dir --force-reinstall --no-deps --no-build-isolation \
        --no-binary xtcocotools,pycocotools xtcocotools==1.14.3 pycocotools==2.0.10
EOF

# RUN pip install --no-cache-dir -r requirements.txt -r requirements-web.txt
# If mmcv/mmdet/mmpose fail to resolve via plain pip (they sometimes need
# OpenMMLab's own wheel index), use instead:
#   pip install openmim && mim install mmengine "mmcv==2.1.0" "mmdet==3.2.0" "mmpose==1.3.2"

COPY src/ src/
COPY app/ app/

# /srv holds the code baked into this image (reproducible delivery).
# WORKSPACE_DIR is where config/session.yaml and the calibration_*/
# <input_dir>/<output_dir> data directories actually live -- bind-mount a
# persistent host directory there at run time (see docker run example below).
# The external MMPose config/weights tree (~2.1GB, LIB_DIR in
# src/utils_floor_align.py) is too large to bake into this image; mount it
# read-only at its existing absolute path instead.
ENV PYTHONPATH=/srv
ENV MPLBACKEND=Agg
ENV WORKSPACE_DIR=/data

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

# Run via `docker compose up -d --build` (see docker-compose.yaml) -- it
# declares the port mapping, GPU reservation, and all three volume mounts
# (workspace data, the external LIB_DIR MMPose assets, and the person-detector
# checkpoint cache) as one versioned file instead of a hand-typed `docker run`
# command. On the cache mount specifically: pose_estimation.py's
# MMPoseInferencer isn't given an explicit det_model, so it falls back to
# auto-fetching a person detector (verified by actually running it:
# rtmdet_m_8xb32-100e_coco-obj365-person-235e8209.pth, ~100MB, via HTTP from
# download.openmmlab.com) and caches it under ~/.cache/torch/hub/checkpoints/.
# Without that mount, every fresh container re-downloads it on first use (and
# fails outright with no network access).
