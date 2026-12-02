"""
Web app for the gait pipeline: ChArUco camera calibration (source/charuco_calibration.py),
synchronized recording from RTSP cameras (ffmpeg), and gait-parameter prediction
(source/pose_estimation.py -> gait_model/v5/batch_infer.py). The pipeline scripts run as
subprocesses from the repo root, one job at a time. Every round also feeds the dementia screening
classifier from the PMU-C 12-month report (source/screening, model in models/screening/report2).

Run from the repo root:  uvicorn webapp.main:app --host 0.0.0.0 --port 8000
"""
import csv
import json
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from contextlib import asynccontextmanager
from datetime import date, datetime
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np
import yaml
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.exceptions import HTTPException as StarletteHTTPException

from source.screening import screening_model, tug_inputs

REPO = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("WEBAPP_DATA", REPO / "webapp_data")).resolve()
CALIBRATIONS, RUNS = DATA / "calibrations", DATA / "runs"
CALIBRATIONS.mkdir(parents=True, exist_ok=True)
RUNS.mkdir(parents=True, exist_ok=True)

ROUND_TYPES = {"go": "Go", "back": "Back", "tug": "TUG"}
FILE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".mp4", ".avi", ".mov", ".mkv"}
ARUCO_DICTS = sorted(name for name in dir(cv2.aruco) if name.startswith("DICT_"))
PARAMETERS = [  # names in the gait model's Left_/Right_ output columns, with units
    ("Cadence", "steps/min"), ("Walking Speed", "m/s"), ("Stride Time", "s"), ("Step Time", "s"),
    ("Opposite Foot Off", "%"), ("Opposite Foot Contact", "%"), ("Foot Off", "%"),
    ("Single Support", "s"), ("Double Support", "s"), ("Stride Length", "m"), ("Step Length", "m"),
    ("Step Width", "m"), ("Limp Index", "ratio"),
]
QUEUED, DONE, FAILED, SELECT, RECORDING = "Queued", "Done", "Failed", "Select person", "Recording"
ID_PATTERN = re.compile(r"\d{8}-\d{6}-[0-9a-f]{4}")
ANSI_CODE = re.compile(r"\x1b\[[0-9;]*m")
RMS_LINE = re.compile(r"^\s*(\S+): intrinsics=([\d.]+)(?:, extrinsics=([\d.]+))?$", re.M)
CAMERA_URL = os.environ.get("CAMERA_URL", "rtsp://localhost:8554/cam{}")  # the form's default: a simulated camera
SCREENING_DIR = REPO / "models" / "screening" / "report2"  # fetched with DVC; not in the repo or the image

jobs = queue.Queue()
recordings = {}  # run id -> (ffmpeg process, its error output) per camera, while the run records
templates = Jinja2Templates(directory=REPO / "webapp" / "templates")
# the screening classifier and its model card, loaded once; None when they aren't installed (the app works without)
SCREENING = ((screening_model.load(SCREENING_DIR / "model_numpy.json"),
              json.loads((SCREENING_DIR / "model_card.json").read_text()))
             if (SCREENING_DIR / "model_numpy.json").exists() else None)


# ---------- storage: one folder per calibration / run, state in its meta.json ----------

def read_meta(folder):
    return json.loads((folder / "meta.json").read_text())


def write_meta(folder, **changes):
    meta = read_meta(folder) if (folder / "meta.json").exists() else {}
    meta.update(changes)
    tmp = folder / "meta.json.tmp"
    tmp.write_text(json.dumps(meta, indent=2, default=float))  # default: numpy numbers (the screening inputs) as floats
    tmp.replace(folder / "meta.json")  # atomic: a page reading meanwhile sees the old or new file, never a partial one
    if "status" in changes:  # each step in the terminal; the commands' own output is in job.log
        print(f"{datetime.now():%H:%M:%S}  {folder.name}  {changes['status']}"
              + (f" - see {folder / 'job.log'}" if changes["status"] == FAILED else ""), flush=True)


def is_active(meta):
    return meta["status"] not in (DONE, FAILED, SELECT)


def new_folder(base):
    folder = base / f"{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:4]}"
    folder.mkdir()
    return folder


def existing_folder(base, item_id):
    if not ID_PATTERN.fullmatch(item_id) or not (base / item_id / "meta.json").exists():
        raise HTTPException(404, "Not found.")
    return base / item_id


def list_items(base):
    return [read_meta(f) for f in sorted(base.iterdir(), reverse=True) if (f / "meta.json").exists()]


def file_url(path):
    return "/files/" + quote(path.relative_to(DATA).as_posix())


def read_log(folder, lines=200):
    """Last lines of the job log, without colour codes; for \\r-overwritten progress lines, the last state."""
    path = folder / "job.log"
    if not path.exists():
        return ""
    text = ANSI_CODE.sub("", path.read_text(errors="replace"))
    return "\n".join(next((s for s in reversed(line.split("\r")) if s.strip()), "")
                     for line in text.split("\n")[-lines:])


# ---------- jobs ----------

def run_step(folder, args, **env):
    """Run one pipeline command from the repo root, appending its output to folder/job.log."""
    with open(folder / "job.log", "a") as log:
        log.write(f"$ {' '.join(map(str, args))}\n")
        log.flush()
        result = subprocess.run(list(map(str, args)), cwd=REPO, stdin=subprocess.DEVNULL, stdout=log,
                                stderr=subprocess.STDOUT,
                                env={**os.environ, "HEADLESS": "1", "MPLBACKEND": "Agg", "PYTHONUNBUFFERED": "1", **env})
    return result.returncode == 0


def calibrate(folder, args):
    write_meta(folder, status="Calibrating")
    ok = run_step(folder, [sys.executable, "-m", "source.charuco_calibration", "--input-dir", folder / "input",
                           "--output", folder / "calibration.npz", "--no-show", *args])
    if not ok:
        return write_meta(folder, status=FAILED)
    # the resolution the intrinsics belong to, to scale them for videos of another size
    width, height, _ = media_info(next((folder / "input" / "extrinsics" / "cam1").iterdir()))
    write_meta(folder, status=DONE, image_size=[width, height])


def detect_people(folder):
    write_meta(folder, status="Detecting people")
    ok = run_step(folder, [sys.executable, "-m", "source.pose_estimation"],
                  SESSION_YAML_PATH=str(folder / "session.yaml"), PREVIEW_ONLY="1")
    if ok and read_meta(folder)["auto_pick"]:  # the person walking, without asking
        person = detections(folder)["walker"]
        write_meta(folder, person=person)
        return predict(folder, person)
    write_meta(folder, status=SELECT if ok else FAILED)


def predict(folder, person):
    write_meta(folder, status="Estimating pose")
    skeleton = folder / "output" / "skeleton"
    ok = run_step(folder, [sys.executable, "-m", "source.pose_estimation"],
                  SESSION_YAML_PATH=str(folder / "session.yaml"), PRESET_TARGET_IDX=str(person))
    if ok:
        write_meta(folder, status="Predicting gait parameters")
        ok = run_step(folder, [sys.executable, "gait_model/v5/batch_infer.py", "--skeleton-dir", skeleton,
                               "--out", folder / "output" / "gait_parameters.csv", "--fps", read_meta(folder)["fps"]])
    if ok:  # the screening classifier's inputs: all six from a TUG take, the three walking ones from a Go or Back clip
        write_meta(folder, status="Measuring screening inputs")
        run = read_meta(folder)
        measure = tug_inputs.round_features if run["round_type"] == "tug" else tug_inputs.walk_features
        features, reason = measure(next(skeleton.glob("*.csv")), run["fps"])
        write_meta(folder, screening_features=features, screening_reason=reason)
    write_meta(folder, status=DONE if ok else FAILED)


def synchronize(folder):
    """Cut the raw recordings to the time span every camera recorded, so that frame k of each video shows the same
    moment, at one constant frame rate and 1080p; then detect the people as for uploaded videos."""
    write_meta(folder, status="Synchronizing")
    run = read_meta(folder)
    raws = [folder / "raw" / f"c{k}.mkv" for k in range(1, run["cameras"] + 1)]
    fits = []  # per camera: (arrival time of frame 0, frame period, frames)
    for raw in raws:
        packets = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time",
                                  "-of", "csv=p=0", raw], capture_output=True, text=True, check=True).stdout
        times = np.array(packets.replace("N/A", "nan").split(), dtype=float)
        frames, middle = np.arange(len(times)), np.median(times)
        stamped = np.abs(times - middle) < len(times)  # leaves out frames ffmpeg could not stamp (stored as 0)
        # a line through the arrival times: the camera's steady frame clock, without the network jitter
        period, offset = np.polyfit(frames[stamped], times[stamped] - middle, 1)
        fits.append((middle + offset, period, len(times)))
    start = max(first for first, _, _ in fits)
    end = min(first + (n - 1) * period for first, period, n in fits)
    fps = round(1 / max(period for _, period, _ in fits), 2)  # the slowest camera's, so none repeats frames
    videos = video_dir(folder, run)
    videos.mkdir(parents=True)
    for k, (raw, (first, period, _)) in enumerate(zip(raws, fits), 1):
        # each frame at its time on the common timeline (0 = start); fps= keeps the frame nearest each tick
        if not run_step(folder, ["ffmpeg", "-v", "error", "-i", raw, "-vf",
                                 f"setpts=({first - start:.6f}+N*{period:.9f})/TB,fps={fps}:start_time=0,scale=-2:1080",
                                 "-frames:v", int((end - start) * fps) + 1, "-c:v", "libx264", "-preset", "veryfast",
                                 "-crf", "18", "-pix_fmt", "yuv420p", videos / f"c{k}.mp4"]):
            return write_meta(folder, status=FAILED)
    write_meta(folder, **write_session(folder, run))
    detect_people(folder)


def worker():
    while True:
        job, folder, *args = jobs.get()
        try:
            job(folder, *args)
        except Exception as exc:  # record it and keep the worker alive for the next job
            with open(folder / "job.log", "a") as log:
                log.write(f"\n{exc!r}\n")
            write_meta(folder, status=FAILED)


@asynccontextmanager
async def lifespan(app):
    for folder in [*CALIBRATIONS.iterdir(), *RUNS.iterdir()]:
        if (folder / "meta.json").exists() and is_active(read_meta(folder)):
            write_meta(folder, status=FAILED)  # its job was lost with the previous server process
    threading.Thread(target=worker, daemon=True).start()
    yield
    for recorders in recordings.values():  # else their ffmpeg processes would outlive the server
        stop_recording(recorders)


app = FastAPI(title="Gait Analysis", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=REPO / "webapp" / "static"), name="static")
app.mount("/files", StaticFiles(directory=DATA), name="files")


@app.exception_handler(StarletteHTTPException)
async def error_page(request, exc):
    return templates.TemplateResponse(request, "error.html", {"message": exc.detail}, status_code=exc.status_code)


# ---------- uploads ----------

def uploads(form, key):
    return [f for f in form.getlist(key) if isinstance(f, UploadFile) and f.filename]


def save(upload, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "wb") as out:
        shutil.copyfileobj(upload.file, out)


def media_info(path):
    """(width, height, fps) of an image (fps 0) or video, or None if it can't be read."""
    image = cv2.imread(str(path))
    if image is not None:
        return image.shape[1], image.shape[0], 0.0
    cap = cv2.VideoCapture(str(path))
    ok, frame = cap.read()
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return (frame.shape[1], frame.shape[0], fps) if ok else None


def form_int(form, key, low, high, label):
    try:
        value = int(str(form.get(key, "")))
    except ValueError:
        raise HTTPException(400, f"{label} must be a whole number.") from None
    if not low <= value <= high:
        raise HTTPException(400, f"{label} must be between {low} and {high}.")
    return value


def video_dir(folder, run):
    """Where the run's camera videos go, in the layout source/utils_floor_align.py reads."""
    return folder / "videos" / f"{run['day']:02d}-{run['month']:02d}" / f"p{run['p_no']}" / f"r{run['round']}"


def write_session(folder, run):
    """Check the run's videos against each other and its calibration, and write the session.yaml the pipeline
    scripts read; returns the videos' resolution and frame rate."""
    videos = video_dir(folder, run)
    infos = [media_info(videos / f"c{k}.mp4") for k in range(1, run["cameras"] + 1)]
    for k, info in enumerate(infos, 1):
        if not info or not info[2]:
            raise ValueError(f"Camera {k}: not a readable video.")
    width, height, fps = infos[0]
    if any(info[:2] != (width, height) for info in infos):
        raise ValueError("All camera videos must have the same resolution.")
    cal_width, cal_height = run["image_size"]
    if width * cal_height != height * cal_width:
        raise ValueError(f"The videos ({width}x{height}) and the calibration images ({cal_width}x{cal_height}) have "
                         f"different aspect ratios - recalibrate at the video resolution.")
    label = ROUND_TYPES[run["round_type"]]
    session = {
        "subject_name": f"{run['name']}_{label}" if run["name"] else label, "p_no": run["p_no"],
        "round": run["round"], "day": run["day"], "month": run["month"], "input_dir": str(folder / "videos"),
        "output_dir": str(folder / "output"), "camera_count": run["cameras"],
        "calibration_file": run["calibration_file"], "fps_analysis": fps,
        "k_scale": width / cal_width, "alignment_method": "pca",
    }
    (folder / "session.yaml").write_text(yaml.safe_dump(session))
    return {"resolution": f"{width}x{height}", "fps": fps}


# ---------- recording ----------

def recorded(folder, k):
    """Frames camera k's recorder has saved so far, and whether it has stopped (from ffmpeg's -progress file)."""
    path = folder / "raw" / f"c{k}.progress"
    text = path.read_text() if path.exists() else ""
    frames = re.findall(r"^frame=(\d+)$", text, re.M)
    return int(frames[-1]) if frames else 0, text.endswith("progress=end\n")


def start_recording(folder, urls):
    """Record each camera's stream as it arrives - no decoding or re-encoding, so the cameras' full resolution and
    frame rate cost almost no CPU - with every frame stamped with its arrival time for synchronize(). Returns once
    every camera delivers video."""
    (folder / "raw").mkdir()
    recorders = []
    for k, url in enumerate(urls, 1):
        errors = tempfile.TemporaryFile()  # not in the data folder: ffmpeg's messages can contain the camera password
        recorders.append((subprocess.Popen(
            ["ffmpeg", "-loglevel", "error", "-rtsp_transport", "tcp", "-use_wallclock_as_timestamps", "1", "-i", url,
             "-map", "0:v:0", "-c", "copy", "-copyts", "-progress", folder / "raw" / f"c{k}.progress",
             folder / "raw" / f"c{k}.mkv"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=errors), errors))
    cameras = range(1, len(urls) + 1)
    deadline = time.monotonic() + 15  # a camera's first frame is its next keyframe, which can be seconds away
    while (time.monotonic() < deadline and all(proc.poll() is None for proc, _ in recorders)
           and not all(recorded(folder, k)[0] for k in cameras)):
        time.sleep(0.2)
    exited = [k for k, (proc, _) in zip(cameras, recorders) if proc.poll() is not None]
    if failed := exited or [k for k in cameras if not recorded(folder, k)[0]]:
        # ffmpeg's first line names the cause ("Failed to resolve hostname ..."); its "[tcp @ 0x...]" prefix is dropped
        messages = [re.sub(r"^\[.*?\] ", "", (m.splitlines() or ["no video received"])[0]) for m in stop_recording(recorders)]
        raise ValueError("; ".join(f"Camera {k}: {messages[k - 1]}" for k in failed))
    return recorders


def stop_recording(recorders):
    """Stop the recorders (on SIGINT ffmpeg finishes its file); returns each one's error output, passwords masked."""
    for proc, _ in recorders:
        proc.send_signal(signal.SIGINT)
    messages = []
    for proc, errors in recorders:
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        errors.seek(0)
        messages.append(re.sub(r"(rtsps?://)[^/@\s]*@", r"\1***@", errors.read().decode(errors="replace")).strip())
        errors.close()
    return messages


def finish_recording(folder, recorders):
    """Stop the recorders and queue the run's synchronization; a camera whose stream ended early goes in the log."""
    lost = [proc.poll() is not None for proc, _ in recorders]  # streams that ended before the stop
    errors = stop_recording(recorders)
    with open(folder / "job.log", "a") as log:
        log.writelines(f"Camera {k}: disconnected during the recording. {error}".rstrip() + "\n"
                       for k, (gone, error) in enumerate(zip(lost, errors), 1) if gone)
    write_meta(folder, status=QUEUED)
    jobs.put((synchronize, folder))


# ---------- pages ----------

@app.get("/")
def index(request: Request):
    return templates.TemplateResponse(request, "index.html", {
        "runs": list_items(RUNS), "calibrations": list_items(CALIBRATIONS), "round_types": ROUND_TYPES})


@app.get("/calibrations/new")
def new_calibration(request: Request, cameras: int = 3):
    return templates.TemplateResponse(request, "calibration_form.html", {
        "cameras": min(max(cameras, 2), 8), "aruco_dicts": ARUCO_DICTS})


@app.post("/calibrations")
async def create_calibration(request: Request):
    form = await request.form()
    cameras = form_int(form, "cameras", 2, 8, "Number of cameras")
    shared = form.get("intrinsics_mode") == "shared"
    cams = [f"cam{k}" for k in range(1, cameras + 1)]
    intrinsics = {"": uploads(form, "intrinsics_shared")} if shared else {c: uploads(form, f"intrinsics_{c}") for c in cams}
    extrinsics = {c: uploads(form, f"extrinsics_{c}")[:1] for c in cams}

    args = ["--shared-intrinsics"] if shared else []
    for kind, groups in (("intrinsics", intrinsics), ("extrinsics", extrinsics)):
        if not all(groups.values()):
            raise HTTPException(400, f"Upload {kind} images for every camera.")
        extensions = {Path(f.filename).suffix.lower() for files in groups.values() for f in files}
        if len(extensions) != 1 or not extensions <= FILE_EXTENSIONS:
            raise HTTPException(400, f"Use one file type for all {kind} files: {', '.join(sorted(FILE_EXTENSIONS))}.")
        args += [f"--{kind}-extension", extensions.pop()[1:]]
    for option in ("squares-x", "squares-y", "square-length-mm", "marker-length-mm", "aruco-dict"):
        if value := str(form.get(option, "")).strip():  # blank: charuco_calibration.py's default
            args += [f"--{option}", value]

    folder = new_folder(CALIBRATIONS)
    for kind, groups in (("intrinsics", intrinsics), ("extrinsics", extrinsics)):
        for cam, files in groups.items():
            for i, upload in enumerate(files, 1):
                await run_in_threadpool(save, upload, folder / "input" / kind / cam / f"{i:04d}{Path(upload.filename).suffix.lower()}")
    write_meta(folder, id=folder.name, name=str(form.get("name", "")).strip() or folder.name, cameras=cameras,
               shared=shared, created=f"{datetime.now():%Y-%m-%d %H:%M}", status=QUEUED)
    jobs.put((calibrate, folder, args))
    return RedirectResponse(f"/calibrations/{folder.name}", status_code=303)


@app.get("/calibrations/{calibration_id}")
def calibration_page(request: Request, calibration_id: str):
    folder = existing_folder(CALIBRATIONS, calibration_id)
    meta, log = read_meta(folder), read_log(folder)
    return templates.TemplateResponse(request, "calibration.html", {
        "calibration": meta, "log": log, "active": is_active(meta), "errors": RMS_LINE.findall(log),
        "npz": file_url(folder / "calibration.npz") if meta["status"] == DONE else None,
        "debug_images": [file_url(p) for p in sorted((folder / "input" / "debug_images").glob("ext_*.png"))]})


@app.get("/runs/new")
def new_run(request: Request, calibration: str = ""):
    calibrations = [c for c in list_items(CALIBRATIONS) if c["status"] == DONE]
    selected = next((c for c in calibrations if c["id"] == calibration), calibrations[0] if calibrations else None)
    return templates.TemplateResponse(request, "run_form.html", {
        "calibrations": calibrations, "selected": selected, "today": date.today().isoformat(),
        "round_types": ROUND_TYPES, "camera_url": CAMERA_URL})


@app.post("/runs")
async def create_run(request: Request):
    form = await request.form()
    calibration = existing_folder(CALIBRATIONS, str(form.get("calibration", "")))
    cal = read_meta(calibration)
    if cal["status"] != DONE:
        raise HTTPException(400, "Choose a finished calibration.")
    p_no = form_int(form, "p_no", 1, 9999, "Participant number")
    round_no = form_int(form, "round", 1, 999, "Round number")
    try:
        day = datetime.strptime(str(form.get("date", "")), "%Y-%m-%d")
    except ValueError:
        raise HTTPException(400, "Enter the recording date.") from None
    round_type = str(form.get("round_type", ""))
    if round_type not in ROUND_TYPES:
        raise HTTPException(400, "Choose the round type.")
    cameras = range(1, cal["cameras"] + 1)
    record = form.get("source") == "record"
    if record:
        urls = [str(form.get(f"url{k}", "")).strip() for k in cameras]
        if not all(re.match(r"rtsps?://", url) for url in urls):
            raise HTTPException(400, "Enter an RTSP URL (rtsp://...) for every camera.")
    else:
        videos = [uploads(form, f"video{k}")[:1] for k in cameras]
        if not all(videos):
            raise HTTPException(400, "Upload one video per camera.")
    run = {"name": re.sub(r"[/\\\x00-\x1f]", "", str(form.get("name", ""))).strip(),  # it becomes part of file names
           "p_no": p_no, "round": round_no, "day": day.day, "month": day.month, "round_type": round_type,
           "calibration": calibration.name, "calibration_name": cal["name"], "cameras": cal["cameras"],
           "calibration_file": str(calibration / "calibration.npz"), "image_size": cal["image_size"],
           "auto_pick": form.get("pick") != "manual"}

    folder = new_folder(RUNS)
    try:
        if record:
            recordings[folder.name] = await run_in_threadpool(start_recording, folder, urls)
        else:
            for k, (video,) in enumerate(videos, 1):
                await run_in_threadpool(save, video, video_dir(folder, run) / f"c{k}.mp4")
            run.update(write_session(folder, run))
    except ValueError as exc:
        shutil.rmtree(folder)
        raise HTTPException(400, str(exc)) from None
    write_meta(folder, id=folder.name, **run, created=f"{datetime.now():%Y-%m-%d %H:%M}",
               **({"status": RECORDING, "started": time.time()} if record else {"status": QUEUED}))
    if not record:
        jobs.put((detect_people, folder))
    return RedirectResponse(f"/runs/{folder.name}", status_code=303)


@app.post("/runs/{run_id}/stop")
async def stop(run_id: str):
    folder = existing_folder(RUNS, run_id)
    if run_id not in recordings:
        raise HTTPException(409, "This run is not recording.")
    await run_in_threadpool(finish_recording, folder, recordings.pop(run_id))
    return RedirectResponse(f"/runs/{run_id}", status_code=303)


def detections(folder):
    """The person boxes found in camera 1's first frame, numbered like the preview image, and which of them walks."""
    return json.loads(next((folder / "output" / "skeleton").glob("*_bboxes.json")).read_text())


def screening(run):
    """The participant's screening, scored as the report scored its patients: each input is its median over the
    participant's rounds of that day that measured it, and enough inputs must have a value. A TUG round is scored from
    the day's TUG rounds; a Go or Back round from the day's Go and Back rounds, which give only the three walking
    inputs (the model fills in the others with its training medians). None when the classifier isn't installed."""
    if not SCREENING:
        return None
    model, card = SCREENING
    tug = run["round_type"] == "tug"
    rounds = [r["screening_features"] for r in list_items(RUNS) if r["status"] == DONE and r.get("screening_features")
              and (r["p_no"], r["day"], r["month"], r["round_type"] == "tug") == (run["p_no"], run["day"], run["month"], tug)]
    values = [[r[f] for r in rounds if np.isfinite(r.get(f, np.nan))] for f in model["features"]]
    result = {"rounds": len(rounds), "kind": "TUG" if tug else "Go and Back", "name": card["name"],
              "status": card["status"], "source": model["feature_source"] + ("" if tug else ", walking only")}
    if sum(len(v) > 0 for v in values) >= model["min_features"]:
        p_impaired, p_classes = screening_model.predict(model, [np.median(v) if v else np.nan for v in values])
        classes = dict(zip(model["three_class"]["classes"], p_classes[0]))
        result.update(p_impaired=p_impaired[0], classes=classes, likely=max(classes, key=classes.get))
    return result


@app.get("/runs/{run_id}")
def run_page(request: Request, run_id: str):
    folder = existing_folder(RUNS, run_id)
    meta = read_meta(folder)
    skeleton = folder / "output" / "skeleton"
    context = {"run": meta, "round_types": ROUND_TYPES, "log": read_log(folder), "active": is_active(meta)}
    if meta["status"] == RECORDING:
        context["recorded"] = [recorded(folder, k) for k in range(1, meta["cameras"] + 1)]
        context["elapsed"] = int(time.time() - meta["started"])
    if not is_active(meta) and next(skeleton.glob("*_bboxes.json"), None):  # to pick the person, or another one
        context["preview"] = file_url(next(skeleton.glob("*_frame0_preview.jpg")))
        context["detected"] = detections(folder)
    if meta["status"] == DONE:
        with open(folder / "output" / "gait_parameters.csv") as f:
            row = next(csv.DictReader(f))
        context["results"] = [(name, float(row[f"Left_{name}"]), float(row[f"Right_{name}"]), unit)
                              for name, unit in PARAMETERS]
        context["skeleton_csv"] = file_url(next(skeleton.glob("*.csv")))
        context["gait_csv"] = file_url(folder / "output" / "gait_parameters.csv")
        context["screening"] = screening(meta)
    return templates.TemplateResponse(request, "run.html", context)


@app.post("/runs/{run_id}/person")
async def choose_person(request: Request, run_id: str):
    folder = existing_folder(RUNS, run_id)
    if is_active(read_meta(folder)) or not next((folder / "output" / "skeleton").glob("*_bboxes.json"), None):
        raise HTTPException(409, "This run has no detected people to choose from right now.")
    person = form_int(await request.form(), "person", 0, len(detections(folder)["bboxes"]) - 1, "Person")
    write_meta(folder, status=QUEUED, person=person, auto_pick=False)
    jobs.put((predict, folder, person))
    return RedirectResponse(f"/runs/{run_id}", status_code=303)
