"""
The gait speed test of package/gait_speed.py as a web page, preconfigured for one site. The doctor presses START as
the participant sets off and STOP at the finish: the page shows the time at once, then the walking speed, step length,
step width and cadence that the gait model (v5) predicts from the cameras' recording of the walk. Recording,
synchronization and analysis are the web app's (webapp/main.py), with the person walking picked automatically.

The screen and buttons can also be package/gait_speed.py on a Raspberry Pi, which sends its START, STOP and CANCEL
here (/trial) and gets each test's gait parameters back.

The cameras and their calibration come from package/config.yaml, not from the page. Start it in the openmmlab
environment, then open http://<this computer>:8000:

    python package/app.py
"""
import asyncio
import csv
import json
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from contextlib import asynccontextmanager
from datetime import date, datetime
from itertools import islice
from pathlib import Path

import uvicorn
import yaml
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # the repo root, for webapp/ when run as a script
from webapp.main import (DONE, FAILED, RECORDING, finish_recording, is_active, jobs, new_folder, read_meta,
                         start_recording, stop_recording, worker, write_meta)

HERE = Path(__file__).resolve().parent
CONFIG = yaml.safe_load((HERE / "config.yaml").read_text())
CALIBRATION = HERE / CONFIG["calibration_file"]  # a relative path is from this folder
if not CALIBRATION.is_file():
    raise SystemExit(f"Calibration file not found: {CALIBRATION} (set calibration_file in {HERE / 'config.yaml'})")
if CONFIG["laps"] not in (1, 2):
    raise SystemExit(f"laps must be 1 (one way) or 2 (there and back), not {CONFIG['laps']!r} "
                     f"(in {HERE / 'config.yaml'})")
TESTS = HERE / "data"  # one folder per test: its recording, analysis and results
TESTS.mkdir(exist_ok=True)

DISTANCE_M = CONFIG["walkway_m"] * CONFIG["laps"]  # total walking distance, for the protocol in the header
PROTOCOL = (f"static start {CONFIG['walkway_m']:g} m out-and-back ({DISTANCE_M:g} m)" if CONFIG["laps"] == 2
            else f"static start {DISTANCE_M:g} m")
MIN_TIME_S = 1.0    # a STOP sooner than this is a mistaken press: ignored (timing continues)
MAX_TIME_S = 120.0  # the test is cancelled automatically after this
HISTORY_ROWS = 10   # number of past tests shown on screen
EXTRA = [("Stride Length", "Stride", "m"), ("Double Support", "Double support", "s")]  # more of the gait model's
                                                                                     # parameters, below the boxes

# what the page's status line and big numbers show, the same on every screen that has the page open
screen = {"status": "ready", "message": "Press START button to begin test", "warn": False, "test": None}
test = None        # the test being recorded: its folder, number, recorders, start time and timeout
connecting = None  # a START connecting to the cameras, as a task: a CANCEL meanwhile waits for it
offline = None     # the cameras that did not answer the last check (None: not checked yet)


def show(status, message, warn=False, shown=None):
    screen.update(status=status, message=message, warn=warn, test=shown)


def side_mean(values, name):
    return (float(values[f"Left_{name}"]) + float(values[f"Right_{name}"])) / 2


def row(meta):
    """One test for the page: the stopwatch's time, and the gait model's parameters once the analysis is done."""
    result = {"no": meta["test_no"], "time": meta["created"], "duration": meta["elapsed_s"], "speed": None,
              "analysis": meta["status"]}
    if meta["status"] == DONE:
        with open(TESTS / meta["id"] / "output" / "gait_parameters.csv") as f:
            values = next(csv.DictReader(f))
        cadence = side_mean(values, "Cadence")
        result.update(speed=side_mean(values, "Walking Speed"), step_length=side_mean(values, "Step Length"),
                      step_width=side_mean(values, "Step Width"),
                      cadence=cadence, steps=round(cadence * meta["elapsed_s"] / 60),  # the model gives no count
                      extra=[(label, round(side_mean(values, name), 2), unit) for name, label, unit in EXTRA])
    return result


def history():
    """The latest stopped tests, newest first."""
    metas = (read_meta(f) for f in sorted(TESTS.iterdir(), reverse=True) if (f / "meta.json").exists())
    return [row(meta) for meta in islice((m for m in metas if "elapsed_s" in m), HISTORY_ROWS)]


def answers(url):
    try:
        return subprocess.run(["ffprobe", "-v", "error", "-rtsp_transport", "tcp", url], stdin=subprocess.DEVNULL,
                              capture_output=True, timeout=10).returncode == 0
    except subprocess.TimeoutExpired:
        return False


def watch_cameras():
    """Check every 15 s between tests that every camera answers, for the status in the page's header."""
    global offline
    while True:
        if screen["status"] in ("ready", "done"):
            offline = [k for k, url in enumerate(CONFIG["cameras"], 1) if not answers(url)]
        time.sleep(15)


@asynccontextmanager
async def lifespan(app):
    for folder in TESTS.iterdir():
        if (folder / "meta.json").exists() and is_active(read_meta(folder)):
            write_meta(folder, status=FAILED)  # its recording or analysis was lost with the previous server process
    threading.Thread(target=worker, daemon=True).start()
    threading.Thread(target=watch_cameras, daemon=True).start()
    yield
    if test:  # else its ffmpeg processes would outlive the server
        stop_recording(test["recorders"])


app = FastAPI(title="Gait Speed Test", lifespan=lifespan)


@app.get("/")
def page():
    return FileResponse(HERE / "index.html")


@app.get("/state")
def state():
    return {**screen, "protocol": PROTOCOL, "offline": offline, "history": history(),
            "elapsed": time.monotonic() - test["started"] if test else None}


@app.post("/start")
async def start():
    await begin()
    return state()


def begin(**pi):
    """START: the test's folder, and its recording starting in the background. A START from the Pi carries the
    trial_key and reply_to its results go back with."""
    global connecting
    if screen["status"] in ("connecting", "testing"):
        raise HTTPException(409, "A test is already running.")
    no = max((read_meta(f)["test_no"] for f in TESTS.iterdir() if (f / "meta.json").exists()), default=0) + 1
    show("connecting", "Connecting to the cameras - the participant waits for TESTING")
    folder = new_folder(TESTS)
    today = date.today()
    write_meta(folder, id=folder.name, test_no=no, created=f"{datetime.now():%Y-%m-%d %H:%M:%S}", status=RECORDING,
               # the run that webapp.main's pipeline expects, with the person walking picked automatically
               name="", p_no=no, round=1, day=today.day, month=today.month, round_type="go",
               cameras=len(CONFIG["cameras"]), calibration_file=str(CALIBRATION), image_size=CONFIG["calibration_size"],
               auto_pick=True, body_models=False, **pi)
    connecting = asyncio.create_task(record(folder, no))
    return connecting


async def record(folder, no):
    global test
    try:
        recorders = await run_in_threadpool(start_recording, folder, CONFIG["cameras"])
    except ValueError as exc:  # cameras that do not answer: their numbers on the page, ffmpeg's reasons in the log
        print(f"START failed: {exc}", flush=True)
        shutil.rmtree(folder)
        cameras = ", ".join(re.findall(r"Camera (\d+):", str(exc)))
        show("ready", f"No video from camera {cameras} - check the cameras, then press START again", warn=True)
        return
    test = {"folder": folder, "no": no, "recorders": recorders, "started": time.monotonic(),
            "timeout": asyncio.create_task(time_out(folder))}
    show("testing", f"ครั้งที่ {no} · กำลังจับเวลา  (CANCEL / Esc = ยกเลิก)")


@app.post("/stop")
async def stop():
    return await stop_test()


async def stop_test(elapsed=None):
    """STOP, timed by the Pi's own stopwatch when the Pi sent it, else from the recording's start."""
    global test
    if screen["status"] != "testing":
        raise HTTPException(409, "No test is running.")
    if elapsed is None:
        elapsed = time.monotonic() - test["started"]
    if elapsed < MIN_TIME_S:  # probably a mistaken press
        show("testing", f"STOP ignored (< {MIN_TIME_S:.1f} s) - still measuring", warn=True)
        return state()
    stopped, test = test, None
    write_meta(stopped["folder"], elapsed_s=round(elapsed, 3))
    show("done", f"ครั้งที่ {stopped['no']} · กด START เพื่อเริ่มรอบใหม่", shown=stopped["no"])
    await run_in_threadpool(finish_recording, stopped["folder"], stopped["recorders"])
    jobs.put((report_results, stopped["folder"]))  # runs once the analysis finish_recording queued is over
    return state()


@app.post("/cancel")
async def cancel():
    if screen["status"] == "connecting":
        await connecting  # then cancel the test, once its recording has started
    if screen["status"] != "testing":
        raise HTTPException(409, "No test is running.")
    await cancel_test("Test cancelled")
    return state()


@app.post("/trial")
async def trial(request: Request):
    """The messages of package/gait_speed.py, the screen and buttons on the Pi: its START, STOP and CANCEL work like
    the page's; "hello" is its check that this computer is online."""
    message = await request.json()
    if message["event"] == "start":
        begin(trial_key=message["trial_key"], reply_to=message["reply_to"])  # not awaited: the Pi times on its own
    elif message["event"] == "stop":
        await stop_test(message["elapsed_s"])
    elif message["event"] == "cancel":
        await cancel()
    return {"ok": True}


def report_results(folder):
    """A test's gait parameters in the terminal and, for a Pi's test, posted to it in the form gait_speed.py's
    ResultHandler reads; a failed analysis sends none, and its boxes show "--"."""
    meta = read_meta(folder)
    test_no = f"Test {meta['test_no']} ({folder.name})"
    message = {"trial_key": meta.get("trial_key")}
    if meta["status"] == DONE:
        gait = row(meta)
        print(f"{test_no}: walking speed {gait['speed']:.2f} m/s, step length {gait['step_length']:.2f} m, "
              f"step width {gait['step_width']:.2f} m, cadence {gait['cadence']:.1f} steps/min, {gait['steps']} steps, "
              + ", ".join(f"{label} {value} {unit}" for label, value, unit in gait["extra"]), flush=True)
        message.update({key: gait[key] for key in ("speed", "step_length", "step_width", "cadence", "steps")},
                       metrics=[{"label": label, "value": value, "unit": unit} for label, value, unit in gait["extra"]])
    if "reply_to" not in meta:  # started from the page
        return
    request = urllib.request.Request(meta["reply_to"], data=json.dumps(message).encode(),
                                     headers={"Content-Type": "application/json"})
    try:
        urllib.request.urlopen(request, timeout=5).close()
        print(f"{test_no}: {'results' if meta['status'] == DONE else 'no results'} sent to the Pi at "
              f"{meta['reply_to']}", flush=True)
    except OSError as exc:  # the Pi is off or unreachable; it shows "--" once it stops waiting
        print(f"{test_no}: results not delivered to {meta['reply_to']}: {exc}", flush=True)


async def cancel_test(reason):
    """End the test without a result, deleting its recording."""
    global test
    cancelled, test = test, None
    show("ready", f"{reason} - press START to begin again", warn=True)
    await run_in_threadpool(stop_recording, cancelled["recorders"])
    shutil.rmtree(cancelled["folder"])


async def time_out(folder):
    await asyncio.sleep(MAX_TIME_S)
    if test and test["folder"] == folder:
        await cancel_test(f"Timeout (> {MAX_TIME_S:.0f} s)")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
