"""
Single-worker job queue that runs pipeline stages as fresh subprocesses.

Jobs run strictly one at a time. This sidesteps two real hazards documented
in src/utils_floor_align.py: (1) config/session.yaml is read at *import
time*, so two jobs for different sessions can never safely run concurrently
against the same workspace; (2) both calibrate_multiview.py and
pose_estimation.py can call exit()/sys.exit() on failure, which is fine for a
short-lived subprocess but would kill a long-lived worker if these modules
were ever imported in-process instead.
"""
import asyncio
import datetime
import glob
import json
import os

import yaml

from app import pipeline_paths as pp
from app.config import JOB_LOGS_DIR, REPO_ROOT, SESSION_YAML_PATH, WORKSPACE_DIR
from app.db import Job, SessionLocal

MODULE_FOR_JOB_TYPE = {
    "calibration": "src.calibrate_multiview",
    "pose_preview": "src.pose_estimation",
    "pose_estimation": "src.pose_estimation",
    "tug_trim_preview": "src.video_autotrim",
    "tug_trim": "src.video_autotrim",
}

_queue = asyncio.Queue()


def enqueue(job_id: int):
    _queue.put_nowait(job_id)


def _write_session_yaml(cs, round_, variant=None):
    cfg = {
        # None/"tug" keeps today's plain subject_name/input_dir -- only a
        # _tug session's "go"/"back" variant redirects to the sibling clip
        # and a suffixed subject_name, so their output never collides with
        # the session's own (unsuffixed) tug output.
        "subject_name": pp.variant_subject_name(cs.subject_name, variant),
        "day": cs.day,
        "month": cs.month,
        "p_no": cs.p_no,
        # utils_floor_align.py requires "round" to be present even for
        # calibration jobs (which don't otherwise use it -- CALIBRATION_FILE
        # and IMAGES_DIR don't depend on round), so calibration jobs pass
        # round_=1 as a harmless placeholder.
        "round": round_,
        "camera_count": cs.camera_count,
        "input_dir": pp.variant_input_dir(cs.input_dir, variant),
        "output_dir": cs.output_dir,
        "alignment_method": cs.alignment_method,
    }
    with open(SESSION_YAML_PATH, "w") as f:
        yaml.dump(cfg, f)


def _expected_output_exists(job, cs) -> bool:
    if job.job_type == "calibration":
        pattern = pp.calibration_file_glob(cs.input_dir, cs.camera_count, cs.day, cs.month)
        return bool(glob.glob(os.path.join(WORKSPACE_DIR, pattern)))
    if job.job_type == "pose_estimation":
        subject = pp.variant_subject_name(cs.subject_name, job.variant)
        path = pp.skeleton_csv_path(cs.output_dir, cs.day, cs.month, subject, cs.p_no, job.round)
        return os.path.exists(os.path.join(WORKSPACE_DIR, path))
    if job.job_type == "tug_trim":
        go_dir = pp.sibling_input_dir(cs.input_dir, "_go")
        back_dir = pp.sibling_input_dir(cs.input_dir, "_back")
        return all(
            os.path.exists(
                os.path.join(WORKSPACE_DIR, pp.video_path(d, cs.day, cs.month, cs.p_no, job.round, cam))
            )
            for d in (go_dir, back_dir)
            for cam in range(1, cs.camera_count + 1)
        )
    # pose_preview's and tug_trim_preview's output is checked directly by
    # their respective review routes.
    return True


async def _run_job(job_id: int):
    db = SessionLocal()
    job = None
    try:
        job = db.get(Job, job_id)
        cs = job.capture_session
        job.status = "running"
        job.started_at = datetime.datetime.utcnow()
        db.commit()

        _write_session_yaml(cs, job.round if job.round is not None else 1, job.variant)

        env = os.environ.copy()
        env["PYTHONPATH"] = REPO_ROOT
        env["HEADLESS"] = "1"
        env["SESSION_YAML_PATH"] = SESSION_YAML_PATH
        if job.job_type in ("pose_preview", "tug_trim_preview"):
            env["PREVIEW_ONLY"] = "1"
        if job.job_type in ("pose_estimation", "tug_trim_preview") and job.target_person_idx is not None:
            env["PRESET_TARGET_IDX"] = str(job.target_person_idx)
        if job.job_type == "tug_trim":
            # Written by app/routes/trim.py's confirm route right after
            # creating this job -- the (possibly user-adjusted) cut points
            # from the review step, same log-file-sibling-JSON pattern as
            # pose_preview's bboxes.json.
            cuts_path = os.path.join(JOB_LOGS_DIR, f"job_{job_id}_cuts.json")
            if os.path.exists(cuts_path):
                with open(cuts_path) as f:
                    c = json.load(f)
                env["PRESET_CUTS"] = f"{c['walk_start']},{c['turn']},{c['walk_end']}"

        log_path = os.path.join(JOB_LOGS_DIR, f"job_{job_id}.log")
        job.log_path = log_path
        db.commit()

        module = MODULE_FOR_JOB_TYPE[job.job_type]
        with open(log_path, "w") as logf:
            proc = await asyncio.create_subprocess_exec(
                "python", "-m", module,
                cwd=WORKSPACE_DIR, env=env,
                stdout=logf, stderr=asyncio.subprocess.STDOUT,
            )
            returncode = await proc.wait()

        success = returncode == 0 and _expected_output_exists(job, cs)
        job.status = "succeeded" if success else "failed"
        if not success:
            job.error_message = f"exit code {returncode}; see job log"
        job.finished_at = datetime.datetime.utcnow()
        db.commit()
    except Exception as exc:
        if job is not None:
            job.status = "failed"
            job.error_message = str(exc)
            job.finished_at = datetime.datetime.utcnow()
            db.commit()
    finally:
        db.close()


async def worker_loop():
    while True:
        job_id = await _queue.get()
        try:
            await _run_job(job_id)
        except Exception:
            pass  # _run_job already records failures; never let the worker die
        finally:
            _queue.task_done()
