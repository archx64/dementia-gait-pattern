import json
import os

from fastapi import APIRouter, Form, Request
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse

from app import jobs
from app import pipeline_paths as pp
from app.config import JOB_LOGS_DIR, WORKSPACE_DIR
from app.db import CaptureSession, Job, SessionLocal
from app.routes.pose import _hit_test
from app.templating import templates

router = APIRouter()


@router.post("/sessions/{session_id}/rounds/{round}/trim/preview")
def start_trim_preview(session_id: int, round: int):
    """Reuses the "pose_preview" job type as-is (same frame0+bboxes output,
    same person-selection need) -- only the post-selection redirect differs
    from the pose-estimation flow, so see select_person below instead of
    duplicating this job type."""
    db = SessionLocal()
    try:
        cs = db.get(CaptureSession, session_id)
        job = Job(capture_session_id=cs.id, job_type="pose_preview", round=round)
        db.add(job)
        db.commit()
        db.refresh(job)
        jobs.enqueue(job.id)
        return RedirectResponse(
            f"/jobs/{job.id}?next=/sessions/{cs.id}/rounds/{round}/trim/select", status_code=303
        )
    finally:
        db.close()


@router.get("/sessions/{session_id}/rounds/{round}/trim/select")
def select_person_page(request: Request, session_id: int, round: int):
    db = SessionLocal()
    try:
        cs = db.get(CaptureSession, session_id)
        return templates.TemplateResponse(
            request, "trim_select_person.html", {"session": cs, "round": round}
        )
    finally:
        db.close()


@router.post("/sessions/{session_id}/rounds/{round}/trim/detect")
def start_trim_detect(session_id: int, round: int, click_x: int = Form(...), click_y: int = Form(...)):
    db = SessionLocal()
    try:
        cs = db.get(CaptureSession, session_id)
        _, preview_json = pp.preview_paths(
            cs.output_dir, cs.day, cs.month, cs.subject_name, cs.p_no, round
        )
        with open(os.path.join(WORKSPACE_DIR, preview_json)) as f:
            bboxes = json.load(f)["bboxes"]
        target_idx = _hit_test(bboxes, click_x, click_y)

        job = Job(
            capture_session_id=cs.id, job_type="tug_trim_preview", round=round,
            target_person_idx=target_idx,
        )
        db.add(job)
        db.commit()
        db.refresh(job)
        jobs.enqueue(job.id)
        return RedirectResponse(
            f"/jobs/{job.id}?next=/sessions/{cs.id}/rounds/{round}/trim/review", status_code=303
        )
    finally:
        db.close()


@router.get("/sessions/{session_id}/rounds/{round}/trim/preview_image")
def trim_preview_image(session_id: int, round: int):
    db = SessionLocal()
    try:
        cs = db.get(CaptureSession, session_id)
        plot_jpg, _ = pp.trim_preview_paths(
            cs.output_dir, cs.day, cs.month, cs.subject_name, cs.p_no, round
        )
        path = os.path.join(WORKSPACE_DIR, plot_jpg)
        if not os.path.exists(path):
            return HTMLResponse("Preview not ready", status_code=404)
        return FileResponse(path)
    finally:
        db.close()


@router.get("/sessions/{session_id}/rounds/{round}/trim/review")
def trim_review_page(request: Request, session_id: int, round: int):
    db = SessionLocal()
    try:
        cs = db.get(CaptureSession, session_id)
        _, cuts_json = pp.trim_preview_paths(
            cs.output_dir, cs.day, cs.month, cs.subject_name, cs.p_no, round
        )
        cuts_path = os.path.join(WORKSPACE_DIR, cuts_json)
        if not os.path.exists(cuts_path):
            return HTMLResponse("Cut-point detection not ready", status_code=404)
        with open(cuts_path) as f:
            cuts = json.load(f)
        return templates.TemplateResponse(
            request, "trim_review.html", {"session": cs, "round": round, "cuts": cuts}
        )
    finally:
        db.close()


@router.post("/sessions/{session_id}/rounds/{round}/trim/confirm")
def confirm_trim(
    session_id: int, round: int,
    walk_start: int = Form(...), turn: int = Form(...), walk_end: int = Form(...),
):
    db = SessionLocal()
    try:
        cs = db.get(CaptureSession, session_id)
        job = Job(capture_session_id=cs.id, job_type="tug_trim", round=round)
        db.add(job)
        db.commit()
        db.refresh(job)

        # Written here (before enqueueing) so app/jobs.py's _run_job can
        # read it once the job actually starts -- same log-file-sibling-JSON
        # pattern as pose_preview's bboxes.json, see app/jobs.py's PRESET_CUTS
        # handling.
        cuts_path = os.path.join(JOB_LOGS_DIR, f"job_{job.id}_cuts.json")
        with open(cuts_path, "w") as f:
            json.dump({"walk_start": walk_start, "turn": turn, "walk_end": walk_end}, f)

        jobs.enqueue(job.id)
        return RedirectResponse(f"/jobs/{job.id}?next=/sessions/{cs.id}", status_code=303)
    finally:
        db.close()
