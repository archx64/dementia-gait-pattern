import glob
import os
import shutil

from fastapi import APIRouter, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse

from app import pipeline_paths as pp
from app.config import WORKSPACE_DIR
from app.db import CaptureSession, GaitModel, Job, SessionLocal
from app.templating import templates

router = APIRouter()

MAX_CAMERAS = 4


@router.get("/")
def list_sessions(request: Request):
    db = SessionLocal()
    try:
        capture_sessions = db.query(CaptureSession).order_by(CaptureSession.created_at.desc()).all()
        return templates.TemplateResponse(
            request, "sessions_list.html", {"sessions": capture_sessions}
        )
    finally:
        db.close()


@router.get("/sessions/new")
def new_session_form(request: Request):
    return templates.TemplateResponse(request, "session_new.html", {})


@router.post("/sessions/new")
def create_session(
    subject_name: str = Form(...),
    day: int = Form(...),
    month: int = Form(...),
    p_no: int = Form(...),
    camera_count: int = Form(2),
    input_dir: str = Form(...),
    output_dir: str = Form(...),
    alignment_method: str = Form("pca"),
):
    camera_count = max(1, min(camera_count, MAX_CAMERAS))
    db = SessionLocal()
    try:
        cs = CaptureSession(
            subject_name=subject_name, day=day, month=month, p_no=p_no,
            camera_count=camera_count,
            input_dir=input_dir, output_dir=output_dir, alignment_method=alignment_method,
        )
        db.add(cs)
        db.commit()
        db.refresh(cs)

        # Pre-create the per-camera ChArUco image directories (calibration is
        # shared across the whole session, not per round -- video directories
        # are created lazily per round in upload_round_videos below).
        for cam_index in range(1, cs.camera_count + 1):
            os.makedirs(
                os.path.join(WORKSPACE_DIR, pp.camera_image_dir(cs.camera_count, cs.day, cs.month, cam_index)),
                exist_ok=True,
            )
        return RedirectResponse(f"/sessions/{cs.id}/upload", status_code=303)
    finally:
        db.close()


def _save_upload(upload_file, dest_path):
    with open(dest_path, "wb") as out:
        shutil.copyfileobj(upload_file.file, out)


@router.get("/sessions/{session_id}/upload")
def upload_calibration_images_form(request: Request, session_id: int):
    db = SessionLocal()
    try:
        cs = db.get(CaptureSession, session_id)
        return templates.TemplateResponse(
            request, "session_upload.html",
            {"session": cs, "camera_range": range(1, cs.camera_count + 1)},
        )
    finally:
        db.close()


@router.post("/sessions/{session_id}/upload")
async def upload_calibration_images(request: Request, session_id: int):
    """ChArUco calibration images (+ optional floor.jpg) -- shared across
    every round of this session, so this is a session-level upload, not a
    per-round one (contrast with upload_round_videos below)."""
    db = SessionLocal()
    try:
        cs = db.get(CaptureSession, session_id)
        form = await request.form()

        for cam_index in range(1, cs.camera_count + 1):
            img_dir = os.path.join(
                WORKSPACE_DIR, pp.camera_image_dir(cs.camera_count, cs.day, cs.month, cam_index)
            )
            os.makedirs(img_dir, exist_ok=True)
            for uf in form.getlist(f"cam{cam_index}_images"):
                if getattr(uf, "filename", ""):
                    _save_upload(uf, os.path.join(img_dir, uf.filename))

            if cam_index == 1:
                floor = form.get("floor_image")
                if floor is not None and getattr(floor, "filename", ""):
                    _save_upload(floor, os.path.join(img_dir, "floor.jpg"))

        return RedirectResponse(f"/sessions/{cs.id}", status_code=303)
    finally:
        db.close()


@router.post("/sessions/{session_id}/upload_calibration_file")
async def upload_calibration_file(session_id: int, calibration_npz: UploadFile = File(...)):
    """Alternative to Upload calibration images + Run Calibration -- drops
    an already-computed .npz straight into this session's calibration path
    (e.g. one computed for another session sharing the same camera rig, the
    way synchronized_meeting/_go/_back/_tug already all share one copy)."""
    db = SessionLocal()
    try:
        cs = db.get(CaptureSession, session_id)
        dest = os.path.join(
            WORKSPACE_DIR,
            pp.calibration_file_path(cs.input_dir, cs.camera_count, cs.day, cs.month),
        )
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with open(dest, "wb") as out:
            out.write(await calibration_npz.read())
        return RedirectResponse(f"/sessions/{cs.id}", status_code=303)
    finally:
        db.close()


@router.get("/sessions/{session_id}/rounds/{round}/upload")
def round_upload_form(request: Request, session_id: int, round: int):
    db = SessionLocal()
    try:
        cs = db.get(CaptureSession, session_id)
        return templates.TemplateResponse(
            request, "round_upload.html",
            {"session": cs, "round": round, "camera_range": range(1, cs.camera_count + 1)},
        )
    finally:
        db.close()


@router.post("/sessions/{session_id}/rounds/{round}/upload")
async def upload_round_videos(request: Request, session_id: int, round: int):
    db = SessionLocal()
    try:
        cs = db.get(CaptureSession, session_id)
        form = await request.form()

        vid_dir = os.path.join(WORKSPACE_DIR, pp.video_dir(cs.input_dir, cs.day, cs.month, cs.p_no, round))
        os.makedirs(vid_dir, exist_ok=True)
        for cam_index in range(1, cs.camera_count + 1):
            video = form.get(f"cam{cam_index}_video")
            if video is not None and getattr(video, "filename", ""):
                _save_upload(video, os.path.join(vid_dir, f"c{cam_index}.mp4"))

        return RedirectResponse(f"/sessions/{cs.id}", status_code=303)
    finally:
        db.close()


def _round_status(db, cs, round_):
    # All cameras' videos need to be present, not just cam1 -- this also
    # picks up pre-existing videos (e.g. already copied onto disk outside
    # the app, matching the same day/p_no/round/camera naming convention),
    # not just ones uploaded through the browser.
    video_uploaded = all(
        os.path.exists(
            os.path.join(WORKSPACE_DIR, pp.video_path(cs.input_dir, cs.day, cs.month, cs.p_no, round_, cam))
        )
        for cam in range(1, cs.camera_count + 1)
    )
    def _pose_done(variant):
        return (
            db.query(Job)
            .filter(
                Job.capture_session_id == cs.id, Job.job_type == "pose_estimation",
                Job.round == round_, Job.variant == variant, Job.status == "succeeded",
            )
            .order_by(Job.finished_at.desc())
            .first()
            is not None
        )

    trim_job = (
        db.query(Job)
        .filter(
            Job.capture_session_id == cs.id, Job.job_type == "tug_trim",
            Job.round == round_, Job.status == "succeeded",
        )
        .order_by(Job.finished_at.desc())
        .first()
    )
    is_tug = cs.input_dir.endswith("_tug")
    result = {
        "round": round_,
        "video_uploaded": video_uploaded,
        # The session's own clip -- for a _tug session this is pose
        # estimation on the raw, untrimmed clip; for every other session
        # it's the only pose-estimation result there is.
        "pose_done": _pose_done(None),
        "trim_done": trim_job is not None,
        "is_tug": is_tug,
    }
    if is_tug:
        # A _tug session can run pose estimation three ways per round (see
        # app/pipeline_paths.py's POSE_VARIANTS) -- these are only
        # meaningful (and only shown in the UI) for _tug sessions.
        for variant in pp.POSE_VARIANTS:
            result[f"pose_done_{variant}"] = _pose_done(variant)
    return result


def _discover_rounds(db, cs, max_scan=200):
    """Round numbers to show: every round with any evidence on disk (a
    video file) or in the job history, plus always one empty slot right
    after the last one -- so the rounds list grows on its own as videos
    get uploaded, instead of being capped by a pre-declared round count.
    A brand new session with nothing uploaded yet shows just round 1."""
    rounds = []
    r = 1
    while r <= max_scan:
        status = _round_status(db, cs, r)
        has_job = (
            db.query(Job)
            .filter(Job.capture_session_id == cs.id, Job.round == r)
            .first()
            is not None
        )
        rounds.append(status)
        if not status["video_uploaded"] and not has_job:
            break
        r += 1
    return rounds


def _last_round_with_evidence(db, cs, max_scan=200):
    """Highest round number that has a video or a non-calibration job --
    calibration jobs are stored with round=1 as a harmless placeholder (see
    app/jobs.py's _write_session_yaml) and aren't tied to any real round's
    identity, so they're excluded here and from every round delete/shift
    below."""
    last = 0
    for r in range(1, max_scan + 1):
        status = _round_status(db, cs, r)
        has_job = (
            db.query(Job)
            .filter(Job.capture_session_id == cs.id, Job.round == r, Job.job_type != "calibration")
            .first()
            is not None
        )
        if status["video_uploaded"] or has_job:
            last = r
        else:
            break
    return last


def _round_artifact_paths(cs, round_):
    """Every on-disk path tied to one round number, for delete/rename. For a
    _tug session this covers all of its pose-estimation variants (its own
    raw clip plus "go"/"back" -- see app/pipeline_paths.py's POSE_VARIANTS):
    the trimmed sibling clips and their pose/gait output live under
    completely separate top-level directories (variant_input_dir/
    variant_subject_name), not just extra files next to the tug session's
    own output, so a plain single-variant path list would leave them behind
    on delete/renumber."""
    is_tug = cs.input_dir.endswith("_tug")
    variants = (None,) + pp.POSE_VARIANTS if is_tug else (None,)

    video_dirs = []
    files = []
    for variant in variants:
        input_dir = pp.variant_input_dir(cs.input_dir, variant)
        subject = pp.variant_subject_name(cs.subject_name, variant)
        video_dirs.append(
            os.path.join(WORKSPACE_DIR, pp.video_dir(input_dir, cs.day, cs.month, cs.p_no, round_))
        )
        skeleton_csv = os.path.join(
            WORKSPACE_DIR,
            pp.skeleton_csv_path(cs.output_dir, cs.day, cs.month, subject, cs.p_no, round_),
        )
        preview_jpg, preview_json = (
            os.path.join(WORKSPACE_DIR, p)
            for p in pp.preview_paths(cs.output_dir, cs.day, cs.month, subject, cs.p_no, round_)
        )
        gait_csv = os.path.join(
            WORKSPACE_DIR,
            pp.gait_csv_path(cs.output_dir, cs.day, cs.month, subject, cs.p_no, round_),
        )
        files.extend([skeleton_csv, preview_jpg, preview_json, gait_csv])

    if is_tug:
        # The tug session's own trim-detection plot + candidate cuts JSON,
        # independent of any pose variant.
        trim_jpg, trim_json = (
            os.path.join(WORKSPACE_DIR, p)
            for p in pp.trim_preview_paths(cs.output_dir, cs.day, cs.month, cs.subject_name, cs.p_no, round_)
        )
        files.extend([trim_jpg, trim_json])

    return {"video_dirs": video_dirs, "files": files}


def _delete_round_artifacts(cs, round_):
    paths = _round_artifact_paths(cs, round_)
    for video_dir in paths["video_dirs"]:
        if os.path.isdir(video_dir):
            shutil.rmtree(video_dir)
    for f in paths["files"]:
        if os.path.exists(f):
            os.remove(f)


def _rename_round_artifacts(cs, src_round, dst_round):
    """Move everything tied to src_round down to dst_round. Callers process
    rounds in ascending order so each destination slot is already empty by
    the time it's used -- no temp names needed."""
    src = _round_artifact_paths(cs, src_round)
    dst = _round_artifact_paths(cs, dst_round)
    for s_dir, d_dir in zip(src["video_dirs"], dst["video_dirs"]):
        if os.path.isdir(s_dir):
            os.makedirs(os.path.dirname(d_dir), exist_ok=True)
            shutil.move(s_dir, d_dir)
    for s, d in zip(src["files"], dst["files"]):
        if os.path.exists(s):
            os.makedirs(os.path.dirname(d), exist_ok=True)
            shutil.move(s, d)


@router.post("/sessions/{session_id}/rounds/{round}/delete")
def delete_round(session_id: int, round: int):
    """Deletes this round's videos/skeleton/gait outputs and job history,
    then shifts every later round down by one to close the gap (round+1
    becomes round, round+2 becomes round+1, etc.) -- round numbers are
    derived purely from what's on disk (see _discover_rounds), so closing
    the gap on disk/DB is what makes the round numbering stay contiguous."""
    db = SessionLocal()
    try:
        cs = db.get(CaptureSession, session_id)
        last = _last_round_with_evidence(db, cs)

        _delete_round_artifacts(cs, round)
        db.query(Job).filter(
            Job.capture_session_id == cs.id, Job.round == round, Job.job_type != "calibration"
        ).delete()
        db.commit()

        for r in range(round + 1, last + 1):
            _rename_round_artifacts(cs, r, r - 1)
            db.query(Job).filter(
                Job.capture_session_id == cs.id, Job.round == r, Job.job_type != "calibration"
            ).update({"round": r - 1})
            db.commit()

        return RedirectResponse(f"/sessions/{cs.id}", status_code=303)
    finally:
        db.close()


@router.get("/sessions/{session_id}")
def session_detail(request: Request, session_id: int):
    db = SessionLocal()
    try:
        cs = db.get(CaptureSession, session_id)
        session_jobs = (
            db.query(Job)
            .filter(Job.capture_session_id == session_id)
            .order_by(Job.created_at.desc())
            .all()
        )
        gait_models = db.query(GaitModel).order_by(GaitModel.uploaded_at.desc()).all()
        # Checked on disk, not just the job history -- a calibration .npz
        # that already exists (e.g. from a prior CLI run, or copied in
        # alongside pre-existing videos) counts as done even if this
        # particular session never triggered a calibration job itself.
        calibration_pattern = pp.calibration_file_glob(cs.input_dir, cs.camera_count, cs.day, cs.month)
        calibration_done = bool(glob.glob(os.path.join(WORKSPACE_DIR, calibration_pattern)))
        rounds = _discover_rounds(db, cs)

        return templates.TemplateResponse(
            request, "session_detail.html",
            {
                "session": cs, "jobs": session_jobs, "gait_models": gait_models,
                "calibration_done": calibration_done, "rounds": rounds,
            },
        )
    finally:
        db.close()


@router.get("/sessions/{session_id}/download/calibration")
def download_calibration(session_id: int):
    db = SessionLocal()
    try:
        cs = db.get(CaptureSession, session_id)
        pattern = pp.calibration_file_glob(cs.input_dir, cs.camera_count, cs.day, cs.month)
        matches = glob.glob(os.path.join(WORKSPACE_DIR, pattern))
        if not matches:
            return HTMLResponse("Calibration file not found", status_code=404)
        return FileResponse(matches[0], filename=os.path.basename(matches[0]))
    finally:
        db.close()


@router.get("/sessions/{session_id}/rounds/{round}/download/skeleton")
@router.get("/sessions/{session_id}/rounds/{round}/download/skeleton/{variant}")
def download_skeleton(session_id: int, round: int, variant: str = None):
    db = SessionLocal()
    try:
        cs = db.get(CaptureSession, session_id)
        subject = pp.variant_subject_name(cs.subject_name, variant)
        path = os.path.join(
            WORKSPACE_DIR,
            pp.skeleton_csv_path(cs.output_dir, cs.day, cs.month, subject, cs.p_no, round),
        )
        if not os.path.exists(path):
            return HTMLResponse("Skeleton CSV not found", status_code=404)
        return FileResponse(path, filename=os.path.basename(path))
    finally:
        db.close()
