#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
ChArUco board camera calibration for this project.

Calculates intrinsic and extrinsic parameters for 2+ cameras from images or
videos of a ChArUco board, and writes them to a calibration .npz file in the
same format source/utils_floor_align.py's MultiviewTriangulator reads
(cam{i}_K/_D/_R/_T per camera -- K: 3x3 intrinsic matrix, D: 4 distortion
coefficients, R: 3x3 rotation matrix, T: 3x1 translation).

Keeps Pose2Sim's input folder layout (this project's own calibrate_multiview.py
instead expects one combined folder per camera):

    <input_dir>/
    +-- intrinsics/
    |   +-- cam1/   images or a video of the board, many angles, full frame
    |   +-- cam2/
    |   +-- ...
    +-- extrinsics/
        +-- cam1/   one image (or one frame of a video) of the board laid in
        |           the scene -- the SAME physical board placement, shot at
        |           the same time, for every camera (each camera's pose is
        |           solved independently against that one shared board
        |           position via solvePnP, so they only end up in a common
        |           world frame if the board didn't move between shots).
        +-- cam2/
        +-- ...

Camera folders should be named cam1/cam2/... (matching this project's c1.mp4/
c2.mp4/... convention) -- MultiviewTriangulator pairs calibration entries
with VIDEO_PATHS positionally after sorting camera names, so cam1 must line
up with c1.mp4, cam2 with c2.mp4, etc.

--freemocap-toml additionally writes the same calibration as a FreeMoCap (v2)
camera_calibration.toml -- millimetres, +Z up (see freemocap_toml_write).
FreeMoCap pairs calibration cameras with videos by camera id, so name the
FreeMoCap videos after the camera folders here (cam1/ -> cam1.mp4, ...).

NOT included here: ChArUco-board floor alignment (R_align/floor_offset).
PCA-based floor alignment runs unconditionally in pose_estimation.py anyway
(see its module docstring), so this is only a loss if you specifically want
alignment_method: charuco in session.yaml -- that path just falls back to
the PCA result when R_align is absent from the calibration file.

Usage:
    python source/charuco_calibration.py --generate-board board.png   # print this first
    python source/charuco_calibration.py --input-dir Calibration --output synchronized_meeting_tug/multicam_calibration_3_A0_21_07.npz
    python source/charuco_calibration.py --input-dir Calibration --output Calibration/calibration.npz --freemocap-toml Calibration/camera_calibration.toml
"""

import argparse, ctypes, functools, json, logging, os, re, select, sys, cv2
from pathlib import Path
from ctypes import util

import numpy as np

try:
    import termios
    import tty
except ImportError:  # Windows
    termios = tty = None


## CONFIG - defaults for every CLI flag below (see --help to override any of these)
CONFIG = {
    'squares_x': 5,             # number of chessboard squares, X direction
    'squares_y': 7,             # number of chessboard squares, Y direction
    'square_length_mm': 163,    # length of one chessboard square (A0 board, measured)
    'marker_length_mm': 121.5,  # length of the aruco marker inside a square (measured)
    'aruco_dict': 'DICT_6X6_250',

    'intrinsics_extension': 'jpg',  # image or video extension in intrinsics/camX
    'extrinsics_extension': 'jpg',  # image or video extension in extrinsics/camX
    'extract_every_n_sec': 1,       # if a video, extract one frame every N seconds

    'min_charuco_corners': 6,       # discard a frame with fewer detected charuco corners
    'min_images_intrinsics': 10,    # warn if fewer valid frames than this

    'calculate_extrinsics': True,
    'show_detection': True,     # cv2.imshow each detection, press any key to move to the next
    'save_debug_images': True,  # save annotated frames to <input_dir>/debug_images

    # Opt-in only (see calibrate_intrinsics' docstring) -- when True, intrinsics/
    # holds one flat pool of images (no per-camera subfolders), solved once and
    # reused for every camera found in extrinsics/.
    'shared_intrinsics': False,
}


def natural_sort_key(path):
    return [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', str(path))]


def build_board(config):
    aruco_dict = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, config['aruco_dict']))
    board = cv2.aruco.CharucoBoard(
        (config['squares_x'], config['squares_y']),
        config['square_length_mm'] / 1000,
        config['marker_length_mm'] / 1000,
        aruco_dict,
    )
    # Sub-pixel corner refinement -- off by default in OpenCV's
    # DetectorParameters() (CORNER_REFINE_NONE). Pose2Sim's own calibration.py
    # explicitly turns this on; without it, corner positions are only as
    # precise as the initial marker detection, which measurably hurts
    # calibrateCamera/solvePnP's reprojection error.
    detector_params = cv2.aruco.DetectorParameters()
    detector_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.CharucoDetector(board, detectorParams=detector_params)
    return board, detector


def generate_charuco_board_image(config, output_path, dpi=300):
    '''Save a printable board image. Print at 100% scale (no "fit to page").'''
    mm_to_px = dpi / 25.4
    width_px = int(round(config['squares_x'] * config['square_length_mm'] * mm_to_px))
    height_px = int(round(config['squares_y'] * config['square_length_mm'] * mm_to_px))
    board, _ = build_board(config)
    img = board.generateImage((width_px, height_px), marginSize=int(mm_to_px * 10), borderBits=1)
    cv2.imwrite(str(output_path), img)
    logging.info(f'Board image ({config["squares_x"]}x{config["squares_y"]} squares, '
                 f'{config["square_length_mm"]}mm/square) saved to {output_path}. Print at {dpi} DPI, 100% scale.')


def extract_frames(video_path, extract_every_n_sec, cam_dir):
    stem = Path(video_path).stem
    existing = sorted(Path(cam_dir).glob(f'{stem}_*.png'), key=natural_sort_key)
    if existing:
        return existing

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = max(1, round(fps * extract_every_n_sec))

    frame_nb, saved = 0, []
    logging.info(f'Extracting frames from {Path(video_path).name}...')
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_nb % step == 0:
            frame_path = Path(cam_dir) / f'{stem}_{frame_nb:05d}.png'
            cv2.imwrite(str(frame_path), frame)
            saved.append(frame_path)
        frame_nb += 1
    cap.release()
    return saved


def list_frames(cam_dir, extension, extract_every_n_sec):
    '''Returns a sorted list of image paths, extracting frames first if files are videos.'''
    files = sorted(Path(cam_dir).glob(f'*.{extension}'), key=natural_sort_key)
    if not files:
        raise FileNotFoundError(f'No .{extension} files found in {cam_dir}')

    frames = []
    for f in files:
        if cv2.imread(str(f)) is not None:
            frames.append(f)
        else:
            frames.extend(extract_frames(f, extract_every_n_sec, cam_dir))
    return sorted(set(frames), key=natural_sort_key)


DETECTION_WINDOW = 'charuco_calibration'


class _XClientMessageEvent(ctypes.Structure):
    _fields_ = [
        ('type', ctypes.c_int), ('serial', ctypes.c_ulong), ('send_event', ctypes.c_int),
        ('display', ctypes.c_void_p), ('window', ctypes.c_ulong), ('message_type', ctypes.c_ulong),
        ('format', ctypes.c_int), ('data', ctypes.c_long * 5),
    ]


class _XEvent(ctypes.Union):
    _fields_ = [('xclient', _XClientMessageEvent), ('pad', ctypes.c_long * 24)]


# Module-level so the callback outlives every call that hands it to Xlib.
_ignore_x_error = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)(lambda display, event: 0)


@functools.lru_cache(maxsize=None)
def _libx11():
    name = util.find_library('X11')
    if name is None:
        return None
    x11 = ctypes.cdll.LoadLibrary(name)
    x11.XOpenDisplay.restype = ctypes.c_void_p
    x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
    x11.XDefaultRootWindow.restype = ctypes.c_ulong
    x11.XDefaultRootWindow.argtypes = [ctypes.c_void_p]
    x11.XInternAtom.restype = ctypes.c_ulong
    x11.XInternAtom.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
    x11.XGetWindowProperty.argtypes = [
        ctypes.c_void_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_long, ctypes.c_long, ctypes.c_int,
        ctypes.c_ulong, ctypes.POINTER(ctypes.c_ulong), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_ulong), ctypes.POINTER(ctypes.c_ulong), ctypes.POINTER(ctypes.c_void_p),
    ]
    x11.XFree.argtypes = [ctypes.c_void_p]
    x11.XSendEvent.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_int, ctypes.c_long, ctypes.POINTER(_XEvent)]
    x11.XSetErrorHandler.restype = ctypes.c_void_p
    x11.XSetErrorHandler.argtypes = [ctypes.c_void_p]
    x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
    return x11


def _x11_get_cardinals(x11, display, window, prop_name):
    '''Reads a format-32 X property (a window list, a PID) -- Xlib returns those as C longs.'''
    actual_type, actual_format = ctypes.c_ulong(), ctypes.c_int()
    nitems, bytes_after, data = ctypes.c_ulong(), ctypes.c_ulong(), ctypes.c_void_p()
    status = x11.XGetWindowProperty(
        display, window, x11.XInternAtom(display, prop_name, False), 0, 4096, False, 0,
        ctypes.byref(actual_type), ctypes.byref(actual_format), ctypes.byref(nitems),
        ctypes.byref(bytes_after), ctypes.byref(data),
    )
    if status != 0 or not data.value:
        return []
    try:
        if actual_format.value != 32:
            return []
        values = ctypes.cast(data, ctypes.POINTER(ctypes.c_ulong))
        return [values[i] for i in range(nitems.value)]
    finally:
        x11.XFree(data)


def _x11_send(x11, display, root, window, message, data):
    event = _XEvent()
    event.xclient.type = 33  # ClientMessage
    event.xclient.window = window
    event.xclient.message_type = x11.XInternAtom(display, message, False)
    event.xclient.format = 32
    for i, value in enumerate(data):
        event.xclient.data[i] = value
    substructure_redirect_and_notify = (1 << 20) | (1 << 19)
    x11.XSendEvent(display, root, False, substructure_redirect_and_notify, ctypes.byref(event))


def _x11_keep_on_top(timeout_s=1.0):
    '''Asks the WM to keep our window always on top -- the EWMH request `wmctrl -b add,above` sends.'''
    # cv2's pip wheels only bundle Qt's xcb plugin, so this is an X11 window even on Wayland (XWayland).
    x11 = _libx11() if sys.platform.startswith('linux') and os.environ.get('DISPLAY') else None
    if x11 is None:
        return -1
    # Xlib's default error handler exits the process, e.g. on a window vanishing mid-lookup.
    previous_handler = x11.XSetErrorHandler(ctypes.cast(_ignore_x_error, ctypes.c_void_p))
    display = x11.XOpenDisplay(None)
    try:
        if not display:
            return -1
        root = x11.XDefaultRootWindow(display)
        for _ in range(max(1, int(timeout_s / 0.02))):
            ours = [w for w in _x11_get_cardinals(x11, display, root, b'_NET_CLIENT_LIST')
                    if _x11_get_cardinals(x11, display, w, b'_NET_WM_PID') == [os.getpid()]]
            if ours:
                break
            key = cv2.waitKey(20)  # a just-created window may not be managed yet; don't drop a key meanwhile
            if key != -1:
                return key
        else:
            return -1
        above = x11.XInternAtom(display, b'_NET_WM_STATE_ABOVE', False)
        _x11_send(x11, display, root, ours[0], b'_NET_WM_STATE', [1, above, 0, 2, 0])  # 1 = add, 2 = from a pager
        return -1
    finally:
        if display:
            x11.XCloseDisplay(display)  # syncs, so any errors land while our handler is installed
        x11.XSetErrorHandler(previous_handler)


def _window_visible(name):
    try:
        return cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:
        return False  # the Qt backend raises instead of returning -1 until some window exists


def _wait_for_key():
    '''Waits for a key in the window or the terminal: GNOME on Wayland won't let cv2's XWayland window take focus.'''
    if termios is None or not (sys.stdin and sys.stdin.isatty()):
        cv2.waitKey(0)
        return
    fd = sys.stdin.fileno()
    saved = termios.tcgetattr(fd)
    tty.setcbreak(fd, termios.TCSANOW)
    try:
        while cv2.waitKey(1) == -1 and _window_visible(DETECTION_WINDOW):
            if select.select([fd], [], [], 0.03)[0]:
                os.read(fd, 1024)  # the whole keypress -- an arrow key is a multi-byte escape sequence
                return
    finally:
        termios.tcsetattr(fd, termios.TCSANOW, saved)


def show_detection(title, img):
    '''Shows img in a window kept on top (reused per camera), then waits for a key.'''
    if not _window_visible(DETECTION_WINDOW):
        cv2.namedWindow(DETECTION_WINDOW)
    cv2.setWindowTitle(DETECTION_WINDOW, title)
    cv2.imshow(DETECTION_WINDOW, img)
    try:
        cv2.setWindowProperty(DETECTION_WINDOW, cv2.WND_PROP_TOPMOST, 1)  # no-op on the Qt backend; Win32/macOS only
    except cv2.error:
        pass
    if _x11_keep_on_top() == -1:
        _wait_for_key()


def close_detection_window():
    '''Closes the window between cameras so it doesn't sit frozen on top through slow steps (video frame extraction).'''
    if _window_visible(DETECTION_WINDOW):
        cv2.destroyWindow(DETECTION_WINDOW)
        cv2.waitKey(1)


def detect_charuco(img_path, board, detector, config, input_dir, prefix):
    '''
    Detects the charuco board in one image.
    Returns (None, None, image_size) if not enough corners were found,
    otherwise (object_points, image_points, image_size).
    '''
    img = cv2.imread(str(img_path))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    charuco_corners, charuco_ids, marker_corners, marker_ids = detector.detectBoard(gray)

    nb_corners = 0 if charuco_corners is None else len(charuco_corners)
    if nb_corners < config['min_charuco_corners']:
        logging.info(f'{img_path.name}: only {nb_corners} charuco corners found, skipped.')
        return None, None, img.shape[1::-1]

    obj_points, img_points = board.matchImagePoints(charuco_corners, charuco_ids)
    logging.info(f'{img_path.name}: {nb_corners} charuco corners found.')

    if config['show_detection'] or config['save_debug_images']:
        debug_img = img.copy()
        if marker_ids is not None and len(marker_ids) > 0:
            cv2.aruco.drawDetectedMarkers(debug_img, marker_corners, marker_ids)
        # drawDetectedCornersCharuco expects (N,1,2) points, detectBoard returns (N,2)
        cv2.aruco.drawDetectedCornersCharuco(debug_img, charuco_corners.reshape(-1, 1, 2), charuco_ids, (0, 255, 0))

        if config['save_debug_images']:
            debug_dir = Path(input_dir) / 'debug_images'
            debug_dir.mkdir(exist_ok=True)
            cv2.imwrite(str(debug_dir / f'{prefix}_{img_path.stem}.png'), debug_img)

        if config['show_detection']:
            show_detection(f'{img_path.name} - press any key (here or in the terminal) for next image', debug_img)

    return obj_points, img_points, img.shape[1::-1]


def calibrate_intrinsics(input_dir, board, detector, config):
    '''
    Normally one subfolder per camera (intrinsics/cam1/, intrinsics/cam2/,
    ...), each calibrated independently. If config['shared_intrinsics'] is
    set, intrinsics/ instead holds one flat pool of images straight inside
    it (no per-camera subfolders) -- solved once and meant to be reused for
    every camera. This is an explicit opt-in, not auto-detected from the
    folder layout: silently treating a forgotten per-camera split as "shared"
    would be a bad default for something this consequential (unit-to-unit
    intrinsics variation is real even for identical camera models -- see
    conversation notes), so a flat intrinsics/ folder without the flag set
    is still a hard error below, not an implicit fallback.
    '''
    intrinsics_dir = Path(input_dir) / 'intrinsics'
    cam_subdirs = sorted([d for d in intrinsics_dir.iterdir() if d.is_dir()], key=natural_sort_key)

    if config['shared_intrinsics']:
        if cam_subdirs:
            raise ValueError(
                f'--shared-intrinsics was set, but {intrinsics_dir} has per-camera subfolders '
                f"({[d.name for d in cam_subdirs]}) -- remove --shared-intrinsics to calibrate "
                f'them separately instead.'
            )
        cam_dirs = [(intrinsics_dir, 'shared')]
    else:
        if not cam_subdirs:
            raise FileNotFoundError(
                f'No camera folders found in {intrinsics_dir}. If you intend one shared '
                f'intrinsics set reused for every camera, pass --shared-intrinsics.'
            )
        cam_dirs = [(d, d.name) for d in cam_subdirs]

    ret, C, S, D, K = [], [], [], [], []
    for cam_dir, cam in cam_dirs:
        logging.info(f'\nCamera {cam} - intrinsics:')
        frames = list_frames(cam_dir, config['intrinsics_extension'], config['extract_every_n_sec'])

        all_obj_points, all_img_points, img_size = [], [], None
        for frame in frames:
            obj_points, img_points, size = detect_charuco(frame, board, detector, config, input_dir, f'int_{cam}')
            img_size = size
            if obj_points is not None:
                all_obj_points.append(obj_points)
                all_img_points.append(img_points)
        if config['show_detection']:
            close_detection_window()

        if len(all_obj_points) < 2:
            raise ValueError(f'Fewer than 2 usable frames for camera {cam}. Cannot calibrate intrinsics.')
        if len(all_obj_points) < config['min_images_intrinsics']:
            logging.info(f'Only {len(all_obj_points)} valid frames for camera {cam}. '
                         f'Intrinsics may not be accurate with fewer than {config["min_images_intrinsics"]}.')

        ret_cam, mtx, dist, _, _ = cv2.calibrateCamera(
            all_obj_points, all_img_points, img_size, None, None,
            flags=cv2.CALIB_FIX_K3 + cv2.CALIB_USE_LU,
        )
        logging.info(f'Intrinsics error for {cam}: {ret_cam:.3f} px.')

        ret.append(ret_cam)
        C.append(cam)
        S.append(list(img_size))
        K.append(mtx)
        D.append(dist.flatten()[:4])

    return ret, C, S, D, K


def _snap_to_board_axis(v, exclude=None):
    '''Nearest signed board axis (±X/±Y/±Z) to v, optionally skipping one axis index.'''
    scores = np.abs(v).astype(float)
    if exclude is not None:
        scores[exclude] = -1
    i = int(np.argmax(scores))
    axis = np.zeros(3)
    axis[i] = np.sign(v[i])
    return axis, i


def _axis_name(axis):
    i = int(np.argmax(np.abs(axis)))
    return ('+' if axis[i] > 0 else '-') + 'XYZ'[i]


def align_world_to_gravity(R):
    '''
    Rotates the world axes (origin stays at the board) to the convention the
    pipeline expects: +Y down, +Z forward (away from the cameras), +X right.
    Gravity comes from the cameras: mounted cameras have no roll, so each one's
    right axis is horizontal and gravity is the direction perpendicular to all
    of them (immune to downward pitch). It's snapped to the nearest board edge,
    so it doesn't matter which way up or which side the board was held.
    Returns M (p_new = M @ p_board) and the angle (deg) between the measured
    and snapped down directions, as a sanity check.
    '''
    down = np.mean([r.T[:, 1] for r in R], axis=0)
    if len(R) >= 2:
        _, s, vt = np.linalg.svd(np.stack([r.T[:, 0] for r in R]))
        if s[1] > 0.3:  # cameras face different directions, so the perpendicular is well defined
            down = vt[-1] if np.dot(vt[-1], down) > 0 else -vt[-1]
    forward = np.mean([r.T[:, 2] for r in R], axis=0)
    y_axis, y_idx = _snap_to_board_axis(down)
    z_axis, _ = _snap_to_board_axis(forward, exclude=y_idx)
    M = np.stack([np.cross(y_axis, z_axis), y_axis, z_axis])
    tilt_deg = float(np.degrees(np.arccos(np.clip(np.dot(down / np.linalg.norm(down), y_axis), -1, 1))))
    return M, tilt_deg


def calibrate_extrinsics(input_dir, board, detector, config, C, K, D):
    extrinsics_dir = Path(input_dir) / 'extrinsics'
    cams = sorted([d for d in extrinsics_dir.iterdir() if d.is_dir()], key=natural_sort_key)
    if len(cams) != len(C):
        raise ValueError(f'Found {len(cams)} camera folders in {extrinsics_dir}, expected {len(C)} '
                          f'(same number of cameras as in intrinsics/).')

    ret, R, T = [], [], []
    for i, cam_dir in enumerate(cams):
        cam = cam_dir.name
        logging.info(f'\nCamera {cam} - extrinsics:')
        frames = list_frames(cam_dir, config['extrinsics_extension'], config['extract_every_n_sec'])

        obj_points, img_points, _ = detect_charuco(frames[0], board, detector, config, input_dir, f'ext_{cam}')
        if config['show_detection']:
            close_detection_window()
        if obj_points is None:
            raise ValueError(f'No charuco board detected for camera {cam} extrinsics ({frames[0]}). '
                              f'Make sure the full board is visible, flat, and in focus.')

        success, rvec, tvec = cv2.solvePnP(obj_points, img_points, K[i], D[i])
        if not success:
            raise RuntimeError(f'solvePnP failed for camera {cam}.')

        reproj, _ = cv2.projectPoints(obj_points, rvec, tvec, K[i], D[i])
        rms_px = float(np.sqrt(np.mean(np.sum((reproj.reshape(-1, 2) - img_points.reshape(-1, 2)) ** 2, axis=1))))
        logging.info(f'Extrinsics error for {cam}: {rms_px:.3f} px.')

        # MultiviewTriangulator builds P = K @ [R|T] (utils_floor_align.py),
        # which requires R as a full 3x3 rotation matrix and T as a (3,1)
        # column -- solvePnP's native rvec (Rodrigues, 3x1) and tvec must be
        # converted/reshaped, not stored as-is or saved flattened.
        R_mat, _ = cv2.Rodrigues(rvec)
        ret.append(rms_px)
        R.append(R_mat)
        T.append(tvec.reshape(3, 1))

    return ret, R, T


def npz_write(output_path, C, D, K, R, T):
    '''Same cam{i}_K/_D/_R/_T schema source/utils_floor_align.py's
    MultiviewTriangulator reads (see its __init__: it globs keys containing
    "cam", splits each on the first "_" to get a camera prefix, then expects
    that prefix's _K/_R/_T to build a projection matrix -- _D isn't read by
    triangulation but is saved for parity with calibrate_multiview.py's
    output and any tool that wants undistortion).'''
    save_dict = {}
    for c in range(len(C)):
        save_dict[f'{C[c]}_K'] = K[c]
        save_dict[f'{C[c]}_D'] = D[c]
        save_dict[f'{C[c]}_R'] = R[c]
        save_dict[f'{C[c]}_T'] = T[c]
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_path, **save_dict)


# Maps this script's world frame (+X right, +Y down, +Z forward -- see
# align_world_to_gravity) onto FreeMoCap's (+X right, +Y forward, +Z up -- the
# board-flat-on-the-floor frame its own calibration produces, see freemocap's
# groundplane_math.py). Proper rotation (det = +1), origin unchanged.
FMC_FROM_WORLD = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=float)


def _toml_value(v):
    if isinstance(v, (bool, np.bool_)):
        return 'true' if v else 'false'
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return repr(float(v))  # repr round-trips; its 1e-05 / inf / nan forms are all valid TOML
    if isinstance(v, str):
        return json.dumps(v)  # JSON string escapes are valid TOML basic-string escapes
    if isinstance(v, (list, tuple, np.ndarray)):
        return '[' + ', '.join(_toml_value(x) for x in v) + ']'
    raise TypeError(f'Cannot write {type(v).__name__} to TOML')


def _toml_table(name, items):
    header = name if re.fullmatch(r'[A-Za-z0-9_.-]+', name) else json.dumps(name)
    return '\n'.join([f'[{header}]'] + [f'{k} = {_toml_value(v)}' for k, v in items.items()]) + '\n'


def freemocap_toml_write(output_path, C, S, D, K, R, T, config, reprojection_error_px):
    '''FreeMoCap v2 camera_calibration.toml -- the anipose-style layout
    freemocap's CalibrationResult.load_anipose_toml reads: one table per camera
    plus [metadata] / [metadata.board]. Written by hand because the toml
    package isn't a dependency here (tomllib is read-only).

    R/T arrive in this script's world frame (metres, +Y down -- what npz_write
    saves) and are converted to FreeMoCap's: millimetres (its whole pipeline,
    e.g. the groundplane's mm/frame thresholds, assumes mm), +Z up, +Y forward
    via FMC_FROM_WORLD, origin still at the board. Rotation is a Rodrigues
    vector; distortion is OpenCV's (k1, k2, p1, p2, k3) with k3 = 0, since
    calibrateCamera ran with CALIB_FIX_K3 (FreeMoCap ignores k3 anyway).

    Table names / ids are the camera folder names. FreeMoCap's triangulation
    pairs a calibration camera with a video when the id is a substring of the
    video's camera id (cam1.mp4 parses to "cam1"), so name the videos to match.

    groundplane_applied = true stops FreeMoCap from re-levelling the skeleton
    off one frame of its feet -- align_world_to_gravity already set +Z up.
    '''
    tables = []
    for c, cam in enumerate(C):
        R_fmc = R[c] @ FMC_FROM_WORLD.T  # p_cam = R p_world + T = (R A^T)(A p_world) + T
        T_fmc = np.asarray(T[c], dtype=float).reshape(3) * 1000.0  # m -> mm
        rvec, _ = cv2.Rodrigues(R_fmc)
        trailing_number = re.search(r'(\d+)$', cam)
        tables.append(_toml_table(cam, {
            'name': cam,
            'id': cam,
            'index': int(trailing_number.group(1)) if trailing_number else c,
            'size': [int(s) for s in S[c]],  # (width, height)
            'matrix': np.asarray(K[c], dtype=float),
            'distortions': list(np.asarray(D[c], dtype=float).ravel()[:4]) + [0.0],
            'rotation': rvec.ravel(),
            'translation': T_fmc,
            'world_orientation': R_fmc.T,  # camera-to-world
            'world_position': -R_fmc.T @ T_fmc,
        }))

    tables.append(_toml_table('metadata', {
        'source': 'charuco_calibration.py',
        'world_frame': 'origin at the board; +X right, +Y forward (away from the cameras), +Z up; millimetres',
        'reprojection_error_px': float(reprojection_error_px),
        'groundplane_applied': True,
    }))
    tables.append(_toml_table('metadata.board', {
        'squares_x': int(config['squares_x']),
        'squares_y': int(config['squares_y']),
        'square_length_mm': float(config['square_length_mm']),
        'marker_length_mm': float(config['marker_length_mm']),
        'aruco_dictionary_enum': int(getattr(cv2.aruco, config['aruco_dict'])),
    }))

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text('\n'.join(tables))


def calibrate(input_dir, output_path, config=CONFIG, freemocap_toml_path=None):
    input_dir = Path(input_dir)
    if freemocap_toml_path and not config['calculate_extrinsics']:
        # Checked up front, before the interactive detection pass -- an
        # intrinsics-only file puts every camera at the origin, useless to FreeMoCap.
        raise ValueError('A FreeMoCap calibration needs extrinsics -- drop --no-extrinsics or --freemocap-toml.')
    board, detector = build_board(config)

    logging.info('Calculating intrinsic parameters...')
    # Image size (S) isn't saved to the npz -- MultiviewTriangulator doesn't
    # use it, matching calibrate_multiview.py's own npz, which never stored it
    # either -- but the FreeMoCap TOML needs it.
    ret_intrinsics, C, S, D, K = calibrate_intrinsics(input_dir, board, detector, config)

    if config['shared_intrinsics']:
        # calibrate_intrinsics solved one shared set (C == ['shared']) --
        # expand it to one entry per camera actually found in extrinsics/ so
        # calibrate_extrinsics (which requires len(cams) == len(C)) and
        # npz_write (which names output keys from C) both see a normal
        # one-entry-per-camera list, just all pointing at the same K/D/ret.
        extrinsics_dir = Path(input_dir) / 'extrinsics'
        cam_names = sorted([d.name for d in extrinsics_dir.iterdir() if d.is_dir()], key=natural_sort_key)
        if not cam_names:
            raise FileNotFoundError(f'No camera folders found in {extrinsics_dir}.')
        logging.info(f"\n--shared-intrinsics: reusing {C[0]!r}'s intrinsics for {cam_names}.")
        ret_intrinsics, C, S, D, K = (
            ret_intrinsics * len(cam_names), cam_names, S * len(cam_names), D * len(cam_names), K * len(cam_names)
        )

    # Identity rotation / zero translation placeholders if extrinsics are
    # skipped -- not geometrically meaningful (this is not "cameras
    # coincident at the origin"), just keeps npz_write/MultiviewTriangulator
    # from choking on a missing key if someone loads an intrinsics-only file.
    R = [np.eye(3) for _ in C]
    T = [np.zeros((3, 1)) for _ in C]

    ret_extrinsics, M = None, None
    if config['calculate_extrinsics']:
        logging.info('\nCalculating extrinsic parameters...')
        ret_extrinsics, R, T = calibrate_extrinsics(input_dir, board, detector, config, C, K, D)
        M, tilt_deg = align_world_to_gravity(R)
        R = [r @ M.T for r in R]  # p_cam = R p_board + T = (R M^T)(M p_board) + T, so T is unchanged
        logging.info(f'\nWorld axes (origin at the board): +X right, +Y down, +Z forward = board axes '
                     f'{[_axis_name(row) for row in M]}; measured gravity is {tilt_deg:.1f} deg off that board edge.')
        if tilt_deg > 20:
            logging.warning('Gravity is far from every board edge -- either the board was tilted for the extrinsics '
                            'shot or the cameras are rolled. Floor alignment downstream will have to correct it.')

    npz_write(output_path, C, D, K, R, T)
    if freemocap_toml_path:
        freemocap_toml_write(freemocap_toml_path, C, S, D, K, R, T, config, np.mean(ret_extrinsics))

    # ret_extrinsics used to overwrite ret_intrinsics under the same `ret`
    # name here, so the summary silently dropped intrinsics RMSE whenever
    # extrinsics were calculated (the default) -- report both, per camera.
    logging.info('\n--> RMS reprojection errors (px):')
    for i, cam in enumerate(C):
        line = f'  {cam}: intrinsics={ret_intrinsics[i]:.3f}'
        if ret_extrinsics is not None:
            line += f', extrinsics={ret_extrinsics[i]:.3f}'
        logging.info(line)
    logging.info(f'Calibration file written to {output_path}')
    if freemocap_toml_path:
        logging.info(f'FreeMoCap calibration written to {freemocap_toml_path} '
                     f'(camera ids {C} -- name the FreeMoCap videos to match, e.g. {C[0]}.mp4)')
        if abs(M[1, 2]) != 1:  # "down" snapped to an in-plane board edge, not the board normal
            logging.info('Note: the board was upright for the extrinsics shot, so FreeMoCap\'s Z = 0 is the '
                         'board origin\'s height, not the floor. Lay the board flat on the floor for that '
                         'shot if you want the floor at Z = 0.')

    if config['show_detection']:
        cv2.destroyAllWindows()

    return output_path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input-dir', default='calibration',
                         help='Directory containing intrinsics/ and extrinsics/ subfolders (default: ./calibration)')
    parser.add_argument('--output',
                         help='Output calibration .npz path (default: <input-dir>/calibration.npz)')
    parser.add_argument('--freemocap-toml', metavar='OUTPUT.toml',
                         help='Also write a FreeMoCap camera_calibration.toml (mm, +Z up). Name the FreeMoCap '
                              'videos after the camera folders, e.g. cam1.mp4')
    parser.add_argument('--generate-board', metavar='OUTPUT.png', help='Save a printable ChArUco board image and exit')
    parser.add_argument('--no-extrinsics', action='store_true', help='Only calculate intrinsics')
    parser.add_argument('--no-show', action='store_true', help="Don't display detections (debug images are still saved)")
    parser.add_argument('--no-debug-images', action='store_true', help="Don't save annotated debug images")

    board_group = parser.add_argument_group('ChArUco board geometry')
    board_group.add_argument('--squares-x', type=int, default=CONFIG['squares_x'], help='Default: %(default)s')
    board_group.add_argument('--squares-y', type=int, default=CONFIG['squares_y'], help='Default: %(default)s')
    board_group.add_argument('--square-length-mm', type=float, default=CONFIG['square_length_mm'], help='Default: %(default)s')
    board_group.add_argument('--marker-length-mm', type=float, default=CONFIG['marker_length_mm'], help='Default: %(default)s')
    board_group.add_argument('--aruco-dict', default=CONFIG['aruco_dict'],
                              help='Any cv2.aruco.DICT_* name, e.g. DICT_6X6_250 (default: %(default)s)')

    capture_group = parser.add_argument_group('Capture format')
    capture_group.add_argument('--intrinsics-extension', default=CONFIG['intrinsics_extension'], help='Default: %(default)s')
    capture_group.add_argument('--extrinsics-extension', default=CONFIG['extrinsics_extension'], help='Default: %(default)s')
    capture_group.add_argument('--extract-every-n-sec', type=float, default=CONFIG['extract_every_n_sec'],
                                help='If intrinsics/extrinsics files are videos, extract one frame every N seconds (default: %(default)s)')
    capture_group.add_argument('--shared-intrinsics', action='store_true',
                                help='intrinsics/ holds one flat pool of images (no per-camera subfolders), solved '
                                     'once and reused for every camera found in extrinsics/. Only use this for '
                                     'identical camera units -- see calibrate_intrinsics() docstring.')

    detect_group = parser.add_argument_group('Detection thresholds')
    detect_group.add_argument('--min-charuco-corners', type=int, default=CONFIG['min_charuco_corners'],
                               help='Discard a frame with fewer detected charuco corners than this (default: %(default)s)')
    detect_group.add_argument('--min-images-intrinsics', type=int, default=CONFIG['min_images_intrinsics'],
                               help='Warn if fewer valid intrinsics frames than this (default: %(default)s)')

    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format='%(message)s')

    config = dict(CONFIG)
    config['calculate_extrinsics'] = not args.no_extrinsics
    config['show_detection'] = not args.no_show
    config['save_debug_images'] = not args.no_debug_images
    config['squares_x'] = args.squares_x
    config['squares_y'] = args.squares_y
    config['square_length_mm'] = args.square_length_mm
    config['marker_length_mm'] = args.marker_length_mm
    config['aruco_dict'] = args.aruco_dict
    config['intrinsics_extension'] = args.intrinsics_extension
    config['extrinsics_extension'] = args.extrinsics_extension
    config['extract_every_n_sec'] = args.extract_every_n_sec
    config['min_charuco_corners'] = args.min_charuco_corners
    config['min_images_intrinsics'] = args.min_images_intrinsics
    config['shared_intrinsics'] = args.shared_intrinsics

    if args.generate_board:
        generate_charuco_board_image(config, args.generate_board)
        return

    output_path = args.output or str(Path(args.input_dir) / 'calibration.npz')
    calibrate(args.input_dir, output_path, config, freemocap_toml_path=args.freemocap_toml)


if __name__ == "__main__":
    main()
