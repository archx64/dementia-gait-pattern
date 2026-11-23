import tkinter as tk
from tkinter import ttk, messagebox
import RPi.GPIO as GPIO      # Raspberry Pi: GPIO numbers (BCM)
import time
import csv
import os
import queue
import json
import socket
import threading
import uuid
import urllib.request
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from datetime import datetime

SERVER_IP = '10.0.2.37'

# ==========================================
# 1. GPIO pins and test distance
# ==========================================
# Every button is wired between a GPIO pin and GND (pressed = LOW)
START_PIN = 17     # Pin 11 (GPIO 17) - START button (green)
STOP_PIN = 27      # Pin 13 (GPIO 27) - STOP button (red)
CANCEL_PIN = None  # START / STOP only (CANCEL is on screen or Esc)
DEBOUNCE_READS = 3   # consecutive LOW reads (~5 ms apart) that count as a press
WALKWAY_METERS = 3.0  # distance between the START and FINISH tape (m)
LAPS = 2              # 1 = one way, 2 = walk there and back (out-and-back)
DISTANCE_METERS = WALKWAY_METERS * LAPS  # total walking distance

MIN_TIME_S = 1.0     # a STOP sooner than this is a mistaken press: ignored (timing continues)
MAX_TIME_S = 120.0   # the test is cancelled automatically after this

HISTORY_ROWS = 10    # number of past tests shown on screen

# Evaluation thresholds (m/s) - confirm with the clinical team before real use
SLOW_THRESHOLD = 0.6   # below this = Slow (High Fall Risk)
NORMAL_THRESHOLD = 1.2 # up to this = Normal, above = Fast

PROTOCOL = (f"static start {WALKWAY_METERS:g} m out-and-back ({DISTANCE_METERS:g} m)" if LAPS == 2
            else f"static start {DISTANCE_METERS:g} m")

# ==========================================
# Connection to the computer that runs the cameras
# ==========================================
PC_ENABLED = True
# The Pi sends start / stop / cancel here: package/app.py on the camera PC (set GAIT_PC_URL to change it for testing)
PC_URL = os.environ.get("GAIT_PC_URL", f"http://{SERVER_IP}:8000/trial")
RESULT_PORT = 8000          # the PC sends results back to http://<Pi's IP>:8000/result
RESULT_TIMEOUT_MS = 300000  # longest wait for the PC's results before showing "--": about a minute per test analysed

# keep the CSV next to the script, whichever folder it is run from
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_FILE = os.path.join(BASE_DIR, "gait_speed_log.csv")

BUTTON_PINS = {START_PIN: "start", STOP_PIN: "stop"}
if CANCEL_PIN is not None:
    BUTTON_PINS[CANCEL_PIN] = "cancel"
GPIO.setmode(GPIO.BCM)
for pin in BUTTON_PINS:
    GPIO.setup(pin, GPIO.IN, pull_up_down=GPIO.PUD_UP)

# System state
is_running = False
start_time = 0
current_trial_key = None  # ID of the trial in progress, used to match the PC's results
pending_results = {}      # trial_key -> test number still waiting for the PC's results
last_test_no = None       # latest test number shown on screen
# GPIO callbacks run in a separate thread, so events go through a queue for the Tkinter main loop to handle
event_queue = queue.Queue()

# ==========================================
# 2. Saving the history to a CSV file
# ==========================================
def load_test_count():
    # continue from the existing CSV so test numbers don't repeat when the program restarts
    if not os.path.isfile(CSV_FILE):
        return 0
    try:
        # use the highest test number (not the row count) in case rows were lost from a corrupted CSV
        with open(CSV_FILE, newline='', encoding='utf-8') as file:
            numbers = [int(row[0]) for row in list(csv.reader(file))[1:] if row and row[0].strip().isdigit()]
        return max(numbers, default=0)
    except Exception as e:
        print(f"Error reading file: {e}")
        return 0

CSV_HEADER = ["No.", "Date Time", "Distance (m)", "Time (s)", "Speed (m/s)", "Evaluation",
              "Step Length (m)", "Step Width (m)", "Cadence (steps/min)", "Steps", "Protocol", "Extra Metrics"]
GAIT_COLUMNS = {"speed": 4, "eval": 5, "step_length": 6, "step_width": 7, "cadence": 8, "steps": 9, "extra": 11}

def read_csv_rows():
    with open(CSV_FILE, newline='', encoding='utf-8') as file:
        return list(csv.reader(file))

def write_csv_rows(rows):
    # write a new file, then replace the old one, so the old file survives a power cut midway
    tmp_file = CSV_FILE + ".tmp"
    with open(tmp_file, mode='w', newline='', encoding='utf-8') as file:
        csv.writer(file).writerows(rows)
    os.replace(tmp_file, CSV_FILE)

def upgrade_csv_header():
    # older CSVs have fewer columns: add the new ones
    if not os.path.isfile(CSV_FILE):
        return
    try:
        rows = read_csv_rows()
        if rows and rows[0] != CSV_HEADER:
            rows = [CSV_HEADER] + [row + [""] * (len(CSV_HEADER) - len(row)) for row in rows[1:]]
            write_csv_rows(rows)
    except Exception as e:
        print(f"Error upgrading file: {e}")

def save_to_csv(test_no, timestamp, time_taken):
    file_exists = os.path.isfile(CSV_FILE)

    try:
        with open(CSV_FILE, mode='a', newline='', encoding='utf-8') as file:
            writer = csv.writer(file)
            if not file_exists:
                writer.writerow(CSV_HEADER)
            writer.writerow([test_no, timestamp, DISTANCE_METERS, f"{time_taken:.2f}", "", "", "", "", "", "", PROTOCOL])
    except Exception as e:
        print(f"Error saving file: {e}")

def update_csv_gait(test_no, gait):
    # the PC's results arrive later, so they fill in the row saved when STOP was pressed
    try:
        rows = read_csv_rows()
        for row in rows[1:]:
            if row and row[0] == str(test_no):
                row += [""] * (len(CSV_HEADER) - len(row))
                for key, col in GAIT_COLUMNS.items():
                    row[col] = gait[key]
                write_csv_rows(rows)
                return
    except Exception as e:
        print(f"Error updating file: {e}")

upgrade_csv_header()

test_count = load_test_count()

# ==========================================
# 3. Connection to the computer that runs the cameras
# ==========================================
send_queue = queue.Queue()

def get_own_ip():
    # find the Pi's IP that the PC uses to reply (no data is actually sent)
    try:
        host = urllib.request.urlparse(PC_URL).hostname
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect((host, 9))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"

def send_to_pc(message):
    # queue it for the sender thread, so the screen doesn't freeze when the PC doesn't answer
    if PC_ENABLED:
        message["reply_to"] = f"http://{get_own_ip()}:{RESULT_PORT}/result"
        send_queue.put(message)

def sender_worker():
    # send one message at a time, in order, so start -> stop never swap
    while True:
        message = send_queue.get()
        try:
            request = urllib.request.Request(PC_URL, data=json.dumps(message).encode("utf-8"),
                                             headers={"Content-Type": "application/json"})
            # a CANCEL right after START waits on the PC until the cameras answer (up to 15 s)
            urllib.request.urlopen(request, timeout=20).close()
            event_queue.put(("pc_status", True))
        except Exception as e:
            print(f"Send to PC failed ({message.get('event')}): {e}")
            event_queue.put(("pc_status", False))
            if message.get("event") == "stop":
                # the PC didn't get the STOP, so no results will come back: don't wait
                event_queue.put(("send_failed", message.get("trial_key")))

class ResultHandler(BaseHTTPRequestHandler):
    # receives the analysis results from the PC: POST /result {"trial_key": ..., "step_length": ..., ...}
    def do_POST(self):
        if self.path != "/result":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                raise ValueError("expected a JSON object")
        except Exception as e:
            self.send_error(400, str(e))
            return
        event_queue.put(("result", data))
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"ok": true}')

    def do_GET(self):
        # lets the PC check that the Pi is online
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({"ok": True, "running": is_running}).encode("utf-8"))

    def log_message(self, *args):
        pass

def start_result_server():
    try:
        server = ThreadingHTTPServer(("0.0.0.0", RESULT_PORT), ResultHandler)
    except OSError as e:
        print(f"Cannot start result server on port {RESULT_PORT}: {e}")
        return
    threading.Thread(target=server.serve_forever, daemon=True).start()

# ==========================================
# 4. START / STOP button handling
# ==========================================
def button_poller():
    # read the button pins every 5 ms instead of interrupts (rpi-lgpio callbacks on the Pi 2 are slow, so short presses were missed)
    # a press is DEBOUNCE_READS consecutive LOW reads, to reject noise from long cables
    pins = BUTTON_PINS
    low_count = {pin: 0 for pin in pins}
    first_low = {pin: 0.0 for pin in pins}
    last_fire = {pin: 0.0 for pin in pins}
    while True:
        now = time.monotonic()
        for pin, action in pins.items():
            if GPIO.input(pin) == GPIO.LOW:
                if low_count[pin] == 0:
                    first_low[pin] = now
                low_count[pin] += 1
                if low_count[pin] == DEBOUNCE_READS and now - last_fire[pin] >= 0.4:
                    last_fire[pin] = now
                    # use the time the press actually started, not when it was confirmed
                    event_queue.put((action, first_low[pin]))
            else:
                low_count[pin] = 0
        time.sleep(0.005)

def evaluate(speed):
    if speed < SLOW_THRESHOLD:
        return "Slow (High Fall Risk)", "slow"
    elif speed <= NORMAL_THRESHOLD:
        return "Normal Speed", "normal"
    else:
        return "Fast / Good Mobility", "fast"

def eval_kind(eval_text):
    # evaluation text in the CSV -> kind (used to pick the colour)
    for kind, prefix in (("slow", "Slow"), ("normal", "Normal"), ("fast", "Fast")):
        if eval_text.startswith(prefix):
            return kind
    return ""

def format_gait(data, key, digits):
    try:
        return f"{float(data[key]):.{digits}f}"
    except (KeyError, TypeError, ValueError):
        return ""

def format_metrics(data):
    # extra values from the PC (e.g. from the AI model): [{"label", "value", "unit"}] -> "LABEL value unit · ..."
    parts = []
    for m in data.get("metrics") or []:
        if isinstance(m, dict) and m.get("label") and m.get("value") not in (None, ""):
            parts.append(f"{m['label']} {m['value']}{(' ' + str(m['unit'])) if m.get('unit') else ''}")
    return "  ·  ".join(parts)

def show_gait(speed="--", step_length="--", step_width="--", cadence="--", steps="--", extra=""):
    speed_label.config(text=speed or "--")
    step_length_label.config(text=step_length or "--")
    step_width_label.config(text=step_width or "--")
    cadence_label.config(text=cadence or "--")
    steps_label.config(text=steps or "--")
    extra_label.config(text=extra)

def set_status(text, kind):
    fg, bg = STATUS_COLORS[kind]
    status_label.config(text=f"STATUS: {text}", fg=fg, bg=bg)

def set_result(speed=None, eval_text=""):
    # evaluation badge + marker on the speed scale bar
    kind = eval_kind(eval_text)
    if kind:
        fg, bg = RESULT_COLORS[kind]
        result_badge.config(text=f"  {RESULT_LABELS[kind]}  ", fg=fg, bg=bg)
    else:
        result_badge.config(text="", bg=CARD)
    global scale_speed
    scale_speed = speed
    draw_scale()

def start_action(pressed_at):
    global is_running, start_time, current_trial_key, last_test_no
    if not is_running:
        is_running = True
        start_time = pressed_at
        last_test_no = None
        current_trial_key = uuid.uuid4().hex[:12]
        send_to_pc({"event": "start", "trial_key": current_trial_key, "test_no": test_count + 1,
                    "walkway_m": WALKWAY_METERS, "distance_m": DISTANCE_METERS, "protocol": PROTOCOL})
        show_gait()
        set_status("TESTING...", "testing")
        time_label.config(text="0.00", fg=TEXT)
        set_result()
        eval_label.config(text=f"ครั้งที่ {test_count + 1} · กำลังจับเวลา  (CANCEL / Esc = ยกเลิก)", fg=MUTED)

def stop_action(pressed_at):
    global is_running, test_count, last_test_no
    if not is_running:
        return

    elapsed_time = pressed_at - start_time
    if elapsed_time < MIN_TIME_S:
        # STOP pressed too soon, probably by mistake: don't save, keep timing
        eval_label.config(text=f"STOP ignored (< {MIN_TIME_S:.1f} s) - still measuring", fg=ORANGE)
        return

    is_running = False
    test_count += 1
    last_test_no = test_count
    send_to_pc({"event": "stop", "trial_key": current_trial_key, "test_no": test_count,
                "elapsed_s": round(elapsed_time, 3)})
    if PC_ENABLED:
        # wait for the walking speed, step length / width and cadence the PC's gait model predicts
        pending_results[current_trial_key] = test_count
        show_gait("...", "...", "...", "...", "...")
        root.after(RESULT_TIMEOUT_MS, lambda key=current_trial_key: expire_result(key))
    now = datetime.now()

    # update the main display
    set_status("DONE", "done")
    time_label.config(text=f"{elapsed_time:.2f}", fg=TEXT)
    eval_label.config(text=f"ครั้งที่ {test_count} · กด START เพื่อเริ่มรอบใหม่", fg=MUTED)

    # add it to the history table on screen
    add_history_row(test_count, (test_count, now.strftime("%Y-%m-%d %H:%M:%S"), f"{elapsed_time:.2f}", "", "", "", "", "", ""))

    # save to CSV
    save_to_csv(test_count, now.strftime("%Y-%m-%d %H:%M:%S"), elapsed_time)

def result_action(data):
    # the PC's results must match a trial already stopped; results of cancelled or timed-out trials are dropped
    test_no = pending_results.pop(data.get("trial_key"), None)
    if test_no is None:
        print(f"Ignored result for unknown trial: {data.get('trial_key')}")
        return
    gait = {"speed": format_gait(data, "speed", 2),
            "step_length": format_gait(data, "step_length", 2),
            "step_width": format_gait(data, "step_width", 2),
            "cadence": format_gait(data, "cadence", 1),
            "steps": format_gait(data, "steps", 0),
            "extra": format_metrics(data)}
    gait["eval"] = evaluate(float(gait["speed"]))[0] if gait["speed"] else ""
    print(f"Results for test {test_no}: walking speed {gait['speed']} m/s, step length {gait['step_length']} m, "
          f"step width {gait['step_width']} m, cadence {gait['cadence']} steps/min, {gait['steps']} steps", flush=True)
    if test_no == last_test_no:
        show_gait(gait["speed"], gait["step_length"], gait["step_width"], gait["cadence"], gait["steps"], gait["extra"])
        set_result(float(gait["speed"]) if gait["speed"] else None, gait["eval"])
    update_history_gait(test_no, gait)
    update_csv_gait(test_no, gait)

def expire_result(trial_key):
    test_no = pending_results.pop(trial_key, None)
    if test_no is not None:
        print(f"No results for test {test_no}: the PC did not send them in time or did not get the STOP", flush=True)
    if test_no is not None and test_no == last_test_no:
        show_gait()

def set_pc_status(online):
    if online:
        pc_status_label.config(text=f"●  {PC_NAME} ONLINE", fg=GREEN)
    else:
        pc_status_label.config(text=f"●  {PC_NAME} OFFLINE", fg=RED)

def cancel_action(reason="Test cancelled"):
    global is_running
    if is_running:
        is_running = False
        send_to_pc({"event": "cancel", "trial_key": current_trial_key})
        show_gait()
        set_status("READY", "ready")
        time_label.config(text="0.00", fg=TEXT)
        set_result()
        eval_label.config(text=f"{reason} - press START to begin again", fg=ORANGE)

# ==========================================
# 5. GUI (Tkinter) - Midnight theme
# ==========================================
BG = "#0E1116"
CARD = "#171B22"
BORDER = "#262C36"
TEXT = "#E8EAED"
MUTED = "#9AA3AE"
AMBER = "#F5B83D"
BLUE = "#7CC4FF"
GREEN = "#6EE7A8"
RED = "#FF8A7A"
ORANGE = "#FFB066"
SANS = "DejaVu Sans"
MONO = "DejaVu Sans Mono"
THAI = "Noto Sans Thai"   # Thai text (installed in ~/.local/share/fonts)

STATUS_COLORS = {"ready": (BLUE, "#16314A"), "testing": (AMBER, "#3D3112"), "done": (GREEN, "#173A2A")}
RESULT_COLORS = {"slow": (RED, "#4A1D19"), "normal": (BLUE, "#16314A"), "fast": (GREEN, "#173A2A")}
RESULT_LABELS = {"slow": "SLOW · HIGH FALL RISK", "normal": "NORMAL SPEED", "fast": "FAST · GOOD MOBILITY"}
SCALE_MAX = max(1.6, NORMAL_THRESHOLD + 0.4)  # right end of the scale bar (m/s)
SCALE_COLORS = ("#C2412F", "#2E8BC0", "#2FA36B")

root = tk.Tk()
root.title("Gait Speed Measurement System")
root.configure(bg=BG)
# scale the UI to the actual screen (designed for 1024x768; a 7-inch 800x480 screen -> UI = 0.625)
SCREEN_W, SCREEN_H = root.winfo_screenwidth(), root.winfo_screenheight()
UI = min(1.0, SCREEN_W / 1024, SCREEN_H / 768)
COMPACT = SCREEN_H < 600   # small screen: true fullscreen (no title bar/taskbar) to have enough room

PC_NAME = "PC" if COMPACT else "CAMERA PC"        # small screen: shorter status text to fit the header
CLOCK_FMT = "%H:%M:%S" if COMPACT else "%Y-%m-%d  %H:%M:%S"

def F(size):
    # font size scaled to the screen (at least 8)
    return max(8, round(size * UI))

def P(px):
    # spacing/size (pixels) scaled to the screen
    return round(px * UI)

root.geometry(f"{min(1024, SCREEN_W)}x{min(768, SCREEN_H)}")
try:
    if COMPACT:
        root.attributes("-fullscreen", True)
    else:
        # open maximized (the title bar is still there to close it)
        root.attributes("-zoomed", True)
except tk.TclError:
    pass

def confirm_quit():
    # fullscreen on a small screen has no window close button -> use the ✕ button at the top right
    if not is_running and messagebox.askyesno("Gait Speed", "ปิดโปรแกรม?", parent=root):
        root.destroy()

def card(parent, **kw):
    return tk.Frame(parent, bg=CARD, highlightthickness=1, highlightbackground=BORDER, **kw)

def value_row(parent, size, fg, unit, unit_size):
    # large number + small unit after it
    row = tk.Frame(parent, bg=CARD)
    value = tk.Label(row, text="--", font=(MONO, F(size), "bold"), fg=fg, bg=CARD)
    value.pack(side="left", anchor="s")
    tk.Label(row, text=f" {unit}", font=(MONO, F(unit_size)), fg=MUTED, bg=CARD).pack(side="left", anchor="s", pady=(0, F(size) // 6))
    return row, value

page = tk.Frame(root, bg=BG)
page.pack(fill="both", expand=True, padx=P(48), pady=(P(12), P(12)) if COMPACT else (P(20), P(20)))

# --- Header: title + protocol | PC status + clock ---
header_frame = tk.Frame(page, bg=BG)
header_frame.pack(fill="x")
title_label = tk.Label(header_frame, text="GAIT SPEED TEST", font=(SANS, F(26), "bold"), fg=TEXT, bg=BG)
title_label.pack(side="left")
tk.Label(header_frame, text=f"   {PROTOCOL}", font=(SANS, F(13)), fg=MUTED, bg=BG).pack(side="left", anchor="s", pady=(P(0), P(6)))
clock_label = tk.Label(header_frame, text="", font=(MONO, F(15)), fg=MUTED, bg=BG)
if COMPACT:
    tk.Button(header_frame, text="✕", font=(SANS, F(22)), fg=MUTED, bg=BG, activebackground=CARD, activeforeground=TEXT,
              bd=0, highlightthickness=0, relief="flat", command=confirm_quit).pack(side="right", padx=(P(16), 0))
clock_label.pack(side="right")
# connection status of the camera PC
pc_status_label = tk.Label(header_frame, text=f"●  {PC_NAME}: --" if PC_ENABLED else f"●  {PC_NAME}: DISABLED",
                           font=(SANS, F(15), "bold"), fg=MUTED, bg=BG)
pc_status_label.pack(side="right", padx=P(28))

# --- Status + instructions ---
status_frame = tk.Frame(page, bg=BG)
status_frame.pack(fill="x", pady=(P(14), P(0)))
status_label = tk.Label(status_frame, text="", font=(SANS, F(18), "bold"), padx=P(16), pady=P(4))
status_label.pack(side="left")
set_status("READY", "ready")
eval_label = tk.Label(status_frame, text="Press START button to begin test", font=(THAI, F(17)), fg=MUTED, bg=BG)
eval_label.pack(side="left", padx=P(16))

# --- Time + speed ---
display_frame = tk.Frame(page, bg=BG)
display_frame.pack(fill="x", pady=(P(14), P(0)))
display_frame.columnconfigure(0, weight=1, uniform="big")
display_frame.columnconfigure(1, weight=1, uniform="big")

box_time = card(display_frame)
box_time.grid(row=0, column=0, sticky="nsew", padx=(P(0), P(14)))
tk.Label(box_time, text="TIME TAKEN", font=(SANS, F(16), "bold"), fg=MUTED, bg=CARD).pack(anchor="w", padx=P(30), pady=(P(18), P(0)))
BIG = 72 if COMPACT else 92   # small screen: smaller big numbers to leave room for the history table
time_row, time_label = value_row(box_time, BIG, TEXT, "s", 40)
time_label.config(text="0.00")
time_row.pack(anchor="w", padx=P(26), pady=(P(0), P(18)), expand=True)

box_speed = card(display_frame)
box_speed.grid(row=0, column=1, sticky="nsew", padx=(P(14), P(0)))
speed_head = tk.Frame(box_speed, bg=CARD)
speed_head.pack(fill="x", padx=P(30), pady=(P(18), P(0)))
tk.Label(speed_head, text="WALKING SPEED", font=(SANS, F(16), "bold"), fg=MUTED, bg=CARD).pack(side="left")
result_badge = tk.Label(speed_head, text="", font=(SANS, F(15), "bold"), bg=CARD, pady=P(4))
result_badge.pack(side="right")
speed_row, speed_label = value_row(box_speed, BIG, AMBER, "m/s", 40)
speed_row.pack(anchor="w", padx=P(26))

# speed scale bar: red < SLOW_THRESHOLD <= blue <= NORMAL_THRESHOLD < green, with a marker at the latest value
scale_canvas = tk.Canvas(box_speed, height=P(58), bg=CARD, highlightthickness=0)
scale_canvas.pack(fill="x", padx=P(30), pady=(P(4), P(16)))
scale_speed = None

def draw_scale(event=None):
    c = scale_canvas
    c.delete("all")
    w = c.winfo_width()
    if w < 50:
        return
    bar_y, bar_h, gap = P(14), P(14), 4
    def x_of(v):
        return min(max(v, 0.0), SCALE_MAX) / SCALE_MAX * w
    edges = [0.0, SLOW_THRESHOLD, NORMAL_THRESHOLD, SCALE_MAX]
    for i, color in enumerate(SCALE_COLORS):
        x0 = x_of(edges[i]) + (gap / 2 if i else 0)
        x1 = x_of(edges[i + 1]) - (gap / 2 if i < 2 else 0)
        c.create_rectangle(x0, bar_y, x1, bar_y + bar_h, fill=color, width=0)
    for v, anchor in ((0.0, "nw"), (SLOW_THRESHOLD, "n"), (NORMAL_THRESHOLD, "n"), (SCALE_MAX, "ne")):
        label = f"{v:g}"
        c.create_text(x_of(v), bar_y + bar_h + P(8), text=label, anchor=anchor, fill=MUTED, font=(MONO, F(12)))
    if scale_speed is not None:
        x = x_of(scale_speed)
        c.create_rectangle(x - 3, bar_y - 8, x + 3, bar_y + bar_h + 8, fill="#FFFFFF", width=0)

scale_canvas.bind("<Configure>", draw_scale)

# --- Values from the cameras (step length / step width / cadence / step count) ---
gait_frame = tk.Frame(page, bg=BG)
gait_frame.pack(fill="x", pady=(P(16), P(0)))

def make_gait_box(column, title, unit):
    gait_frame.columnconfigure(column, weight=1, uniform="gait")
    box = card(gait_frame)
    box.grid(row=0, column=column, sticky="nsew", padx=(0 if column == 0 else 10, 0 if column == 3 else 10))
    tk.Label(box, text=title, font=(SANS, F(13), "bold"), fg=MUTED, bg=CARD).pack(anchor="w", padx=P(22), pady=(P(12), P(0)))
    row, value = value_row(box, 28 if COMPACT else 34, BLUE, unit, 17)
    row.pack(anchor="w", padx=P(20), pady=(P(0), P(10)))
    return value

step_length_label = make_gait_box(0, "STEP LENGTH", "m")
step_width_label = make_gait_box(1, "STEP WIDTH", "m")
cadence_label = make_gait_box(2, "CADENCE", "steps/min")
steps_label = make_gait_box(3, "STEPS", "steps")
# extra values from the PC (blank if none), shown on one line below the boxes
extra_label = tk.Label(status_frame if COMPACT else page, text="", font=(MONO, F(14)), fg=BLUE, bg=BG, anchor="w")
if COMPACT:
    extra_label.pack(side="right")
else:
    extra_label.pack(fill="x", pady=(P(6), P(0)))
show_gait()

# --- Bottom row: on-screen buttons (left) + history table (right) ---
bottom_frame = tk.Frame(page, bg=BG)
bottom_frame.pack(fill="both", expand=True, pady=(P(16), P(0)))

def screen_press(action):
    event_queue.put((action, time.monotonic()))

button_frame = tk.Frame(bottom_frame, bg=BG, width=P(330))
button_frame.pack(side="left", fill="y", padx=(P(0), P(26)))
button_frame.pack_propagate(False)
btn_style = dict(fg="white", activeforeground="white", bd=0, relief="flat", highlightthickness=0, cursor="hand2")
start_btn = tk.Button(button_frame, text="START", font=(SANS, F(30), "bold"), bg="#1E8E3E", activebackground="#27B04D",
                      command=lambda: screen_press("start"), **btn_style)
start_btn.pack(fill="both", expand=True)
small_btns = tk.Frame(button_frame, bg=BG)
small_btns.pack(fill="x", pady=(P(14), P(0)))
small_btns.columnconfigure(0, weight=1, uniform="btn")
small_btns.columnconfigure(1, weight=1, uniform="btn")
stop_btn = tk.Button(small_btns, text="STOP", font=(SANS, F(22), "bold"), bg="#C62828", activebackground="#E53935",
                     pady=P(16), command=lambda: screen_press("stop"), **btn_style)
stop_btn.grid(row=0, column=0, sticky="nsew", padx=(P(0), P(7)))
cancel_btn = tk.Button(small_btns, text="CANCEL", font=(SANS, F(18), "bold"), bg="#20252D", activebackground="#2C333D",
                       pady=P(16), command=cancel_action, **btn_style)
cancel_btn.config(fg=TEXT, activeforeground=TEXT)
cancel_btn.grid(row=0, column=1, sticky="nsew", padx=(P(7), P(0)))

# --- History Table ---
history_frame = card(bottom_frame)
history_frame.pack(side="left", fill="both", expand=True)
history_title = tk.Label(history_frame, text="ประวัติการทดสอบ", font=(THAI, F(13), "bold"), fg=MUTED, bg=CARD)
history_title.pack(anchor="w", padx=P(20), pady=(P(10), P(4)))

style = ttk.Style()
style.theme_use("clam")
style.layout("History.Treeview", [("Treeview.treearea", {"sticky": "nswe"})])  # no border
style.configure("History.Treeview", background=CARD, foreground=TEXT, fieldbackground=CARD,
                rowheight=P(27), font=(MONO, F(12)), borderwidth=0)
style.configure("History.Treeview.Heading", background=CARD, foreground=MUTED, font=(THAI, F(12)),
                relief="flat", borderwidth=0)
style.map("History.Treeview.Heading", background=[("active", CARD)])
style.map("History.Treeview", background=[("selected", "#243042")])

columns = ("no", "time", "duration", "speed", "eval", "step_length", "step_width", "cadence", "steps")
tree = ttk.Treeview(history_frame, columns=columns, show="headings", height=5 if COMPACT else HISTORY_ROWS, style="History.Treeview")
if COMPACT:
    # small screen: main columns only (the camera values are already in the boxes above)
    tree.configure(displaycolumns=("no", "time", "duration", "speed", "eval"))
headings = {"no": ("ครั้งที่", 70), "time": ("เวลาบันทึก", 210), "duration": ("วินาที", 90), "speed": ("m/s", 80),
            "eval": ("ผลการประเมิน", 240), "step_length": ("Step len", 100), "step_width": ("Step width", 110),
            "cadence": ("Cadence", 100), "steps": ("ก้าว", 60)}
for col, (text, width) in headings.items():
    tree.heading(col, text=text, anchor="w")
    tree.column(col, width=P(width), anchor="w", stretch=True)
tree.pack(fill="both", expand=True, padx=P(12), pady=(P(0), P(10)))
# colour by evaluation + highlight the latest row
for kind, (fg, _) in RESULT_COLORS.items():
    tree.tag_configure(kind, foreground=fg)
tree.tag_configure("latest", background="#1B3A2A", font=(MONO, F(12), "bold"))

history_items = {}  # test number -> table row

def add_history_row(test_no, values):
    # show the latest entry on top and keep only HISTORY_ROWS entries
    for item in tree.get_children():
        tree.item(item, tags=tuple(t for t in tree.item(item, "tags") if t != "latest"))
    kind = eval_kind(str(values[4]))
    history_items[str(test_no)] = tree.insert("", 0, values=values, tags=("latest", kind) if kind else ("latest",))
    for item in tree.get_children()[HISTORY_ROWS:]:
        history_items.pop(str(tree.set(item, "no")), None)
        tree.delete(item)

def update_history_gait(test_no, gait):
    item = history_items.get(str(test_no))
    if item and tree.exists(item):
        for column in ("speed", "eval", "step_length", "step_width", "cadence", "steps"):
            tree.set(item, column, gait[column])
        kind = eval_kind(gait["eval"])
        if kind:  # colour by evaluation, as rows loaded from the CSV are
            tree.item(item, tags=tuple(tree.item(item, "tags")) + (kind,))

def load_history():
    # load past history from the CSV at startup
    if not os.path.isfile(CSV_FILE):
        return
    try:
        with open(CSV_FILE, newline='', encoding='utf-8') as file:
            rows = list(csv.reader(file))[1:]
    except Exception as e:
        print(f"Error reading file: {e}")
        return
    for row in rows[-HISTORY_ROWS:]:
        if len(row) < 5:
            continue
        row = row + [""] * (len(CSV_HEADER) - len(row))
        add_history_row(row[0], (row[0], row[1], row[3], row[4], row[5], row[6], row[7], row[8], row[9]))

load_history()

# Esc on the keyboard = cancel a test started by mistake
root.bind("<Escape>", lambda e: cancel_action())

# --- Real-time updates (current clock + walking timer) ---
def update_timer():
    # 1. handle events from the buttons and the PC (in the main thread only)
    while True:
        try:
            action, payload = event_queue.get_nowait()
        except queue.Empty:
            break
        if action == "start":
            start_action(payload)
        elif action == "stop":
            stop_action(payload)
        elif action == "cancel":
            cancel_action()
        elif action == "result":
            result_action(payload)
        elif action == "pc_status":
            set_pc_status(payload)
        elif action == "send_failed":
            expire_result(payload)

    # 2. update the current clock at the top right
    current_datetime = datetime.now().strftime(CLOCK_FMT)
    clock_label.config(text=current_datetime)

    # 3. update the timer while walking (the speed comes from the PC's analysis after STOP)
    if is_running:
        current_time = time.monotonic() - start_time
        time_label.config(text=f"{current_time:.2f}")
        if current_time > MAX_TIME_S:
            cancel_action(f"Timeout (> {MAX_TIME_S:.0f} s)")

    root.after(50, update_timer)

# start the button-reading thread once the GUI is built
threading.Thread(target=button_poller, daemon=True).start()

# start the result receiver and the sender for the PC
if PC_ENABLED:
    start_result_server()
    threading.Thread(target=sender_worker, daemon=True).start()
    def heartbeat():
        # check every 15 s whether the PC is online (when not testing)
        if not is_running and send_queue.empty():
            send_to_pc({"event": "hello"})
        root.after(15000, heartbeat)
    heartbeat()

update_timer()

try:
    root.mainloop()
finally:
    GPIO.cleanup()
