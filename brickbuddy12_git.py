"""
BrickBuddy sorting station - runs on the Raspberry Pi.

It serves the BrickBuddy website and does the sorting in the background:
photo -> Brickognize -> your CSV -> which bag (camera picks the color).

v10: the camera only takes the full photo when a brick is in front of it.
When a brick is detected the Pico gets STOP. Once the brick has been dealt
with the Pico gets a bag number and START (bag 0 = discharge pile, used for
bricks that aren't in the set or can't be identified). Then we wait for the
Pico to send DONE, and send GO to start the motors again.

Run with:   python3 brickbuddy12.py
Then open:  http://<your-pi>:5000   on any phone/laptop on the same Wi-Fi.

Needs:  pip install requests flask pyserial --break-system-packages
        Pillow, OpenCV and NumPy (sudo apt install python3-pil python3-opencv python3-numpy)
"""

import csv
import io
import math
import subprocess
import threading
import time
import serial
import cv2
import numpy as np
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ser = serial.Serial("/dev/ttyAMA0", 115200, timeout=2)
time.sleep(2)
uart_lock = threading.Lock()  # Prevent overlapping UART commands from web + worker threads.


def send_to_pico(bag_number):
    message = str(bag_number) + "\n"
    with uart_lock:
        ser.write(message.encode())
        ser.flush()
    print(f"Sent bag {bag_number} to Pico")


def send_sort_command(bag_number):
    """Send the bag number, then START."""
    bag_number = str(bag_number)

    if bag_number not in ["0", "1", "2", "3", "4"]:
        print("Invalid bag number:", bag_number)
        return False

    with uart_lock:
        # If the website Stop button was pressed during identification, do not
        # send a later bag/START command that would restart the Pico.
        if stop_event.is_set():
            print("Sorter stop requested; skipping bag/START command")
            return False
        ser.reset_input_buffer()          # forget old messages so we only see a fresh DONE
        commands = bag_number + "\nSTART\n"
        ser.write(commands.encode())
        ser.flush()

    print(f"Sent bag {bag_number} and START to Pico")

    return True


def send_stop_command():
    """Tell the Pico to stop (called as soon as a brick is detected)."""
    with uart_lock:
        ser.write(b"STOP\n")
        ser.flush()
    print("Sent STOP to Pico")


def send_go_command():
    """Tell the Pico to start all of its motors."""
    with uart_lock:
        # Do not restart the motors after a website Stop request.
        if stop_event.is_set():
            print("Sorter stop requested; skipping GO command")
            return
        ser.write(b"GO\n")
        ser.flush()
    print("Sent GO to Pico")


def wait_for_done():
    """Wait for the Pico to send DONE over UART. Returns True if it did."""
    set_status("Waiting for the Pico to finish...")
    deadline = time.time() + DONE_TIMEOUT
    while not stop_event.is_set() and time.time() < deadline:
        line = ser.readline().decode(errors="ignore").strip()   # waits up to 2s per try
        if line:
            print(f"  Pico says: {line}")
        if line.upper() == "DONE":
            return True
    if not stop_event.is_set():
        print(f"  No DONE from the Pico after {DONE_TIMEOUT}s - carrying on anyway")
    return False


import requests
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image, ImageChops, ImageDraw, ImageFilter

# ---------------- SETTINGS ----------------
HERE = Path(__file__).resolve().parent
SITE_DIR = HERE / "brickbuddy_site"
CSV_NAME = "Lego1 - Legopartlist.csv"      # looked for next to this file, then one folder up
PHOTO_FILE = str(HERE / "brick.jpg")
MIN_CONFIDENCE = 0.50           # ignore guesses Brickognize is unsure about
PORT = 5000
CAMERA = "0"                    # camera number: 0 if only one camera is plugged in

# Brick presence detection: fixed empty-belt reference + connected changed regions.
# Put empty_belt_reference.jpg in the same folder as this server file.
REFERENCE_FILE = HERE / "empty_belt_reference.jpg"
CURRENT_REFERENCE_FILE = HERE / "empty_belt_reference_current.jpg"
PRESENCE_FILE = str(HERE / "presence.jpg")
PRESENCE_MASK_FILE = str(HERE / "presence_mask.jpg")
PRESENCE_WIDTH = 640
PRESENCE_HEIGHT = 360
PRESENCE_DIFF = 30          # pixel difference threshold (0-255)
MIN_OBJECT_AREA = 150       # minimum connected changed region in pixels
FRAMES_REQUIRED = 1         # one detection check, followed by one confirmation check
POLL_SECONDS = 0.3
SETTLE_SECONDS = 0.6
DONE_TIMEOUT = 30          # max seconds to wait for the Pico to say DONE
STARTUP_DELAY = 60         # seconds to run the motors before looking for the first brick

# Camera region used for brick-presence detection.
# This is the adjusted polygon that excludes part of the upper-right edge.
POLYGON = [
    (0.02, 0.97),
    (0.30, 0.50),
    (0.40, 0.485),
    (0.88, 0.50),
    (0.88, 0.97)
]

# Column names from your sheet (lowercase, extra spaces don't matter)
COL_SET = "lego set id"
COL_BRICK = "element id"
COL_QTY = "quantity"
COL_COLOR = "color"
COL_BAG = "bag"
COL_SEQ = "sequence"

BRICKOGNIZE_URL = "https://api.brickognize.com/predict/"

# What each LEGO color looks like (approximate RGB). The camera's photo is
# compared against these. If a color keeps getting mixed up, look at the
# "photo RGB" printed in the terminal for that brick and nudge the numbers.
# Names must match your CSV's Color column (capitals don't matter).
COLOR_RGB = {
    "black": (5, 19, 29),
    "white": (255, 255, 255),
    "red": (201, 26, 9),
    "dark red": (114, 14, 15),
    "blue": (0, 85, 191),
    "dark blue": (10, 52, 99),
    "medium blue": (90, 147, 219),
    "dark azure": (7, 139, 201), "medium azure": (54, 174, 191),
    "yellow": (242, 205, 55),
    "bright light orange": (248, 187, 61),
    "orange": (254, 138, 24),
    "dark orange": (169, 85, 0),
    "green": (35, 120, 65),
    "dark green": (24, 70, 50),
    "bright green": (75, 159, 74),
    "lime": (187, 233, 11),
    "sand green": (160, 188, 172),
    "olive green": (155, 154, 90),
    "reddish brown": (88, 42, 18),
    "brown": (124, 80, 58),
    "tan": (228, 205, 158),
    "dark tan": (149, 138, 115),
    "nougat": (208, 145, 104),
    "medium nougat": (170, 125, 85),
    "light bluish gray": (160, 165, 169),
    "dark bluish gray": (108, 110, 104),
    "light gray": (155, 161, 157), "dark gray": (99, 95, 98),
    "pink": (255, 148, 194),
    "dark pink": (200, 80, 155),
    "purple": (136, 62, 160),
    "dark purple": (63, 54, 145),
}
# ------------------------------------------

app = Flask(__name__, static_folder=str(SITE_DIR), static_url_path="")

import logging
logging.getLogger("werkzeug").setLevel(logging.ERROR)   # hide the /api/status spam

lock = threading.Lock()
stop_event = threading.Event()
placed = defaultdict(int)       # how many of each brick/bag sorted so far

state = {
    "running": False,
    "set_id": "",
    "status": "Ready to begin",
    "current": None,            # latest result
    "history": [],              # older results, newest first
    "counts": [0, 0, 0, 0],     # pieces placed in bags 1-4 (within the set's quantities)
    "unassigned": 0,            # pieces whose bag is 0 / not 1-4
    "extras": 0,                # pieces that went to a bag after it was already full
    "identified": 0,            # bricks the camera/Brickognize recognized
}


# ---------------- CSV ----------------
def find_csv():
    for folder in (HERE, HERE.parent, Path.cwd()):
        path = folder / CSV_NAME
        if path.exists():
            return path
    return None


def load_parts(chosen_set):
    """
    Return {brick_id: [rows]} for just the chosen set, ordered by sequence.
    Skips title rows, cleans up stray spaces, ignores exact duplicate rows.
    """
    path = find_csv()
    if path is None:
        raise FileNotFoundError(f"Can't find {CSV_NAME} (looked next to the script and one folder up)")
    parts = defaultdict(list)
    seen = set()
    header = None
    with open(path, newline="", encoding="utf-8-sig") as f:
        for raw in csv.reader(f):
            cells = [c.strip() for c in raw]
            if any(c.lower() == COL_BRICK for c in cells):
                header = [c.lower() for c in cells]
                continue
            if header is None or not any(cells):
                continue
            row = dict(zip(header, cells))
            if row.get(COL_SET) != chosen_set:
                continue
            key = tuple(cells)
            if key in seen:
                continue
            seen.add(key)
            parts[row[COL_BRICK]].append(row)
    for rows in parts.values():
        rows.sort(key=lambda r: int(r.get(COL_SEQ) or 1))
    return parts


# ---------------- camera + Brickognize ----------------
def take_photo():
    subprocess.run(
        ["rpicam-still", "--camera", CAMERA, "-n", "-t", "2000", "-o", PHOTO_FILE],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


# ---------------- brick presence detection ----------------
def take_small_photo(path):
    """Capture a presence-check image using the same rpicam-still method as before."""
    last_error = ""
    for attempt in range(3):
        result = subprocess.run(
            ["rpicam-still", "--camera", CAMERA, "-n", "-t", "200",
             "--width", str(PRESENCE_WIDTH),
             "--height", str(PRESENCE_HEIGHT), "-o", path],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
        )
        if result.returncode == 0:
            return
        last_error = result.stderr.strip()
        print(f"  Camera attempt {attempt + 1} failed: {last_error[-300:]}")
        time.sleep(1)
    raise subprocess.CalledProcessError(1, "rpicam-still", stderr=last_error)


def make_belt_mask(width, height):
    """Create a mask that includes only the existing conveyor detection polygon."""
    points = np.array(
        [[(int(x * width), int(y * height)) for x, y in POLYGON]],
        dtype=np.int32,
    )
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, points, 255)
    return mask


def load_presence_reference(reference_path=REFERENCE_FILE):
    """Load an empty-conveyor reference and prepare its grayscale image/mask."""
    if not reference_path.exists():
        raise FileNotFoundError(
            f"Missing {reference_path.name}. Put it next to the BrickBuddy server."
        )

    reference = cv2.imread(str(reference_path))
    if reference is None:
        raise RuntimeError(f"Could not open {reference_path.name}.")

    reference = cv2.resize(
        reference, (PRESENCE_WIDTH, PRESENCE_HEIGHT)
    )
    reference_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    belt_mask = make_belt_mask(PRESENCE_WIDTH, PRESENCE_HEIGHT)
    return reference_gray, belt_mask


# Load the original reference when the server starts. It will be refreshed
# with a new empty-belt photo before presence monitoring begins.
REFERENCE_GRAY, BELT_MASK = load_presence_reference()


def refresh_presence_reference():
    """Capture a fresh empty-belt image and use it as the new detection baseline."""
    global REFERENCE_GRAY, BELT_MASK

    take_small_photo(str(CURRENT_REFERENCE_FILE))
    REFERENCE_GRAY, BELT_MASK = load_presence_reference(CURRENT_REFERENCE_FILE)
    print("Captured a fresh empty-belt reference.")


def detect_brick_in_current_photo():
    """Compare the current camera image with the empty reference.

    Returns (detected, largest_connected_changed_area).
    """
    current = cv2.imread(PRESENCE_FILE)
    if current is None:
        raise RuntimeError("Could not read the latest presence camera image.")

    current = cv2.resize(
        current, (PRESENCE_WIDTH, PRESENCE_HEIGHT)
    )
    current_gray = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)

    # Blur slightly to reduce the conveyor's fine dotted texture.
    reference_blur = cv2.GaussianBlur(REFERENCE_GRAY, (5, 5), 0)
    current_blur = cv2.GaussianBlur(current_gray, (5, 5), 0)

    # Compensate for a small overall brightness shift between images.
    signed_difference = (
        current_blur.astype(np.int16) - reference_blur.astype(np.int16)
    )
    belt_pixels = BELT_MASK > 0
    brightness_shift = int(np.median(signed_difference[belt_pixels]))

    adjusted_current = np.clip(
        current_blur.astype(np.int16) - brightness_shift, 0, 255
    ).astype(np.uint8)

    difference = cv2.absdiff(reference_blur, adjusted_current)

    # Keep only changed pixels inside the conveyor polygon.
    _, changed = cv2.threshold(
        difference, PRESENCE_DIFF, 255, cv2.THRESH_BINARY
    )
    changed = cv2.bitwise_and(changed, BELT_MASK)

    # Remove isolated specks and connect nearby changed pixels.
    kernel = np.ones((3, 3), np.uint8)
    changed = cv2.morphologyEx(changed, cv2.MORPH_OPEN, kernel)
    changed = cv2.morphologyEx(changed, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(
        changed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    largest_area = max(
        (cv2.contourArea(contour) for contour in contours),
        default=0,
    )

    # Save the mask for troubleshooting if detection needs tuning.
    cv2.imwrite(PRESENCE_MASK_FILE, changed)

    return largest_area >= MIN_OBJECT_AREA, largest_area


def brick_in_view():
    """Capture one frame and check for a connected region that differs from empty belt."""
    take_small_photo(PRESENCE_FILE)
    detected, largest_area = detect_brick_in_current_photo()
    print(f"  presence check: largest changed region = {largest_area:.0f} pixels")
    return detected


def wait_for_brick():
    """Wait until a brick is present in FRAMES_REQUIRED consecutive camera checks."""
    set_status("Waiting for a brick...")
    consecutive_detections = 0

    while not stop_event.is_set():
        if brick_in_view():
            consecutive_detections += 1
        else:
            consecutive_detections = 0

        if consecutive_detections >= FRAMES_REQUIRED:
            # Let the brick settle, then verify it is still present.
            stop_event.wait(SETTLE_SECONDS)
            if stop_event.is_set():
                return False
            if brick_in_view():
                return True
            consecutive_detections = 0

        stop_event.wait(POLL_SECONDS)

    return False


def identify_brick():
    """Send a shrunken copy of the photo to Brickognize, return (part id, name, score) or None."""
    # The camera photo is huge; a smaller copy uploads much faster and identifies just as well.
    img = Image.open(PHOTO_FILE).convert("RGB")
    img.thumbnail((800, 800))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=90)
    data = buf.getvalue()

    last_error = None
    for attempt in range(3):
        try:
            resp = requests.post(
                BRICKOGNIZE_URL,
                files={"query_image": ("brick.jpg", data, "image/jpeg")},
                timeout=(10, 60),          # 10s to connect, 60s to send and get a reply
            )
            resp.raise_for_status()
            break
        except requests.RequestException as e:
            last_error = e
            print(f"  Brickognize attempt {attempt + 1} failed: {e}")
            time.sleep(1)
    else:
        raise last_error

    items = resp.json().get("items", [])
    items = [i for i in items if i.get("type", "part") == "part"]
    if not items:
        return None
    best = items[0]
    if best.get("score", 0) < MIN_CONFIDENCE:
        return None
    return best["id"], best.get("name", ""), best.get("score", 0)


# ---------------- color detection ----------------
def rgb_to_lab(rgb):
    """Convert RGB to Lab, a color space where distance matches how different colors look."""
    def lin(c):
        c /= 255
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (lin(c) for c in rgb)
    x = (0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.95047
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    z = (0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.08883

    def f(t):
        return t ** (1 / 3) if t > 0.008856 else 7.787 * t + 16 / 116
    fx, fy, fz = f(x), f(y), f(z)
    return 116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)


def lab_distance(a, b):
    return math.dist(a, b)


def median(values):
    values = sorted(values)
    return values[len(values) // 2]


def brick_color_from_photo():
    """
    Return the brick's typical RGB color from the photo. The edges of the photo
    are treated as the background; pixels in the middle that differ from it are
    treated as the brick.
    """
    img = Image.open(PHOTO_FILE).convert("RGB")
    img.thumbnail((160, 160))
    w, h = img.size
    px = img.load()
    labs = {(x, y): rgb_to_lab(px[x, y]) for x in range(w) for y in range(h)}

    edge = max(2, int(min(w, h) * 0.08))
    border = [labs[(x, y)] for x in range(w) for y in range(h)
              if x < edge or y < edge or x >= w - edge or y >= h - edge]
    bg = tuple(median([p[i] for p in border]) for i in range(3))

    x0, x1, y0, y1 = int(w * 0.15), int(w * 0.85), int(h * 0.15), int(h * 0.85)
    brick = [(x, y) for x in range(x0, x1) for y in range(y0, y1)
             if lab_distance(labs[(x, y)], bg) > 18]
    if len(brick) < 0.01 * w * h:       # nothing stands out: just use the center
        cx0, cx1, cy0, cy1 = int(w * 0.35), int(w * 0.65), int(h * 0.35), int(h * 0.65)
        brick = [(x, y) for x in range(cx0, cx1) for y in range(cy0, cy1)]
    return tuple(median([px[x, y][i] for x, y in brick]) for i in range(3))


def detect_color(candidates):
    """Pick whichever of the candidate colors is closest to what the camera sees."""
    known = [c for c in candidates if c.lower() in COLOR_RGB]
    for c in candidates:
        if c.lower() not in COLOR_RGB:
            print(f"  (No reference color for '{c}' - add it to COLOR_RGB)")
    if not known:
        return candidates[0]
    rgb = brick_color_from_photo()
    lab = rgb_to_lab(rgb)
    best = min(known, key=lambda c: lab_distance(lab, rgb_to_lab(COLOR_RGB[c.lower()])))
    print(f"  Color check: looks {best} (photo RGB {rgb[0]},{rgb[1]},{rgb[2]}; "
          f"choices were {', '.join(candidates)})")
    return best


# ---------------- sorting logic ----------------
def pick_row(rows):
    """
    Decide which CSV row (bag) this brick belongs to.
    - If the brick has more than one color in the set, the camera picks the closest color.
    - If the same brick is split across bags (sequence 1, 2...), fill sequence 1 first.
    - If every bag for it is already full, the extra piece goes to the first matching row.
    Returns (row, count_in_bag, is_extra).
    """
    colors = sorted({r[COL_COLOR] for r in rows if r.get(COL_COLOR)})
    if len(colors) > 1:
        color = detect_color(colors)
        rows = [r for r in rows if r.get(COL_COLOR) == color]

    for r in rows:
        key = (r[COL_BRICK], r.get(COL_COLOR, ""), r[COL_BAG], r.get(COL_SEQ, ""))
        if placed[key] < int(r[COL_QTY]):
            placed[key] += 1
            return r, placed[key], False
    return rows[0], None, True


def set_status(text):
    with lock:
        state["status"] = text


def publish(result):
    result["time"] = datetime.now().strftime("%H:%M:%S")
    with lock:
        if state["current"]:
            state["history"].insert(0, state["current"])
            del state["history"][30:]
        state["current"] = result
        state["status"] = result.get("summary", state["status"])


def run_one_cycle(parts):
    """One photo -> identify -> bag. Returns False if the camera is broken (stop)."""
    set_status("Taking a photo...")
    try:
        take_photo()
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        publish({"kind": "error", "text": f"Camera error: {e}",
                 "summary": "Camera error"})
        print(f"Camera error: {e}")
        return False

    set_status("Identifying the brick...")
    try:
        found = identify_brick()
    except requests.RequestException as e:
        send_sort_command(0)      # couldn't reach Brickognize -> discharge pile, and restart the Pico
        publish({"kind": "error", "text": f"Couldn't reach Brickognize: {e} - sent to the discharge pile.",
                 "summary": "Couldn't reach Brickognize"})
        print(f"Couldn't reach Brickognize: {e} -> sending to discharge pile")
        return True

    if found is None:
        send_sort_command(0)      # couldn't identify -> discharge pile, and restart the Pico
        publish({"kind": "unknown", "text": "Couldn't identify that one - sent to the discharge pile.",
                 "summary": "Couldn't identify that brick"})
        print("Couldn't identify that one -> sending to discharge pile")
        return True

    brick_id, name, score = found
    base = {"brick_id": brick_id, "name": name, "score": round(score * 100)}
    with lock:
        state["identified"] += 1
    print(f"Brick {brick_id} ({name}), confidence {score:.0%}")

    if brick_id not in parts:
        send_sort_command(0)
        publish({**base, "kind": "reject", "text": "Not part of this set - rejected",
                 "summary": f"{brick_id} isn't in this set"})
        print("  Not part of this set -> sending to discharge pile")
        return True

    row, count, is_extra = pick_row(parts[brick_id])
    bag = row[COL_BAG]
    color = row.get(COL_COLOR, "")

    # Brick identified -> send the bag number and START to the Pico
    if bag.isdigit() and 1 <= int(bag) <= 4:
        send_sort_command(bag)
    else:
        send_sort_command(0)      # no valid bag -> discharge pile, and restart the Pico

    with lock:
        if is_extra:
            state["extras"] += 1
        elif bag.isdigit() and 1 <= int(bag) <= 4:
            state["counts"][int(bag) - 1] += 1
        else:
            state["unassigned"] += 1
    publish({**base, "kind": "bag", "bag": bag, "color": color, "extra": is_extra,
             "count": count, "qty": row[COL_QTY],
             "summary": f"{brick_id} sorted into Bin {bag}"})
    tag = f" [{color}]" if color else ""
    print(f"  -> BAG {bag}{tag}  " + ("(extra piece)" if is_extra else f"({count}/{row[COL_QTY]})"))
    return True


def startup_wait():
    """Let the motors run for STARTUP_DELAY seconds before looking for bricks. Returns False if stopped."""
    for remaining in range(STARTUP_DELAY, 0, -1):
        if stop_event.is_set():
            return False
        set_status(f"Motors running - checking for bricks in {remaining}s...")
        stop_event.wait(1)
    return True


def worker_loop(parts):
    try:
        send_go_command()                         # start all motors as soon as sorting begins
        if not startup_wait():                    # run the motors for a while first
            return                                # stopped during the wait

        # Establish a fresh baseline once startup has finished and the belt is empty.
        refresh_presence_reference()

        while not stop_event.is_set():
            if not wait_for_brick():
                break
            send_stop_command()                   # brick detected -> stop the Pico
            if not run_one_cycle(parts):          # identify + send bag number and START
                break
            done_received = wait_for_done()       # Pico finished sorting the brick
            if stop_event.is_set():
                break

            if done_received:
                # The conveyor is empty after DONE. Let it settle, then refresh
                # the reference before starting the motors for the next cycle.
                stop_event.wait(0.5)
                if stop_event.is_set():
                    break
                refresh_presence_reference()
            else:
                print("Skipping reference refresh because the Pico did not send DONE.")

            send_go_command()                     # start the motors again
    except (subprocess.CalledProcessError, FileNotFoundError, RuntimeError) as e:
        publish({"kind": "error", "text": f"Camera error: {e}",
                 "summary": "Camera error"})
        print(f"Camera error: {e}")
    finally:
        with lock:
            state["running"] = False
            state["status"] = "Sorting stopped"


def reset_progress(set_id):
    placed.clear()
    with lock:
        state.update(set_id=set_id, current=None, history=[], counts=[0, 0, 0, 0],
                     unassigned=0, extras=0, identified=0, status="Ready to begin")


# ---------------- web routes ----------------
@app.get("/")
def home():
    return send_from_directory(SITE_DIR, "index.html")


@app.get("/api/health")
def api_health():
    return jsonify(ok=True, message="BrickBuddy Pi server is running")


@app.get("/api/status")
def api_status():
    with lock:
        snap = dict(state)
        snap["counts"] = list(state["counts"])
        snap["history"] = state["history"][:10]
        snap["sorted"] = sum(state["counts"])
    return jsonify(snap)


@app.post("/api/start")
def api_start():
    body = request.get_json(silent=True) or {}
    set_id = str(body.get("set_id", "")).strip()
    resume = bool(body.get("resume"))
    with lock:
        if state["running"]:
            return jsonify(error="The sorter is already running."), 400
        same_set = state["set_id"] == set_id
    try:
        parts = load_parts(set_id)
    except OSError as e:
        return jsonify(error=str(e)), 400
    if not parts:
        return jsonify(error=f"No parts found for set {set_id} in {CSV_NAME}."), 400
    if not (resume and same_set):
        reset_progress(set_id)
    stop_event.clear()
    with lock:
        state.update(running=True, set_id=set_id, status="Starting...")
    threading.Thread(target=worker_loop, args=(parts,), daemon=True).start()
    return jsonify(ok=True)


@app.post("/api/stop")
def api_stop():
    # Stop the background worker and immediately tell the Pico to stop its motors.
    stop_event.set()
    try:
        send_stop_command()
    except serial.SerialException as e:
        print(f"UART STOP command failed: {e}")
        return jsonify(ok=False, error=f"Could not send STOP to Pico: {e}"), 500
    return jsonify(ok=True, message="STOP sent to Pico")


@app.post("/api/reset")
def api_reset():
    with lock:
        if state["running"]:
            return jsonify(error="Stop sorting first."), 400
        set_id = state["set_id"]
    reset_progress(set_id)
    return jsonify(ok=True)


if __name__ == "__main__":
    csv_path = find_csv()
    print(f"Using spreadsheet: {csv_path or 'NOT FOUND - put ' + CSV_NAME + ' next to this file'}")
    print(f"Open BrickBuddy on any device on your Wi-Fi: http://<pi-address>:{PORT}")
    app.run(host="0.0.0.0", port=PORT, threaded=True)
