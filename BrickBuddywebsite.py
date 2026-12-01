"""
BrickBuddy sorting station - runs on the Raspberry Pi.

It serves the BrickBuddy website and does the sorting in the background:
photo -> Brickognize -> your CSV -> which bag (camera picks the color).

Run with:   python3 brickbuddy_server.py
Then open:  http://<your-pi>:5000   on any phone/laptop on the same Wi-Fi.

Needs:  pip install requests flask --break-system-packages
        Pillow (usually already installed; otherwise: sudo apt install python3->
"""

import csv
import math
import subprocess
import threading
import time
import serial
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ser = serial.Serial("/dev/ttyAMA0", 115200, timeout=2)
time.sleep(2)
def send_to_pico(bag_number):
    message = str(bag_number) + "\n"
    ser.write(message.encode())
    print(f"Sent bag {bag_number} to Pico")

def send_sort_command(bag_number):
    bag_number = str(bag_number)

    if bag_number not in ["0" "1", "2", "3", "4"]:
        print("Invalid bag number:", bag_number)
        return False

    commands = bag_number + "\nSTART\n"
    ser.write(commands.encode())
    ser.flush()

    print(f"Sent bag {bag_number} and START to Pico")

    return True


import requests
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image

# ---------------- SETTINGS ----------------
HERE = Path(__file__).resolve().parent
SITE_DIR = HERE / "brickbuddy_site"
CSV_NAME = "Lego1 - Legopartlist.csv"      # looked for next to this file, then>
PHOTO_FILE = str(HERE / "brick.jpg")
SECONDS_BETWEEN_BRICKS = 4      # time to swap in the next brick
MIN_CONFIDENCE = 0.50           # ignore guesses Brickognize is unsure about
PORT = 5000

# Column names from your sheet (lowercase, extra spaces don't matter)
COL_SET = "lego set id"
COL_BRICK = "element id"
COL_QTY = "quantity"COL_COLOR = "color"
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

lock = threading.Lock()
stop_event = threading.Event()
placed = defaultdict(int)       # how many of each brick/bag sorted so far

state = {
    "running": False,
    "set_id": "",
    "status": "Ready to begin",  "current": None,            # latest result
    "history": [],              # older results, newest first
    "counts": [0, 0, 0, 0],     # pieces placed in bags 1-4 (within the set's q>
    "unassigned": 0,            # pieces whose bag is 0 / not 1-4
    "extras": 0,                # pieces that went to a bag after it was alread>
    "identified": 0,            # bricks the camera/Brickognize recognized
}


# ---------------- CSV ----------------
def find_csv():
    for folder in (HERE, HERE.parent, Path.cwd()):
        path = folder / CSV_NAME
        if path.exists():
            return path
    return None


def load_parts(chosen_set):  """
    Return {brick_id: [rows]} for just the chosen set, ordered by sequence.
    Skips title rows, cleans up stray spaces, ignores exact duplicate rows.
    """
    path = find_csv()
    if path is None:
        raise FileNotFoundError(f"Can't find {CSV_NAME} (looked next to the scr>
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
            if row.get(COL_SET) != chosen_set:              continue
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
        ["rpicam-still","--camera", "1", "-n", "-t", "2000", "-o", PHOTO_FILE],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def identify_brick():    """Send the photo to Brickognize, return (part id, name, score) or None."""
    with open(PHOTO_FILE, "rb") as img:
        resp = requests.post(
            BRICKOGNIZE_URL,
            files={"query_image": ("brick.jpg", img, "image/jpeg")},
            timeout=30,
        )
    resp.raise_for_status()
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
    """Convert RGB to Lab, a color space where distance matches how different c>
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
    return math.dist(a, b)def median(values):
    values = sorted(values)
    return values[len(values) // 2]


def brick_color_from_photo():
    """
    Return the brick's typical RGB color from the photo. The edges of the photo
    are treated as the background; pixels in the middle that differ from it are>
    """
    img = Image.open(PHOTO_FILE).convert("RGB")
    img.thumbnail((160, 160))
    w, h = img.size
    px = img.load()
    labs = {(x, y): rgb_to_lab(px[x, y]) for x in range(w) for y in range(h)}

    edge = max(2, int(min(w, h) * 0.08))
    border = [labs[(x, y)] for x in range(w) for y in range(h)             if x < edge or y < edge or x >= w - edge or y >= h - edge]
    bg = tuple(median([p[i] for p in border]) for i in range(3))

    x0, x1, y0, y1 = int(w * 0.15), int(w * 0.85), int(h * 0.15), int(h * 0.85)
    brick = [(x, y) for x in range(x0, x1) for y in range(y0, y1)
             if lab_distance(labs[(x, y)], bg) > 18]
    if len(brick) < 0.01 * w * h:       # nothing stands out: just use the cent>
        cx0, cx1, cy0, cy1 = int(w * 0.35), int(w * 0.65), int(h * 0.35), int(h>
        brick = [(x, y) for x in range(cx0, cx1) for y in range(cy0, cy1)]
    return tuple(median([px[x, y][i] for x, y in brick]) for i in range(3))


def detect_color(candidates):
    """Pick whichever of the candidate colors is closest to what the camera see>
    known = [c for c in candidates if c.lower() in COLOR_RGB]
    for c in candidates:
        if c.lower() not in COLOR_RGB:
            print(f"  (No reference color for '{c}' - add it to COLOR_RGB)")
    if not known:
        return candidates[0]  rgb = brick_color_from_photo()
    lab = rgb_to_lab(rgb)
    best = min(known, key=lambda c: lab_distance(lab, rgb_to_lab(COLOR_RGB[c.lo>
    print(f"  Color check: looks {best} (photo RGB {rgb[0]},{rgb[1]},{rgb[2]}; "
          f"choices were {', '.join(candidates)})")
    return best


# ---------------- sorting logic ----------------
def pick_row(rows):
    """
    Decide which CSV row (bag) this brick belongs to.
    - If the brick has more than one color in the set, the camera picks the clo>
    - If the same brick is split across bags (sequence 1, 2...), fill sequence >
    - If every bag for it is already full, the extra piece goes to the first ma>
    Returns (row, count_in_bag, is_extra).
    """
    colors = sorted({r[COL_COLOR] for r in rows if r.get(COL_COLOR)})
    if len(colors) > 1:
        color = detect_color(colors)       rows = [r for r in rows if r.get(COL_COLOR) == color]

    for r in rows:
        key = (r[COL_BRICK], r.get(COL_COLOR, ""), r[COL_BAG], r.get(COL_SEQ, ">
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
            state["history"].insert(0, state["current"])            del state["history"][30:]
        state["current"] = result
        state["status"] = result.get("summary", state["status"])


def run_one_cycle(parts):
    """One photo -> identify -> bag. Returns False if the camera is broken (sto>
    set_status("Taking a photo...")
    try:
        take_photo()
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        publish({"kind": "error", "text": f"Camera error: {e}", "summary": "Cam>
        print(f"Camera error: {e}")
        return False

    set_status("Identifying the brick...")
    try:
        found = identify_brick()
    except requests.RequestException as e:
        publish({"kind": "error", "text": f"Couldn't reach Brickognize: {e}",                "summary": "Couldn't reach Brickognize"})
        print(f"Couldn't reach Brickognize: {e}")
        return True

    if found is None:
        publish({"kind": "unknown", "text": "Couldn't identify that one. Try re>
                 "summary": "Couldn't identify that brick"})
        print("Couldn't identify that one. Try repositioning it.")
        return True

    brick_id, name, score = found
    base = {"brick_id": brick_id, "name": name, "score": round(score * 100)}
    with lock:
        state["identified"] += 1
    print(f"Brick {brick_id} ({name}), confidence {score:.0%}")

    if brick_id not in parts:
        send_sort_command(0)
        
        publish({**base, "kind": "reject", "text": "Not part of this set - reje>
                 "summary": f"{brick_id} isn't in this set"})
        print("  Not part of this set -> sending to reject pile")        return True
            row, count, is_extra = pick_row(parts[brick_id])
    bag = row[COL_BAG]
    color = row.get(COL_COLOR, "")
   # Send the assigned bag number to the Pico
    if bag.isdigit() and 1 <= int(bag) <= 4:
    send_sort_command(bag) 
    
    with lock:
        if is_extra:
            state["extras"] += 1
        elif bag.isdigit() and 1 <= int(bag) <= 4:
            state["counts"][int(bag) - 1] += 1
        else:
            state["unassigned"] += 1
    publish({**base, "kind": "bag", "bag": bag, "color": color, "extra": is_ext>
             "count": count, "qty": row[COL_QTY],
             "summary": f"{brick_id} sorted into Bin {bag}"})
    tag = f" [{color}]" if color else ""
    print(f"  -> BAG {bag}{tag}  " + ("(extra piece)" if is_extra else f"({coun>
    return True def worker_loop(parts):
    try:
        while not stop_event.is_set():
            if not run_one_cycle(parts):
                break
            set_status("Waiting for the next brick...")
            stop_event.wait(SECONDS_BETWEEN_BRICKS)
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
        snap["sorted"] = sum(state["counts"])    return jsonify(snap)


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
    stop_event.set()
    return jsonify(ok=True)


@app.post("/api/reset")
def api_reset():
    with lock:
        if state["running"]:
            return jsonify(error="Stop sorting first."), 400
        set_id = state["set_id"]
    reset_progress(set_id)
    return jsonify(ok=True)if __name__ == "__main__":
    csv_path = find_csv()
    print(f"Using spreadsheet: {csv_path or 'NOT FOUND - put ' + CSV_NAME + ' next to this file'}")
    print(f"Open BrickBuddy on any device on your Wi-Fi: http://<pi-address>:{PORT}")
    app.run(host="0.0.0.0", port=PORT, threaded=True)
        