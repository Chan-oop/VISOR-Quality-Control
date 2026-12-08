# HOW TO RUN (two terminals)
#   Terminal 1 (system Python, has picamera2):
#       /usr/bin/python3 /home/pichan/picam_stream.py
#   Terminal 2 (this file):
#       conda activate yolo
#       python /home/pichan/yolo_server_picam.py
#   Web app: http://10.51.238.40:5000/
#
# v3 - stable can detection and counting, faster than v2
#   1. Detection: a can no longer needs YOLO >= 0.30. A weak YOLO box
#      (>= 0.10) is accepted when YOLO and MobileNet agree on "can".
#      A can that YOLO mislabels as a bottle is no longer thrown away.
#   2. Counting: an object is counted once, then ignored until it has
#      been gone for COUNT_CLEAR_SECONDS (time, not frames), so short
#      detection dropouts can no longer cause double counts.
#   3. Display: the last box is held on screen for BOX_HOLD_SECONDS,
#      so it does not blink on and off.
#   4. Speed: weak boxes are filtered BEFORE MobileNet, and boxes YOLO
#      is very sure about skip MobileNet entirely.
#   5. /save_frame route saves clean camera frames for retraining.
#   6. Overlay: one status strip, plain labels, slim bin-full banner.
#   7. Event log (CSV per day) + report page at /report.
#   8. New web page (templates/index.html, "design B"): bin cards,
#      "Can in view" chips, bin-full alert. It uses /video_web (boxes,
#      counts strip and clock, no banner) and the in-view fields in /counts. The TFT still uses
#      /frame.jpg with the full overlay ("design A").
#   9. Quick pass: items carried past the camera by the arm (about
#      1-1.5 s in view) are counted from 2 sightings within 1.5 s, or
#      from a single very sure sighting. Fresher camera frames (no
#      waiting on the camera script).
#  10. Cans: YOLO is weak on cans, so a can that YOLO weakly calls a
#      "bottle" is rescued when MobileNet is very sure and the box has a
#      can's shape; a clear can (YOLO 0.20+, MobileNet 0.95+) counts
#      from a single frame, like bottles; photos of
#      cans YOLO found hard are saved with labels, ready for retraining.
#  11. Sharper picture: the camera sends 640x480 (picam_stream.py v4).
#      YOLO, MobileNet and the web page use that full picture; the TFT
#      gets a 320x240 copy. Saved training photos are 640x480 too.
#   All tuning values are in the TUNING section below.

import io
import os
import csv
import time
import datetime
import threading
import logging
from collections import deque

import requests
import cv2
import numpy as np
import torch

from flask import (Flask, Response, render_template, jsonify, request,
                   render_template_string)
from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms
from torchvision.models import mobilenet_v3_small

# Excel export (/report.xlsx). Install once on the Pi:
#   conda activate yolo
#   pip install openpyxl
try:
    import openpyxl
    from openpyxl.chart import BarChart, Reference
    from openpyxl.styles import Font, PatternFill, Alignment
    HAVE_EXCEL = True
except ImportError:
    HAVE_EXCEL = False

torch.set_num_threads(4)

# PiCam local server
CAMERA_URL = "http://127.0.0.1:8000/frame.jpg"

# Custom trained model
MODEL_PATH = "/home/pichan/best_ncnn_model"   # NCNN export of best.pt (imgsz=416)
MOBILENET_PATH = "/home/pichan/mobilenet_recycling.pth"

# TFT picture size
WIDTH = 320
HEIGHT = 240

# The camera picture is analysed and shown on the web page at this size
# (sharper than the TFT). Match OUTPUT_SIZE in picam_stream.py.
PROC_WIDTH = 640
PROC_HEIGHT = 480

# How often to fetch a new picture from picam_stream.py (more is wasted:
# YOLO only analyses a few per second)
CAMERA_FETCH_FPS = 15

CAN = "aluminum_can"
BOTTLE = "plastic_bottle"

# =====================================================================
# TUNING
# =====================================================================

# YOLO input size. Should match the imgsz your best.pt was trained with
# (check with the command in the notes). Bigger finds small/far cans
# better but is slower: 320 fastest, 416 middle, 640 slowest.
YOLO_IMGSZ = 384   # multiple of 32 (360 is rounded up to 384); 352 is faster

# YOLO boxes below this confidence are ignored completely
YOLO_CANDIDATE_CONF = 0.05

# Maximum MobileNet checks per frame (each one costs time on the Pi)
MAX_CANDIDATES = 3

# If YOLO is at least this sure, trust it and skip MobileNet (faster).
# Set to 1.01 to always double-check with MobileNet.
YOLO_TRUST_CONF = 0.85
# Only these classes may skip MobileNet. Bottles are always
# double-checked, because people / clothes were being seen as bottles.
YOLO_TRUST_CLASSES = {CAN}

# Ignore boxes bigger than this share of the picture. A real can or
# bottle on the table is about 10-25%; a person close to the camera
# is much bigger. Raise it if a bottle held close is being ignored.
MAX_BOX_FRACTION = 0.45

# GET http://10.51.238.40:5000/save_frame saves the current camera
# frame (no boxes drawn) here, to collect photos for retraining YOLO.
SAVE_DIR = "/home/pichan/can_dataset"

# Event log: one CSV file per day (opens in Excel / Google Sheets).
# Report page: http://10.51.238.40:5000/report
LOG_DIR = "/home/pichan/visor_logs"

# MobileNet must always be at least this sure (per class).
# Bottles are stricter because they were giving false counts.
MOBILE_MIN_CONF = {
    CAN: 0.80,
    BOTTLE: 0.90,
}

# Minimum YOLO confidence for each final class.
# Cans are hard for YOLO, so they get a low floor.
YOLO_MIN_CONF = {
    CAN: 0.10,
    BOTTLE: 0.60,
}

# A bottle only counts when YOLO AND MobileNet both say "bottle".
# (Also stops a can that MobileNet mistakes for a bottle.)
BOTTLE_MUST_AGREE = True

# Below this YOLO confidence, a box only counts if YOLO and MobileNet
# agree on the class AND MobileNet is very sure.
YOLO_STRONG_CONF = 0.30
MOBILE_CONF_FOR_WEAK_YOLO = 0.90

# Counting, tuned for items the arm carries past the camera (about
# 1-1.5 s in view, so only 2-4 frames). An item is counted when EITHER
#   - it is seen COUNT_CONFIRM_HITS times within COUNT_WINDOW_SECONDS, or
#   - one single frame is very sure (QUICK_COUNT_* below).
# The same kind of item is then not counted again until none has been
# seen for COUNT_CLEAR_SECONDS (raise it if one pass is counted twice,
# lower it if two items passing close together are counted as one).
COUNT_CONFIRM_HITS = {
    CAN: 2,
    BOTTLE: 2,
}
COUNT_WINDOW_SECONDS = 1.5
COUNT_CLEAR_SECONDS = 1.0

# "Very sure" single frame: YOLO at least this sure for that class, AND
# MobileNet at least QUICK_COUNT_MOBILE (or skipped because YOLO was
# already sure). Set a value to 1.01 to always need 2 sightings.
QUICK_COUNT_YOLO = {
    CAN: 0.20,     # cans count from one clear frame (raise to 0.35 if
                   # the gripper is ever counted as a can)
    BOTTLE: 0.80,
}
QUICK_COUNT_MOBILE = {
    CAN: 0.95,
    BOTTLE: 0.97,
}

# ---- Can helpers (the YOLO model is weak on cans) ----
# A weak YOLO box that YOLO calls something else is accepted as a CAN
# when MobileNet is at least this sure AND the box has a can's shape and
# size. Catches cans YOLO calls "bottle". Needs 2 sightings to count.
# Set to 1.01 to turn it off.
CAN_RESCUE_MOBILE = 0.97
CAN_ASPECT_STANDING = (1.15, 2.4)   # box height / width, can upright
CAN_ASPECT_LYING = (0.42, 0.87)     # box height / width, can on its side
CAN_AREA = (0.008, 0.30)            # box size as a share of the picture

# Save photos of cans YOLO found hard, each with a YOLO label file
# (boxes already drawn), to retrain YOLO later. Look through them and
# delete wrong ones before training.
AUTO_SAVE_HARD_CANS = True
AUTO_SAVE_DIR = "/home/pichan/can_dataset/auto"
AUTO_SAVE_MIN_GAP = 2.0     # seconds between saved photos
AUTO_SAVE_MAX = 500         # stop saving after this many photos
HARD_CAN_YOLO = 0.50        # "hard" = YOLO below this, or said bottle

# Keep drawing the last box this long after a missed frame
BOX_HOLD_SECONDS = 0.6

# Maximum capacity per container
CAN_LIMIT = 3
BOTTLE_LIMIT = 2

# Print one line per candidate box (useful for tuning; set False later)
DEBUG_CANDIDATES = True

# Box colours (BGR) - same blue/red as the iPhone web app cards
CLASS_COLORS = {
    CAN: (255, 132, 10),     # Blue  #0A84FF
    BOTTLE: (48, 59, 255),   # Red   #FF3B30
}

# Names shown on screen
CLASS_LABELS = {
    CAN: "Can",
    BOTTLE: "Bottle",
}

# Show the confidence % next to each label (handy while tuning)
SHOW_CONFIDENCE = False

# Show the clock in the top-right corner of the video
SHOW_CLOCK = True

# What the web page video shows (the TFT always shows everything).
# The bin-full banner is never drawn on the web video because the
# page shows its own alert.
WEB_SHOW_LABELS = True    # "Can" / "Bottle" tags on the boxes
WEB_SHOW_STATUS = False   # server-drawn strip; off because index.html draws its own

# Top of the TFT reset buttons; the warning banner stays above this
TFT_BUTTON_TOP = 199

# =====================================================================

app = Flask(__name__)
logging.getLogger("werkzeug").setLevel(logging.ERROR)

print("Loading YOLO...")
model = YOLO(MODEL_PATH)
print("YOLO loaded!")
print("Classes:", model.names)

print("Loading MobileNet...")

checkpoint = torch.load(
    MOBILENET_PATH,
    map_location="cpu",
    weights_only=True
)

mobilenet_classes = checkpoint["classes"]

mobilenet = mobilenet_v3_small(weights=None)

mobilenet.classifier[3] = torch.nn.Linear(
    mobilenet.classifier[3].in_features,
    len(mobilenet_classes)
)

mobilenet.load_state_dict(checkpoint["model_state_dict"])
mobilenet.eval()

mobilenet_transform = transforms.Compose([
    transforms.Resize((160, 160)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

print("MobileNet loaded!")
print("MobileNet classes:", mobilenet_classes)

# Shared camera image
camera_frame = None
camera_number = 0

# Shared processed JPEGs: TFT version (full overlay) and web version
# (no bin-full banner - the web page shows its own alert)
processed_jpeg = None
processed_web_jpeg = None
processed_number = 0

# What is in view right now (for the "Can in view" chips on the web page)
in_view = {CAN: False, BOTTLE: False}

camera_lock = threading.Lock()
processed_condition = threading.Condition()

# Recycling counters (protected by count_lock)
recycle_counts = {CAN: 0, BOTTLE: 0}
count_lock = threading.Lock()

# Latest frame exactly as YOLO sees it (for /save_frame)
latest_raw = None
raw_lock = threading.Lock()


# ---------------------------------------------------------------------
# Event log (CSV, one file per day)
#   time, event, item, count, limit, confidence, source
#   Events: Server started / Counted / Bin full / Reset
#   For "Reset" rows, count = how many items were in the bin.
# ---------------------------------------------------------------------
LOG_FIELDS = ["time", "event", "item", "count", "limit",
              "confidence", "source"]
log_lock = threading.Lock()


def limit_for(name):
    return CAN_LIMIT if name == CAN else BOTTLE_LIMIT


def log_path(day):
    return os.path.join(LOG_DIR, f"events_{day}.csv")


def log_event(event, item=None, count="", limit="", confidence="",
              source=""):
    now = datetime.datetime.now()
    row = {
        "time": now.strftime("%Y-%m-%d %H:%M:%S"),
        "event": event,
        "item": CLASS_LABELS.get(item, "") if item else "",
        "count": count,
        "limit": limit,
        "confidence": confidence,
        "source": source,
    }

    try:
        with log_lock:
            os.makedirs(LOG_DIR, exist_ok=True)
            path = log_path(now.date().isoformat())
            new_file = not os.path.exists(path)

            with open(path, "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
                if new_file:
                    writer.writeheader()
                writer.writerow(row)
    except Exception as e:
        # Logging must never stop detection
        print("Log write failed:", e)


def read_events(day):
    path = log_path(day)
    if not os.path.exists(path):
        return []
    with log_lock:
        with open(path, newline="") as f:
            return list(csv.DictReader(f))


def summarize(events):
    """Totals per item for a list of events (any time range)."""
    summary = {}
    full_since = {}

    for name in (CAN, BOTTLE):
        summary[CLASS_LABELS[name]] = {
            "counted": 0,
            "times_bin_full": 0,
            "resets": 0,
            "minutes_full_to_reset": [],
        }

    for e in events:
        item = e.get("item")
        if item not in summary:
            continue
        stats = summary[item]
        t = datetime.datetime.strptime(e["time"], "%Y-%m-%d %H:%M:%S")

        if e["event"] == "Counted":
            stats["counted"] += 1
        elif e["event"] == "Bin full":
            stats["times_bin_full"] += 1
            full_since[item] = t
        elif e["event"] == "Reset":
            stats["resets"] += 1
            if item in full_since:
                wait = (t - full_since.pop(item)).total_seconds()
                stats["minutes_full_to_reset"].append(wait)

    for stats in summary.values():
        waits = stats.pop("minutes_full_to_reset")
        avg = round(sum(waits) / len(waits)) if waits else None
        stats["avg_seconds_full_to_reset"] = avg
        stats["avg_minutes_full_to_reset"] = (       # kept for /report.json
            round(avg / 60, 1) if avg is not None else None)
        stats["avg_full_to_reset_text"] = duration_text(avg)

    return summary


def duration_text(seconds):
    """6 -> "6s", 90 -> "1:30s", 3725 -> "62:05s", None -> "-"."""
    if seconds is None:
        return "\u2013"
    seconds = int(round(seconds))
    if seconds < 60:
        return f"{seconds}s"
    return f"{seconds // 60}:{seconds % 60:02d}s"


TIME_FORMAT = "%Y-%m-%d %H:%M:%S"
MAX_REPORT_DAYS = 366


def event_time(e):
    return datetime.datetime.strptime(e["time"], TIME_FORMAT)


def requested_day():
    """?date=YYYY-MM-DD, default today. Rejects anything else."""
    value = request.args.get("date", "")
    try:
        return datetime.date.fromisoformat(value).isoformat()
    except ValueError:
        return datetime.date.today().isoformat()


def requested_range():
    """Time range from ?from=...&to=... (YYYY-MM-DDTHH:MM), default today.

    Also accepts the old ?date=YYYY-MM-DD (that whole day).
    """
    today = datetime.datetime.combine(datetime.date.today(),
                                      datetime.time())
    start = today
    end = today + datetime.timedelta(hours=23, minutes=59, seconds=59)

    if request.args.get("date"):
        start = datetime.datetime.fromisoformat(requested_day())
        end = start + datetime.timedelta(hours=23, minutes=59, seconds=59)

    try:
        if request.args.get("from"):
            start = datetime.datetime.fromisoformat(request.args["from"])
        if request.args.get("to"):
            end = datetime.datetime.fromisoformat(request.args["to"])
            if end.second == 0:
                end += datetime.timedelta(seconds=59)   # include that minute
    except ValueError:
        pass   # bad input: keep the defaults

    if end < start:
        start, end = end, start

    # Keep reports to at most a year so a typo can't read years of files
    if end - start > datetime.timedelta(days=MAX_REPORT_DAYS):
        start = end - datetime.timedelta(days=MAX_REPORT_DAYS)

    return start, end


def read_events_range(start, end):
    """All logged events between start and end (inclusive), oldest first."""
    events = []
    day = start.date()
    while day <= end.date():
        for e in read_events(day.isoformat()):
            try:
                t = event_time(e)
            except (KeyError, ValueError):
                continue
            if start <= t <= end:
                events.append(e)
        day += datetime.timedelta(days=1)
    return events


def short_day(t):
    """Dec 4 (no leading zero on the day)."""
    return f"{t:%b} {t.day}"


def counts_over_time(events, start, end):
    """Items counted per hour (ranges up to 2 days) or per day.

    Returns {"unit", "rows": [(label, tooltip, excel_label, cans, bottles)]}
    """
    hourly = end - start <= datetime.timedelta(days=2)

    if hourly:
        step = datetime.timedelta(hours=1)
        first = start.replace(minute=0, second=0, microsecond=0)
    else:
        step = datetime.timedelta(days=1)
        first = datetime.datetime.combine(start.date(), datetime.time())

    buckets = {}
    t = first
    while t <= end:
        buckets[t] = [0, 0]
        t += step

    for e in events:
        if e.get("event") != "Counted":
            continue
        t = event_time(e)
        key = (t.replace(minute=0, second=0, microsecond=0) if hourly
               else datetime.datetime.combine(t.date(), datetime.time()))
        if key in buckets:
            if e.get("item") == CLASS_LABELS[CAN]:
                buckets[key][0] += 1
            elif e.get("item") == CLASS_LABELS[BOTTLE]:
                buckets[key][1] += 1

    rows = []
    for t, (cans, bottles) in buckets.items():
        if hourly:
            label = t.strftime("%H:%M")
            if t.hour == 0 and t != first:
                label = short_day(t)
            tip = f"{short_day(t)}, {t:%H:%M}\u2013{t + step:%H:%M}"
            excel = (f"{t:%H:%M}" if start.date() == end.date()
                     else f"{short_day(t)} {t:%H:%M}")
        else:
            label = short_day(t)
            tip = f"{t:%a} {short_day(t)}"
            excel = short_day(t)
        rows.append((label, tip, excel, cans, bottles))

    # Hourly view: skip the empty hours before the first item and after
    # the last one (keep one empty hour on each side)
    if hourly:
        busy = [i for i, r in enumerate(rows) if r[3] or r[4]]
        if busy:
            rows = rows[max(0, busy[0] - 1): busy[-1] + 2]

    return {"unit": "hour" if hourly else "day", "rows": rows}


class PassCounter:
    """Counts an item carried past the camera, once.

    - Counts when the item is seen `confirm_hits` times within
      `window_seconds`, or right away when one sighting is very sure.
      Works with only 2-4 frames, so a fast pass is not missed.
    - After counting, it will not count again until nothing of this kind
      has been seen for `clear_seconds`, so one pass is never counted
      twice.
    """

    def __init__(self, confirm_hits, window_seconds, clear_seconds):
        self.confirm_hits = confirm_hits
        self.window = window_seconds
        self.clear_seconds = clear_seconds
        self.hits = deque()
        self.counted = False
        self.last_seen = None

    def update(self, detected, now, sure=False):
        """Feed one frame. Returns True when a new item should be counted."""
        if detected:
            self.hits.append(now)
            self.last_seen = now

        # Forget sightings older than the window
        while self.hits and now - self.hits[0] > self.window:
            self.hits.popleft()

        if not self.counted:
            if detected and (sure or len(self.hits) >= self.confirm_hits):
                self.counted = True
                return True
        elif (
            self.last_seen is not None
            and now - self.last_seen >= self.clear_seconds
        ):
            # Item has gone: ready for the next one
            self.counted = False
            self.hits.clear()

        return False


def classify_with_mobilenet(img, box):
    # Get YOLO bounding-box coordinates
    x1, y1, x2, y2 = map(int, box.xyxy[0])

    # Keep coordinates inside the image
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(img.shape[1], x2)
    y2 = min(img.shape[0], y2)

    if x2 <= x1 or y2 <= y1:
        return None, 0.0

    # Crop the detected object
    crop = img[y1:y2, x1:x2]

    # Convert OpenCV BGR to RGB
    crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(crop_rgb)

    # Prepare image for MobileNet
    input_tensor = mobilenet_transform(pil_image).unsqueeze(0)

    # Run MobileNet
    with torch.inference_mode():
        output = mobilenet(input_tensor)
        probabilities = torch.softmax(output[0], dim=0)

    class_id = int(probabilities.argmax())
    confidence = float(probabilities[class_id])

    return mobilenet_classes[class_id], confidence


def accept_detection(yolo_name, yolo_conf, mobile_name, mobile_conf):
    """Decide whether a YOLO box + MobileNet result is a real object.

    MobileNet decides the final class. YOLO only has to be confident
    enough that *something* is there for that class.
    """
    if mobile_name not in CLASS_COLORS:
        return False, f"MobileNet class '{mobile_name}' ignored"

    if mobile_conf < MOBILE_MIN_CONF[mobile_name]:
        return False, "MobileNet unsure"

    if mobile_name == BOTTLE and BOTTLE_MUST_AGREE and yolo_name != BOTTLE:
        return False, "bottle needs YOLO and MobileNet to agree"

    if yolo_conf < YOLO_MIN_CONF[mobile_name]:
        return False, f"YOLO too weak for {mobile_name}"

    if yolo_conf < YOLO_STRONG_CONF:
        if yolo_name != mobile_name:
            return False, "weak YOLO and models disagree"
        if mobile_conf < MOBILE_CONF_FOR_WEAK_YOLO:
            return False, "weak YOLO needs MobileNet >= 0.90"

    return True, "ACCEPTED"


def can_shape_ok(x1, y1, x2, y2):
    """True if a box has the shape and size of a can (upright or lying)."""
    w, h = max(1.0, x2 - x1), max(1.0, y2 - y1)
    ratio = h / w
    area = w * h / (PROC_WIDTH * PROC_HEIGHT)
    upright = CAN_ASPECT_STANDING[0] <= ratio <= CAN_ASPECT_STANDING[1]
    lying = CAN_ASPECT_LYING[0] <= ratio <= CAN_ASPECT_LYING[1]
    return (upright or lying) and CAN_AREA[0] <= area <= CAN_AREA[1]


def detect_objects(img):
    """Return (detections, sure, hard).

    detections: list of (class_name, confidence, (x1, y1, x2, y2))
    sure: set of class names seen with a "very sure" box in this frame
    hard: True if a can was found that YOLO had trouble with
    """
    results = model(
        img,
        imgsz=YOLO_IMGSZ,
        conf=YOLO_CANDIDATE_CONF,
        # One box per object, even if YOLO is unsure of the class.
        # Stops a can's "bottle" box from pushing its "can" box out
        # of the candidate list.
        agnostic_nms=True,
        verbose=False
    )

    boxes = results[0].boxes

    # Strongest YOLO boxes first
    order = sorted(
        range(len(boxes)),
        key=lambda i: float(boxes[i].conf[0]),
        reverse=True
    )

    detections = []
    sure = set()
    hard = False
    mobilenet_runs = 0
    lowest_useful = min(YOLO_MIN_CONF.values())

    for i in order:
        box = boxes[i]

        yolo_name = model.names[int(box.cls[0])]
        yolo_conf = float(box.conf[0])

        # Sorted strongest first, so everything after this is weaker too
        if yolo_conf < lowest_useful:
            break

        bx1, by1, bx2, by2 = map(float, box.xyxy[0])

        # A weak box YOLO calls something else can only become a can
        # ("rescue"), so skip it unless it has a can's shape
        rescue = yolo_conf < YOLO_STRONG_CONF and yolo_name != CAN
        if rescue and not (CAN_RESCUE_MOBILE <= 1
                           and can_shape_ok(bx1, by1, bx2, by2)):
            continue

        # Too big to be a can or bottle (usually a person close by)
        if (bx2 - bx1) * (by2 - by1) > MAX_BOX_FRACTION * PROC_WIDTH * PROC_HEIGHT:
            if DEBUG_CANDIDATES:
                print(f"  YOLO {yolo_name} {yolo_conf:.2f} | "
                      f"box too big -> ignored")
            continue

        if yolo_conf >= YOLO_TRUST_CONF and yolo_name in YOLO_TRUST_CLASSES:
            # YOLO is sure: no need to spend time on MobileNet
            final_name, final_conf = yolo_name, yolo_conf
            accepted, reason = True, "ACCEPTED (YOLO sure)"
            mobile_text = "skipped"
        else:
            if mobilenet_runs >= MAX_CANDIDATES:
                break
            mobilenet_runs += 1

            mobile_name, mobile_conf = classify_with_mobilenet(img, box)
            if rescue:
                if mobile_name == CAN and mobile_conf >= CAN_RESCUE_MOBILE:
                    accepted, reason = True, "ACCEPTED (can, YOLO said " + yolo_name + ")"
                else:
                    accepted, reason = False, "weak box, not a sure can"
            else:
                accepted, reason = accept_detection(
                    yolo_name, yolo_conf, mobile_name, mobile_conf
                )
            final_name, final_conf = mobile_name, mobile_conf
            mobile_text = f"{mobile_name} {mobile_conf:.2f}"

        if accepted:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            detections.append((final_name, final_conf, (x1, y1, x2, y2)))

            # Very sure? Then one frame is enough to count it
            mobile_sure = (mobile_text == "skipped"
                           or final_conf >= QUICK_COUNT_MOBILE.get(final_name, 1.01))
            if (mobile_sure and yolo_name == final_name
                    and yolo_conf >= QUICK_COUNT_YOLO.get(final_name, 1.01)):
                sure.add(final_name)
                reason += " (very sure)"

            if final_name == CAN and (yolo_name != CAN or yolo_conf < HARD_CAN_YOLO):
                hard = True

        if DEBUG_CANDIDATES:
            print(
                f"  YOLO {yolo_name} {yolo_conf:.2f} | "
                f"MobileNet {mobile_text} -> {reason}"
            )

    return detections, sure, hard


# ---------------------------------------------------------------------
# Training photos of cans YOLO found hard (YOLO label format)
# ---------------------------------------------------------------------
auto_save = {"last": 0.0, "count": None}


def save_hard_example(img, detections, now):
    """Save the clean frame + a label file with every accepted box."""
    if now - auto_save["last"] < AUTO_SAVE_MIN_GAP:
        return
    try:
        os.makedirs(AUTO_SAVE_DIR, exist_ok=True)
        if auto_save["count"] is None:
            auto_save["count"] = len([f for f in os.listdir(AUTO_SAVE_DIR)
                                      if f.endswith(".jpg")])
        if auto_save["count"] >= AUTO_SAVE_MAX:
            return

        class_ids = {name: int(i) for i, name in model.names.items()}
        h, w = img.shape[:2]
        lines = []
        for name, _, (x1, y1, x2, y2) in detections:
            if name in class_ids:
                lines.append(
                    f"{class_ids[name]} {(x1 + x2) / 2 / w:.6f} "
                    f"{(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} "
                    f"{(y2 - y1) / h:.6f}")

        base = os.path.join(
            AUTO_SAVE_DIR,
            time.strftime("hardcan_%Y%m%d_%H%M%S")
            + f"_{auto_save['count'] + 1:04d}")
        cv2.imwrite(base + ".jpg", img)
        with open(base + ".txt", "w") as f:
            f.write("\n".join(lines) + "\n")

        auto_save["last"] = now
        auto_save["count"] += 1
    except Exception as e:
        print("Could not save training photo:", e)


# ---------------------------------------------------------------------
# On-screen overlay (shared by the TFT and the web app)
# Shapes are drawn with OpenCV (anti-aliased); text with a TrueType
# font through PIL, which looks much cleaner than OpenCV's built-in
# fonts at 320x240.
# ---------------------------------------------------------------------

# DejaVu Sans (already installed on Raspberry Pi OS), same as the web
# page. Liberation Sans is only a fallback.
FONT_FILES = {
    "regular": [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ],
    "bold": [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
    ],
}


def load_font(weight, size):
    for path in FONT_FILES[weight]:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


FONT_STATUS = load_font("regular", 11)
FONT_STATUS_BOLD = load_font("bold", 11)
FONT_TAG = load_font("bold", 10)
FONT_BANNER = load_font("bold", 10)

# Interface colours: grey "lab software" panel, black text
PANEL_BGR = (236, 236, 236)      # #ECECEC
EDGE_BGR = (128, 128, 128)       # #808080, panel edge line
TEXT_BLACK = (0, 0, 0)           # RGB
WARN_BGR = (74, 213, 255)        # #FFD54A, bin-full yellow
WARN_EDGE_BGR = (0, 109, 138)    # #8A6D00

STRIP_H = 20                     # height of the top status strip


def text_size(text, font):
    left, top, right, bottom = font.getbbox(text)
    return right - left, bottom - top


def text_width(text, font):
    return font.getlength(text) if hasattr(font, "getlength") \
        else text_size(text, font)[0]


def filled_round_rect(img, x1, y1, x2, y2, radius, color, alpha=1.0):
    """Filled (optionally rounded / see-through) rectangle."""
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(img.shape[1] - 1, x2), min(img.shape[0] - 1, y2)
    if x2 <= x1 or y2 <= y1:
        return

    layer = img.copy() if alpha < 1.0 else img
    r = max(0, min(radius, (x2 - x1) // 2, (y2 - y1) // 2))

    cv2.rectangle(layer, (x1 + r, y1), (x2 - r, y2), color, -1)
    cv2.rectangle(layer, (x1, y1 + r), (x2, y2 - r), color, -1)
    if r > 0:
        for cx, cy in ((x1 + r, y1 + r), (x2 - r, y1 + r),
                       (x1 + r, y2 - r), (x2 - r, y2 - r)):
            cv2.circle(layer, (cx, cy), r, color, -1, cv2.LINE_AA)

    if alpha < 1.0:
        cv2.addWeighted(layer, alpha, img, 1 - alpha, 0, dst=img)


_font_cache = {}


def font_at(weight, size):
    """TrueType font, cached by weight and pixel size."""
    key = (weight, int(round(size)))
    if key not in _font_cache:
        _font_cache[key] = load_font(weight, key[1])
    return _font_cache[key]


def draw_overlay(img, boxes_to_draw, cans, bottles,
                 show_labels=True, show_status=True, show_banner=True):
    """Status strip, detection boxes and the bin-full banner.

    Works at any picture size: everything is scaled from the 320x240
    TFT layout (k = 1 on the TFT, 2 on the 640x480 web picture).
    The TFT stream uses everything; the web page stream leaves out the
    bin-full banner (the page shows its own alert).
    """
    W, H = img.shape[1], img.shape[0]
    k = W / WIDTH
    px = lambda v: int(round(v * k))
    texts = []  # (x, y_center, text, font, rgb)

    f_tag = font_at("bold", 10 * k)
    f_status = font_at("regular", 11 * k)
    f_status_bold = font_at("bold", 11 * k)
    strip_h = px(STRIP_H)

    # ---- Detection boxes with a small plain label ----
    placed_tags = []

    for class_name, confidence, (x1, y1, x2, y2) in boxes_to_draw:
        color = CLASS_COLORS[class_name]
        cv2.rectangle(img, (x1, y1), (x2, y2), color, max(2, px(2)), cv2.LINE_AA)

        label = CLASS_LABELS[class_name]
        if SHOW_CONFIDENCE:
            label += f"  {confidence * 100:.0f}%"

        tw, th = text_size(label, f_tag)
        tag_w, tag_h = int(tw) + px(10), th + px(6)

        # Above the box; inside it if that would hit the status strip
        tag_x1 = min(max(0, x1 - 1), W - tag_w)
        tag_y1 = y1 - tag_h
        if tag_y1 < strip_h + px(2):
            tag_y1 = max(y1, strip_h + px(2))

        # Never stack two labels on top of each other
        for qx1, qy1, qx2, qy2 in placed_tags:
            if (tag_x1 < qx2 and tag_x1 + tag_w > qx1
                    and tag_y1 < qy2 and tag_y1 + tag_h > qy1):
                tag_y1 = qy2 + px(2)
        tag_y1 = min(tag_y1, H - tag_h - 1)
        placed_tags.append((tag_x1, tag_y1, tag_x1 + tag_w, tag_y1 + tag_h))

        if show_labels:
            cv2.rectangle(img, (tag_x1, tag_y1),
                          (tag_x1 + tag_w, tag_y1 + tag_h), color, -1)
            texts.append((tag_x1 + px(5), tag_y1 + tag_h / 2, label, f_tag,
                          (255, 255, 255)))

    if not show_status:
        _draw_texts(img, texts)
        return

    # ---- Top status strip: grey panel, counts left, clock right ----
    cv2.rectangle(img, (0, 0), (W - 1, strip_h - 1), PANEL_BGR, -1)
    cv2.line(img, (0, strip_h - 1), (W - 1, strip_h - 1), EDGE_BGR, max(1, px(1)))
    cy = (strip_h - 1) / 2
    x = px(6)

    for name, value, limit in ((CAN, cans, CAN_LIMIT),
                               (BOTTLE, bottles, BOTTLE_LIMIT)):
        full = value >= limit

        # Colour key with a grey edge, like the web page
        kx, ky = int(round(x)), int(cy) - px(4)
        cv2.rectangle(img, (kx, ky), (kx + px(8), ky + px(8)), CLASS_COLORS[name], -1)
        cv2.rectangle(img, (kx, ky), (kx + px(8), ky + px(8)), EDGE_BGR, 1)
        x += px(13)

        label = CLASS_LABELS[name] + "s"
        texts.append((x, cy, label, f_status, TEXT_BLACK))
        x += text_width(label, f_status) + px(4)

        number = f"{value}/{limit}"
        nw = text_width(number, f_status_bold)
        if full:   # yellow behind the number when the bin is full
            cv2.rectangle(img, (int(x) - px(2), px(3)),
                          (int(x + nw) + px(2), strip_h - px(4)), WARN_BGR, -1)
        texts.append((x, cy, number, f_status_bold, TEXT_BLACK))
        x += nw + px(14)

    if SHOW_CLOCK:
        clock = time.strftime("%H:%M:%S")
        texts.append((W - px(6) - text_width(clock, f_status), cy,
                      clock, f_status, TEXT_BLACK))

    # ---- Bin-full banner, a slim strip just above the TFT buttons ----
    can_full = cans >= CAN_LIMIT
    bottle_full = bottles >= BOTTLE_LIMIT

    if show_banner and (can_full or bottle_full):
        if can_full and bottle_full:
            message = "Both bins full. Empty them, then press Reset."
        elif can_full:
            message = "Can bin full. Empty it, then press Reset cans."
        else:
            message = "Bottle bin full. Empty it, then press Reset bottles."

        y2 = px(TFT_BUTTON_TOP) - 1
        y1 = y2 - px(19)
        cv2.rectangle(img, (0, y1), (W - 1, y2), WARN_BGR, -1)
        cv2.rectangle(img, (0, y1), (W - 1, y2), WARN_EDGE_BGR, 1)
        font = font_at("bold", 10 * k)
        if text_width(message, font) > W - px(10):   # keep it on one line
            font = font_at("bold", 9 * k)
        texts.append(((W - text_width(message, font)) / 2,
                      (y1 + y2) / 2, message, font, TEXT_BLACK))

    _draw_texts(img, texts)


def _draw_texts(img, texts):
    """All text in one PIL pass."""
    if not texts:
        return
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    for tx, ty_center, text, font, rgb in texts:
        left, top, right, bottom = font.getbbox(text)
        draw.text((tx - left, ty_center - (top + bottom) / 2), text,
                  font=font, fill=rgb)
    img[:] = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def camera_worker():
    global camera_frame, camera_number

    session = requests.Session()
    last_id = None

    while True:
        try:
            response = session.get(
                CAMERA_URL,
                timeout=3
            )

            if response.status_code != 200:
                time.sleep(0.1)
                continue

            # picam_stream.py v3 numbers its frames: skip one we already have
            frame_id = response.headers.get("X-Frame-Id")
            if frame_id is not None and frame_id == last_id:
                time.sleep(0.01)
                continue
            last_id = frame_id

            array = np.frombuffer(
                response.content,
                dtype=np.uint8
            )

            img = cv2.imdecode(
                array,
                cv2.IMREAD_COLOR
            )

            if img is not None:
                with camera_lock:
                    camera_frame = img
                    camera_number += 1
                time.sleep(1.0 / CAMERA_FETCH_FPS)

        except Exception as e:
            print("PiCam error:", e)
            time.sleep(1)


def yolo_worker():
    global processed_jpeg, processed_web_jpeg, processed_number, latest_raw

    counters = {
        name: PassCounter(
            COUNT_CONFIRM_HITS[name],
            COUNT_WINDOW_SECONDS,
            COUNT_CLEAR_SECONDS
        )
        for name in CLASS_COLORS
    }

    # Last boxes drawn for each class: (detections, time)
    last_boxes = {name: ([], 0.0) for name in CLASS_COLORS}

    last_camera_number = -1

    while True:
        with camera_lock:
            if (
                camera_frame is not None
                and camera_number != last_camera_number
            ):
                img = camera_frame.copy()
                last_camera_number = camera_number
            else:
                img = None

        if img is None:
            time.sleep(0.02)
            continue

        # Analysis size (640x480); the TFT copy is made further down
        if img.shape[1] != PROC_WIDTH or img.shape[0] != PROC_HEIGHT:
            img = cv2.resize(img, (PROC_WIDTH, PROC_HEIGHT),
                             interpolation=cv2.INTER_AREA)

        # Rotate image 180 degrees
        img = cv2.rotate(img, cv2.ROTATE_180)

        # Keep a clean copy (no boxes) for /save_frame
        with raw_lock:
            latest_raw = img.copy()

        start_time = time.perf_counter()
        now = time.monotonic()

        detections, sure, hard = detect_objects(img)

        # Keep photos of hard cans for retraining (before drawing on img)
        if AUTO_SAVE_HARD_CANS and hard:
            save_hard_example(img, detections, now)

        # For the "Can in view" / "Bottle in view" chips on the web page
        for name in in_view:
            in_view[name] = any(d[0] == name for d in detections)

        # ------------------------------
        # Counting (one counter per class)
        # ------------------------------
        for name, counter in counters.items():
            seen = any(d[0] == name for d in detections)

            if counter.update(seen, now, name in sure):
                with count_lock:
                    recycle_counts[name] += 1
                    new_count = recycle_counts[name]
                print(f"{name.upper()} COUNTED: {new_count}")

                confidence = max(d[1] for d in detections if d[0] == name)
                limit = limit_for(name)
                log_event("Counted", name, new_count, limit,
                          f"{confidence:.2f}")

                # Log the alarm once, at the moment the bin becomes full
                if new_count == limit:
                    log_event("Bin full", name, new_count, limit)

        # ------------------------------
        # Drawing (hold last boxes briefly so they don't blink)
        # ------------------------------
        boxes_to_draw = []
        for name in CLASS_COLORS:
            current = [d for d in detections if d[0] == name]

            if current:
                last_boxes[name] = (current, now)
                boxes_to_draw += current
            else:
                held, seen_at = last_boxes[name]
                if now - seen_at <= BOX_HOLD_SECONDS:
                    boxes_to_draw += held

        # Read counters safely
        with count_lock:
            display_cans = recycle_counts[CAN]
            display_bottles = recycle_counts[BOTTLE]

        # Web version: boxes, labels, counts strip and clock, no banner
        # (the page shows its own bin-full alert)
        web_img = img.copy()
        draw_overlay(web_img, boxes_to_draw, display_cans, display_bottles,
                     show_labels=WEB_SHOW_LABELS,
                     show_status=WEB_SHOW_STATUS,
                     show_banner=False)

        # TFT version (320x240): boxes, labels, status strip, banner
        tft_img = cv2.resize(img, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        sx, sy = WIDTH / PROC_WIDTH, HEIGHT / PROC_HEIGHT
        tft_boxes = [(n, c, (int(x1 * sx), int(y1 * sy), int(x2 * sx), int(y2 * sy)))
                     for n, c, (x1, y1, x2, y2) in boxes_to_draw]
        draw_overlay(tft_img, tft_boxes, display_cans, display_bottles)

        ok_tft, tft_buffer = cv2.imencode(
            ".jpg", tft_img, [cv2.IMWRITE_JPEG_QUALITY, 70])
        ok_web, web_buffer = cv2.imencode(
            ".jpg", web_img, [cv2.IMWRITE_JPEG_QUALITY, 80])

        if not (ok_tft and ok_web):
            continue

        with processed_condition:
            processed_jpeg = tft_buffer.tobytes()
            processed_web_jpeg = web_buffer.tobytes()
            processed_number += 1
            processed_condition.notify_all()

        if DEBUG_CANDIDATES:
            elapsed = time.perf_counter() - start_time
            print(f"Frame processed in {elapsed:.2f} s\n")


# iPhone web app
@app.route("/")
def home():
    return render_template("index.html")


# Send live counter values to iPhone
@app.route("/counts")
def counts():
    with count_lock:
        return jsonify({
            "cans": recycle_counts[CAN],
            "bottles": recycle_counts[BOTTLE],
            "can_limit": CAN_LIMIT,
            "bottle_limit": BOTTLE_LIMIT,
            "can_full": recycle_counts[CAN] >= CAN_LIMIT,
            "bottle_full": recycle_counts[BOTTLE] >= BOTTLE_LIMIT,
            "can_in_view": in_view[CAN],
            "bottle_in_view": in_view[BOTTLE],
        })


def reset_source():
    """Who pressed reset: the ESP32 touch screen or a browser."""
    agent = request.headers.get("User-Agent", "")
    return "TFT screen" if "ESP32" in agent else "Web app"


# Reset aluminum-can counter
@app.route("/reset_can", methods=["POST"])
def reset_can():
    with count_lock:
        before = recycle_counts[CAN]
        recycle_counts[CAN] = 0

    log_event("Reset", CAN, before, CAN_LIMIT, source=reset_source())
    print("Aluminum can counter reset!")
    return "Can counter reset", 200


# Reset plastic-bottle counter
@app.route("/reset_bottle", methods=["POST"])
def reset_bottle():
    with count_lock:
        before = recycle_counts[BOTTLE]
        recycle_counts[BOTTLE] = 0

    log_event("Reset", BOTTLE, before, BOTTLE_LIMIT, source=reset_source())
    print("Plastic bottle counter reset!")
    return "Bottle counter reset", 200


# ---------------------------------------------------------------------
# Reports
#   /report        page for people: pick a time range, see totals,
#                  a chart and every event
#   /report.xlsx   the same range as an Excel file (summary, chart,
#                  all events). Needs: pip install openpyxl
#   /report.csv    raw log rows for the range (plain spreadsheet text)
#   /report.json   used by the live page for "Today: N items sorted"
# ---------------------------------------------------------------------
REPORT_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Recycling report</title>
<style>
  @font-face { font-family: "DejaVu Sans"; font-weight: 400; font-display: swap;
    src: url(/font/dejavu-400.woff2) format("woff2"); }
  @font-face { font-family: "DejaVu Sans"; font-weight: 700; font-display: swap;
    src: url(/font/dejavu-700.woff2) format("woff2"); }
  :root { --window: #ECECEC; --face: #E1E1E1; --frame: #A0A0A0;
          --hi: #FFFFFF; --lo: #808080; --ink: #000; --muted: #444;
          --can: #0A84FF; --bottle: #FF3B30; --warn: #FFD54A; }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--window); color: var(--ink);
         font: 400 14px/1.4 "DejaVu Sans", Verdana, Tahoma, sans-serif; }
  main { max-width: 960px; margin: 0 auto; padding: 18px 14px 30px;
         display: grid; gap: 12px; }
  h1 { font-size: 22px; margin: 0; }
  .sub { margin: -8px 0 0; color: var(--muted); }
  fieldset { margin: 0; min-width: 0; padding: 6px 12px 12px;
             border: 1px solid var(--frame); }
  legend { padding: 0 4px; font-size: 13px; }
  .raised { background: var(--face); border: 2px solid;
            border-color: var(--hi) var(--lo) var(--lo) var(--hi); }
  .sunken { background: #fff; border: 1px solid;
            border-color: var(--lo) var(--hi) var(--hi) var(--lo); }
  .range { display: flex; flex-wrap: wrap; gap: 10px 14px; align-items: flex-end; }
  .range label { display: flex; flex-direction: column; gap: 3px; font-size: 13px; }
  .range input { font: inherit; font-size: 13px; color: var(--ink); padding: 4px 6px; }
  .btn { display: inline-flex; align-items: center; min-height: 30px;
         padding: 3px 14px; font: inherit; color: var(--ink);
         text-decoration: none; cursor: pointer; }
  .btn.main { font-weight: 700; }
  .btn:active { border-color: var(--lo) var(--hi) var(--hi) var(--lo); }
  .btn:focus-visible, .quick a:focus-visible, input:focus-visible {
    outline: 1px dotted var(--ink); outline-offset: -4px; }
  .quick { display: flex; gap: 14px; flex-wrap: wrap; width: 100%; font-size: 13px; }
  .quick a { color: #0000CC; }
  .row { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 12px; }
  .key { display: inline-block; width: 9px; height: 9px; margin-right: 5px;
         border: 1px solid var(--lo); vertical-align: -1px; }
  dl { display: grid; grid-template-columns: 1fr auto; gap: 6px 12px; margin: 4px 0 0; }
  dt { color: var(--muted); }
  dd { margin: 0; min-width: 76px; padding: 0 6px; text-align: right; font-weight: 700; }
  .chart-head { display: flex; justify-content: flex-end; gap: 14px;
                font-size: 13px; margin-bottom: 4px; }
  #chart { position: relative; padding: 6px 6px 0; }
  #chart svg { display: block; width: 100%; }
  .tip { position: absolute; pointer-events: none; background: #FFFFE1;
         color: #000; border: 1px solid #000; font-size: 12px; line-height: 1.5;
         padding: 4px 8px; white-space: nowrap; display: none; }
  .tip i { display: inline-block; width: 8px; height: 8px; margin-right: 5px;
           border: 1px solid var(--lo); }
  .empty { color: var(--muted); padding: 26px 0; text-align: center; }
  details { margin-top: 8px; font-size: 13px; }
  details table { margin-top: 6px; }
  .tools { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
  .note { font-size: 13px; background: var(--warn); border: 1px solid #8A6D00;
          padding: 3px 8px; }
  .table-wrap { overflow-x: auto; }
  td { white-space: nowrap; }
  table { width: 100%; border-collapse: collapse; background: #fff; font-size: 13px; }
  th, td { text-align: left; padding: 4px 10px; border: 1px solid #D0D0D0; }
  th { background: var(--face); font-weight: 400; border-color: var(--hi) var(--lo) var(--lo) var(--hi); }
  td.num { font-variant-numeric: tabular-nums; }
  .tag { display: inline-block; padding: 0 6px; font-size: 12px; border: 1px solid; }
  .t-counted { background: #F4F4F4; border-color: #B0B0B0; }
  .t-bin-full { background: var(--warn); border-color: #8A6D00; font-weight: 700; }
  .t-reset { background: #DFF5E1; border-color: #2E8B3A; }
  .t-server-started { background: #fff; border-color: #C8C8C8; color: var(--muted); }
  .more { color: var(--muted); font-size: 13px; margin: 0; }
</style>
</head>
<body>
<main>
  <h1>Recycling report</h1>
  <p class="sub">{{ range_text }}</p>

  <form method="get" action="/report">
    <fieldset class="range">
      <legend>Time range</legend>
      <label>From
        <input class="sunken" type="datetime-local" name="from" value="{{ from_value }}" required>
      </label>
      <label>To
        <input class="sunken" type="datetime-local" name="to" value="{{ to_value }}" required>
      </label>
      <button class="btn raised main" type="submit">Show</button>
      <div class="quick">
        {% for name, link in quick %}<a href="{{ link }}">{{ name }}</a>{% endfor %}
      </div>
    </fieldset>
  </form>

  <div class="row">
    {% for item, color in [("Can", "#0A84FF"), ("Bottle", "#FF3B30")] %}
    {% set s = summary[item] %}
    <fieldset>
      <legend><i class="key" style="background: {{ color }}"></i>{{ item }} bin</legend>
      <dl>
        <dt>Items counted</dt><dd class="sunken">{{ s.counted }}</dd>
        <dt>Times the bin was full</dt><dd class="sunken">{{ s.times_bin_full }}</dd>
        <dt>Bins emptied</dt><dd class="sunken">{{ s.resets }}</dd>
        <dt>Avg. time from full to emptied</dt>
        <dd class="sunken">{{ s.avg_full_to_reset_text }}</dd>
      </dl>
    </fieldset>
    {% endfor %}
  </div>

  <fieldset>
    <legend>Items counted per {{ chart.unit }}</legend>
    <div class="chart-head">
      <span><i class="key" style="background: var(--can)"></i>Cans</span>
      <span><i class="key" style="background: var(--bottle)"></i>Bottles</span>
    </div>
    <div id="chart" class="sunken"><div class="tip" id="tip"></div></div>
    <details>
      <summary>Show as table</summary>
      <table>
        <tr><th>{{ chart.unit|capitalize }}</th><th>Cans</th><th>Bottles</th></tr>
        {% for label, tip, excel, cans, bottles in chart.rows %}
        <tr><td>{{ tip }}</td><td class="num">{{ cans }}</td><td class="num">{{ bottles }}</td></tr>
        {% endfor %}
      </table>
    </details>
  </fieldset>

  <div class="tools">
    <a class="btn raised main" href="/report.xlsx?{{ query }}">Download Excel</a>
    <a class="btn raised" href="/">Live view</a>
    {% if not have_excel %}
    <span class="note">Excel needs one install on the Pi:
      <code>pip install openpyxl</code> (in the yolo environment)</span>
    {% endif %}
  </div>

  <fieldset>
    <legend>Events</legend>
    {% if events %}
    <div class="table-wrap sunken">
    <table>
      <tr><th>Time</th><th>Event</th><th>Item</th><th>Count</th><th>Details</th></tr>
      {% for e in events %}
      <tr>
        <td class="num">{{ e.time[5:16] if multi_day else e.time[11:] }}</td>
        <td><span class="tag t-{{ e.event|lower|replace(' ', '-') }}">{{ "Bin emptied" if e.event == "Reset" else e.event }}</span></td>
        <td>{{ e.item }}</td>
        <td class="num">{{ e.count ~ (" / " ~ e.limit if e.limit else "") }}</td>
        <td>{% if e.confidence %}Confidence {{ e.confidence }}{% endif %}{% if e.source %}Pressed on {{ e.source }}{% endif %}</td>
      </tr>
      {% endfor %}
    </table>
    </div>
    {% if total_events > events|length %}
    <p class="more">Showing the newest {{ events|length }} of {{ total_events }} events.
      Download Excel for all of them.</p>
    {% endif %}
    {% else %}
    <div class="empty">No events recorded in this time range.</div>
    {% endif %}
  </fieldset>
</main>

<script>
  // Grouped bar chart: cans and bottles per hour / day
  const DATA = {{ chart.rows|tojson }};
  const box = document.getElementById("chart");
  const tip = document.getElementById("tip");
  const NS = "http://www.w3.org/2000/svg";

  function el(name, attrs, parent) {
    const node = document.createElementNS(NS, name);
    for (const k in attrs) node.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(node);
    return node;
  }

  // Bar with a 4px rounded top, square at the baseline
  function bar(x, y, w, h) {
    const r = Math.min(4, w / 2, h);
    return `M${x},${y + h} V${y + r} Q${x},${y} ${x + r},${y} ` +
           `H${x + w - r} Q${x + w},${y} ${x + w},${y + r} V${y + h} Z`;
  }

  function niceStep(max) {
    const raw = Math.max(1, max / 4);
    const p = Math.pow(10, Math.floor(Math.log10(raw)));
    for (const m of [1, 2, 5, 10]) if (m * p >= raw) return m * p;
  }

  function draw() {
    box.querySelectorAll("svg, .empty").forEach(n => n.remove());
    const total = DATA.reduce((n, r) => n + r[3] + r[4], 0);
    if (!DATA.length || total === 0) {
      const p = document.createElement("div");
      p.className = "empty";
      p.textContent = "No items counted in this time range.";
      box.appendChild(p);
      return;
    }

    const W = box.clientWidth, H = 240;
    const m = { l: 34, r: 6, t: 10, b: 26 };
    const pw = W - m.l - m.r, ph = H - m.t - m.b;
    const max = Math.max(...DATA.map(r => Math.max(r[3], r[4])));
    const step = niceStep(max);
    const top = Math.ceil(max / step) * step;
    const y = v => m.t + ph - v / top * ph;

    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, height: H,
                            role: "img",
                            "aria-label": "Items counted over time" });
    box.insertBefore(svg, tip);

    // Hairline grid + y ticks
    for (let v = 0; v <= top; v += step) {
      el("line", { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v),
                   stroke: v === 0 ? "#808080" : "#E4E4E4",
                   "stroke-width": 1 }, svg);
      el("text", { x: m.l - 8, y: y(v) + 4, "text-anchor": "end",
                   "font-size": 11, fill: "#000" }, svg).textContent = v;
    }

    const slot = pw / DATA.length;
    const w = Math.max(2, Math.min(24, (slot - 6) / 2));
    const every = Math.max(1, Math.ceil(DATA.length / Math.floor(pw / 52)));
    const hover = el("rect", { y: m.t, height: ph, fill: "#EEF4FF",
                               visibility: "hidden" }, svg);
    svg.insertBefore(hover, svg.firstChild);

    DATA.forEach((r, i) => {
      const cx = m.l + slot * i + slot / 2;
      [[r[3], "#0A84FF", cx - w - 1], [r[4], "#FF3B30", cx + 1]]
        .forEach(([v, color, x]) => {
          if (v > 0) el("path", { d: bar(x, y(v), w, y(0) - y(v)),
                                  fill: color }, svg);
        });
      if (i % every === 0) {
        el("text", { x: cx, y: H - 8, "text-anchor": "middle",
                     "font-size": 11, fill: "#000" }, svg)
          .textContent = r[0];
      }
      // Hit area = the whole slot, bigger than the bars
      const hit = el("rect", { x: m.l + slot * i, y: m.t, width: slot,
                               height: ph, fill: "transparent" }, svg);
      const show = () => {
        hover.setAttribute("x", m.l + slot * i);
        hover.setAttribute("width", slot);
        hover.setAttribute("visibility", "visible");
        tip.innerHTML = `<b>${r[1]}</b><br>` +
          `<i style="background:#0A84FF"></i>Cans ${r[3]}<br>` +
          `<i style="background:#FF3B30"></i>Bottles ${r[4]}`;
        tip.style.display = "block";
        // Beside the hovered slot, never on top of its bars
        let left = m.l + slot * (i + 1) + 6;
        if (left + tip.offsetWidth > W) left = m.l + slot * i - tip.offsetWidth - 6;
        tip.style.left = Math.max(0, left) + "px";
        tip.style.top = m.t + "px";
      };
      hit.addEventListener("mouseenter", show);
      hit.addEventListener("click", show);
    });

    svg.addEventListener("mouseleave", () => {
      tip.style.display = "none";
      hover.setAttribute("visibility", "hidden");
    });
  }

  draw();
  let timer;
  window.addEventListener("resize", () => {
    clearTimeout(timer); timer = setTimeout(draw, 150);
  });
</script>
</body>
</html>"""


def range_query(start, end):
    return (f"from={start.strftime('%Y-%m-%dT%H:%M')}"
            f"&to={end.strftime('%Y-%m-%dT%H:%M')}")


def range_text(start, end):
    if start.date() == end.date():
        if start.time() == datetime.time() and end.strftime("%H:%M") == "23:59":
            return f"{start:%A %B} {start.day}, {start.year}"
        return (f"{short_day(start)}, {start.year}  {start:%H:%M}"
                f" – {end:%H:%M}")
    return (f"{short_day(start)}, {start.year} {start:%H:%M} – "
            f"{short_day(end)}, {end.year} {end:%H:%M}")


def quick_ranges():
    today = datetime.datetime.combine(datetime.date.today(), datetime.time())
    day = datetime.timedelta(days=1)
    last_minute = datetime.timedelta(hours=23, minutes=59)
    return [
        ("Today", today, today + last_minute),
        ("Yesterday", today - day, today - day + last_minute),
        ("Last 7 days", today - 6 * day, today + last_minute),
        ("Last 30 days", today - 29 * day, today + last_minute),
    ]


@app.route("/report")
def report_page():
    start, end = requested_range()
    events = read_events_range(start, end)
    newest_first = list(reversed(events))

    return render_template_string(
        REPORT_PAGE,
        range_text=range_text(start, end),
        from_value=start.strftime("%Y-%m-%dT%H:%M"),
        to_value=end.strftime("%Y-%m-%dT%H:%M"),
        query=range_query(start, end),
        quick=[(name, "/report?" + range_query(a, b))
               for name, a, b in quick_ranges()],
        summary=summarize(events),
        chart=counts_over_time(events, start, end),
        events=newest_first[:300],
        total_events=len(events),
        multi_day=start.date() != end.date(),
        have_excel=HAVE_EXCEL,
    )


def build_excel(events, start, end):
    """Excel workbook: Summary sheet with a chart, and an Events sheet."""
    wb = openpyxl.Workbook()
    bold = Font(bold=True)
    head_fill = PatternFill("solid", start_color="F3F4F6")
    muted = Font(color="6B7280")

    # ---- Summary ----
    ws = wb.active
    ws.title = "Summary"
    ws["A1"] = "VISOR Recycling Report"
    ws["A1"].font = Font(bold=True, size=14)
    ws["A2"] = range_text(start, end)
    ws["A2"].font = muted

    headers = ["Item", "Items counted", "Times bin was full",
               "Bins emptied", "Avg. time full to emptied"]
    ws.append([])
    ws.append(headers)
    for cell in ws[4]:
        cell.font = bold
        cell.fill = head_fill

    summary = summarize(events)
    for item in ("Can", "Bottle"):
        s = summary[item]
        secs = s["avg_seconds_full_to_reset"]
        ws.append([item + "s", s["counted"], s["times_bin_full"], s["resets"],
                   secs / 86400 if secs is not None else "\u2013"])
        # Excel time value shown as 6s or 1:30s (still a real number)
        avg_cell = ws.cell(row=ws.max_row, column=5)
        avg_cell.number_format = '[<0.000694444]s"s";[m]:ss"s"'
        avg_cell.alignment = Alignment(horizontal="right")
    # Totals written as numbers (some Excel views don't run formulas)
    ws.append(["Total"] + [sum(summary[i][key] for i in ("Can", "Bottle"))
                           for key in ("counted", "times_bin_full", "resets")])
    for cell in ws[7]:
        cell.font = bold

    # Counts per hour / day + chart
    chart_data = counts_over_time(events, start, end)
    # Chart right under the summary, the hour/day table below the chart
    first_row = 30
    ws.cell(row=first_row - 1, column=1,
            value=f"Items counted per {chart_data['unit']}").font = bold
    for col, title in enumerate([chart_data["unit"].capitalize(),
                                 "Cans", "Bottles"], start=1):
        c = ws.cell(row=first_row, column=col, value=title)
        c.font = bold
        c.fill = head_fill
    for i, (_, _, label, cans, bottles) in enumerate(chart_data["rows"], 1):
        ws.cell(row=first_row + i, column=1, value=label)
        ws.cell(row=first_row + i, column=2, value=cans)
        ws.cell(row=first_row + i, column=3, value=bottles)
    last_row = first_row + len(chart_data["rows"])

    chart = BarChart()
    chart.type = "col"
    chart.grouping = "clustered"
    chart.title = f"Items counted per {chart_data['unit']}"
    chart.y_axis.title = "Items"
    chart.y_axis.majorGridlines = None
    biggest = max([max(r[3], r[4]) for r in chart_data["rows"]] + [1])
    chart.y_axis.scaling.min = 0
    chart.y_axis.majorUnit = next(u for u in (1, 2, 5, 10, 20, 50, 100, 200,
                                              500, 1000, 10 ** 9)
                                  if biggest / u <= 6)   # whole numbers only
    chart.x_axis.delete = False   # newer openpyxl hides axes otherwise
    chart.y_axis.delete = False
    chart.add_data(Reference(ws, min_col=2, max_col=3,
                             min_row=first_row, max_row=last_row),
                   titles_from_data=True)
    chart.set_categories(Reference(ws, min_col=1,
                                   min_row=first_row + 1, max_row=last_row))
    for series, color in zip(chart.series, ("0A84FF", "FF3B30")):
        series.graphicalProperties.solidFill = color
        series.graphicalProperties.line.solidFill = color
    chart.gapWidth = 60
    chart.legend.position = "b"   # below the chart, not over the title
    chart.height = 9
    chart.width = 20
    ws.add_chart(chart, "A9")

    for col, width in zip("ABCDE", (18, 15, 19, 14, 28)):
        ws.column_dimensions[col].width = width
    ws.sheet_properties.pageSetUpPr.fitToPage = True   # print 1 page wide
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0

    # ---- Events ----
    ev = wb.create_sheet("Events")
    ev.append(["Time", "Event", "Item", "Count", "Limit",
               "Confidence", "Pressed on"])
    for cell in ev[1]:
        cell.font = bold
        cell.fill = head_fill

    def number(value, kind=int):
        try:
            return kind(value)
        except (TypeError, ValueError):
            return value or None

    for e in events:
        event = "Bin emptied" if e.get("event") == "Reset" else e.get("event")
        ev.append([event_time(e), event, e.get("item") or None,
                   number(e.get("count")), number(e.get("limit")),
                   number(e.get("confidence"), float), e.get("source") or None])
        ev.cell(row=ev.max_row, column=1).number_format = "yyyy-mm-dd hh:mm:ss"

    ev.freeze_panes = "A2"
    ev.print_title_rows = "1:1"
    ev.sheet_properties.pageSetUpPr.fitToPage = True
    ev.page_setup.fitToWidth = 1
    ev.page_setup.fitToHeight = 0
    ev.auto_filter.ref = f"A1:G{max(1, ev.max_row)}"
    for col, width in zip("ABCDEFG", (21, 16, 10, 8, 8, 12, 14)):
        ev.column_dimensions[col].width = width
    for row in ev.iter_rows(min_row=2, min_col=4, max_col=6):
        for cell in row:
            cell.alignment = Alignment(horizontal="right")

    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()


@app.route("/report.xlsx")
def report_excel():
    if not HAVE_EXCEL:
        return ("Excel export needs openpyxl. On the Pi run:\n"
                "  conda activate yolo\n"
                "  pip install openpyxl\n"
                "then restart the server.", 500,
                {"Content-Type": "text/plain; charset=utf-8"})

    start, end = requested_range()
    data = build_excel(read_events_range(start, end), start, end)
    name = (f"visor_report_{start.strftime('%Y-%m-%d_%H%M')}"
            f"_to_{end.strftime('%Y-%m-%d_%H%M')}.xlsx")
    return Response(
        data,
        mimetype="application/vnd.openxmlformats-officedocument"
                 ".spreadsheetml.sheet",
        headers={"Content-Disposition": f"attachment; filename={name}"}
    )


@app.route("/report.csv")
def report_csv():
    start, end = requested_range()
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=LOG_FIELDS)
    writer.writeheader()
    for e in read_events_range(start, end):
        writer.writerow({k: e.get(k, "") for k in LOG_FIELDS})
    return Response(
        out.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition":
                 f"attachment; filename=visor_events_{start.date()}.csv"}
    )


@app.route("/report.json")
def report_json():
    start, end = requested_range()
    events = read_events_range(start, end)
    data = {"from": start.isoformat(), "to": end.isoformat(),
            "summary": summarize(events)}
    if request.args.get("events") != "0":   # ?events=0 -> totals only
        data["events"] = events
    return jsonify(data)


# ---------------------------------------------------------------------
# DejaVu Sans for the report page (free licence; the same font Raspberry
# Pi OS uses). Kept in this file so phones and laptops get it without
# internet.
# ---------------------------------------------------------------------
import base64 as _b64
FONTS = {
    "dejavu-400.woff2": _b64.b64decode(
    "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"
    "KGlli5jUPwv+9nwO"
    ),
    "dejavu-700.woff2": _b64.b64decode(
    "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"
    "E6gRA4WKXCHK4juV1/5DWQwuxBE="
    ),
}


@app.route("/font/<name>")
def font_file(name):
    data = FONTS.get(name)
    if data is None:
        return "Not found", 404
    return Response(data, mimetype="font/woff2",
                    headers={"Cache-Control": "max-age=86400"})


# Save the current clean frame for YOLO retraining.
# Open http://10.51.238.40:5000/save_frame in a browser (or refresh it)
# each time the can is in a new position.
@app.route("/save_frame")
def save_frame():
    with raw_lock:
        img = None if latest_raw is None else latest_raw.copy()

    if img is None:
        return "Waiting for PiCam...", 503

    os.makedirs(SAVE_DIR, exist_ok=True)
    name = time.strftime("can_%Y%m%d_%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}.jpg"
    path = os.path.join(SAVE_DIR, name)
    cv2.imwrite(path, img)

    total = len([f for f in os.listdir(SAVE_DIR) if f.endswith(".jpg")])
    print("Saved", path)
    return f"Saved {path} ({total} photos so far)", 200


@app.route("/frame.jpg")
def frame():
    with processed_condition:
        jpeg = processed_jpeg

    if jpeg is None:
        return "Waiting for PiCam...", 503

    return Response(
        jpeg,
        mimetype="image/jpeg",
        headers={"Cache-Control": "no-store"}
    )


def generate_video(web=False):
    last_sent_number = -1

    while True:
        with processed_condition:
            ready = processed_condition.wait_for(
                lambda: (
                    processed_jpeg is not None
                    and processed_number != last_sent_number
                ),
                timeout=10
            )

            if not ready:
                continue

            jpeg = processed_web_jpeg if web else processed_jpeg
            last_sent_number = processed_number

        yield (
            b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n'
            + jpeg
            + b'\r\n'
        )


# Full overlay (same picture as the TFT)
@app.route("/video")
def video():
    return Response(
        generate_video(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store"}
    )


# For the web page: same picture without the bin-full banner
@app.route("/video_web")
def video_web():
    return Response(
        generate_video(web=True),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store"}
    )


if __name__ == "__main__":

    log_event("Server started")

    print("Starting PiCam worker...")
    threading.Thread(
        target=camera_worker,
        daemon=True
    ).start()

    print("Starting YOLO worker...")
    threading.Thread(
        target=yolo_worker,
        daemon=True
    ).start()

    print("Starting Flask server...")
    app.run(
        host="0.0.0.0",
        port=5000,
        threaded=True,
        use_reloader=False
    )


