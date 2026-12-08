# Code guide

This guide explains what each part of the three programs does and why it is there.

---

## 1. `pi/picam_stream.py`: camera server

It runs with the system Python, because that is where `picamera2` is installed. It has one job: always have the newest camera picture ready as a JPEG.

| Part | What it does |
|---|---|
| `SENSOR_MODE = (1296, 972)` | Uses the full OV5647 sensor with 2×2 binning. This gives a wide view. Some modes only use the centre of the sensor and look zoomed in. |
| `OUTPUT_SIZE = (640, 480)` | The picture size sent to the server. It must match `PROC_WIDTH`/`PROC_HEIGHT` in the server. |
| `ZOOM = 1.25` | Crops the centre of the sensor through `ScalerCrop` for a narrower view. The crop still has more real pixels than the output, so the picture stays sharp up to 2.0. |
| `EXPOSURE_US = 8000` | 1/125 s exposure, so a can moving in the arm's gripper is sharp instead of blurred. Gain stays automatic. |
| Configuration block | Finds the chosen sensor mode in `picam.sensor_modes` and builds a video configuration. Older Picamera2 versions get a fallback (`raw=` instead of `sensor=`). |
| `camera_worker()` thread | Captures frames non-stop, encodes each one as a JPEG (quality 85) and stores it with a running number (`frame_id`). |
| `CameraHandler` | A tiny HTTP server on `127.0.0.1:8000`. `GET /frame.jpg` returns the newest JPEG with an `X-Frame-Id` header, so the server never analyses the same frame twice. It returns 503 until the first frame is ready. |

---

## 2. `pi/yolo_server_picam.py`: detection, counting and web server

It runs in the `yolo` conda environment. Three threads share the work:

- **camera thread:** fetches frames
- **YOLO thread:** detects, counts and draws
- **Flask:** answers the TFT and the browsers

### 2.1 Settings (`TUNING` section)

| Setting | Meaning |
|---|---|
| `YOLO_IMGSZ = 384` | YOLO input size. Bigger finds small cans better but runs slower. |
| `YOLO_CANDIDATE_CONF = 0.05` | Boxes weaker than this are ignored. |
| `MAX_CANDIDATES = 3` | At most 3 MobileNet checks per frame, to keep the Pi fast. |
| `YOLO_TRUST_CONF = 0.85`, `YOLO_TRUST_CLASSES = {can}` | A can that YOLO is very sure about skips MobileNet. Bottles are always double-checked, because people and clothes were being seen as bottles. |
| `MAX_BOX_FRACTION = 0.45` | Ignores boxes bigger than 45% of the picture, which is usually a person close to the camera. |
| `MOBILE_MIN_CONF`, `YOLO_MIN_CONF` | Minimum confidence for each class from each model. Bottles are stricter, cans are more forgiving because YOLO is weak on cans. |
| `BOTTLE_MUST_AGREE` | A bottle only counts when YOLO and MobileNet both say "bottle". |
| `YOLO_STRONG_CONF`, `MOBILE_CONF_FOR_WEAK_YOLO` | A weak YOLO box counts only if both models agree and MobileNet is at least 0.90. |
| `COUNT_CONFIRM_HITS`, `COUNT_WINDOW_SECONDS`, `COUNT_CLEAR_SECONDS` | Counting rules for items carried past the camera (see `PassCounter`). |
| `QUICK_COUNT_YOLO`, `QUICK_COUNT_MOBILE` | When one frame is "very sure", it is enough to count the item. |
| `CAN_RESCUE_MOBILE`, `CAN_ASPECT_*`, `CAN_AREA` | Turns a weak "bottle" box back into a can when MobileNet is very sure and the box has a can's shape and size. |
| `AUTO_SAVE_HARD_CANS` and related settings | Saves photos of cans YOLO found hard, with YOLO label files, for retraining. |
| `BOX_HOLD_SECONDS = 0.6` | Keeps the last box on screen briefly so it does not blink. |
| `CAN_LIMIT = 3`, `BOTTLE_LIMIT = 2` | Bin capacity in the demo. |
| `WEB_SHOW_*`, `SHOW_CLOCK`, `TFT_BUTTON_TOP` | What each screen draws. |

### 2.2 Loading the models

- **YOLO11n:** loaded from its NCNN export, which runs fast on the Pi's CPU.
- **MobileNetV3-small:** built with a new last layer sized for the recycling classes. Its weights are then loaded from `mobilenet_recycling.pth`.
- Each crop sent to MobileNet is resized to 160 × 160 and normalised with ImageNet values.

### 2.3 Event log and reports

| Function | What it does |
|---|---|
| `log_event()` | Adds one row to `visor_logs/events_YYYY-MM-DD.csv`: time, event (`Server started`, `Counted`, `Bin full`, `Reset`), item, count, limit, confidence and source. Errors are only printed, so logging can never stop detection. |
| `read_events()`, `read_events_range()` | Read one day, or every day in a time range, and keep the events inside it. |
| `summarize()` | For each item: items counted, times the bin was full, bins emptied, and average time from full to emptied. |
| `counts_over_time()` | Buckets the counts per hour (ranges up to 2 days) or per day, for the chart. Empty hours at the start and end are trimmed. |
| `requested_range()` | Reads `?from=&to=` (or the old `?date=`), swaps them if they are reversed and caps the range at one year. |

### 2.4 `PassCounter`: count each item once

The arm carries an item past the camera in about 1–1.5 s, which is only 2–4 analysed frames. `PassCounter.update()` counts the item when either:

- it is seen `confirm_hits` times within `window_seconds`, or
- one sighting is **very sure**.

After counting, it ignores that kind of item until none has been seen for `clear_seconds`. This prevents double counts when detection drops out for a frame. There is one counter for cans and one for bottles.

### 2.5 Detection: `detect_objects()`

1. Runs YOLO with `agnostic_nms`. This keeps one box per object, so a can's "bottle" box cannot push its "can" box out of the list.
2. Goes through the boxes from strongest to weakest and stops below the lowest useful confidence.
3. Skips boxes that are too big, and weak non-can boxes that do not have a can's shape.
4. **Very sure cans** are accepted without MobileNet. Every other box is cropped and checked by `classify_with_mobilenet()`.
5. `accept_detection()` applies the rules from 2.1. MobileNet decides the class, and YOLO only has to be sure enough that something is there.
6. **Can rescue:** a weak box that YOLO called something else becomes a can if MobileNet is at least 0.97 sure.
7. It returns the accepted detections, the classes seen "very sure" in this frame, and whether a hard can was seen.

`can_shape_ok()` checks a box's height/width ratio (can upright or lying down) and its share of the picture.

### 2.6 Drawing the overlay

- `draw_overlay()` draws everything on the 320 × 240 TFT layout and scales it for the 640 × 480 web picture (`k = 2`).
  - **Boxes:** a coloured box and label for each item. Cans are blue `#0A84FF` and bottles red `#FF3B30`. Labels never stack on top of each other.
  - **Status strip:** a grey strip with each bin's count and limit (yellow when full) and a clock.
  - **Bin-full banner:** a slim yellow banner just above the TFT's buttons, for example "Can bin full. Empty it, then press Reset cans."
- Shapes are drawn with OpenCV. All text is drawn in one pass with PIL (`_draw_texts`) in DejaVu Sans, which looks cleaner than OpenCV's fonts.

### 2.7 Worker threads

- **`camera_worker()`:** fetches `/frame.jpg` from the camera server about 15 times a second and skips frame numbers it already has.
- **`yolo_worker()`:** runs once for each new frame.
  1. Resizes the frame to 640 × 480 and rotates it 180° (the camera is mounted upside down).
  2. Keeps a clean copy for `/save_frame`, then runs `detect_objects()`.
  3. Saves hard-can photos and updates the "in view" flags.
  4. Feeds each `PassCounter`. On a new count it raises the total and logs `Counted`. When the bin reaches its limit, it logs `Bin full` once.
  5. Holds the last boxes for 0.6 s.
  6. Makes two JPEGs:
     - **web version:** 640 × 480, boxes and labels, no banner
     - **TFT version:** 320 × 240, full overlay
  7. Publishes both JPEGs and wakes any waiting video streams.

### 2.8 Web routes

| Route | Code |
|---|---|
| `/` | `render_template("index.html")`: the live web app |
| `/counts` | JSON with counts, limits, full flags and "in view" flags. The web page polls it. |
| `/reset_can`, `/reset_bottle` | Set a bin to 0 and log `Reset`. `reset_source()` reads the User-Agent: requests from the ESP32 are logged as "TFT screen", anything else as "Web app". |
| `/report` | `REPORT_PAGE` template: time range form, quick links (Today, Yesterday, Last 7 days, Last 30 days), bin totals, an SVG bar chart with hover tooltips, and the newest 300 events. |
| `/report.xlsx` | `build_excel()` with openpyxl: a Summary sheet with a native Excel chart, and an Events sheet with filters. |
| `/report.csv`, `/report.json` | Raw rows / totals (`?events=0` returns totals only). |
| `/font/<name>` | Serves DejaVu Sans from inside the file, so the report page looks the same with no internet. |
| `/save_frame` | Saves the current clean frame to `can_dataset/`. |
| `/frame.jpg` | Newest TFT picture (what the ESP32 downloads). |
| `/video`, `/video_web` | MJPEG streams (`multipart/x-mixed-replace`) from `generate_video()`. |

At start-up, the server logs `Server started`, starts both threads and runs Flask on `0.0.0.0:5000`.

---

## 3. `esp32/visor_tft_display/visor_tft_display.ino`: TFT display

It runs on the ESP32 DevKit with a 2.8" ILI9341 touch screen (rotation 3, 320 × 240).

| Part | What it does |
|---|---|
| `secrets.h` | Holds the Wi-Fi name and password, kept out of GitHub. |
| URLs | The Pi's `/frame.jpg`, `/reset_can` and `/reset_bottle`. |
| Layout constants | Video in rows 0–199, control bar in rows 200–239. `BAR_TOP` matches `TFT_BUTTON_TOP = 199` on the Pi, so the full-bin banner always sits just above the buttons. |
| `tft_output()` | TJpg_Decoder callback. It draws each decoded block and stops at the control bar, which saves time and never covers the buttons. |
| `drawBevelButton()` | A grey raised button with a blue or red square for its bin. When pressed, it is drawn pushed in. |
| `drawControlBar()` | The bottom bar with "Reset cans" and "Reset bottles". |
| `showStatus()` | A two-line message in the video area: starting up, Wi-Fi lost, or Pi not running. |
| `resetCounter()`, `pressButton()` | Send `POST /reset_can` or `/reset_bottle` (1.5 s connect / 3 s timeout) while the button is shown pushed in. |
| `checkTouch()` | Reads the touch point, rotates it 180° to match the screen, checks which button was hit, and waits for release so one tap is one reset. |
| `ensureBuffer()` | Allocates the JPEG buffer once and only grows it when a frame is bigger. |
| `fetchAndDrawFrame()` | Downloads `/frame.jpg`, reads exactly `Content-Length` bytes and decodes it to the screen. |
| `setup()` | Starts the screen, sets touch calibration and colours, sets up the button touch areas and draws the bar, then connects to Wi-Fi and sets up the JPEG decoder. |
| `loop()` | Checks touch, shows "Wi-Fi disconnected" if needed, draws a frame, and shows "Waiting for Raspberry Pi…" after 5 failed frames. It checks touch again and waits 30 ms. |

Colours match the web app and the overlay. Cans are blue (10, 132, 255), bottles red (255, 59, 48), and the window grey is `#ECECEC`.
