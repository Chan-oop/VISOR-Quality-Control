# VISOR – Quality Control Station

Stage 3 of **VISOR**, an ECET capstone project at Camosun College (2026) that sorts aluminum cans and plastic bottles with a robot arm.

After the SO-ARM101 arm drops an item into its bin, this station checks it a second time. A Pi Camera on a Raspberry Pi 4 sees each can or bottle as the arm carries it past. It counts each item once and shows the result on two screens:

- a **2.8" ILI9341 touch screen** driven by an **ESP32**
- a **web app** that runs in any browser

When a bin is full, both screens raise an alert. Every count, full bin and reset is logged, and the report page can export the log to Excel.

```
Pi Camera (OV5647)
   │  picam_stream.py        640×480 JPEG frames on 127.0.0.1:8000
   ▼
Raspberry Pi 4
   │  yolo_server_picam.py   YOLO11n + MobileNetV3 → pass counter → event log
   │                         Flask web server on port 5000
   ├──────────────► Browser: live view, bin cards, full-bin alert, /report
   ▼
ESP32 DevKit + 2.8" TFT      visor_tft_display.ino
   pulls /frame.jpg over Wi-Fi, draws it over SPI, touch buttons reset the bins
```

## Repository layout

| Path | What it is |
|---|---|
| `pi/picam_stream.py` | Camera server. It captures frames from the Pi Camera and serves the newest one. |
| `pi/yolo_server_picam.py` | Main program: detection, counting, drawing, event log, reports and the Flask web server. |
| `pi/templates/index.html` | The live web page that the server shows at `/` (add your copy, see below). |
| `esp32/visor_tft_display/visor_tft_display.ino` | ESP32 sketch for the TFT touch screen. |
| `esp32/visor_tft_display/secrets.example.h` | Template for your Wi-Fi name and password. |
| `docs/CODE_GUIDE.md` | Explains every part of each file. |

## Hardware

- Raspberry Pi 4 with a Pi Camera module (OV5647)
- ESP32 DevKit (WROOM-32, Micro-USB)
- 2.8" ILI9341 SPI touch screen (320 × 240)
- Custom two-layer PCB (Altium), 60 × 100 mm, and a 3D-printed snap-fit enclosure

## Setup

### 1. Raspberry Pi

The camera script uses the **system Python**, which already has `picamera2`. The server runs in a **conda environment** named `yolo`.

```bash
conda activate yolo
pip install ultralytics flask requests opencv-python numpy torch torchvision pillow openpyxl
```

The model files are too large for this repository, so keep them on the Pi. The paths are set at the top of `yolo_server_picam.py`:

| File | Setting |
|---|---|
| `best_ncnn_model/` (YOLO11n NCNN export) | `MODEL_PATH` |
| `mobilenet_recycling.pth` | `MOBILENET_PATH` |

### 2. Run it (two terminals)

```bash
# Terminal 1: camera
/usr/bin/python3 pi/picam_stream.py

# Terminal 2: detection server
conda activate yolo
python pi/yolo_server_picam.py
```

Open `http://<pi-address>:5000/` for the live view and `http://<pi-address>:5000/report` for the report.

### 3. ESP32

1. In the Arduino IDE, install the **TFT_eSPI** and **TJpg_Decoder** libraries, and set up `User_Setup.h` for the ILI9341.
2. Copy `secrets.example.h` to `secrets.h` in the same folder, then fill in your Wi-Fi name and password. `secrets.h` is never uploaded (see `.gitignore`).
3. Change the Pi's address in `imageURL`, `resetCanURL` and `resetBottleURL` if yours is not `10.51.238.40`.
4. Upload the sketch to the ESP32 DevKit.

## Web routes

| Route | Purpose |
|---|---|
| `/` | Live web app (`templates/index.html`) |
| `/video_web` | Live video for the web page (boxes and labels, no banner) |
| `/video`, `/frame.jpg` | Full overlay, the same picture as the TFT |
| `/counts` | Bin counts, limits, full flags and "in view" flags as JSON |
| `/reset_can`, `/reset_bottle` | POST: empty a bin. The log records whether the TFT or the web app sent it. |
| `/report` | Report page: time range, totals, chart and events |
| `/report.xlsx`, `/report.csv`, `/report.json` | The same report as Excel, CSV or JSON |
| `/save_frame` | Saves a clean camera frame for retraining |

## Results (Dec 4, 2026 test)

| | Cans | Bottles |
|---|---|---|
| Items counted | 15 | 4 |
| Times the bin was full | 3 | 1 |

Every count had a detection confidence between 0.93 and 1.00.

## Team

Martin Quijano (Loading), Dileesh Chandran (Pick & Place), Chan Tran (Quality Control)
