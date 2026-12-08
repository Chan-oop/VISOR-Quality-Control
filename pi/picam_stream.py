# /usr/bin/python3 /home/pichan/picam_stream.py
#
# v4: sharper and narrower
#   - Sends 640x480 instead of 320x240 (4x the pixels). The server
#     analyses this sharper picture and makes the TFT's 320x240 copy.
#   - ZOOM crops the centre of the sensor for a narrower view. The crop
#     still has more real pixels than the 640x480 output, so zooming up
#     to 2.0 stays sharp (it is not just stretching the picture).
#
# v3: quick pass (items carried past the camera by the arm)
#   - Short exposure (EXPOSURE_US) so a moving can or bottle is sharp,
#     not a blur. Gain is still automatic.
#   - No 0.2 s wait when the server asks for a frame: it always gets the
#     newest picture straight away.
#   - Each frame has a number (X-Frame-Id), so the server never
#     analyses the same picture twice.
#
# v2: wider view
#   The camera used to pick its own sensor mode for the small 320x240
#   picture. On the OV5647 some modes only use the centre of the sensor,
#   which looks zoomed in. This version always uses SENSOR_MODE and the
#   whole area of that mode, then shrinks it to 320x240.
#   Run camera_fov_test.py to see which mode gives the widest view.

from picamera2 import Picamera2
from libcamera import Transform
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import threading
import time

# Sensor mode to use (one of the sizes from: rpicam-hello --list-cameras)
#   (1296, 972)  full sensor, 2x2 binned: wide view, good quality  <- default
#   (2592, 1944) full sensor, full resolution (also wide, slower)
#   (640, 480)   can be a centre crop on some OV5647 drivers
#   (1920, 1080) centre crop: zoomed in
# Set to None to let the camera choose (the old behaviour).
SENSOR_MODE = (1296, 972)

# Picture size sent to the server (match PROC_WIDTH / PROC_HEIGHT there)
OUTPUT_SIZE = (640, 480)

# Narrower view: 1.0 = whole sensor, 1.25 = a bit narrower, 1.5 = narrower,
# 2.0 = half the width (the most that stays sharp in the 1296x972 mode).
ZOOM = 1.25

# JPEG quality of the frames sent to the server
JPEG_QUALITY = 85

# Exposure time in microseconds. Shorter = less motion blur but a darker,
# noisier picture (gain is raised automatically to make up for it).
#   8000 (1/125 s) is a good start for items moving past the camera.
#   Raise to 12000-16000 if the picture is too dark or grainy.
#   None = fully automatic (the old behaviour, blurs fast movement).
EXPOSURE_US = 8000

# Initialize Raspberry Pi Camera
picam = Picamera2()

main = {"size": tuple(OUTPUT_SIZE), "format": "RGB888"}

mode = None
if SENSOR_MODE is not None:
    for m in picam.sensor_modes:
        if tuple(m["size"]) == tuple(SENSOR_MODE):
            mode = m
            break
    if mode is None:
        print("SENSOR_MODE", SENSOR_MODE, "not found, letting the camera choose")

if mode is None:
    config = picam.create_video_configuration(
        main=main,
        #reverse frame
        #transform=Transform(hflip=1, vflip=1),
        buffer_count=3
    )
else:
    try:
        config = picam.create_video_configuration(
            main=main,
            sensor={"output_size": mode["size"], "bit_depth": mode["bit_depth"]},
            #reverse frame
            #transform=Transform(hflip=1, vflip=1),
            buffer_count=3
        )
    except TypeError:   # older Picamera2
        config = picam.create_video_configuration(
            main=main,
            raw={"size": mode["size"], "format": mode["unpacked"]},
            buffer_count=3
        )

picam.configure(config)
picam.start()

# Which part of the sensor to use: the centre, 1/ZOOM of the full area
try:
    mx, my, mw, mh = picam.camera_properties["ScalerCropMaximum"]
    zoom = max(1.0, float(ZOOM))
    cw, ch = int(mw / zoom), int(mh / zoom)
    crop = (mx + (mw - cw) // 2, my + (mh - ch) // 2, cw, ch)
    picam.set_controls({"ScalerCrop": crop})
    print("View: zoom", zoom, "sensor area", crop)
except Exception as e:
    print("Could not set the view:", e)

# Short exposure for moving items (gain stays automatic)
if EXPOSURE_US:
    try:
        picam.set_controls({"ExposureTime": int(EXPOSURE_US)})
        print("Exposure fixed at", EXPOSURE_US, "us")
    except Exception as e:
        print("Could not set exposure:", e)

print("PiCam started! Sensor mode:",
      "camera's choice" if mode is None else "%dx%d" % tuple(mode["size"]))

# Shared JPEG frame and its number
latest_jpeg = None
frame_id = 0
frame_lock = threading.Lock()


def camera_worker():
    global latest_jpeg, frame_id

    while True:
        # Capture latest image
        image = picam.capture_image()

        # Convert image to JPEG
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=JPEG_QUALITY)

        with frame_lock:
            latest_jpeg = buffer.getvalue()
            frame_id += 1


class CameraHandler(BaseHTTPRequestHandler):

    def log_message(self, *args):
        pass   # don't print a line for every frame

    def do_GET(self):

        if self.path == "/frame.jpg":

            with frame_lock:
                frame = latest_jpeg
                number = frame_id

            if frame is None:
                self.send_error(503, "Camera not ready")
                return

            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(frame)))
            self.send_header("X-Frame-Id", str(number))
            self.end_headers()
            self.wfile.write(frame)

        elif self.path == "/":

            message = b"PiCam streaming server running"

            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(message)))
            self.end_headers()
            self.wfile.write(message)

        else:
            self.send_error(404)


threading.Thread(
    target=camera_worker,
    daemon=True
).start()

print("PiCam server: http://127.0.0.1:8000/frame.jpg")

server = HTTPServer(("127.0.0.1", 8000), CameraHandler)

try:
    server.serve_forever()
except KeyboardInterrupt:
    pass
finally:
    server.server_close()
    picam.stop()

