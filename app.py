"""
LaneVision - web interface for the Road Lane & Runway Detection project
Image Processing Course - Istanbul Okan University
Ece Şahin & Ece Dedebal

Run:  python app.py        (opens http://127.0.0.1:8000 in the browser)

This file only connects the page (web/ folder) to our own detection scripts:
  /api/scenes          list of sample photos
  /api/detect          runs one script on a sample or an uploaded photo
  /api/image/...       step images of a detection
  /api/filter          only the methods that the user switched on
  /api/video           lane lines (or filters) on the highway video or an uploaded video
"""
import base64
import json
import logging
import os
import socket
import sys
import tempfile
import threading
import uuid
import webbrowser
from collections import OrderedDict
from urllib.parse import quote

import cv2
import numpy as np
from flask import Flask, Response, abort, jsonify, request, send_from_directory

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

import lane_core as lc
import road1_straight
import road2_dual_carriageway
import road3_curve
import road4_night
import road5_night_wet_curve
import road6_rain
import road_video as rv
import runway1_approach
import runway2_helicopter
import runway3_dusk_lights
import runway4_fog_rain

PORT = 8000
MAX_UPLOADS = 20                       # uploaded photos kept in memory
MAX_VIDEOS = 3                         # uploaded videos kept until the program stops
MAX_VIDEO_SECONDS = 120

find_lines = lc.hough                  # used by "Use filters" (video_frame() wraps lc.hough for a moment)

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024

# id: (script, photo, name, group, result, problem, solution)
SCENES = OrderedDict([
    ("road1", (road1_straight, "road1.jpg", "Straight road", "Roads",
               "Both lane lines found",
               "The yellow line is almost as bright as the asphalt, so it vanishes in grayscale.",
               "The left line is searched only in the yellow mask, the right line only in the white mask.")),
    ("road2", (road2_dual_carriageway, "road2.jpg", "Dual carriageway", "Roads",
               "Three lines found on each road",
               "Two roads and six lines in one photo. The barrier and the white rock wall looked like lanes.",
               "One region per road, a top-hat filter for the wall, and clustering to separate the lines.")),
    ("road3", (road3_curve, "road3.jpg", "Curved road", "Roads",
               "Both lane lines found",
               "Hough only finds straight lines, so the curve was lost.",
               "A curve is fitted step by step, starting from the straight Hough line.")),
    ("road4", (road4_night, "road4.jpg", "Night", "Roads",
               "Both lane lines found",
               "The photo is very dark, and yellow street lights tint the asphalt.",
               "CLAHE raises the contrast, and the yellow mask is switched off.")),
    ("road5", (road5_night_wet_curve, "road5.jpg", "Night, wet curve", "Roads",
               "Both lane borders found",
               "There is almost no paint, and the wet road reflects headlights.",
               "Top-hat removes the reflections. The curb edges are used as lane borders.")),
    ("road6", (road6_rain, "road6.jpg", "Rain", "Roads",
               "Edge line and center line found",
               "Taken from the roadside, so both lines lean the same way.",
               "Lines are grouped by steepness instead of left and right, with a stronger blur for the raindrops.")),
    ("runway1", (runway1_approach, "runway1.jpg", "Approach", "Runways",
                 "Edges, centerline and 12 threshold stripes found",
                 "The threshold stripes are parallel lines that Hough reads as lanes.",
                 "Lines are grouped by direction, and the stripes are counted separately.")),
    ("runway2", (runway2_helicopter, "runway2.jpg", "Helicopter cockpit", "Runways",
                 "Edges and centerline found",
                 "The instrument panel hides part of the view, and there is blue tape on the window.",
                 "The region goes around the panel. The colorless mask removes the tape.")),
    ("runway3", (runway3_dusk_lights, "runway3.jpg", "Dusk, lights on", "Runways",
                 "Edges, centerline and 7 threshold stripes found",
                 "Bright colored lights run beside the edge line, and the centerline dashes are very short.",
                 "The colorless mask removes the lights. The centerline goes through the centers of the dashes.")),
    ("runway4", (runway4_fog_rain, "runway4.jpg", "Fog and rain", "Runways",
                 "Taxiway line found, runway edges calculated",
                 "Fog hides the runway edges, and there are raindrops on the window.",
                 "Edges are drawn from the threshold stripes to the vanishing point. "
                 "A curve follows the yellow taxiway line.")),
])

# What the colors in the result picture mean
GREEN, RED, YELLOW, CYAN, ORANGE = "#2FCB4A", "#E5322D", "#F2D21B", "#12C6D6", "#F0933F"
ROAD_LEGEND = [[GREEN, "Lane"], [RED, "Lane lines"]]
LEGENDS = {
    "road2": ROAD_LEGEND + [[ORANGE, "Second lane"]],
    "runway2": [[GREEN, "Runway surface"], [RED, "Edge lines"], [YELLOW, "Centerline"]],
    "runway4": [[GREEN, "Runway surface"], [RED, "Edge lines"], [YELLOW, "Taxiway line"],
                [CYAN, "Threshold stripes"]],
}
RUNWAY_LEGEND = LEGENDS["runway2"] + [[CYAN, "Threshold stripes"]]


def describe(title):
    """Step title of a script, e.g. "2b Yellow mask" -> (short label, heading, explanation)."""
    t = title.lower()
    number = t.split()[0]
    if number.startswith("1"):
        return "Original", "Original photo", "Resized to 960 px wide, so every photo is processed at the same scale."
    if number.startswith("7"):
        return "Result", "Result", "The detected lines and the area between them, drawn on the photo."
    if "clahe" in t:
        return "CLAHE", "Grayscale with CLAHE", "Contrast is raised locally, because this photo is too dark or foggy to show its lines."
    if number == "2":
        return "Grayscale", "Grayscale", "Edge detection only needs brightness, so color is dropped."
    if number == "5b":
        return "Edges", "Edges in the region", "What is left once everything outside the region is ignored."
    if "colorless" in t:
        return "Paint", "Paint mask", "Thin, bright and colorless pixels only. Colored lights and tape are removed."
    if "color+" in t:
        return "Paint", "Paint mask", "Combines the color mask and the top-hat filter to isolate lane paint."
    if "yellow" in t:
        return "Yellow", "Yellow mask", "Keeps strongly saturated yellow pixels: yellow paint."
    if "white" in t:
        return "White", "White mask", "Keeps pixels brighter than most of the road: white paint."
    if "top-hat" in t:
        return "Top-hat", "Top-hat mask", "Keeps thin bright shapes such as paint. Wide bright areas disappear."
    if number.startswith("3"):
        return "Blur", "Gaussian blur", "Smooths out asphalt texture and raindrops before edges are searched."
    if number.startswith("4"):
        return "Canny", "Canny edges", "Marks sudden changes in brightness. Thresholds come from the road area, not the sky."
    if number.startswith("5"):
        return "Region", "Region of interest", "Only the area inside the yellow outline is searched."
    if "vanishing" in t:
        return "Hough", "Hough transform", "The segments point to one vanishing point, marked in red."
    if "seed" in t:
        return "Hough", "Hough transform", "The straight line in red is the starting point for fitting the curve."
    return "Hough", "Hough transform", "Finds straight segments, then groups them into lane lines."


# ------------------------------------------------------------------
# Detection. Every script hands its step images to lc.save_results().
# While a script runs here, that function is replaced, so we receive the
# steps and nothing in results/ is overwritten. The lock keeps two requests
# from replacing it at the same time.
# ------------------------------------------------------------------
lock = threading.RLock()
photos = OrderedDict()                 # id -> list of (step title, image)


def run_script(module, path):
    caught = {}
    original = lc.save_results
    lc.save_results = lambda name, result, steps, *a, **kw: caught.update(steps)
    try:
        module.run(path)
    finally:
        lc.save_results = original
    return sorted(caught.items())


def get_steps(photo_id):
    """Step images of a sample photo (calculated the first time) or of an upload."""
    with lock:
        if photo_id not in photos:
            if photo_id not in SCENES:
                abort(404)
            module, file = SCENES[photo_id][:2]
            photos[photo_id] = run_script(module, os.path.join(BASE_DIR, "images", file))
        return photos[photo_id]


def forget_old_uploads():
    uploads = [k for k in photos if k not in SCENES]
    for k in uploads[:-MAX_UPLOADS]:
        del photos[k]


def picture(img, kind="jpg", headers=None):
    args = [cv2.IMWRITE_JPEG_QUALITY, 88] if kind == "jpg" else []
    ok, buf = cv2.imencode("." + kind, img, args)
    if not ok:
        abort(500)
    return Response(buf.tobytes(), mimetype="image/jpeg" if kind == "jpg" else "image/png", headers=headers)


def answer(photo_id, scene_id, uploaded):
    steps = get_steps(photo_id)
    _, _, name, group, found, problem, solution = SCENES[scene_id]
    h, w = steps[0][1].shape[:2]
    info = []
    for title, _ in steps:
        label, heading, text = describe(title)
        info.append({"number": title.split()[0], "label": label, "heading": heading, "text": text})
    return jsonify({
        "id": photo_id, "width": w, "height": h, "steps": info,
        "name": "Your photo" if uploaded else name,
        "found": f"Processed with the settings of: {name}" if uploaded else found,
        "problem": problem, "solution": solution, "uploaded": uploaded,
        "legend": LEGENDS.get(scene_id, ROAD_LEGEND if group == "Roads" else RUNWAY_LEGEND),
    })


def read_upload(file):
    data = np.frombuffer(file.read(), np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


@app.get("/api/scenes")
def scenes():
    return jsonify([{"id": k, "name": s[2], "group": s[3]} for k, s in SCENES.items()])


@app.get("/api/detect/<scene_id>")
def detect_sample(scene_id):
    if scene_id not in SCENES:
        abort(404)
    return answer(scene_id, scene_id, uploaded=False)


@app.post("/api/detect")
def detect_upload():
    scene_id, file = request.form.get("scene"), request.files.get("photo")
    if scene_id not in SCENES or file is None:
        return jsonify(error="Choose a photo and the scene it looks like."), 400
    img = read_upload(file)
    if img is None:
        return jsonify(error="This file could not be read. Use a JPG or PNG photo."), 400
    fd, path = tempfile.mkstemp(suffix=".png")
    os.close(fd)
    try:
        cv2.imwrite(path, img)
        with lock:
            steps = run_script(SCENES[scene_id][0], path)
            photo_id = uuid.uuid4().hex
            photos[photo_id] = steps
            forget_old_uploads()
    except Exception as e:                       # settings of another photo can fail on a new one
        app.logger.warning("detection failed: %r", e)
        return jsonify(error="No lines could be calculated with these settings. Try another scene."), 422
    finally:
        os.remove(path)
    return answer(photo_id, scene_id, uploaded=True)


@app.get("/api/image/<photo_id>/<int:n>.<kind>")
def step_image(photo_id, n, kind):
    steps = get_steps(photo_id)
    if n >= len(steps) or kind not in ("jpg", "png"):
        abort(404)
    img = steps[n][1]
    width = request.args.get("w", type=int)
    if width and 16 <= width < img.shape[1]:
        img = cv2.resize(img, (width, round(img.shape[0] * width / img.shape[1])), interpolation=cv2.INTER_AREA)
    return picture(img, kind)


# ------------------------------------------------------------------
# Use filters: the user switches every method on or off. The methods that are
# on run in this order, each one on the output of the method before it.
# ------------------------------------------------------------------
METHODS = ["gray", "clahe", "blur", "color", "tophat", "canny", "roi", "hough", "lanes"]


def number(name, default, low, high):
    return min(high, max(low, request.args.get(name, default, type=int)))


def to_gray(img):
    return img if img.ndim == 2 else lc.to_gray(img)


def run_filters(photo, on):
    """Returns ([(method, image), ...], number of Hough segments or None, notes for the user)."""
    h, w = photo.shape[:2]
    img, results, notes, segments = photo, [("photo", photo)], [], None
    has_mask = "color" in on or "tophat" in on
    need_lines = "hough" in on or "lanes" in on
    top = int(h * (1 - number("height", 45, 20, 80) / 100))
    polys = [np.array([(0, h), (int(0.42 * w), top), (int(0.58 * w), top), (w, h)], np.int32)]

    if "gray" in on:
        img = to_gray(img)
        results.append(("gray", img))

    if "clahe" in on:
        clahe = cv2.createCLAHE(clipLimit=number("clip", 3, 1, 10), tileGridSize=(8, 8))
        if img.ndim == 2:
            img = clahe.apply(img)
        else:                                        # color photo: only the brightness is changed
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            lab[:, :, 0] = clahe.apply(lab[:, :, 0])
            img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        results.append(("clahe", img))

    if "blur" in on:
        k = number("kernel", 5, 3, 31) | 1           # must be odd
        img = cv2.GaussianBlur(img, (k, k), 0)
        results.append(("blur", img))

    if "color" in on:
        paint = request.args.get("paint", "both")
        hls = cv2.cvtColor(photo, cv2.COLOR_BGR2HLS)  # colors are only in the original photo
        mask = np.zeros((h, w), np.uint8)
        if paint in ("white", "both"):
            mask |= cv2.inRange(hls, (0, number("white", 190, 80, 250), 0), (180, 255, 255))
        if paint in ("yellow", "both"):
            mask |= cv2.inRange(hls, (15, 60, 120), (35, 255, 255))
        img = cv2.bitwise_and(img, img, mask=mask)
        results.append(("color", img))

    if "tophat" in on:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (number("width", 31, 5, 81), 1))
        img = cv2.morphologyEx(to_gray(img), cv2.MORPH_TOPHAT, kernel)
        results.append(("tophat", img))

    if "canny" in on:
        low, high = number("low", 50, 0, 255), number("high", 150, 0, 255)
        img = cv2.Canny(to_gray(img), min(low, high), max(low, high))
        results.append(("canny", img))
    elif need_lines:                                  # Hough needs a black and white picture
        if has_mask:
            _, img = cv2.threshold(to_gray(img), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            notes.append("Canny is off, so Hough searches the bright pixels of the mask.")
        else:
            img = cv2.Canny(to_gray(img), 50, 150)
            notes.append("Hough can only search edges, so Canny ran in the background with 50 and 150.")

    if "roi" in on:
        img = lc.apply_roi(img, polys)
        results.append(("roi", img))

    if need_lines:
        segments = find_lines(img, threshold=number("votes", 50, 10, 200),
                              min_len=number("length", 40, 10, 200), max_gap=number("gap", 20, 0, 100))
        if "hough" in on:
            img = photo.copy()
            for x1, y1, x2, y2 in segments:
                cv2.line(img, (x1, y1), (x2, y2), (32, 45, 255), 3, cv2.LINE_AA)
            results.append(("hough", img))
        else:
            notes.append("Lane lines are made from Hough segments, so Hough ran in the background.")

    if "lanes" in on:
        y_top = top / h if "roi" in on else 0.55
        left, right = lc.average_left_right(segments, photo.shape, y_top)
        img = lc.draw_lanes(photo, [left, right], fill_pair=(0, 1))
        results.append(("lanes", img))
        missing = [name for name, line in (("left", left), ("right", right)) if line is None]
        if missing:
            notes.append(f"No {' or '.join(missing)} lane line found. Try other settings, or switch a method on or off.")
    return results, None if segments is None else len(segments), notes


def data_url(img):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode() if ok else ""


@app.get("/api/filter/<photo_id>")
def filter_photo(photo_id):
    on = {m for m in request.args.get("on", "").split(",") if m in METHODS}
    photo = get_steps(photo_id)[0][1]
    results, lines, notes = run_filters(photo, on)
    if request.args.get("download"):
        return picture(results[-1][1], "png")
    return jsonify(lines=lines, notes=notes, width=photo.shape[1], height=photo.shape[0],
                   steps=[{"method": m, "image": data_url(img)} for m, img in results])


@app.post("/api/photo")
def add_photo():
    """Keeps an uploaded photo for "Use filters" (no detection yet)."""
    file = request.files.get("photo")
    img = read_upload(file) if file else None
    if img is None:
        return jsonify(error="This file could not be read. Use a JPG or PNG photo."), 400
    h, w = img.shape[:2]
    img = cv2.resize(img, (lc.WORK_WIDTH, max(1, int(h * lc.WORK_WIDTH / w))), interpolation=cv2.INTER_AREA)
    with lock:
        photo_id = uuid.uuid4().hex
        photos[photo_id] = [("1 Input", img)]
        forget_old_uploads()
    return jsonify(id=photo_id)


# ------------------------------------------------------------------
# Video. The browser plays the video itself.
#  - Automatic detection: the lane lines of every frame are calculated once,
#    and the page draws them over the video.
#  - Use filters: the page asks for the current frame with the chosen methods.
# ------------------------------------------------------------------
class Video:
    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()   # for reading single frames
        self.cap, self.frame, self.time = None, None, 0.0
        self.jobs = {}                 # road area -> {"progress": 0..1, "data": ..., "error": ...}
        cap = cv2.VideoCapture(path)
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 24
        self.count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ok, first = cap.read()
        cap.release()
        self.size = fit(first).shape[1::-1] if ok else None

    def frame_at(self, t):
        """The frame that is on screen at t seconds."""
        half = 0.5 / self.fps
        with self.lock:
            if self.cap is None or t < self.time - half or t > self.time + 1:
                if self.cap is None:
                    self.cap = cv2.VideoCapture(self.path)
                self.cap.set(cv2.CAP_PROP_POS_MSEC, max(0, t) * 1000)
                self.read_next()
            while self.time < t - half and self.read_next():
                pass
            return self.frame

    def read_next(self):
        ok, frame = self.cap.read()
        if ok:
            self.frame, self.time = fit(frame), self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        return ok

    def close(self):
        with self.lock:
            if self.cap is not None:
                self.cap.release()
        try:
            os.remove(self.path)
        except OSError:                # still in use: removed with the folder at the end
            pass


def fit(frame):
    if frame.shape[1] == lc.WORK_WIDTH:
        return frame
    return cv2.resize(frame, (lc.WORK_WIDTH, int(frame.shape[0] * lc.WORK_WIDTH / frame.shape[1])),
                      interpolation=cv2.INTER_AREA)


upload_dir = tempfile.TemporaryDirectory(prefix="lanevision-", ignore_cleanup_errors=True)
videos = OrderedDict()                 # id -> Video


def get_video(video_id):
    with lock:
        if video_id == "highway" and "highway" not in videos and os.path.exists(rv.VIDEO):
            videos["highway"] = Video(rv.VIDEO)
        if video_id not in videos:
            abort(404)
        return videos[video_id]


def road_area(top, bottom):
    """Region of interest of an uploaded video: from the horizon (top) to the hood (bottom)."""
    side = top + 0.8 * (bottom - top)
    return [[(0.0, bottom), (0.0, side), (0.42, top), (0.58, top), (1.0, side), (1.0, bottom)]]


def frame_lines(frame, polys):
    """rv.frame_lines() + the Hough segments of that frame (caught from lc.hough)."""
    caught = []

    def hough(*args, **kwargs):
        caught[:] = find_lines(*args, **kwargs)
        return list(caught)

    with lock:
        lc.hough = hough
        try:
            left, right, _ = rv.frame_lines(frame, polys)
        finally:
            lc.hough = find_lines
    return left, right, [list(s) for s in caught]


def analyse_video(source, job, roi, top, bottom):
    cap = cv2.VideoCapture(source.path)
    try:
        left, right = rv.SmoothLine(), rv.SmoothLine()
        w, h = source.size
        polys, frames, last = None, [], -1.0
        y_ref, y_bot = int(bottom * h), int(bottom * h)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            last = t if t > last else last + 1 / source.fps
            frame = fit(frame)
            if polys is None:
                polys = lc.roi_polygons(frame, roi)
            new_left, new_right, segments = frame_lines(frame, polys)
            ab_l, ab_r = left.update(new_left, y_ref), right.update(new_right, y_ref)
            y_top = int(top * h)                          # same end points as rv.draw()
            vp = lc.vanishing_y(ab_l, ab_r)
            if vp is not None and y_top < vp + 5 < y_bot:
                y_top = int(vp) + 5
            points = [None if ab is None else lc.line_points(ab, y_top, y_bot).tolist() for ab in (ab_l, ab_r)]
            frames.append({"t": round(last, 4), "left": points[0], "right": points[1],
                           "foundLeft": new_left is not None, "foundRight": new_right is not None,
                           "hough": segments})
            job["progress"] = min(0.99, len(frames) / max(1, source.count))
        job["data"] = {"fps": source.fps, "width": w, "height": h,
                       "clip": [p.tolist() for p in polys or []], "frames": frames}
    except Exception as e:
        app.logger.warning("video detection failed: %r", e)
        job["error"] = "The lane could not be calculated in this video. Try another road area."
    finally:
        cap.release()


@app.get("/api/video/<video_id>/lanes")
def video_lanes(video_id):
    """202 + progress while it is calculated, then 200 + the lines of every frame."""
    source = get_video(video_id)
    if video_id == "highway":
        key, args = "own", (rv.ROI, rv.Y_TOP, rv.Y_BOTTOM)
    else:
        top = number("top", 55, 5, 90) / 100
        bottom = max(top + 0.05, number("bottom", 95, 10, 100) / 100)
        key, args = (top, bottom), (road_area(top, bottom), top, bottom)
    with lock:
        job = source.jobs.get(key)
        if job is None:
            job = {"progress": 0}
            source.jobs[key] = job
            threading.Thread(target=analyse_video, args=(source, job, *args), daemon=True).start()
    if "error" in job:
        return jsonify(error=job["error"]), 422
    if "data" in job:
        return jsonify(job["data"])
    return jsonify(progress=job["progress"]), 202


@app.get("/api/video/<video_id>/frame")
def video_frame(video_id):
    """One frame of the video after the methods that are switched on."""
    frame = get_video(video_id).frame_at(request.args.get("t", 0, type=float))
    if frame is None:
        abort(404)
    on = {m for m in request.args.get("on", "").split(",") if m in METHODS}
    results, lines, notes = run_filters(frame, on)
    return picture(results[-1][1], headers={"X-Lines": "" if lines is None else str(lines),
                                            "X-Notes": quote(json.dumps(notes)), "Cache-Control": "no-store"})


@app.post("/api/video")
def add_video():
    file = request.files.get("video")
    if file is None or not file.filename:
        return jsonify(error="Choose a video first."), 400
    video_id = uuid.uuid4().hex
    ending = os.path.splitext(file.filename)[1].lower()
    if ending not in (".mp4", ".mov", ".m4v", ".webm", ".avi", ".mkv"):
        return jsonify(error="Use a video file, best an MP4."), 400
    path = os.path.join(upload_dir.name, video_id + ending)
    file.save(path)
    source = Video(path)
    if source.size is None:
        source.close()
        return jsonify(error="This video could not be read. Use an MP4 (H.264) video."), 400
    if source.count / source.fps > MAX_VIDEO_SECONDS:
        source.close()
        return jsonify(error=f"This video is too long. Use one of up to {MAX_VIDEO_SECONDS // 60} minutes."), 400
    with lock:
        videos[video_id] = source
        for old in [k for k in videos if k != "highway"][:-MAX_VIDEOS]:
            videos.pop(old).close()
    return jsonify(id=video_id, width=source.size[0], height=source.size[1])


@app.errorhandler(413)
def too_big(_):
    return jsonify(error="This file is too big. The limit is 500 MB."), 413


@app.get("/api/video-still.jpg")
def video_picture():
    """Result of one video frame, for the home page."""
    frame = get_video("highway").frame_at(12.5)
    polys = lc.roi_polygons(frame, rv.ROI)
    left, right, _ = frame_lines(frame, polys)
    return picture(rv.draw(frame, left, right, frame.shape[0], polys))


@app.get("/video/highway.mp4")
def video_file():
    return send_from_directory(os.path.join(BASE_DIR, "videos"), "highway.mp4")


# ------------------------------------------------------------------
# The page itself
# ------------------------------------------------------------------
@app.get("/")
def index():
    return send_from_directory(os.path.join(BASE_DIR, "web"), "index.html")


@app.get("/web/<path:name>")
def web_files(name):
    return send_from_directory(os.path.join(BASE_DIR, "web"), name)


@app.get("/favicon.ico")
def favicon():
    return send_from_directory(os.path.join(BASE_DIR, "images"), "logo.webp")


def free_port():
    """PORT, or the next free one when an older LaneVision is still running there."""
    for port in range(PORT, PORT + 20):
        with socket.socket() as s:
            s.settimeout(0.5)
            if s.connect_ex(("127.0.0.1", port)) != 0:      # nobody answers: free
                return port
    sys.exit("No free port found. Close the other terminals and try again.")


if __name__ == "__main__":
    port = free_port()
    if port != PORT:
        print(f"Another program is still running on port {PORT}, so this one uses {port}.")
    if "--no-browser" not in sys.argv:
        threading.Timer(1.0, webbrowser.open, [f"http://127.0.0.1:{port}"]).start()
    print(f"LaneVision: http://127.0.0.1:{port}   (Ctrl+C to stop)")
    logging.getLogger("werkzeug").setLevel(logging.ERROR)    # no line for every request; real errors are still shown
    app.run(host="127.0.0.1", port=port, threaded=True)
