"""
ROAD VIDEO - Highway dashcam video (34 s, 24 fps)
Method: the same 7 steps on EVERY frame + smoothing over time

Why a video is easier than many photos:
  The camera is fixed on the car, so the road is always at the same place in the
  image. ONE set of settings (ROI, thresholds) works for the whole video.

What is new for video:
  - Temporal smoothing: the lane line of the current frame is mixed with the lines
    of the previous frames (exponential moving average). The lines do not shake.
  - If a line is not found in a frame (e.g. a gap between dashes, a truck covering it),
    the last good line is kept for a while.
  - A new line that jumps too far from the smoothed one is ignored (noise), unless
    the line has been lost for several frames (e.g. after a lane change). Then the
    smoothing starts again from the new line.

Special problems in this video:
  - The car hood (and the sky reflected on it) covers the bottom of the image ->
    the ROI stops above the hood.
  - Lines of the neighbouring lanes and the road edges lean much less (shallow slope)
    than the lines of our own lane -> only steep lines are used.
  - Lane changes, an exit ramp and a truck next to the car.

Usage:
  python road_video.py              -> shows the video while processing (Space = pause, ESC/Q = stop)
  python road_video.py --no-show    -> only writes results/highway_result.mp4
"""
import os
import sys

import cv2
import numpy as np

import lane_core as lc

VIDEO = os.path.join(lc.BASE_DIR, "videos", "highway.mp4")
OUT = os.path.join(lc.BASE_DIR, "results", "highway_result.mp4")

# road area above the hood (ratios of the frame size)
ROI = [[(0.00, 0.66), (0.00, 0.60), (0.44, 0.31), (0.58, 0.31), (1.00, 0.56), (1.00, 0.66),
        (0.80, 0.67), (0.76, 0.63), (0.70, 0.60), (0.60, 0.575), (0.50, 0.57), (0.40, 0.58),
        (0.32, 0.61), (0.27, 0.67)]]                  # bottom edge follows the curve of the hood
Y_TOP, Y_BOTTOM = 0.33, 0.66
HOUGH = dict(threshold=20, min_len=15, max_gap=60)
MIN_SLOPE, MAX_SLOPE = 0.6, 4.0      # our lane lines are steep, neighbour lanes are shallow
SMOOTH = 0.2                          # how much the new frame counts (0..1)
MAX_JUMP = 60                         # px: bigger jump at the bottom = noise
LOST_FRAMES = 8                       # after this many frames without a match -> start again


class SmoothLine:
    """One lane line (x = a*y + b) smoothed over time."""

    def __init__(self):
        self.ab = None
        self.lost = 0

    def update(self, new, y_ref):
        if new is None:
            self.lost += 1
        elif self.ab is None or self.lost >= LOST_FRAMES:
            self.ab, self.lost = new, 0                       # first line / start again
        elif abs((new[0] * y_ref + new[1]) - (self.ab[0] * y_ref + self.ab[1])) > MAX_JUMP:
            self.lost += 1                                    # sudden jump -> ignore
        else:
            self.ab = tuple((1 - SMOOTH) * o + SMOOTH * n for o, n in zip(self.ab, new))
            self.lost = 0
        return self.ab if self.lost < 3 * LOST_FRAMES else None


def frame_lines(img, polys):
    """The 7 steps on one frame. Returns left / right line (x = a*y + b) and step images."""
    h, w = img.shape[:2]
    gray = lc.to_gray(img)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    cmask = lc.color_mask(img, polys, white_pct=95, white_delta=25, yellow=True, yellow_sat=120)
    thmask, _ = lc.tophat_mask(blur, polys, width=31, pct=93)
    paint = lc.apply_roi(cmask & thmask, polys)          # bright, thin = lane paint
    edges = lc.canny(blur, polys)
    edges_roi = lc.apply_roi(lc.lane_edges(edges, paint), polys)
    lines = lc.hough(edges_roi, **HOUGH)

    groups = {
        "left":  {"a": (-1 / MIN_SLOPE, -1 / MAX_SLOPE), "x": (0.15, 0.52)},
        "right": {"a": (1 / MAX_SLOPE, 1 / MIN_SLOPE), "x": (0.48, 0.90)},
    }
    found = lc.fit_line_groups(lines, groups, img.shape)
    steps = {"1 Input": img, "2 Grayscale": gray, "2b Paint mask": paint, "3 Gaussian": blur,
             "4 Canny": edges, "5 ROI": lc.draw_roi(img, polys), "5b Lane edges in ROI": edges_roi,
             "6 Hough": lc.draw_segments(img.shape, lines)}
    return found["left"], found["right"], steps


def draw(img, left_ab, right_ab, h, polys):
    y_top, y_bot = int(Y_TOP * h), int(Y_BOTTOM * h)
    vp = lc.vanishing_y(left_ab, right_ab)
    if vp is not None and y_top < vp + 5 < y_bot:
        y_top = int(vp) + 5
    left = lc.line_points(left_ab, y_top, y_bot)
    right = lc.line_points(right_ab, y_top, y_bot)
    return lc.draw_runway(img, left, right, clip=polys)   # red lines, green lane, not on the hood


def run(show=True):
    cap = cv2.VideoCapture(VIDEO)
    if not cap.isOpened():
        raise FileNotFoundError(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    writer, polys = None, None
    L, R = SmoothLine(), SmoothLine()
    found_both = 0
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame.shape[1] != lc.WORK_WIDTH:          # e.g. a 4K video -> 960 px like the photos
            frame = cv2.resize(frame, (lc.WORK_WIDTH, int(frame.shape[0] * lc.WORK_WIDTH / frame.shape[1])),
                               interpolation=cv2.INTER_AREA)
        h, w = frame.shape[:2]
        if writer is None:
            polys = lc.roi_polygons(frame, ROI)
            writer = cv2.VideoWriter(OUT, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        left_new, right_new, steps = frame_lines(frame, polys)
        y_ref = int(Y_BOTTOM * h)
        left_ab, right_ab = L.update(left_new, y_ref), R.update(right_new, y_ref)
        found_both += left_new is not None and right_new is not None
        out = draw(frame, left_ab, right_ab, h, polys)

        # small picture-in-picture: the Hough step of this frame
        pip = cv2.resize(steps["6 Hough"], (w // 4, h // 4))
        out[10:10 + h // 4, w - w // 4 - 10:w - 10] = pip
        cv2.rectangle(out, (w - w // 4 - 10, 10), (w - 10, 10 + h // 4), (255, 255, 255), 1)
        cv2.rectangle(out, (0, 0), (190, 36), (0, 0, 0), -1)
        cv2.putText(out, f"frame {i + 1}/{n}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 2, cv2.LINE_AA)
        writer.write(out)

        if i == 24:                                   # save the steps of one frame (t = 1 s)
            steps["7 Output"] = out
            lc.save_results("road_video_frame", out, steps)

        if show:
            cv2.imshow("Road video (Space = pause, ESC = stop)", out)
            key = cv2.waitKey(int(1000 / fps)) & 0xFF       # about real speed
            if key == 32:
                key = cv2.waitKey(0) & 0xFF
            if key in (27, ord("q")):
                break
        i += 1
    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    print(f"video: {i} frames, both lines found directly in {found_both} frames "
          f"({100 * found_both / max(1, i):.0f}%), saved {OUT}")


if __name__ == "__main__":
    run(show="--no-show" not in sys.argv)