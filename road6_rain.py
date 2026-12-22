"""
ROAD 6 - Rainy road, wet asphalt reflecting the sky, photo taken from the roadside
Method: Top-hat + Hough + grouping lines by STEEPNESS (not by left/right)

Special problems:
  - The camera stands on the left shoulder, not inside the lane. Because of that BOTH
    lane lines lean the same way (positive slope), so the usual "negative slope = left,
    positive slope = right" rule fails. Here the lines are grouped by how steep they are:
        steep line   (slope > 1.2)       -> left edge line of the road
        shallow line (0.25 < slope < 0.9) -> dashed center line
  - Wet asphalt reflects the bright sky -> wide bright stripes. Top-hat (wide kernel)
    removes them and keeps only the painted lines.
  - Rain drops / leaves give noise -> stronger Gaussian blur.
"""
import numpy as np
import lane_core as lc

IMAGE, SHOW = lc.parse_args("images/road6.jpg", __file__)   # python thisfile.py [image] [--no-show]

ROI = [[(0.52, 1.00), (0.44, 0.565), (0.55, 0.565), (1.00, 0.74), (1.00, 1.00)]]
GAUSS = 7
HOUGH = dict(threshold=20, min_len=20, max_gap=80)
Y_TOP = 0.57
GROUPS = {"edge line": (1.2, 6.0), "center line": (0.25, 0.9)}   # slope ranges


def group_by_slope(lines, shape, y_top):
    h, w = shape[:2]
    out = {}
    for name, (lo, hi) in GROUPS.items():
        g = []
        for x1, y1, x2, y2 in lines:
            if x1 == x2:
                continue
            m = (y2 - y1) / (x2 - x1)
            if lo < m < hi:
                g.append((m, y1 - m * x1, np.hypot(x2 - x1, y2 - y1)))
        if not g:
            out[name] = None
            continue
        g = np.array(g)
        m = np.average(g[:, 0], weights=g[:, 2])
        b = np.average(g[:, 1], weights=g[:, 2])
        ys = np.array([h - 1, int(y_top * h)])
        out[name] = np.stack([(ys - b) / m, ys], axis=1).astype(np.int32)
    return out


def run(path=IMAGE, show=False):
    img = lc.load_image(path)
    polys = lc.roi_polygons(img, ROI)

    gray = lc.to_gray(img)
    blur = lc.cv2.GaussianBlur(gray, (GAUSS, GAUSS), 0)
    thmask, tophat = lc.tophat_mask(blur, polys, width=61, pct=95)
    paint = lc.apply_roi(thmask, polys)
    edges = lc.canny(blur, polys)
    edges_roi = lc.apply_roi(lc.lane_edges(edges, paint), polys)

    lines = lc.hough(edges_roi, **HOUGH)
    found = group_by_slope(lines, img.shape, Y_TOP)
    lanes = [found["edge line"], found["center line"]]
    pair = (0, 1) if all(l is not None for l in lanes) else None
    result = lc.draw_lanes(img, [l for l in lanes if l is not None] if pair is None else lanes, fill_pair=pair)

    steps = {"1 Input": img, "2 Grayscale": gray, "3 Gaussian (7x7)": blur,
             "2b Top-hat mask": thmask, "4 Canny": edges, "5 ROI": lc.draw_roi(img, polys),
             "5b Lane edges in ROI": edges_roi, "6 Hough": lc.draw_segments(img.shape, lines),
             "7 Output": result}
    lc.save_results("road6_rain", result, steps, show=show)
    print("road6:", {k: ("OK" if v is not None else "-") for k, v in found.items()})
    return result


if __name__ == "__main__":
    run(show=SHOW)
