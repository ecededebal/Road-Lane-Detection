"""
ROAD 2 - Dual carriageway (two roads with a median), photographed from a bridge
Method: Top-hat + Hough on the paint mask + clustering into SEVERAL lane lines

Special problems:
  - There is no single "our lane": the photo shows 2 roads x 2 lanes. Instead of
    one left/right pair, ALL lane lines are found: Hough segments that lie on the
    same line are grouped (rho/theta clustering), each group = one lane line.
  - The median barrier and its shadow make strong edges -> two separate ROI
    polygons (left road, right road) leave the median out.
  - The white chalk wall on the left is bright -> a brightness threshold would take
    it as paint. Top-hat keeps only thin bright structures (lane paint).
  - Far away the roads bend and the lines come very close together, so the ROI
    stops at 45% of the height where the lines are still straight. (Limitation.)
"""
import numpy as np
import lane_core as lc

IMAGE, SHOW = lc.parse_args("images/road2.jpg", __file__)   # python thisfile.py [image] [--no-show]

Y_TOP = 0.45
ROI = [
    [(0.00, 0.80), (0.235, Y_TOP), (0.425, Y_TOP), (0.365, 1.00), (0.00, 1.00)],   # left road
    [(0.645, 1.00), (0.555, Y_TOP), (0.64, Y_TOP), (1.00, 0.70), (1.00, 1.00)],    # right road
]
GAUSS = 5
HOUGH = dict(threshold=20, min_len=20, max_gap=60)
LANE_COLORS = [(0, 160, 0), (0, 120, 255)]       # fill: lane 1 green, lane 2 orange
LINES_PER_ROAD = 3      # each road: edge line + dashed center line + edge line
DUP_DIST = 35           # two lines closer than this (mean px) are the same line


def line_x(seed, y):
    (xb, yb), (xt, yt) = seed
    return xb + (xt - xb) * (y - yb) / (yt - yb)


def run(path=IMAGE, show=False):
    img = lc.load_image(path)
    h, w = img.shape[:2]
    polys = lc.roi_polygons(img, ROI)

    gray = lc.to_gray(img)
    blur = lc.cv2.GaussianBlur(gray, (GAUSS, GAUSS), 0)
    thmask, _ = lc.tophat_mask(blur, polys, width=31, pct=90)
    paint = lc.apply_roi(thmask, polys)
    edges = lc.canny(blur, polys)

    layer = np.zeros_like(img)
    hough_vis = np.zeros_like(img)
    counts = []
    y0, y1 = int(Y_TOP * h), h - 1
    for road_poly in polys:                                      # each road separately
        road_paint = lc.apply_roi(paint, [road_poly])
        # Hough directly on the paint mask -> one segment along each painted line
        # (on Canny edges every painted line would be found twice, once per side)
        lines = lc.hough(road_paint, **HOUGH)
        hough_vis |= lc.draw_segments(img.shape, lines)
        clusters = lc.cluster_segments(lines, theta_tol_deg=4, rho_tol=30, min_total_len=120)
        # strongest clusters first (total segment length = how much paint supports the line)
        clusters.sort(key=lambda c: -sum(np.hypot(x2 - x1, y2 - y1) for x1, y1, x2, y2 in c))
        merged = []
        ys = np.linspace(y0, y1, 20)
        for c in clusters:
            s = lc.seed_from_segments(c)
            if s is None or abs(s[0][1] - s[1][1]) < 0.12 * h:      # too short / horizontal
                continue
            xs = line_x(s, ys)
            dup = False
            for m in merged:                       # same line found twice? (barrier, curb...)
                xm = line_x(m, ys)
                ok = (xs > 0) & (xs < w) & (xm > 0) & (xm < w)
                if ok.sum() >= 3 and np.mean(np.abs(xs[ok] - xm[ok])) < DUP_DIST:
                    dup = True
                    break
            if not dup:
                merged.append(s)
            if len(merged) == LINES_PER_ROAD:
                break
        merged.sort(key=lambda s: line_x(s, y0))                  # left -> right
        # lane areas between neighbouring lines
        for i in range(len(merged) - 1):
            a, b = merged[i], merged[i + 1]
            quad = np.array([[line_x(a, y1), y1], [line_x(a, y0), y0],
                             [line_x(b, y0), y0], [line_x(b, y1), y1]], np.int32)
            lc.cv2.fillPoly(layer, [quad], LANE_COLORS[i % 2])
        for s in merged:
            p = np.array([[line_x(s, y1), y1], [line_x(s, y0), y0]], np.int32)
            lc.cv2.polylines(layer, [p], False, (0, 0, 255), 6, lc.cv2.LINE_AA)
        counts.append(len(merged))
    layer = lc.apply_roi(layer, polys)                            # keep drawing inside each road
    result = lc.cv2.addWeighted(img, 1.0, layer, 0.6, 0)

    steps = {"1 Input": img, "2 Grayscale": gray, "3 Gaussian": blur,
             "2b Top-hat mask": thmask, "4 Canny": edges, "5 ROI (2 roads)": lc.draw_roi(img, polys),
             "5b Paint in ROI": paint, "6 Hough": hough_vis, "7 Output": result}
    lc.save_results("road2_dual_carriageway", result, steps, show=show)
    print(f"road2: lane lines -> left road: {counts[0]}, right road: {counts[1]}")
    return result


if __name__ == "__main__":
    run(show=SHOW)
