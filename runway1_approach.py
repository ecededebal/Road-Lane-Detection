"""
RUNWAY 1 - Daytime approach, photographed from a small aircraft in the air
Method: Top-hat + Hough + grouping lines by direction + threshold stripe counting

What is detected:
  - left and right runway edge lines (red), runway surface (green)
  - dashed centerline (yellow)
  - threshold markings ("piano keys", cyan boxes) and their number

Special problems:
  - The threshold stripes are many parallel white lines. In Hough they look like
    lane lines, so a plain left/right average would be pulled towards them.
    Solution: lines are grouped by DIRECTION (a = dx/dy) and POSITION:
        left edge  : leans right going up   (a between -1.2 and -0.3)
        right edge : leans left going up    (a between  0.3 and  1.2)
        centerline : almost vertical (|a| < 0.12), in the middle, ABOVE the threshold
    The threshold stripes are counted separately as connected white components.
  - The bright dry grass around the runway is wide -> removed by top-hat.
  - Propeller shadow and aircraft nose at the bottom -> outside the ROI.
"""
import numpy as np
import lane_core as lc

IMAGE, SHOW = lc.parse_args("images/runway1.jpg", __file__)   # python thisfile.py [image] [--no-show]

ROI = [[(0.365, 0.600), (0.483, 0.300), (0.540, 0.300), (0.660, 0.600)]]   # runway only
THRESHOLD_REGION = [(0.38, 0.525), (0.63, 0.525), (0.64, 0.595), (0.37, 0.595)]
GAUSS = 3
HOUGH = dict(threshold=15, min_len=12, max_gap=25)
Y_TOP, Y_BOTTOM = 0.31, 0.59
GROUPS = {
    "left edge":  {"a": (-1.2, -0.3), "x": (0.36, 0.50)},
    "right edge": {"a": (0.3, 1.2), "x": (0.50, 0.67)},
    "centerline": {"a": (-0.12, 0.12), "x": (0.48, 0.53), "y": (0.30, 0.50)},
}


def run(path=IMAGE, show=False, return_steps=False, save=True):
    """show: open windows step by step | return_steps: also return the step images (for app.py)
    save: write images into results/"""
    img = lc.load_image(path)
    h, w = img.shape[:2]
    polys = lc.roi_polygons(img, ROI)
    thr_poly = lc.roi_polygons(img, [THRESHOLD_REGION])[0]

    gray = lc.to_gray(img)
    blur = lc.cv2.GaussianBlur(gray, (GAUSS, GAUSS), 0)
    thmask, _ = lc.tophat_mask(blur, polys, width=21, pct=85)
    paint = lc.apply_roi(thmask, polys)
    edges = lc.canny(blur, polys)
    edges_roi = lc.apply_roi(lc.lane_edges(edges, paint), polys)

    lines = lc.hough(edges_roi, **HOUGH)
    found = lc.fit_line_groups(lines, GROUPS, img.shape)
    y_top, y_bot = int(Y_TOP * h), int(Y_BOTTOM * h)
    left = lc.line_points(found["left edge"], y_top, y_bot)
    right = lc.line_points(found["right edge"], y_top, y_bot)
    center = lc.line_points(found["centerline"], y_top, int(0.52 * h))
    stripes = lc.threshold_stripes(paint, thr_poly, min_area=25, max_area=600,
                                   edge_lines=(found["left edge"], found["right edge"]))

    label = f"Threshold stripes: {len(stripes)}" if stripes else None
    result = lc.draw_runway(img, left, right, center, stripes, label=label)

    steps = {"1 Input": img, "2 Grayscale": gray, "2b Top-hat mask": thmask,
             "3 Gaussian": blur, "4 Canny": edges, "5 ROI": lc.draw_roi(img, polys + [thr_poly]),
             "5b Lane edges in ROI": edges_roi, "6 Hough": lc.draw_segments(img.shape, lines),
             "7 Output": result}
    if save or show:
        lc.save_results("runway1_approach", result, steps, show=show, save=save)
    print("runway1:", {k: ("OK" if v is not None else "-") for k, v in found.items()},
          f"threshold stripes: {len(stripes)}")
    if return_steps:
        return result, dict(sorted(steps.items()))
    return result


if __name__ == "__main__":
    run(show=SHOW)