"""
RUNWAY 2 - On the runway, photographed from a helicopter cockpit
Method: Top-hat + colorless mask + Hough + grouping lines by direction

What is detected:
  - left and right runway edge lines (red), runway surface (green)
  - dashed centerline (yellow)

Special problems:
  - The instrument panel covers the bottom right and the window frame + a blue
    tape stripe cover the right side. The ROI is cut around the panel, and the
    drawing is clipped so it never covers the instruments.
  - The blue tape on the window is bright. Lane paint is white = bright AND colorless,
    so a low-saturation mask removes the tape (and the green grass).
  - The camera is low and on the left part of the runway, so the left edge line is
    almost horizontal in the image (a = dx/dy around -2.8) and the centerline leans
    to the right. The usual "negative slope = left" rule would still work, but tyre
    marks lean the same way as the centerline. Groups by direction AND position:
        left edge  : a between -4.0 and -1.5
        right edge : a between  1.0 and  2.5
        centerline : a between -0.45 and -0.1, middle of the image
    (tyre marks: a around -0.7, so they fall between the groups)
"""
import lane_core as lc

IMAGE, SHOW = lc.parse_args("images/runway2.jpg", __file__)   # python thisfile.py [image] [--no-show]

# runway area without the instrument panel and the window frame
ROI = [[(0.00, 1.00), (0.00, 0.43), (0.60, 0.115), (0.71, 0.115), (0.97, 0.39),
        (0.86, 0.43), (0.63, 0.53), (0.60, 1.00)]]
GAUSS = 5
HOUGH = dict(threshold=20, min_len=25, max_gap=40)
Y_TOP = 0.13
GROUPS = {
    "left edge":  {"a": (-4.0, -1.5), "x": (0.00, 0.62)},
    "right edge": {"a": (1.0, 2.5), "x": (0.66, 1.00)},
    "centerline": {"a": (-0.45, -0.1), "x": (0.48, 0.66)},
}


def run(path=IMAGE, show=False, return_steps=False, save=True):
    """show: open windows step by step | return_steps: also return the step images (for app.py)
    save: write images into results/"""
    img = lc.load_image(path)
    h, w = img.shape[:2]
    polys = lc.roi_polygons(img, ROI)

    gray = lc.to_gray(img)
    blur = lc.cv2.GaussianBlur(gray, (GAUSS, GAUSS), 0)
    thmask, _ = lc.tophat_mask(blur, polys, width=41, pct=93)
    colorless = lc.low_saturation(img, max_sat=60)
    paint = lc.apply_roi(thmask & colorless, polys)
    edges = lc.canny(blur, polys)
    edges_roi = lc.apply_roi(lc.lane_edges(edges, paint), polys)

    lines = lc.hough(edges_roi, **HOUGH)
    found = lc.fit_line_groups(lines, GROUPS, img.shape)
    y_top = int(Y_TOP * h)
    left = lc.line_points(found["left edge"], y_top, h - 1)
    right = lc.line_points(found["right edge"], y_top, h - 1)
    center = lc.line_points(found["centerline"], y_top, h - 1)
    result = lc.draw_runway(img, left, right, center, clip=polys)

    steps = {"1 Input": img, "2 Grayscale": gray, "2b Top-hat mask": thmask,
             "2c Paint (top-hat + colorless)": paint, "3 Gaussian": blur, "4 Canny": edges,
             "5 ROI": lc.draw_roi(img, polys), "6 Hough": lc.draw_segments(img.shape, lines),
             "7 Output": result}
    if save or show:
        lc.save_results("runway2_helicopter", result, steps, show=show, save=save)
    print("runway2:", {k: ("OK" if v is not None else "-") for k, v in found.items()})
    if return_steps:
        return result, dict(sorted(steps.items()))
    return result


if __name__ == "__main__":
    run(show=SHOW)