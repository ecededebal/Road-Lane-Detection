"""
RUNWAY 3 - Dusk, runway lights switched on, photographed on the runway
Method: Top-hat + colorless mask + Hough + grouping lines by direction
        + dash-center line fit (centerline) + threshold stripe counting

What is detected:
  - left and right runway edge lines (red), runway surface (green)
  - dashed centerline (yellow)
  - threshold markings (cyan boxes) and their number

Special problems:
  - Red, green and orange runway / taxiway lights are small and very bright.
    Top-hat alone would keep them as "paint". Paint is white = bright AND colorless,
    so the low-saturation mask removes the colored lights.
  - A row of orange taxiway lights and other painted lines run PARALLEL to the left
    edge line (same direction, a around -5). Their centers are overexposed, so they
    look white and pass the colorless mask. The left edge is the OUTERMOST of these
    parallel lines (closest to the grass), so the segments are clustered by position
    and the outermost strong cluster is used ("pick": "outer_left").
  - The centerline dashes far away are only ~10 px long, too short for Hough.
    Each dash is found as a small connected component and a line is fitted through
    the dash centers.
  - A thin transverse threshold line connects the stripes; a vertical morphological
    opening (1 x 7) removes it before counting.
  - The threshold stripes are seen from a very low angle, so they look like wide
    horizontal bars (~70 px) instead of long stripes. A narrow top-hat kernel would
    remove them as "wide bright areas", so a 91 px kernel is used here. Near-horizontal segments are not used
    for the lines; the bars are counted as connected white components.
"""
import lane_core as lc

IMAGE, SHOW = lc.parse_args("images/runway3.jpg", __file__)   # python thisfile.py [image] [--no-show]

ROI = [[(0.00, 0.625), (0.455, 0.472), (0.62, 0.472), (1.00, 1.00), (0.00, 1.00)]]
THRESHOLD_REGION = [(0.00, 0.645), (0.72, 0.645), (0.72, 0.700), (0.00, 0.700)]
CENTER_REGION = [(0.455, 0.49), (0.525, 0.49), (0.53, 0.63), (0.45, 0.63)]
GAUSS = 3
HOUGH = dict(threshold=20, min_len=20, max_gap=40)
Y_TOP = 0.48
GROUPS = {
    "left edge":  {"a": (-9.0, -4.0), "x": (0.00, 0.47), "y": (0.47, 0.64), "pick": "outer_left"},
    "right edge": {"a": (0.6, 1.4), "x": (0.58, 1.00)},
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
    thmask, _ = lc.tophat_mask(blur, polys, width=91, pct=90)   # wide: threshold bars are ~70 px wide
    colorless = lc.low_saturation(img, max_sat=55)
    paint = lc.apply_roi(thmask & colorless, polys)
    edges = lc.canny(blur, polys)
    edges_roi = lc.apply_roi(lc.lane_edges(edges, paint), polys)

    lines = lc.hough(edges_roi, **HOUGH)
    found = lc.fit_line_groups(lines, GROUPS, img.shape)
    y_top = int(Y_TOP * h)
    left = lc.line_points(found["left edge"], y_top, h - 1)
    right = lc.line_points(found["right edge"], y_top, h - 1)
    # centerline: dashes are too short for Hough -> line through the dash centers
    center_poly = lc.roi_polygons(img, [CENTER_REGION])[0]
    found["centerline"], dashes = lc.dash_line(paint, center_poly)
    vp = lc.vanishing_y(found["left edge"], found["right edge"])
    if vp is not None:
        y_top = max(y_top, int(vp) + 2)
        left = lc.line_points(found["left edge"], y_top, h - 1)
        right = lc.line_points(found["right edge"], y_top, h - 1)
    center = lc.line_points(found["centerline"], y_top, int(0.63 * h))
    stripes = lc.threshold_stripes(paint, thr_poly, min_area=400, max_area=3000,
                                   edge_lines=(found["left edge"], found["right edge"]),
                                   open_kernel=(1, 7))

    label = f"Threshold stripes: {len(stripes)}" if stripes else None
    result = lc.draw_runway(img, left, right, center, stripes, label=label, clip=polys)

    steps = {"1 Input": img, "2 Grayscale": gray, "2b Top-hat mask": thmask,
             "2c Paint (top-hat + colorless)": paint, "3 Gaussian": blur, "4 Canny": edges,
             "5 ROI": lc.draw_roi(img, polys + [thr_poly, center_poly]),
             "6 Hough": lc.draw_segments(img.shape, lines), "7 Output": result}
    if save or show:
        lc.save_results("runway3_dusk_lights", result, steps, show=show, save=save)
    print("runway3:", {k: ("OK" if v is not None else "-") for k, v in found.items()},
          f"threshold stripes: {len(stripes)}")
    if return_steps:
        return result, dict(sorted(steps.items()))
    return result


if __name__ == "__main__":
    run(show=SHOW)