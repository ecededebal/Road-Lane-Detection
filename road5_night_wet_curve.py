"""
ROAD 5 - Night, wet asphalt, curved road, photographed from a bridge
Method: CLAHE + top-hat + Hough seed + curve growing

Special problems:
  - There is almost no lane paint: the lane is bounded by the curb on the left and
    the median island (plus a short painted line) on the right. We detect those
    boundaries as the lane lines.
  - Wet asphalt reflects the headlights -> big bright areas that a color/brightness
    threshold would take as paint. The top-hat filter only keeps THIN bright
    structures, so the wide reflections disappear.
  - The road bends -> curve fitting instead of straight lines.
"""
import lane_core as lc

IMAGE, SHOW = lc.parse_args("images/road5.jpg", __file__)   # python thisfile.py [image] [--no-show]

# road surface only: from the left curb to the median island on the right
ROI = [[(0.04, 1.00), (0.44, 0.24), (0.74, 0.18), (0.80, 1.00)]]
GAUSS = 5
HOUGH = dict(threshold=30, min_len=40, max_gap=40)
Y_TOP = 0.24


def run(path=IMAGE, show=False):
    img = lc.load_image(path)
    h, w = img.shape[:2]
    polys = lc.roi_polygons(img, ROI)

    gray = lc.to_gray(img, clahe=True)
    blur = lc.cv2.GaussianBlur(gray, (GAUSS, GAUSS), 0)
    thmask, tophat = lc.tophat_mask(blur, polys, width=25, pct=93)
    paint = lc.apply_roi(thmask, polys)
    edges = lc.canny(blur, polys)
    edges_roi = lc.apply_roi(lc.lane_edges(edges, paint), polys)    # Canny edges near thin bright pixels

    lines = lc.hough(edges_roi, **HOUGH)
    left, right = lc.average_left_right(lines, img.shape, Y_TOP, min_slope=0.6, max_slope=8.0, split=0.45)
    left_c = lc.grow_curve(paint, left, int(Y_TOP * h), band_bottom=30, band_top=12)
    right_c = lc.grow_curve(paint, right, int(Y_TOP * h), band_bottom=30, band_top=12)
    result = lc.draw_lanes(img, [left_c, right_c], fill_pair=(0, 1))

    hough_vis = lc.draw_lanes(lc.draw_segments(img.shape, lines), [left, right], thickness=3)
    steps = {"1 Input": img, "2 Gray + CLAHE": gray, "3 Gaussian": blur,
             "2b Top-hat (thin bright)": tophat, "4 Canny": edges, "5b Lane edges in ROI": edges_roi,
             "5 ROI": lc.draw_roi(img, polys), "6 Hough (straight seed)": hough_vis,
             "7 Output (curve)": result}
    lc.save_results("road5_night_wet_curve", result, steps, show=show)
    print("road5:", "left OK" if left_c is not None else "left -", "/", "right OK" if right_c is not None else "right -")
    return result


if __name__ == "__main__":
    run(show=SHOW)
