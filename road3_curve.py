"""
ROAD 3 - Curved road, daytime, white center line + thin white edge lines
Method: Hough seed + curve growing (2nd degree polynomial)

Why not plain Hough: Hough only gives straight lines, so the bend at the far end
is lost. Here the straight Hough line is used as a starting point and a curve
x = a*y^2 + b*y + c is grown upwards along the lane pixels, so it bends with the road.
The thin, faint edge lines are found with a top-hat filter in addition to the color mask.
"""
import lane_core as lc

IMAGE, SHOW = lc.parse_args("images/road3.jpg", __file__)   # python thisfile.py [image] [--no-show]

ROI = [[(-0.10, 1.00), (0.30, 0.61), (0.75, 0.61), (1.10, 0.95), (1.10, 1.00)]]
GAUSS = 5
HOUGH = dict(threshold=20, min_len=20, max_gap=60)
Y_TOP = 0.62


def run(path=IMAGE, show=False):
    img = lc.load_image(path)
    h, w = img.shape[:2]
    polys = lc.roi_polygons(img, ROI)

    gray = lc.to_gray(img)
    blur = lc.cv2.GaussianBlur(gray, (GAUSS, GAUSS), 0)
    cmask = lc.color_mask(img, polys, white_pct=96, white_delta=25, yellow=False)
    thmask, _ = lc.tophat_mask(blur, polys, width=31, pct=92)
    paint = lc.apply_roi(cmask | thmask, polys)          # lane paint pixels in ROI
    edges = lc.canny(blur, polys)
    edges_roi = lc.apply_roi(lc.lane_edges(edges, paint), polys)

    lines = lc.hough(edges_roi, **HOUGH)
    left, right = lc.average_left_right(lines, img.shape, Y_TOP)
    left_c = lc.grow_curve(paint, left, int(Y_TOP * h))
    right_c = lc.grow_curve(paint, right, int(Y_TOP * h))
    result = lc.draw_lanes(img, [left_c, right_c], fill_pair=(0, 1))

    hough_vis = lc.draw_lanes(lc.draw_segments(img.shape, lines), [left, right], thickness=3)
    steps = {"1 Input": img, "2 Grayscale": gray, "3 Gaussian": blur,
             "2b Paint mask (color+tophat)": cmask | thmask, "4 Canny": edges,
             "5 ROI": lc.draw_roi(img, polys), "5b Lane edges in ROI": edges_roi,
             "6 Hough (straight seed)": hough_vis, "7 Output (curve)": result}
    lc.save_results("road3_curve", result, steps, show=show)
    print("road3:", "left OK" if left_c is not None else "left -", "/", "right OK" if right_c is not None else "right -")
    return result


if __name__ == "__main__":
    run(show=SHOW)
