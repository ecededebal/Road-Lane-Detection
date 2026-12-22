"""
ROAD 4 - Night highway, street lights, motion blur
Method: Hough (lanes are straight lines)

Special problems:
  - Image is very dark -> CLAHE contrast enhancement before everything else.
  - Yellow street lights color the left side of the road -> yellow mask is OFF,
    otherwise the lit asphalt would be detected as yellow paint.
  - White threshold is adaptive (taken from the road brightness), so the
    headlight-lit area does not hide the lines.
"""
import lane_core as lc

IMAGE, SHOW = lc.parse_args("images/road4.jpg", __file__)   # python thisfile.py [image] [--no-show]

ROI = [[(0.00, 1.00), (0.42, 0.72), (0.58, 0.72), (1.00, 1.00)]]    # horizon is at ~70%
GAUSS = 5
HOUGH = dict(threshold=20, min_len=20, max_gap=70)
Y_TOP = 0.72


def run(path=IMAGE, show=False):
    img = lc.load_image(path)
    polys = lc.roi_polygons(img, ROI)

    gray = lc.to_gray(img, clahe=True)
    blur = lc.cv2.GaussianBlur(gray, (GAUSS, GAUSS), 0)
    cmask = lc.color_mask(img, polys, white_pct=94, white_delta=30, yellow=False)
    edges = lc.canny(blur, polys)
    edges_roi = lc.apply_roi(lc.lane_edges(edges, cmask), polys)
    lines = lc.hough(edges_roi, **HOUGH)
    left, right = lc.average_left_right(lines, img.shape, Y_TOP)
    result = lc.draw_lanes(img, [left, right], fill_pair=(0, 1))

    steps = {"1 Input": img, "2 Gray + CLAHE": gray, "2b White mask": cmask,
             "3 Gaussian": blur, "4 Canny": edges, "5 ROI": lc.draw_roi(img, polys),
             "5b Lane edges in ROI": edges_roi, "6 Hough": lc.draw_segments(img.shape, lines),
             "7 Output": result}
    lc.save_results("road4_night", result, steps, show=show)
    print("road4:", "left OK" if left is not None else "left -", "/", "right OK" if right is not None else "right -")
    return result


if __name__ == "__main__":
    run(show=SHOW)
