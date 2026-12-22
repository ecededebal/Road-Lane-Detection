"""
ROAD 1 - Straight road, daytime, yellow dashed + white solid line
Method: Hough (lanes are straight lines)

Special problems:
  - The yellow paint has almost the same brightness as the beige asphalt, so it
    disappears in grayscale. Solution: HLS color mask (yellow = high saturation).
  - The white road-edge line on the far left has almost the same angle as the yellow
    center line, so averaging all "left" lines mixes them. Solution: the LEFT lane line
    is searched only in the yellow mask, the RIGHT one only in the white mask.
"""
import lane_core as lc

IMAGE, SHOW = lc.parse_args("images/road1.jpg", __file__)   # python thisfile.py [image] [--no-show]

ROI = [[(-0.10, 1.00), (0.40, 0.60), (0.60, 0.60), (1.10, 1.00)]]   # horizon is at ~55%
GAUSS = 5
HOUGH = dict(threshold=20, min_len=15, max_gap=80)                  # long gaps: dashed yellow
Y_TOP = 0.60


def run(path=IMAGE, show=False):
    img = lc.load_image(path)
    polys = lc.roi_polygons(img, ROI)

    gray = lc.to_gray(img)
    blur = lc.cv2.GaussianBlur(gray, (GAUSS, GAUSS), 0)
    white = lc.color_mask(img, polys, white_pct=97, white_delta=25, yellow=False)
    hls = lc.cv2.cvtColor(img, lc.cv2.COLOR_BGR2HLS)
    yellow = lc.cv2.inRange(hls, (15, 60, 150), (35, 255, 255))
    cmask = white | yellow
    edges = lc.canny(blur, polys)
    edges_roi = lc.apply_roi(lc.lane_edges(edges, cmask), polys)

    yellow_edges = lc.apply_roi(lc.cv2.Canny(lc.cv2.GaussianBlur(yellow, (5, 5), 0), 50, 150), polys)
    white_edges = lc.apply_roi(lc.lane_edges(edges, white), polys)
    yellow_lines = lc.hough(yellow_edges, **HOUGH)
    white_lines = lc.hough(white_edges, **HOUGH)
    left, _ = lc.average_left_right(yellow_lines, img.shape, Y_TOP, stop_at_vp=False)   # yellow
    _, right = lc.average_left_right(white_lines, img.shape, Y_TOP, stop_at_vp=False)   # white
    left, right = lc.trim_to_vanishing(left, right, img.shape[0])
    lines = yellow_lines + white_lines
    result = lc.draw_lanes(img, [left, right], fill_pair=(0, 1))

    steps = {"1 Input": img, "2 Grayscale": gray, "2b Yellow mask": yellow, "2c White mask": white,
             "3 Gaussian": blur, "4 Canny": edges, "5 ROI": lc.draw_roi(img, polys),
             "6 Hough": lc.draw_segments(img.shape, lines),
             "7 Output": result}
    lc.save_results("road1_straight", result, steps, show=show)
    print("road1:", "left OK" if left is not None else "left -", "/", "right OK" if right is not None else "right -")
    return result


if __name__ == "__main__":
    run(show=SHOW)
