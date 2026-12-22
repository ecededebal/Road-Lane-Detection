"""
RUNWAY 4 - Fog and rain drops on the windshield, aircraft about to enter the runway
Method: top-hat + Hough -> VANISHING POINT, threshold stripes -> runway width,
        yellow mask + polynomial curve (taxiway guidance line)

What is detected:
  - the runway ahead (red edges, green surface), from the threshold to the horizon
  - threshold markings ahead (cyan boxes)
  - the curved YELLOW taxiway centerline that leads onto the runway (orange curve)

Special problems:
  - Fog: very low contrast, everything is gray -> CLAHE before edge detection.
  - Rain drops on the windshield are blurry round spots. They are wide and soft,
    so top-hat (thin bright structures only) removes most of them.
  - Taxiway markings are yellow, runway markings are white. The yellow line is
    separated with an HLS yellow mask (high saturation). It bends, so a straight
    Hough line cannot describe it: a 3rd degree polynomial x = f(y) is fitted to
    the largest yellow component.
  - The runway edge lines are not visible in the fog: the clearest white lines on
    both sides belong to the paved shoulders / other markings and do NOT pass through
    the point where the runway meets the horizon. So the edges are built instead:
      1. All lines along the runway (joints, markings, light rows) meet at one point,
         the VANISHING POINT. It is computed as the least-squares intersection of the
         Hough lines (outliers removed).
      2. The threshold stripes ahead cover the full runway width.
      3. Runway edges = lines from the vanishing point to the outer corners of the
         threshold stripes.
"""
import numpy as np
import lane_core as lc

IMAGE, SHOW = lc.parse_args("images/runway4.jpg", __file__)   # python thisfile.py [image] [--no-show]

ROI = [[(0.00, 0.53), (1.00, 0.53), (1.00, 0.75), (0.00, 0.75)]]       # band below the horizon
THRESHOLD_REGION = [(0.37, 0.57), (0.64, 0.57), (0.64, 0.618), (0.37, 0.618)]
GAUSS = 3
HOUGH = dict(threshold=15, min_len=20, max_gap=30)


def yellow_curve(img, y_from, min_pixels=300):
    """Largest yellow component below y_from -> 3rd degree polynomial x = f(y)."""
    hls = lc.cv2.cvtColor(img, lc.cv2.COLOR_BGR2HLS)
    mask = lc.cv2.inRange(hls, (15, 60, 90), (35, 255, 255))
    mask[:y_from] = 0
    n, labels, stats, _ = lc.cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n < 2:
        return None, mask
    big = 1 + int(np.argmax(stats[1:, lc.cv2.CC_STAT_AREA]))
    ys, xs = np.nonzero(labels == big)
    if len(xs) < min_pixels:
        return None, mask
    coef = np.polyfit(ys, xs, 3)
    yy = np.linspace(ys.min(), ys.max(), 60)
    return np.stack([np.polyval(coef, yy), yy], axis=1).astype(np.int32), mask


def run(path=IMAGE, show=False, return_steps=False, save=True):
    """show: open windows step by step | return_steps: also return the step images (for app.py)
    save: write images into results/"""
    img = lc.load_image(path)
    h, w = img.shape[:2]
    polys = lc.roi_polygons(img, ROI)
    thr_poly = lc.roi_polygons(img, [THRESHOLD_REGION])[0]

    gray = lc.to_gray(img, clahe=True)
    blur = lc.cv2.GaussianBlur(gray, (GAUSS, GAUSS), 0)
    thmask, _ = lc.tophat_mask(lc.cv2.GaussianBlur(lc.to_gray(img), (3, 3), 0), polys, width=41, pct=90)
    colorless = lc.low_saturation(img, max_sat=70)
    paint = lc.apply_roi(thmask & colorless, polys)
    edges = lc.canny(blur, polys)
    edges_roi = lc.apply_roi(lc.lane_edges(edges, paint), polys)

    # 1. vanishing point of all lines along the runway
    lines = lc.hough(edges_roi, **HOUGH)
    vp = lc.vanishing_point(lines, min_abs_a=0.3)

    # 2. threshold stripes ahead -> runway width
    stripes = lc.threshold_stripes(paint, thr_poly, min_area=30, max_area=3000, min_count=2,
                                   min_fill=0.10)

    # 3. runway edges: vanishing point -> outer corners of the threshold stripes
    left = right = None
    if vp is not None and stripes:
        xl = min(x for x, y, bw, bh in stripes)
        xr = max(x + bw for x, y, bw, bh in stripes)
        yb = max(y + bh for x, y, bw, bh in stripes)
        top = (int(vp[0]), int(vp[1]))
        left = np.array([[xl, yb], top], np.int32)
        right = np.array([[xr, yb], top], np.int32)

    taxi, ymask = yellow_curve(img, int(0.5 * h))
    label = "Runway: threshold + vanishing point" if left is not None else None
    result = lc.draw_runway(img, left, right, None, stripes, extra=[(taxi, (0, 140, 255))], label=label)

    hough_vis = lc.draw_segments(img.shape, lines)
    if vp is not None:
        lc.cv2.circle(hough_vis, (int(vp[0]), int(vp[1])), 8, (0, 0, 255), -1)
    steps = {"1 Input": img, "2 Gray + CLAHE": gray, "2b Top-hat + colorless": paint,
             "2c Yellow mask": ymask, "3 Gaussian": blur, "4 Canny": edges,
             "5 ROI": lc.draw_roi(img, polys + [thr_poly]),
             "6 Hough + vanishing point": hough_vis, "7 Output": result}
    if save or show:
        lc.save_results("runway4_fog_rain", result, steps, show=show, save=save)
    print("runway4:", "vanishing point", "OK" if vp is not None else "-", "| threshold",
          "OK" if stripes else "-", "| runway edges", "OK" if left is not None else "-",
          "| taxi line", "OK" if taxi is not None else "-")
    if return_steps:
        return result, dict(sorted(steps.items()))
    return result


if __name__ == "__main__":
    run(show=SHOW)