"""
lane_core.py - shared functions for all road scripts
Road Lane Detection - Classical Image Processing
Ece Şahin & Ece Dedebal

Every roadX_*.py file imports this module and only sets its own parameters
and chooses which steps to use. Detection methods:

  A) Hough + left/right averaging : straight lanes (road 1, road 4)
  B) Hough seed + curve growing   : curved lanes, x = a*y^2 + b*y + c (road 3, road 5)
  C) Hough + line clustering      : several lane lines in one image (road 2)
  (road 6 groups Hough lines by steepness, written in road6_rain.py)

Runway helpers: grouping lines by direction (fit_line_groups), colorless mask,
threshold stripe counting, dash-center line fit, vanishing point, draw_runway.
"""
import os

import cv2
import numpy as np

WORK_WIDTH = 960
BASE_DIR = os.path.dirname(os.path.abspath(__file__))   # folder of this file


# ==================================================================
# STEP 1 - read image
# ==================================================================
def load_image(path):
    if not os.path.exists(path):                        # VS Code may run from another folder
        path = os.path.join(BASE_DIR, path)
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    h, w = img.shape[:2]
    return cv2.resize(img, (WORK_WIDTH, int(h * WORK_WIDTH / w)), interpolation=cv2.INTER_AREA)


# ==================================================================
# STEP 2 - grayscale (+ optional contrast enhancement for dark images)
# ==================================================================
def to_gray(img, clahe=False):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if clahe:
        # CLAHE: local histogram equalization, brings out lines in dark images
        gray = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)
    return gray


# ==================================================================
# STEP 5 - region of interest. Points are given as (x, y) ratios of the image,
# so the same values work for any resolution. Several polygons can be given.
# ==================================================================
def roi_polygons(img, polys):
    h, w = img.shape[:2]
    return [np.array([(int(x * w), int(y * h)) for x, y in p], dtype=np.int32) for p in polys]


def apply_roi(img, polys):
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(mask, polys, 255)
    if img.ndim == 3:
        mask = cv2.merge([mask] * 3)
    return cv2.bitwise_and(img, mask)


def draw_roi(img, polys):
    vis = img.copy()
    cv2.polylines(vis, polys, True, (0, 255, 255), 3)
    return vis


def roi_values(gray, polys):
    """Pixel values inside the ROI (used for adaptive thresholds)."""
    m = apply_roi(np.full(gray.shape, 255, np.uint8), polys)
    return gray[m > 0]


# ==================================================================
# Color mask in HLS: white + yellow lane paint.
# White threshold is adaptive: brighter than most of the road inside the ROI.
# ==================================================================
def color_mask(img, polys, white_pct=97, white_delta=25, yellow=True, yellow_sat=150):
    hls = cv2.cvtColor(img, cv2.COLOR_BGR2HLS)
    road_L = roi_values(hls[:, :, 1], polys)
    thr = max(np.percentile(road_L, white_pct), np.median(road_L) + white_delta, 60)
    mask = cv2.inRange(hls, (0, int(thr), 0), (180, 255, 255))
    if yellow:
        mask |= cv2.inRange(hls, (15, 60, yellow_sat), (35, 255, 255))
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


# ==================================================================
# Top-hat mask: keeps only THIN bright structures (lane paint) and removes
# wide bright areas (headlight reflections, wet asphalt, white rock walls).
# ==================================================================
def tophat_mask(gray, polys, width=31, pct=96):
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (width, 1))
    th = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    vals = roi_values(th, polys)
    thr = max(np.percentile(vals, pct), 15)
    _, mask = cv2.threshold(th, thr, 255, cv2.THRESH_BINARY)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), th


# ==================================================================
# STEP 4 - Canny. Thresholds come from the road (ROI) median, not the sky.
# ==================================================================
def canny(gray, polys, sigma=0.33, low_range=(20, 60), high_range=(60, 150)):
    v = np.median(roi_values(gray, polys))
    low = int(np.clip((1 - sigma) * v, *low_range))
    high = int(np.clip((1 + sigma) * v, *high_range))
    return cv2.Canny(gray, low, high)


def lane_edges(edges, cmask):
    """Canny edges next to lane-colored pixels + edges of the color mask itself."""
    near = cv2.dilate(cmask, np.ones((7, 7), np.uint8))
    out = cv2.bitwise_and(edges, near)
    out |= cv2.Canny(cv2.GaussianBlur(cmask, (5, 5), 0), 50, 150)
    return out


# ==================================================================
# METHOD A - Hough + left/right averaging (straight lanes)
# ==================================================================
def hough(edges, threshold=25, min_len=25, max_gap=60):
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold,
                            minLineLength=min_len, maxLineGap=max_gap)
    return [] if lines is None else [tuple(int(v) for v in l) for l in lines.reshape(-1, 4)]


def average_left_right(lines, shape, y_top_ratio, min_slope=0.35, max_slope=5.0, split=0.5,
                       stop_at_vp=True):
    h, w = shape[:2]
    left, right = [], []
    for x1, y1, x2, y2 in lines:
        if x1 == x2:
            continue
        m = (y2 - y1) / (x2 - x1)
        if not (min_slope < abs(m) < max_slope):
            continue
        b = y1 - m * x1
        length = np.hypot(x2 - x1, y2 - y1)
        xm = (x1 + x2) / 2
        if m < 0 and xm < w * (split + 0.1):
            left.append((m, b, length))
        elif m > 0 and xm > w * (split - 0.1):
            right.append((m, b, length))

    def fit(group):
        if not group:
            return None
        g = np.array(group)
        return np.average(g[:, 0], weights=g[:, 2]), np.average(g[:, 1], weights=g[:, 2])

    L, R = fit(left), fit(right)
    y_bot, y_top = h - 1, int(h * y_top_ratio)
    if stop_at_vp and L and R and L[0] != R[0]:        # stop at the vanishing point
        x_vp = (R[1] - L[1]) / (L[0] - R[0])
        y_top = max(y_top, int(L[0] * x_vp + L[1] + 0.05 * h))

    def pts(line):
        if line is None:
            return None
        m, b = line
        ys = np.array([y_bot, y_top])
        return np.stack([(ys - b) / m, ys], axis=1).astype(np.int32)

    return pts(L), pts(R)


def trim_to_vanishing(left, right, h, margin=0.05):
    """Cut two straight lane lines (bottom/top points) where they would meet."""
    if left is None or right is None:
        return left, right
    def mb(p):
        (x1, y1), (x2, y2) = p
        m = (y2 - y1) / (x2 - x1)
        return m, y1 - m * x1
    (m1, b1), (m2, b2) = mb(left), mb(right)
    if m1 == m2:
        return left, right
    y_vp = m1 * (b2 - b1) / (m1 - m2) + b1
    y_top = max(left[1][1], right[1][1], int(y_vp + margin * h))
    fix = lambda p, m, b: np.array([p[0], [(y_top - b) / m, y_top]], np.int32)
    return fix(left, m1, b1), fix(right, m2, b2)


# ==================================================================
# METHOD B - Hough line as a seed, then grow a curve upwards
# Start from the straight Hough line near the bottom, take the lane pixels that
# are close to the current model, refit x = f(y), move a bit further up, repeat.
# Works for curves AND for lines that are almost horizontal in the image.
# ==================================================================
def grow_curve(binary, seed, y_top, steps=8, band_bottom=25, band_top=8, min_points=40,
               return_coef=False):
    if seed is None:
        return None
    h = binary.shape[0]
    ys_nz, xs_nz = binary.nonzero()
    (xb, yb), (xt, yt) = seed[0], seed[-1]
    y_bot = int(yb)
    coef = np.polyfit([yb, yt], [xb, xt], 1)            # start with the straight Hough line
    y_reached = y_bot
    for k in range(1, steps + 1):
        y_lim = y_bot - k * (y_bot - y_top) / steps
        band = band_bottom + (band_top - band_bottom) * (y_bot - ys_nz) / max(1, y_bot - y_top)
        sel = (ys_nz >= y_lim) & (ys_nz <= y_bot) & (np.abs(xs_nz - np.polyval(coef, ys_nz)) < band)
        if sel.sum() < min_points:
            continue
        ys, xs = ys_nz[sel], xs_nz[sel]
        deg = 2 if (ys.max() - ys.min()) > 0.12 * h else 1
        coef = np.polyfit(ys, xs, deg)
        y_reached = int(ys.min())
    if return_coef:
        return coef, y_reached, y_bot
    ys = np.linspace(y_reached, y_bot, 40)
    return np.stack([np.polyval(coef, ys), ys], axis=1).astype(np.int32)


# ==================================================================
# METHOD C - several lane lines: group Hough segments that lie on the same line.
# Each segment is written in normal form (rho, theta); segments with close
# rho and theta belong to the same lane line.
# ==================================================================
def cluster_segments(lines, theta_tol_deg=4, rho_tol=25, min_total_len=60):
    segs = []
    for x1, y1, x2, y2 in lines:
        theta = np.arctan2(x1 - x2, y2 - y1)           # direction normal
        if theta < 0:
            theta += np.pi
        rho = x1 * np.cos(theta) + y1 * np.sin(theta)
        segs.append((theta, rho, np.hypot(x2 - x1, y2 - y1), (x1, y1, x2, y2)))
    segs.sort(key=lambda s: -s[2])                     # longest first
    clusters = []
    for th, rho, ln, seg in segs:
        for c in clusters:
            dth = abs(th - c["theta"])
            if np.degrees(min(dth, np.pi - dth)) < theta_tol_deg and abs(rho - c["rho"]) < rho_tol:
                c["segs"].append(seg)
                c["len"] += ln
                break
        else:
            clusters.append({"theta": th, "rho": rho, "len": ln, "segs": [seg]})
    return [c["segs"] for c in clusters if c["len"] >= min_total_len]


def seed_from_segments(segs):
    """Straight line x = f(y) through all segment end points, ordered bottom -> top."""
    xs = [p for s in segs for p in (s[0], s[2])]
    ys = [p for s in segs for p in (s[1], s[3])]
    if max(ys) - min(ys) < 5:
        return None
    k, c = np.polyfit(ys, xs, 1)
    yb, yt = max(ys), min(ys)
    return np.array([[k * yb + c, yb], [k * yt + c, yt]])


# ==================================================================
# RUNWAY helpers
# ==================================================================
def fit_line_groups(lines, groups, shape):
    """Groups Hough segments and averages each group into one line x = a*y + b.
    a = dx/dy ("inverse slope"): 0 = vertical line, which suits runway centerlines.
    groups: {"name": {"a": (min, max), "x": (min, max), "y": (min, max), "pick": ...}}
            x / y are optional ratio ranges for the middle point of a segment.
            pick (optional): "outer_left" / "outer_right" -> when several parallel
            lines have the same direction (e.g. a row of lights next to the edge line),
            segments are clustered by position and the OUTERMOST cluster is used.
    Returns {"name": (a, b) or None}."""
    h, w = shape[:2]
    out = {}
    for name, g in groups.items():
        params, weights = [], []
        for x1, y1, x2, y2 in lines:
            if y1 == y2:
                continue
            a = (x2 - x1) / (y2 - y1)
            if not (g["a"][0] <= a <= g["a"][1]):
                continue
            xm, ym = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
            if "x" in g and not (g["x"][0] <= xm <= g["x"][1]):
                continue
            if "y" in g and not (g["y"][0] <= ym <= g["y"][1]):
                continue
            params.append((a, x1 - a * y1))                         # this segment's line
            weights.append(np.hypot(x2 - x1, y2 - y1))
        if not params:
            out[name] = None
            continue
        p, wt = np.array(params), np.array(weights)
        if "pick" in g:
            p, wt = outermost_cluster(p, wt, g, h)
        # weighted MEDIAN of all segment lines: a few wrong segments cannot pull it away
        out[name] = tuple(weighted_median(p[:, k], wt) for k in range(2))
    return out


def outermost_cluster(p, wt, g, h, tol=12, min_support=120):
    """Clusters segment lines by their x position at a reference height and returns
    the outermost cluster that has at least min_support pixels of segments."""
    y_ref = h * (sum(g["y"]) / 2 if "y" in g else 0.6)
    x_ref = p[:, 0] * y_ref + p[:, 1]
    order = np.argsort(x_ref)
    clusters, cur = [], [order[0]]
    for i in order[1:]:
        if x_ref[i] - x_ref[cur[-1]] <= tol:
            cur.append(i)
        else:
            clusters.append(cur)
            cur = [i]
    clusters.append(cur)
    strong = [c for c in clusters if wt[c].sum() >= min_support] or clusters
    pick = strong[0] if g["pick"] == "outer_left" else strong[-1]
    return p[pick], wt[pick]


def weighted_median(values, weights):
    order = np.argsort(values)
    v, wgt = values[order], weights[order]
    cum = np.cumsum(wgt)
    return float(v[np.searchsorted(cum, cum[-1] / 2)])


def line_points(ab, y_top, y_bottom):
    if ab is None:
        return None
    a, b = ab
    return np.array([[a * y_bottom + b, y_bottom], [a * y_top + b, y_top]], np.int32)


def vanishing_y(ab1, ab2):
    """y where two lines x = a*y + b meet."""
    if ab1 is None or ab2 is None or abs(ab1[0] - ab2[0]) < 1e-9:
        return None
    return (ab2[1] - ab1[1]) / (ab1[0] - ab2[0])


def vanishing_point(lines, iterations=4, keep_dist=12, min_abs_a=0.0, max_abs_a=50.0):
    """Point where the runway-direction lines meet (least squares intersection).
    Every Hough segment is a line n.x = c (n = unit normal). The point that is
    closest to all lines is solved; lines far from it (outliers) are dropped and
    the point is solved again."""
    L = []
    for x1, y1, x2, y2 in lines:
        if y1 == y2:
            continue
        a = abs((x2 - x1) / (y2 - y1))
        if not (min_abs_a <= a <= max_abs_a):
            continue
        n = np.array([y2 - y1, -(x2 - x1)], float)
        length = np.linalg.norm(n)
        n /= length
        L.append((n[0], n[1], n @ np.array([x1, y1], float), length))
    if len(L) < 3:
        return None
    L = np.array(L)
    for _ in range(iterations):
        A, c, wt = L[:, :2], L[:, 2], L[:, 3]
        p = np.linalg.lstsq(A * wt[:, None], c * wt, rcond=None)[0]
        d = np.abs(A @ p - c)
        if (d < keep_dist).sum() < 3:
            break
        L = L[d < max(keep_dist, np.percentile(d, 60))]
    return float(p[0]), float(p[1])


def threshold_stripes(mask, region_poly, min_area=40, max_area=5000, min_count=4,
                      edge_lines=(), min_edge_dist=6, min_fill=0.25, open_kernel=None):
    """Runway threshold markings ("piano keys"): a row of separate white stripes.
    Connected components inside region_poly with a plausible size are counted.
    Components lying on a detected edge line (edge_lines: x = a*y + b) are pieces
    of the edge line, not stripes, so they are skipped. A thin diagonal piece of
    an edge line also fills only a small part of its bounding box (min_fill).
    open_kernel (w, h): morphological opening first, e.g. (1, 7) removes a thin
    horizontal line that connects the stripes to each other."""
    m = apply_roi(mask, [region_poly])
    if open_kernel is not None:
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((open_kernel[1], open_kernel[0]), np.uint8))
    n, _, stats, cents = cv2.connectedComponentsWithStats(m, connectivity=8)
    boxes = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if not (min_area <= area <= max_area) or area / float(bw * bh) < min_fill:
            continue
        cx, cy = cents[i]
        if any(ab is not None and abs(ab[0] * cy + ab[1] - cx) < min_edge_dist for ab in edge_lines):
            continue
        boxes.append(tuple(stats[i, :4]))
    return boxes if len(boxes) >= min_count else []


def low_saturation(img, max_sat=60):
    """Mask of colorless pixels (white / gray). Colored objects such as blue tape,
    green grass or colored runway lights are removed."""
    return cv2.inRange(cv2.cvtColor(img, cv2.COLOR_BGR2HLS), (0, 0, 0), (180, 255, max_sat))


def dash_line(mask, region_poly, min_area=4, max_area=400, min_count=3):
    """Dashed centerline far away: the dashes are too short for Hough.
    Each dash is a small connected component; a line x = a*y + b is fitted
    through the dash centers (needs at least min_count dashes)."""
    m = apply_roi(mask, [region_poly])
    n, _, stats, cents = cv2.connectedComponentsWithStats(m, connectivity=8)
    c = np.array([cents[i] for i in range(1, n)
                  if min_area <= stats[i, cv2.CC_STAT_AREA] <= max_area])
    if len(c) < min_count or np.ptp(c[:, 1]) < 5:
        return None, []
    a, b = np.polyfit(c[:, 1], c[:, 0], 1)
    return (a, b), c


def draw_runway(img, left, right, center=None, stripes=(), extra=(), label=None, clip=None):
    """left/right/center: 2-point arrays. extra: list of (points, BGR color) curves.
    clip: list of polygons; the drawing is kept only inside them (e.g. not over the cockpit)."""
    layer = np.zeros_like(img)
    h, w = img.shape[:2]
    if left is not None and right is not None:
        cv2.fillPoly(layer, [np.array([left[0], left[1], right[1], right[0]])], (0, 160, 0))
    for p in (left, right):
        if p is not None:
            cv2.line(layer, tuple(p[0]), tuple(p[1]), (0, 0, 255), 6, cv2.LINE_AA)
    if center is not None:
        cv2.line(layer, tuple(center[0]), tuple(center[1]), (0, 255, 255), 4, cv2.LINE_AA)
    for pts, col in extra:
        if pts is not None:
            cv2.polylines(layer, [pts], False, col, 6, cv2.LINE_AA)
    if clip is not None:
        layer = apply_roi(layer, clip)
    out = cv2.addWeighted(img, 1.0, layer, 0.6, 0)
    for x, y, bw, bh in stripes:
        cv2.rectangle(out, (int(x), int(y)), (int(x + bw), int(y + bh)), (255, 255, 0), 2)
    if label:
        cv2.rectangle(out, (0, h - 34), (14 * len(label) + 16, h), (0, 0, 0), -1)
        cv2.putText(out, label, (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return out


# ==================================================================
# STEP 7 - drawing
# ==================================================================
def draw_lanes(img, lanes, fill_pair=None, color=(0, 0, 255), thickness=8):
    """lanes: list of point arrays. fill_pair: (i, j) -> fill area between lane i and j."""
    layer = np.zeros_like(img)
    if fill_pair is not None:
        a, b = lanes[fill_pair[0]], lanes[fill_pair[1]]
        if a is not None and b is not None:
            cv2.fillPoly(layer, [np.vstack([a, b[::-1]])], (0, 160, 0))
    for pts in lanes:
        if pts is not None:
            cv2.polylines(layer, [pts], False, color, thickness, cv2.LINE_AA)
    return cv2.addWeighted(img, 1.0, layer, 0.7, 0)


def draw_segments(shape, lines):
    vis = np.zeros(shape, np.uint8)
    for x1, y1, x2, y2 in lines:
        cv2.line(vis, (x1, y1), (x2, y2), (255, 255, 0), 2, cv2.LINE_AA)
    return vis


# ==================================================================
# Saving: final image + panel with every step
# ==================================================================
def window_open(title):
    """True while the window is visible (False after it is closed with X)."""
    try:
        return cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:
        return False


def wait_key_or_close(titles):
    """Waits until a key is pressed OR all windows are closed with X.
    Returns the key code (-1 if the windows were closed)."""
    while True:
        key = cv2.waitKey(100)
        if key != -1:
            return key & 0xFF
        if not any(window_open(t) for t in titles):
            return -1


def show_steps(steps, max_w=1200, max_h=800):
    """Shows every step in a window, one after another.
    Any key (or closing the window) -> next step, ESC -> skip the rest."""
    for title, im in steps.items():
        scale = min(max_w / im.shape[1], max_h / im.shape[0], 1.0)
        view = cv2.resize(im, None, fx=scale, fy=scale)
        cv2.imshow(title, view)
        print(f"  showing: {title}   (any key = next, ESC = skip)")
        key = wait_key_or_close([title])
        cv2.destroyAllWindows()
        if key == 27:
            break


def parse_args(default_image, script_file):
    """python roadX.py [image] [--no-show]
    Arguments are only read when THIS road file is the one started from the terminal
    (not when it is imported by run_all.py)."""
    import sys
    if os.path.basename(sys.argv[0]) != os.path.basename(script_file):
        return default_image, False
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    return (args[0] if args else default_image), ("--no-show" not in sys.argv)


def save_results(name, result, steps, out_dir=None, show=False, save=True):
    steps = dict(sorted(steps.items()))                 # 1, 2, 2b, 3, 4, 5, 5b, 6, 7
    if show:
        show_steps(steps)
    if not save:
        return
    out_dir = out_dir or os.path.join(BASE_DIR, "results")
    os.makedirs(out_dir, exist_ok=True)
    cv2.imwrite(os.path.join(out_dir, f"{name}_result.jpg"), result)
    tiles = []
    for title, im in steps.items():
        if im.ndim == 2:
            im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        t = cv2.resize(im, (480, int(im.shape[0] * 480 / im.shape[1])))
        cv2.rectangle(t, (0, 0), (8 + 13 * len(title), 32), (0, 0, 0), -1)
        cv2.putText(t, title, (6, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(t)
    th = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, th - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]
    cv2.imwrite(os.path.join(out_dir, f"{name}_steps.jpg"), np.vstack(rows))
