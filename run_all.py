"""
Runs the 6 road scripts (or the 4 runway scripts).

Usage:
    python run_all.py                  -> 6 windows at once (final result of every road)
    python run_all.py --steps          -> every step of every road, one by one
    python run_all.py --runways        -> 4 windows at once (final result of every runway)
    python run_all.py --runways --steps-> every step of every runway, one by one
    python run_all.py --no-show        -> no windows, only saves into results/

All results are also saved into results/ (all_results.jpg / all_runway_results.jpg).
In the windows: press any key to close all of them.
"""
import os
import sys

import cv2
import numpy as np

import road1_straight
import road2_dual_carriageway
import road3_curve
import road4_night
import road5_night_wet_curve
import road6_rain
import runway1_approach
import runway2_helicopter
import runway3_dusk_lights
import runway4_fog_rain

ROADS = [
    ("1 Straight road", road1_straight),
    ("2 Dual carriageway", road2_dual_carriageway),
    ("3 Curved road", road3_curve),
    ("4 Night", road4_night),
    ("5 Night, wet, curve", road5_night_wet_curve),
    ("6 Rain", road6_rain),
]

RUNWAYS = [
    ("Runway 1 Approach", runway1_approach),
    ("Runway 2 Helicopter", runway2_helicopter),
    ("Runway 3 Dusk, lights", runway3_dusk_lights),
    ("Runway 4 Fog, rain", runway4_fog_rain),
]

WIN_W = 480          # width of each window (px); 3 windows per row

step_by_step = "--steps" in sys.argv
show_windows = "--no-show" not in sys.argv and not step_by_step

runways = "--runways" in sys.argv
items = RUNWAYS if runways else ROADS
per_row = 2 if runways else 3

tiles, results = [], []
for title, module in items:
    result = module.run(show=step_by_step)
    results.append((title, result))
    t = cv2.resize(result, (640, 480))
    cv2.rectangle(t, (0, 0), (20 + 14 * len(title), 40), (0, 0, 0), -1)
    cv2.putText(t, title, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    tiles.append(t)

grid = np.vstack([np.hstack(tiles[i:i + per_row]) for i in range(0, len(tiles), per_row)])
name = "all_runway_results.jpg" if runways else "all_results.jpg"
cv2.imwrite(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", name), grid)
print("saved results/" + name)

if show_windows:
    # 6 windows at the same time, placed as a 3 x 2 grid on the screen
    for i, (title, result) in enumerate(results):
        scale = min(WIN_W / result.shape[1], 360 / result.shape[0])   # fit into 480 x 360
        view = cv2.resize(result, None, fx=scale, fy=scale)
        cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
        cv2.imshow(title, view)
        cv2.moveWindow(title, (i % per_row) * (WIN_W + 5), (i // per_row) * 400)
    print(f"{len(results)} windows are open. Press any key (or close them all with X) to finish.")
    from lane_core import wait_key_or_close
    wait_key_or_close([t for t, _ in results])
    cv2.destroyAllWindows()