# Road Lane & Runway Marking Detection

**Image Processing Course – Term Project**
Ece Şahin (220212038) · Ece Dedebal (220212040)

![All road results](results/all_results.jpg)

![All runway results](results/all_runway_results.jpg)

---

## 1. About the Project

In this project we tried to find **lane lines on roads** and **markings on airport runways** in
photos, and we also tested a short **highway video**. We only used **classical image processing**
methods with OpenCV, so there is no deep learning or trained model in the project.

Our goal was not to build a perfect system. We wanted to see where classical methods work well and
where they have problems. Because of that, we picked photos with different conditions:
daytime, night, rain, fog, curves and different camera angles.

At the beginning we tried to solve all photos with one program, but this did not work well. So in
the end we wrote **a separate script for every photo**, and all of them use the same shared
functions.

**Tools we used:**
- Python 3
- OpenCV (image processing)
- NumPy (calculations)
- Flask (web interface)
- VS Code

---

## 2. Installation

You only need to install the libraries once:
```
pip install -r requirements.txt
```
(The scripts use OpenCV and NumPy. Flask is only needed for the web interface.)

---

## 3. How to Run

**Web interface (LaneVision):**
```
python app.py
```
The page opens at http://127.0.0.1:8000. **Ctrl+C** in the terminal stops it.
- **Home:** the aim of the project and the methods we used
- **Image detection:** the 10 photos or your own photo
- **Video detection:** the highway video or your own video (up to 2 minutes, best an MP4)
- On both pages you can choose **Automatic detection** or **Use filters**. With "Use filters" you
  switch every method on or off and change its settings.
- **About:** results and limits

**Scripts without the web interface:**

Open a terminal in VS Code (**Terminal → New Terminal**) and write one of these commands.

**See all steps of one road:**
```
python road1_straight.py
python road2_dual_carriageway.py
python road3_curve.py
python road4_night.py
python road5_night_wet_curve.py
python road6_rain.py
```

**See all steps of one runway:**
```
python runway1_approach.py
python runway2_helicopter.py
python runway3_dusk_lights.py
python runway4_fog_rain.py
```

**See the results of all roads / all runways at the same time:**
```
python run_all.py
python run_all.py --runways
```

**See all steps of all roads / all runways one after another:**
```
python run_all.py --steps
python run_all.py --runways --steps
```

**Run the highway video:**
```
python road_video.py
```

**Only save the images, without opening windows:**
```
python run_all.py --no-show
python run_all.py --runways --no-show
python road_video.py --no-show
```

When a window opens, click on it and press **any key** to go to the next step.
**ESC** skips the rest. In the video, **Space** pauses and **ESC** stops.

Everything is also saved in the `results/` folder:
- `..._result.jpg` → final result
- `..._steps.jpg` → all steps in one picture
- `highway_result.mp4` → the processed video

---

## 4. Files

```
Road_Lane_Detection/
├── images/                      input photos
├── videos/                      input video (highway.mp4)
├── results/                     output images
├── app.py                       web interface (Flask), uses the scripts below
├── web/                         page of the web interface (HTML, CSS, JavaScript)
├── requirements.txt             needed libraries
├── lane_core.py                 shared functions (used by all scripts)
├── road1_straight.py            Road 1: straight road
├── road2_dual_carriageway.py    Road 2: dual carriageway from a bridge
├── road3_curve.py               Road 3: curved road
├── road4_night.py               Road 4: night
├── road5_night_wet_curve.py     Road 5: night, wet, curved road
├── road6_rain.py                Road 6: rainy road
├── runway1_approach.py          Runway 1: approach from the air
├── runway2_helicopter.py        Runway 2: helicopter cockpit
├── runway3_dusk_lights.py       Runway 3: dusk, lights on
├── runway4_fog_rain.py          Runway 4: fog and rain
├── road_video.py                highway video
└── run_all.py                   runs all roads or all runways
```

`lane_core.py` has the functions that every script needs (reading the image, Canny, Hough,
drawing...). Each road or runway file only has its own settings and its own special solution.
At the top of every file there is a short note that explains the problem of that photo.

---

## 5. Main Steps

Every script follows these 7 steps:

```
1 Input → 2 Grayscale → 3 Gaussian → 4 Canny → 5 ROI → 6 Hough → 7 Output
```

![Steps of Road 1](results/road1_straight_steps.jpg)

**Step 1 – Input**
We read the photo and resize it to 960 pixels width. Our photos had different sizes, so this way
the same settings work for all of them.

**Step 2 – Grayscale**
We convert the photo to gray. Edge detection only looks at brightness, so we do not need colors here.

**Step 3 – Gaussian Blur**
We blur the image a little. This removes small noise like asphalt texture or raindrops, so they are
not found as edges later.

**Step 4 – Canny Edge Detection**
Canny finds the places where the brightness changes suddenly. Lane lines are bright on dark asphalt,
so they give strong edges. We calculate the Canny thresholds from the brightness of the road area,
not from the whole photo (the bright sky was causing problems).

**Step 5 – Region of Interest (ROI)**
We keep only the road area and delete the rest (sky, trees, buildings). Usually the ROI is a
trapezoid shape: wide at the bottom and narrow near the horizon.

**Step 6 – Hough Transform**
Hough finds straight line pieces in the edge image. It gives many small pieces, so we filter them
(for example we remove almost horizontal ones) and combine them into one line for each lane line.
For roads, lines going up to the right are the left lane, and lines going up to the left are the
right lane.

**Step 7 – Output**
We draw the lane lines in **red** and fill the lane area in **green** on the original photo.

---

## 6. Extra Techniques

Only these 7 steps were not enough for every photo, so we added some extra methods:

- **HLS color mask:** We use the HLS color space to find white paint (very bright) and yellow
  paint (yellow color with strong saturation).
- **Top-hat filter:** A morphology operation that keeps only **thin** bright things like lane paint.
  Big bright areas like reflections, white walls or grass are removed.
- **CLAHE:** Makes dark or foggy images more contrasted, so lines are easier to see.
- **Curve fitting:** Hough only finds straight lines. For curved roads we start from the Hough line
  and fit a curve (2nd degree polynomial) step by step, so the line can follow the curve.
- **Line clustering:** When there are more than 2 lines in a photo, we group the Hough pieces that
  have a similar angle and position. Each group becomes one line.
- **Colorless mask:** Paint is white, so it is bright **and** has no color. With this mask we can
  remove colored lights or colored objects.
- **Vanishing point:** All lines along the road or runway meet at one point on the horizon. We find
  this point by calculating where most of the Hough lines cross.

---

## 7. Roads

### Road 1 – Straight road
- **Problem:** The yellow line had almost the same brightness as the asphalt, so it disappeared
  in grayscale.
- **Solution:** We used the HLS yellow mask. We searched the left line only in the yellow mask and
  the right line only in the white mask.

### Road 2 – Dual carriageway (photo from a bridge)
- **Problem:** There are two roads and 6 lane lines in the photo. The barrier in the middle and the
  white rock wall were detected as lanes.
- **Solution:** We used two separate ROIs (one for each road), the top-hat filter for the white wall,
  and line clustering to find 3 lines on each road.

### Road 3 – Curved road
- **Problem:** Hough only gives straight lines, so the curve was lost.
- **Solution:** Curve fitting. The red line now bends with the road.

### Road 4 – Night
- **Problem:** The photo is very dark, and the yellow street lights make the asphalt look yellow.
- **Solution:** CLAHE for contrast, and we turned off the yellow mask for this photo.

### Road 5 – Night, wet, curved road
- **Problem:** There is almost no lane paint, and the wet road reflects the car lights.
- **Solution:** CLAHE + top-hat (removes reflections). We used the curb edges as lane borders and
  curve fitting for the curve.

### Road 6 – Rainy road
- **Problem:** The photo is taken from the side of the road, so both lines lean the same way. The
  normal left/right rule did not work.
- **Solution:** We grouped the lines by how steep they are instead of left/right. We also used a
  stronger blur because of the raindrops.

---

## 8. Runways

Runways have different markings than roads:
- **Edge lines** on both sides (white)
- **Centerline** in the middle (white, dashed)
- **Threshold stripes** ("piano keys") where the runway starts (white)
- **Taxiway line** that leads to the runway (yellow)

For runways we did not use the left/right rule. Instead, we grouped the line pieces by their
**direction and position** (edge lines, centerline). We also used the **median** of the pieces
instead of the average, so a few wrong pieces cannot move the line. Threshold stripes are counted
as separate white blobs.

![Steps of Runway 1](results/runway1_approach_steps.jpg)

### Runway 1 – Approach from the air
- **Problem:** The threshold stripes are many parallel lines and Hough sees them as lanes.
- **Solution:** Grouping by direction. We counted the stripes separately → **12 stripes (correct)**.

### Runway 2 – Helicopter cockpit
- **Problem:** The instrument panel covers part of the image and there is a blue tape on the window.
- **Solution:** The ROI goes around the panel and we do not draw on it. The colorless mask removes
  the blue tape.

### Runway 3 – Dusk, lights on
- **Problem:** Red, green and orange runway lights are very bright. A row of lights runs next to the
  edge line. The centerline dashes are very short.
- **Solution:** The colorless mask removes the lights, we take the outermost line as the edge, and
  we draw the centerline through the centers of the small dashes → **7 stripes (correct)**.

### Runway 4 – Fog and rain
- **Problem:** Because of the fog, the edge lines of the runway are not visible. There are also
  raindrops on the window.
- **Solution:** We found the vanishing point and the threshold stripes, and drew the runway edges
  from the stripes to the vanishing point. The curved yellow taxiway line was found with the yellow
  mask and curve fitting.

---

## 9. Results

**Roads**

| Road | First try (one program) | Final |
|---|---|---|
| 1 Straight | ❌ no yellow line | ✅ |
| 2 Dual carriageway | ❌ barrier found as lane | ✅ 3 lines on each road |
| 3 Curve | ❌ no lines | ✅ follows the curve |
| 4 Night | ✅ | ✅ |
| 5 Night, wet | ❌ wrong lines | ✅ |
| 6 Rain | ⚠️ only one line | ✅ |

**Runways**

| Runway | Edges | Centerline | Threshold stripes | Extra |
|---|---|---|---|---|
| 1 Approach | ✅ | ✅ | ✅ 12 | – |
| 2 Helicopter | ✅ | ✅ | not visible | panel not covered |
| 3 Dusk | ✅ | ✅ | ✅ 7 | lights ignored |
| 4 Fog | ✅ (calculated) | – | ✅ found | ✅ yellow taxiway line |

---

## 10. Video

We also tested a 34-second highway dashcam video (`videos/highway.mp4`). The same steps run on
every frame of the video.

- Because the camera is fixed on the car, **one set of settings works for the whole video**.
  This was easier than the photos, where every photo needed its own settings.
- The ROI stops above the car hood, so the hood and the sky reflected on it are not used.
- We added **smoothing over time**: each new line is mixed with the lines of the previous frames,
  so the lines do not shake. If a line is missing in a frame (for example a gap between dashes or a
  truck next to us), the last good line is used. Sudden jumps are ignored.
- In the output video, the small window at the top right shows the Hough step of each frame.

**Result:** both lane lines were found directly in **94% of the frames** (765 of 818).

![Steps of one video frame](results/road_video_frame_steps.jpg)

---

## 11. What We Learned / Development

1. **First, one program for all photos:** It worked on only 2 of 6 road photos. By looking at the
   step images we found the problems (wrong Canny thresholds, missing yellow line, crossing lines)
   and fixed them. After that, 4 of 6 worked.
2. **Then, a separate script for each photo:** We added top-hat, CLAHE, curve fitting and line
   clustering. In the end all 6 roads worked.
3. **Runways:** We added new methods for parallel markings, colored lights and fog. All 4 runways
   worked.
4. **Video:** We used the same steps on every frame and added smoothing over time.

Looking at the step-by-step images helped us a lot, because we could see exactly in which step
something went wrong.

---

## 12. Limitations

- The settings (ROI, thresholds) are made for each photo. A new photo would need new settings.
  This is the biggest weakness of classical methods.
- The camera angle is very important. Photos from a bridge or from the roadside needed special
  solutions.
- On Road 5 there is no paint, so we used the curb as the border.
- On Runway 4 the edges are calculated, not really detected, because they are not visible in the fog.
- The video part is only one daytime highway video; night or rain videos were not tested.
- We could not find a suitable runway video (in cockpit videos the runway is very small and the
  window pillar hides the centerline), so the video part is only for the road.