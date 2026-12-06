# Road-Lane-Detection
Road lane detection using Python and OpenCV
# Road Lane Detection

## Project Overview
This project aims to detect road lane markings using Python and OpenCV as part of an Image Processing course.

## Objectives
- Detect solid and dashed lane markings.
- Apply image processing techniques to road images.
- Investigate the detection of road defects and unexpected objects.
- Explore possible applications to airport runway markings.

## Technologies
- Python
- OpenCV
- NumPy

## Planned Methodology
1. Collect sample road images.
2. Convert images to grayscale.
3. Apply Gaussian blur for noise reduction.
4. Use Canny edge detection.
5. Select a region of interest.
6. Apply Hough Line Transform to detect lane markings.
7. Evaluate results and improve detection of dashed lines.

## Project Status
In development. Implementation and test results will be added progressively.
## Road Lane Detection – Test Results

### Test 1: Straight Highway
- The lane detection algorithm detected the road lane lines successfully.
- Hough Transform was used to detect straight lines.

### Test 2: Highway with Vehicles
- The algorithm detected the right lane line.
- The left lane line was not detected correctly.
- Vehicles and road perspective affected the detection result.

### Test 3: Curved Road
- The algorithm detected road edges and generated green lines.
- However, the straight-line approach could not fully follow the road curvature.
- This test showed a limitation of the current Hough Transform-based approach.