
import cv2
import numpy as np

# PROJECT: Road Lane and Airport Runway Line Detection

# STEP 1: Check OpenCV installation
print("Road Lane Detection Project Starting!")
print("OpenCV Version:", cv2.__version__)

# STEP 2: Read the road image
image = cv2.imread("images/road_3.jpg")

if image is None:
    print("Image could not be loaded!")

else:
    print("Image loaded successfully!")
    print("Image dimensions:", image.shape)

    # STEP 3: Convert the image to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # STEP 4: Apply Gaussian Blur
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # STEP 5: Apply Canny Edge Detection
    edges = cv2.Canny(blurred, 50, 150)

    # STEP 6: Define the Region of Interest (ROI)
    height, width = edges.shape

    mask = np.zeros_like(edges)

    polygon = np.array([[
        (0, height),
        (width, height),
        (int(width * 0.58), int(height * 0.58)),
        (int(width * 0.42), int(height * 0.58))
    ]], dtype=np.int32)

    cv2.fillPoly(mask, polygon, 255)

    roi = cv2.bitwise_and(edges, mask)

    # STEP 7: Detect lines using Hough Transform
    lines = cv2.HoughLinesP(
        roi,
        rho=1,
        theta=np.pi / 180,
        threshold=50,
        minLineLength=40,
        maxLineGap=100
    )

    # STEP 8: Group and average detected lines
    line_image = image.copy()

    left_points = []
    right_points = []

    if lines is not None:
        detected_lines = np.asarray(lines).reshape(-1, 4)

        for x1, y1, x2, y2 in detected_lines:

            if x2 == x1:
                continue

            slope = (y2 - y1) / (x2 - x1)

            if abs(slope) < 0.5:
                continue

            if slope < 0:
                left_points.extend([(x1, y1), (x2, y2)])
            else:
                right_points.extend([(x1, y1), (x2, y2)])

    # STEP 9: Draw average left lane line
    if len(left_points) >= 2:
        points = np.array(left_points)

        fit = np.polyfit(
            points[:, 1],
            points[:, 0],
            1
        )

        y1 = height - 1
        y2 = int(height * 0.58)

        x1 = int(fit[0] * y1 + fit[1])
        x2 = int(fit[0] * y2 + fit[1])

        cv2.line(
            line_image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            5
        )

    # STEP 10: Draw average right lane line
    if len(right_points) >= 2:
        points = np.array(right_points)

        fit = np.polyfit(
            points[:, 1],
            points[:, 0],
            1
        )

        y1 = height - 1
        y2 = int(height * 0.58)

        x1 = int(fit[0] * y1 + fit[1])
        x2 = int(fit[0] * y2 + fit[1])

        cv2.line(
            line_image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            5
        )

    # STEP 11: Display all processing results
    cv2.imshow("1 - Original Image", image)
    cv2.imshow("2 - Grayscale Image", gray)
    cv2.imshow("3 - Gaussian Blur Image", blurred)
    cv2.imshow("4 - Canny Edge Image", edges)
    cv2.imshow("5 - ROI Image", roi)
    cv2.imshow("6 - Detected Lane Lines", line_image)

    cv2.waitKey(0)
    cv2.destroyAllWindows()

    print("Image processing completed successfully!")
