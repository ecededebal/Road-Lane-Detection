
import cv2
import numpy as np
import matplotlib.pyplot as plt

# PROJECT: Road Lane and Airport Runway Line Detection

# STEP 1: Check OpenCV installation
print("Road Lane Detection Project Starting!")
print("OpenCV Version:", cv2.__version__)

# STEP 2: Read the road image
image = cv2.imread("images/road.jpg")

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

    # STEP 7: Display all processing results
    cv2.imshow("1 - Original Image", image)
    cv2.imshow("2 - Grayscale Image", gray)
    cv2.imshow("3 - Gaussian Blur Image", blurred)
    cv2.imshow("4 - Canny Edge Image", edges)
    cv2.imshow("5 - ROI Image", roi)

    cv2.waitKey(0)
    cv2.destroyAllWindows()

    print("Image processing completed successfully!")
