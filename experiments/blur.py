import cv2
import numpy as np

# img = cv2.imread("frames/first_frame_0.jpg")
img = cv2.imread("contrast.png")

# Strong blur to destroy wood texture
blur = cv2.GaussianBlur(img, (15, 15), 0)

# Convert to HSV
hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)

# Cards are usually bright / low saturation
lower = np.array([0, 0, 120])
upper = np.array([180, 80, 255])

mask = cv2.inRange(hsv, lower, upper)

# Morphological cleanup
kernel = np.ones((10,10), np.uint8)

mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

# Find contours
contours, _ = cv2.findContours(
    mask,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

debug = img.copy()

for c in contours:

    area = cv2.contourArea(c)

    if area < 5000:
        continue

    x, y, w, h = cv2.boundingRect(c)

    cx = x + w // 2
    cy = y + h // 2

    cv2.rectangle(debug, (x, y), (x+w, y+h), (0,255,0), 2)
    cv2.circle(debug, (cx, cy), 10, (0,0,255), -1)

cv2.imwrite("mask.png", mask)
cv2.imwrite("result.png", debug)