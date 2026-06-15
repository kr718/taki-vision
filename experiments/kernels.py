import cv2
import numpy as np

def contrast_image(img, alpha=1.5, beta=0):
    """
    Increase/decrease image contrast.

    Parameters:
        img   : input image
        alpha : contrast multiplier
                1.0 = original
                >1  = more contrast
                <1  = less contrast
        beta  : brightness adjustment

    Returns:
        contrasted image
    """

    contrasted = cv2.convertScaleAbs(
        img,
        alpha=alpha,
        beta=beta
    )

    return contrasted

def preprocess_image(image_path):
    img = cv2.imread(image_path)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    blur = cv2.GaussianBlur(gray, (21, 21), 0)

    th = cv2.adaptiveThreshold(
        blur,
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY_INV,
        11,
        2
    )

    return th

import cv2
import numpy as np

def find_two_deck_centers(image_path):
    img = cv2.imread(image_path)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    th = cv2.adaptiveThreshold(
        blur,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        21,
        5
    )

    kernel = np.ones((3, 3), np.uint8)

    # Opening separates weak connections/noise
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(
        th,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    candidates = []

    for c in contours:
        area = cv2.contourArea(c)
        if area < 1000:
            continue

        x, y, w, h = cv2.boundingRect(c)

        # Optional: ignore weird huge contour covering table
        if w > img.shape[1] * 0.8 or h > img.shape[0] * 0.8:
            continue

        candidates.append((area, x, y, w, h, c))

    # Pick 2 largest separate regions
    candidates = sorted(candidates, key=lambda item: item[0], reverse=True)[:2]

    centers = []
    debug = img.copy()

    for area, x, y, w, h, c in candidates:
        cx = x + w // 2
        cy = y + h // 2

        centers.append((cx, cy))

        cv2.rectangle(debug, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.circle(debug, (cx, cy), 10, (0, 0, 255), -1)

    cv2.imwrite("threshold_debug.png", th)
    cv2.imwrite("deck_centers_debug.png", debug)

    return centers