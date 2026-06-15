import cv2
import numpy as np

def contrast_image(img, alpha=1.8, beta=0):
    contrasted = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
    return contrasted

import cv2
import numpy as np

def isolate_white_cards(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    h, s, v = cv2.split(hsv)

    # White-ish areas:
    # low saturation, high brightness
    white_mask = cv2.inRange(
        hsv,
        np.array([0, 0, 130]),
        np.array([180, 60, 255])
    )

    # Remove brown/yellow table tones
    brown_mask = cv2.inRange(
        hsv,
        np.array([5, 40, 80]),
        np.array([45, 255, 255])
    )

    white_mask[brown_mask > 0] = 0

    kernel = np.ones((5, 5), np.uint8)

    white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, kernel)
    white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, kernel)

    cv2.imwrite("white_card_mask.png", white_mask)

    return white_mask

img = cv2.imread("frames/first_frame_0.jpg")

mask = isolate_white_cards(img)
cv2.imwrite("iso_mask.png", mask)