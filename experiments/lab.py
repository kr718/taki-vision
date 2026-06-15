import cv2
import numpy as np

def find_cards_with_contrast(image_path):
    img = cv2.imread(image_path)

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    L, A, B = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=3.0,
        tileGridSize=(8, 8)
    )

    L2 = clahe.apply(L)

    lab2 = cv2.merge((L2, A, B))
    contrast_img = cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)

    gray = cv2.cvtColor(contrast_img, cv2.COLOR_BGR2GRAY)

    blur = cv2.GaussianBlur(gray, (21, 21), 0)

    _, mask = cv2.threshold(
        blur,
        180,
        255,
        cv2.THRESH_BINARY
    )

    kernel = np.ones((7, 7), np.uint8)

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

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

    cv2.imwrite("contrast.png", contrast_img)
    cv2.imwrite("mask.png", mask)
    cv2.imwrite("cards_debug.png", debug)

find_cards_with_contrast("frames/first_frame_0.jpg")