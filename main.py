import cv2
import numpy as np
from kernels import preprocess_image,find_two_deck_centers

frame_index = 0
skip_num_frames = 10
video_path = "IMG_4670.MOV"

def skip_frames(cap,num):
    for i in range(num-1):
        cap.read()

# Open video
cap = cv2.VideoCapture(video_path)

# Read first frame
for frame_index in range (10):
    output_image = f"frames/first_frame_{frame_index}.jpg"
    frame_index+=1
    success, frame = cap.read()

    if success:
        cv2.imwrite(output_image, frame)
        print(f"Saved first frame to {output_image}")
    else:
        print("Failed to read video")
    
    skip_frames(cap=cap,num=skip_num_frames)

cap.release()

th = preprocess_image("frames/first_frame_0.jpg")

kernel = np.ones((3,3), np.uint8)
th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel)

contours, _ = cv2.findContours(
    th,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

cv2.imwrite("processed.png", th)

contour_img = cv2.cvtColor(th, cv2.COLOR_GRAY2BGR)
# Draw contours
cv2.drawContours(
    contour_img,
    contours,
    -1,             # draw all contours
    (0, 255, 0),    # green color
    2               # thickness
)

# Save image with contours
cv2.imwrite("contours.png", contour_img)

find_two_deck_centers("frames/first_frame_0.jpg")