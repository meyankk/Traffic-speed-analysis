import cv2
import sys
import os
import numpy as np
from tracker import *

import tkinter as tk
from tkinter import filedialog, messagebox

# GUI to select video
def select_video_file():
    root = tk.Tk()
    root.withdraw()  # Hide main window
    file_path = filedialog.askopenfilename(
        title="Select Traffic Video",
        filetypes=[("Video Files", "*.mp4 *.avi *.mov *.mkv"), ("All Files", "*.*")]
    ) 
    return file_path

# Prompt user to select a video
video_path = select_video_file()

if not video_path or not os.path.exists(video_path):
    messagebox.showerror("Error", "No valid video file selected.")
    sys.exit("No valid video file selected.")

# Initialize tracker
tracker = EuclideanDistTracker()

# Load video
cap = cv2.VideoCapture(video_path)
f = 25
w = int(1000 / (f - 1))

# Object Detection
object_detector = cv2.createBackgroundSubtractorMOG2(history=100, varThreshold=50)

# Kernels
kernalOp = np.ones((3, 3), np.uint8)
kernalCl = np.ones((11, 11), np.uint8)
fgbg = cv2.createBackgroundSubtractorMOG2(detectShadows=True)
kernal_e = np.ones((5, 5), np.uint8)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, None, fx=0.5, fy=0.5)
    height, width, _ = frame.shape

    roi = frame[50:540, 200:960]

    # Apply background subtraction and masking
    fgmask = fgbg.apply(roi)
    _, imBin = cv2.threshold(fgmask, 200, 255, cv2.THRESH_BINARY)
    mask1 = cv2.morphologyEx(imBin, cv2.MORPH_OPEN, kernalOp)
    mask2 = cv2.morphologyEx(mask1, cv2.MORPH_CLOSE, kernalCl) 
    e_img = cv2.erode(mask2, kernal_e)

    contours, _ = cv2.findContours(e_img, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    detections = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 1000:
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(roi, (x, y), (x + w, y + h), (0, 255, 0), 3)
            detections.append([x, y, w, h])

    boxes_ids = tracker.update(detections)
    for box_id in boxes_ids:
        x, y, w, h, id = box_id
        speed = tracker.getsp(id)

        if speed < tracker.limit():
            color = (0, 255, 0)
            text_color = (255, 255, 0)
        else:
            color = (0, 165, 255)
            text_color = (0, 0, 255)

        cv2.putText(roi, f"{id} {speed}", (x, y - 15), cv2.FONT_HERSHEY_PLAIN, 1, text_color, 2)
        cv2.rectangle(roi, (x, y), (x + w, y + h), color, 3)

        if tracker.f[id] == 1 and speed != 0:
            tracker.capture(roi, x, y, h, w, speed, id)

    # Draw reference lines
    cv2.line(roi, (0, 410), (960, 410), (0, 0, 255), 2)
    cv2.line(roi, (0, 430), (960, 430), (0, 0, 255), 2)
    cv2.line(roi, (0, 235), (960, 235), (0, 0, 255), 2)
    cv2.line(roi, (0, 255), (960, 255), (0, 0, 255), 2)

    cv2.imshow("Traffic Monitoring", roi)

    key = cv2.waitKey(w - 10)
    if key == 27:  # ESC to quit
        tracker.end()
        break

tracker.end()
cap.release()
cv2.destroyAllWindows()
