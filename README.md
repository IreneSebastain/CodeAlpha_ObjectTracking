# CodeAlpha Task 4 — Object Detection and Tracking

## 📌 Project Overview

This project is developed as part of the **CodeAlpha Artificial Intelligence Internship — Task 4: Object Detection and Tracking**.

The system uses a webcam or video file as input and performs real-time object detection and tracking using a **pre-trained YOLO model**, **OpenCV**, and the **ByteTrack tracking algorithm**.

The application detects objects in each video frame, draws bounding boxes around them, identifies their object classes, assigns tracking IDs, displays the number of detected objects, and shows the processing FPS.

---

## 🎯 Objectives

The main objectives of this project are:

- Detect objects in real-time video.
- Use a pre-trained YOLO model for object detection.
- Draw bounding boxes around detected objects.
- Identify the class of each detected object.
- Track objects across consecutive video frames.
- Assign unique tracking IDs to detected objects.
- Display the number of detected objects.
- Display approximate FPS.
- Save the processed video.
- Capture screenshots of detection results.

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| OpenCV | Video capture and image processing |
| Ultralytics YOLO | Object detection |
| ByteTrack | Object tracking |
| NumPy | Numerical operations |

---

## 🧠 How the System Works

The project follows this pipeline:

```text
Webcam / Video File
        ↓
   OpenCV Capture
        ↓
     Video Frame
        ↓
   YOLO Detection
        ↓
 Object Class + Bounding Box
        ↓
     ByteTrack
        ↓
    Tracking IDs
        ↓
 Bounding Boxes + Labels
        ↓
 FPS + Object Count
        ↓
 Display / Save Output