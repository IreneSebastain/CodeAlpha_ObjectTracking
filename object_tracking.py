import cv2
import time
from pathlib import Path
from ultralytics import YOLO


# ============================================================
# CODEALPHA - TASK 4
# OBJECT DETECTION AND TRACKING
# ============================================================

# ----------------------- SETTINGS ----------------------------

# YOLO model
MODEL_NAME = "yolo11n.pt"

# Confidence threshold
CONFIDENCE = 0.50

# Webcam index
CAMERA_INDEX = 0

# Video source
# Set to None to use webcam.
# Example:
# VIDEO_SOURCE = "input/test_video.mp4"
VIDEO_SOURCE = None

# Save processed video?
SAVE_OUTPUT = True

# Output video path
OUTPUT_PATH = "output/tracked_video.mp4"

# Window name
WINDOW_NAME = "CodeAlpha - Object Detection and Tracking"


# ============================================================
# LOAD YOLO MODEL
# ============================================================

print("\n==============================================")
print(" CODEALPHA - OBJECT DETECTION & TRACKING")
print("==============================================")

print("\nLoading YOLO model...")

try:
    model = YOLO(MODEL_NAME)
except Exception as e:
    print("\nERROR: Could not load YOLO model.")
    print("Reason:", e)
    print("\nTry installing Ultralytics using:")
    print("pip install ultralytics")
    exit()


print("YOLO model loaded successfully.")


# ============================================================
# SELECT VIDEO SOURCE
# ============================================================

if VIDEO_SOURCE is None:

    print("\nUsing webcam...")
    source = CAMERA_INDEX

else:

    print("\nUsing video file:")
    print(VIDEO_SOURCE)

    if not Path(VIDEO_SOURCE).exists():
        print("\nERROR: Video file does not exist.")
        print("Check the VIDEO_SOURCE path.")
        exit()

    source = VIDEO_SOURCE


# ============================================================
# OPEN VIDEO SOURCE
# ============================================================

cap = cv2.VideoCapture(source)

if not cap.isOpened():

    print("\nERROR: Could not open video source.")

    if VIDEO_SOURCE is None:
        print("Check that your webcam is connected and available.")

    else:
        print("Check that the video file is valid.")

    exit()


# ============================================================
# VIDEO INFORMATION
# ============================================================

frame_width = int(
    cap.get(cv2.CAP_PROP_FRAME_WIDTH)
)

frame_height = int(
    cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
)

fps_input = cap.get(cv2.CAP_PROP_FPS)


# Webcam FPS can sometimes return 0
if fps_input <= 0:
    fps_input = 30


print("\nVideo information:")
print("------------------------------")
print("Resolution:", frame_width, "x", frame_height)
print("Input FPS:", round(fps_input, 2))
print("------------------------------")


# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

if SAVE_OUTPUT:

    output_file = Path(OUTPUT_PATH)

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )


# ============================================================
# VIDEO WRITER
# ============================================================

video_writer = None

if SAVE_OUTPUT:

    fourcc = cv2.VideoWriter_fourcc(
        *"mp4v"
    )

    video_writer = cv2.VideoWriter(
        OUTPUT_PATH,
        fourcc,
        fps_input,
        (frame_width, frame_height)
    )

    if not video_writer.isOpened():

        print("\nWARNING:")
        print("Could not create output video.")
        print("Video will not be saved.")

        video_writer = None

    else:

        print("\nOutput will be saved to:")
        print(OUTPUT_PATH)


# ============================================================
# FPS CALCULATION
# ============================================================

previous_time = time.time()


# ============================================================
# MAIN PROCESSING LOOP
# ============================================================

print("\n==============================================")
print(" SYSTEM STARTED")
print("==============================================")

print("\nControls:")
print("  Q - Quit")
print("  S - Save screenshot")
print("  P - Pause / Resume")

print("\nStarting detection...\n")


paused = False


while True:

    # --------------------------------------------------------
    # READ FRAME
    # --------------------------------------------------------

    if not paused:

        success, frame = cap.read()

        if not success:

            print("\nVideo ended or frame could not be read.")
            break


        # ----------------------------------------------------
        # YOLO DETECTION + TRACKING
        # ----------------------------------------------------

        try:

            results = model.track(

                frame,

                # Maintain IDs between frames
                persist=True,

                # ByteTrack tracker
                tracker="bytetrack.yaml",

                # Confidence threshold
                conf=CONFIDENCE,

                # Don't display YOLO's own window
                verbose=False

            )

        except Exception as e:

            print("\nERROR during YOLO processing:")
            print(e)
            break


        # ----------------------------------------------------
        # GET CURRENT RESULT
        # ----------------------------------------------------

        result = results[0]


        # ----------------------------------------------------
        # DRAW YOLO DETECTIONS
        # ----------------------------------------------------

        annotated_frame = result.plot()


        # ----------------------------------------------------
        # COUNT DETECTED OBJECTS
        # ----------------------------------------------------

        object_count = 0

        if result.boxes is not None:

            object_count = len(
                result.boxes
            )


        # ----------------------------------------------------
        # COUNT OBJECT CLASSES
        # ----------------------------------------------------

        class_counts = {}

        if result.boxes is not None:

            for class_id in result.boxes.cls:

                class_id = int(
                    class_id.item()
                )

                class_name = model.names[
                    class_id
                ]

                if class_name not in class_counts:

                    class_counts[class_name] = 0

                class_counts[class_name] += 1


        # ----------------------------------------------------
        # FPS CALCULATION
        # ----------------------------------------------------

        current_time = time.time()

        elapsed_time = (
            current_time - previous_time
        )

        if elapsed_time > 0:

            fps = 1 / elapsed_time

        else:

            fps = 0

        previous_time = current_time


        # ----------------------------------------------------
        # DISPLAY INFORMATION PANEL
        # ----------------------------------------------------

        cv2.rectangle(

            annotated_frame,

            (10, 10),

            (310, 125),

            (0, 0, 0),

            -1

        )


        cv2.putText(

            annotated_frame,

            f"Objects: {object_count}",

            (20, 40),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.7,

            (255, 255, 255),

            2

        )


        cv2.putText(

            annotated_frame,

            f"FPS: {fps:.1f}",

            (20, 70),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.7,

            (255, 255, 255),

            2

        )


        cv2.putText(

            annotated_frame,

            "Tracker: ByteTrack",

            (20, 100),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.6,

            (255, 255, 255),

            2

        )


        # ----------------------------------------------------
        # DISPLAY CLASS COUNTS
        # ----------------------------------------------------

        y_position = 150

        for class_name, count in class_counts.items():

            text = (
                f"{class_name}: {count}"
            )

            cv2.putText(

                annotated_frame,

                text,

                (20, y_position),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.6,

                (255, 255, 255),

                2

            )

            y_position += 25


        # ----------------------------------------------------
        # SAVE PROCESSED FRAME
        # ----------------------------------------------------

        if video_writer is not None:

            video_writer.write(
                annotated_frame
            )


    else:

        # Display the previous frame
        # while paused
        annotated_frame = annotated_frame.copy()


    # ========================================================
    # DISPLAY FRAME
    # ========================================================

    cv2.imshow(

        WINDOW_NAME,

        annotated_frame

    )


    # ========================================================
    # KEYBOARD CONTROLS
    # ========================================================

    key = cv2.waitKey(1) & 0xFF


    # --------------------------------------------------------
    # QUIT
    # --------------------------------------------------------

    if key == ord("q"):

        print("\nStopping program...")
        break


    # --------------------------------------------------------
    # SCREENSHOT
    # --------------------------------------------------------

    elif key == ord("s"):

        screenshot_folder = Path(
            "output/screenshots"
        )

        screenshot_folder.mkdir(
            parents=True,
            exist_ok=True
        )

        timestamp = time.strftime(
            "%Y%m%d_%H%M%S"
        )

        screenshot_path = (
            screenshot_folder
            / f"screenshot_{timestamp}.jpg"
        )

        cv2.imwrite(

            str(screenshot_path),

            annotated_frame

        )

        print(
            f"\nScreenshot saved: {screenshot_path}"
        )


    # --------------------------------------------------------
    # PAUSE / RESUME
    # --------------------------------------------------------

    elif key == ord("p"):

        paused = not paused

        if paused:

            print("\nVideo paused.")

        else:

            print("\nVideo resumed.")


# ============================================================
# RELEASE RESOURCES
# ============================================================

cap.release()


if video_writer is not None:

    video_writer.release()


cv2.destroyAllWindows()


# ============================================================
# FINISHED
# ============================================================

print("\n==============================================")
print(" PROGRAM FINISHED")
print("==============================================")

if SAVE_OUTPUT and video_writer is not None:

    print(
        "Processed video:",
        OUTPUT_PATH
    )

print("Thank you!")