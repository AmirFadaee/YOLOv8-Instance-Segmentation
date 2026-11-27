from ultralytics import YOLO
from collections import Counter
from datetime import datetime
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import cv2
import time
import torch
import os 
import csv
MODEL_PATH = "yolov8n-seg.pt"

CAMERA_ID = 0

IMAGE_SIZE = 416
CONFIDENCE = 0.35
DEVICE = "cpu"

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

VIDEO_FPS = 20

OUTPUT_DIR = "outputs"
VIDEO_DIR = os.path.join(OUTPUT_DIR, "videos")
CSV_DIR = os.path.join(OUTPUT_DIR, "csv")

os.makedirs(VIDEO_DIR, exist_ok=True)
os.makedirs(CSV_DIR, exist_ok=True)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

video_path = os.path.join(
    VIDEO_DIR,
    f"segmentation_{timestamp}.mp4"
)

csv_path = os.path.join(
    CSV_DIR,
    f"segmentation_{timestamp}.csv"
)

model = YOLO(MODEL_PATH)
cam = cv2.VideoCapture(CAMERA_ID)

if not cam.isOpened():
    raise RuntimeError("Cannot open webcam!")

cam.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
cam.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

ret, first_frame = cam.read()

if not ret:
    cam.release()
    raise RuntimeError("Cannot read from webcam!")

frame_height, frame_width = first_frame.shape[:2]
fourcc = cv2.VideoWriter_fourcc(*"mp4v")

video_writer = cv2.VideoWriter(
    video_path,
    fourcc,
    VIDEO_FPS,
    (frame_width, frame_height)
)

if not video_writer.isOpened():
    cam.release()
    raise RuntimeError("Cannot create output video!")

csv_file = open(
    csv_path,
    mode="w",
    newline="",
    encoding="utf-8-sig"
)

csv_fields = [
    "timestamp",
    "frame_number",
    "object_index",
    "class_id",
    "class_name",
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2",
    "mask_area_pixels",
    "contour_area_pixels",
    "inference_time_ms",
    "fps"
]

csv_writer = csv.DictWriter(
    csv_file,
    fieldnames=csv_fields
)

csv_writer.writeheader()

prev_time = time.perf_counter()
frame_count = 0
fps = 0.0

print("Starting Real-Time Segmentation...")
print("Press Q to stop recording.")


try:

    while True:

        ret, frame = cam.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)

        frame_count += 1

        inference_start = time.perf_counter()

        results = model.predict(
            source=frame,
            imgsz=IMAGE_SIZE,
            conf=CONFIDENCE,
            device=DEVICE,
            verbose=False
        )
        inference_end = time.perf_counter()

        result = results[0]

        inference_time = (
            inference_end - inference_start
        ) * 1000
        annotated_frame = result.plot()

        boxes = result.boxes

        masks = result.masks

        object_count = len(boxes) if boxes is not None else 0

        class_counter = Counter()

        if boxes is not None and masks is not None:

            boxes_xyxy = boxes.xyxy.cpu().numpy()

            class_ids = boxes.cls.cpu().numpy().astype(int)

            confidences = boxes.conf.cpu().numpy()

            mask_data = masks.data.cpu().numpy()

            for index, box in enumerate(boxes_xyxy):

                x1, y1, x2, y2 = map(int, box)

                class_id = int(class_ids[index])

                confidence = float(confidences[index])

                class_name = model.names[class_id]

                class_counter[class_name] += 1

                mask = mask_data[index]
                resized_mask = cv2.resize(
                    mask,
                    (frame_width, frame_height),
                    interpolation=cv2.INTER_NEAREST
                )
                binary_mask = (
                    resized_mask > 0.5
                ).astype(np.uint8)

                mask_area = int(
                    np.count_nonzero(binary_mask)
                )
                contours, hierarchy = cv2.findContours(
                    binary_mask,
                    cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE
                )
                contour_area = sum(
                    cv2.contourArea(contour)
                    for contour in contours
                )
                cv2.drawContours(
                    annotated_frame,
                    contours,
                    -1,
                    (0, 255, 0),
                    2
                )
                label = (
                    f"{class_name} "
                    f"{confidence:.2f} "
                    f"Area:{mask_area}"
                )

                label_y = max(y1 - 10, 20)

                cv2.putText(
                    annotated_frame,
                    label,
                    (x1, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    2
                )

                csv_writer.writerow({

                    "timestamp": datetime.now().isoformat(
                        timespec="milliseconds"
                    ),

                    "frame_number": frame_count,

                    "object_index": index,

                    "class_id": class_id,

                    "class_name": class_name,

                    "confidence": round(confidence, 4),

                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,

                    "mask_area_pixels": mask_area,

                    "contour_area_pixels": round(
                        contour_area, 2
                    ),

                    "inference_time_ms": round(
                        inference_time, 2
                    ),

                    "fps": round(fps, 2)

                })

        current_time = time.perf_counter()

        elapsed_time = current_time - prev_time

        current_fps = (
            1 / elapsed_time
            if elapsed_time > 0
            else 0
        )
        fps = (
            current_fps
            if fps == 0
            else 0.9 * fps + 0.1 * current_fps
        )

        prev_time = current_time

        cv2.putText(
            annotated_frame,
            f"FPS: {fps:.2f}",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2
        )

        cv2.putText(
            annotated_frame,
            f"Inference: {inference_time:.1f} ms",
            (20, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2
        )

        cv2.putText(
            annotated_frame,
            f"Objects: {object_count}",
            (20, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 0),
            2
        )
        text_y = 125

        for class_name, count in class_counter.most_common(5):

            cv2.putText(
                annotated_frame,
                f"{class_name}: {count}",
                (20, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 200, 0),
                2
            )

            text_y += 25

        video_writer.write(annotated_frame)

        cv2.imshow(
            "YOLOv8 Instance Segmentation",
            annotated_frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        if frame_count % 30 == 0:
            csv_file.flush()

finally:
    cam.release()

    video_writer.release()

    csv_file.close()

    cv2.destroyAllWindows()

    print("\nProcessing Finished!")

    print("Total Frames:", frame_count)

    print("Video Saved:", video_path)

    print("CSV Saved:", csv_path)
