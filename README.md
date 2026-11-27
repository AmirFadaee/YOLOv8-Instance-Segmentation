# YOLOv8 Instance Segmentation

A real-time instance segmentation project using YOLOv8n-seg and OpenCV.

## Features

- Real-time object detection and instance segmentation
- Bounding boxes and segmentation masks
- Object contour extraction
- Mask area calculation in pixels
- Object class and confidence display
- Per-class object counting
- FPS and inference time measurement
- Webcam video recording
- CSV data logging

## Technologies

- Python 3.12
- YOLOv8 (Ultralytics)
- OpenCV
- PyTorch
- NumPy
- Pandas
- Matplotlib

## Project Structure

\\\	ext
YOLOv8_Instance_Segmentation/
├── main.py
├── main.ipynb
├── test.jpg
├── requirements.txt
├── README.md
├── .gitignore
└── outputs/
    ├── videos/
    └── csv/
\\\

## Installation

Clone the repository:

\\\ash
git clone https://github.com/YOUR_USERNAME/YOLOv8_Instance_Segmentation.git
cd YOLOv8_Instance_Segmentation
\\\

Create and activate a virtual environment:

\\\ash
python -m venv .venv
.venv\\Scripts\\activate
\\\

Install CPU-only PyTorch:

\\\ash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
\\\

Install project dependencies:

\\\ash
pip install -r requirements.txt
\\\

## Run

\\\ash
python main.py
\\\

The YOLOv8 segmentation model weights are downloaded automatically when needed.

Press **Q** to stop the webcam and save the output files.

## Output

- Processed videos are saved in \outputs/videos/\.
- Object detection and segmentation data are saved in \outputs/csv/\.

## Hardware

Developed and tested using CPU inference.

## Author

Amir Fadaee
