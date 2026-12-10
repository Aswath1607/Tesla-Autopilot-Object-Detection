# Tesla Autopilot Clone: Object Detection

## Project Overview
This project implements a computer vision object detection pipeline modeled after Tesla Autopilot using **YOLOv8n** trained on the **KITTI Vision Benchmark** dataset. The system detects and classifies 8 road object categories—including vehicles, pedestrians, cyclists, and trams—to improve autonomous driving safety and situational awareness.

---

## Dataset Details & Preprocessing
* **Dataset:** KITTI 2D Object Detection Dataset (`kitti-dataset` and `kitti-dataset-yolo-format`).
* **Total Samples:** 7,481 paired RGB road images (`image_2`) and normalized YOLO bounding-box annotation files.
* **Classes (8):** `Car`, `Pedestrian`, `Van`, `Cyclist`, `Truck`, `Misc`, `Tram`, `Person_sitting`.
* **Preprocessing Pipeline:**
  1. Matched sorted RGB images (`.png`) with corresponding YOLO label files (`.txt`).
  2. Split the dataset into **90% training** (`6,732` image-label pairs) and **10% validation** (`749` image-label pairs) using `train_test_split(..., test_size=0.1, shuffle=True)`.
  3. Structured files into `/kaggle/working/train` and `/kaggle/working/valid` directories and generated `kitti.yaml`.

---

## Model Selection & Training
* **Architecture:** `YOLOv8n` (Ultralytics, pretrained weights `yolov8n.pt`, 186 fused layers, 2,685,928 parameters, 6.8 GFLOPs).
* **Training Hyperparameters:**
  * `epochs=10`
  * `patience=3`
  * `mixup=0.1`
  * `imgsz=640`, `batch=16`
  * `device=0` (NVIDIA Tesla P100 GPU)

---

## Installation & How to Run
1. Upload `kitti-object-detection-yolov8n.ipynb` to **Kaggle** (or Jupyter/Colab).
2. Attach the `kitti-dataset` and `kitti-dataset-yolo-format` datasets.
3. Enable **GPU P100** and **Internet** in Session Options.
4. Install dependencies and run all cells:
   ```bash
   pip install ultralytics ray[tune]
   ```

---

## Results & Performance Metrics

Evaluated via `model.val()` across **749 validation images** (`4,151` object instances):

| Class | Images | Instances | Box Precision (P) | Recall (R) | mAP50 | mAP50-95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **all** | **749** | **4151** | **0.759** | **0.573** | **0.663** | **0.437** |
| **Car** | 667 | 2893 | 0.913 | 0.803 | 0.910 | 0.680 |
| **Pedestrian** | 178 | 501 | 0.584 | 0.504 | 0.675 | 0.361 |
| **Van** | 214 | 298 | 0.806 | 0.601 | 0.724 | 0.524 |
| **Cyclist** | 120 | 178 | 0.903 | 0.523 | 0.681 | 0.382 |
| **Truck** | 107 | 116 | 0.875 | 0.784 | 0.861 | 0.639 |
| **Misc** | 72 | 89 | 0.626 | 0.270 | 0.325 | 0.220 |
| **Tram** | 38 | 55 | 0.651 | 0.764 | 0.781 | 0.506 |
| **Person_sitting** | 10 | 21 | 0.410 | 0.333 | 0.344 | 0.184 |

* **Inference Speed:** `2.4ms` preprocess, `3.3ms` inference, `0.7ms` postprocess per image at `(1, 3, 640, 640)`.

---

## Challenges & Potential Improvements
* **Challenges Faced:**
  * **Class Imbalance:** `Car` accounts for 2,893 instances whereas `Person_sitting` has only 21 instances, leading to lower recall on underrepresented classes.
  * **Small/Occluded Objects:** Distant pedestrians and partially occluded vehicles occasionally resulted in background false negatives.
* **Potential Improvements:**
  * Train for `50–100` epochs so box and classification losses fully converge.
  * Evaluate larger architectures (`yolov8s.pt` or `yolov8m.pt`) at higher resolution (`1280px`) to boost recall on small pedestrians and cyclists.