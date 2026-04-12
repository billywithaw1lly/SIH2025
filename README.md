# Gun Detection System — SIH 2025

A real-time **firearm detection system** built for **Smart India Hackathon 2025**, powered by YOLOv8. The system processes video feeds and automatically detects the presence of guns/firearms using custom-trained deep learning models.

---

## Problem Statement

Unauthorized firearms in public spaces pose a serious security threat. Manual CCTV monitoring is infeasible at scale. This project aims to automate weapon detection from video footage using computer vision, enabling faster threat response.

---

## How It Works

1. A video file (or live camera feed) is fed into the detection pipeline.
2. YOLOv8 runs inference on each frame to detect objects.
3. A custom-trained model (`gun_detection.pt` / `gun_dtct_best.pt`) identifies firearms with bounding boxes and confidence scores.
4. The annotated output is saved as a processed video (`out.mp4`).

---

## Repository Structure

```
SIH2025/
│
├── video.py                     # Main script for gun detection on video
├── video_object_detection.py    # General object detection pipeline
│
├── gun_detection.pt             # Custom YOLOv8 model (gun detection)
├── gun_dtct_best.pt             # Best-performing custom model weights
├── yolov8n.pt                   # YOLOv8 nano base model
│
├── your_video.mp4               # Sample input video
├── out.mp4                      # Sample output with detections overlaid
│
└── .txt                         # Dependencies / requirements
```

---

## Getting Started

### Prerequisites

- Python 3.8+
- pip

### Installation

```bash
# Clone the repository
git clone https://github.com/billywithaw1lly/SIH2025.git
cd SIH2025

# Install dependencies
pip install ultralytics opencv-python
```

> If a `requirements.txt` or `.txt` file is present, you can also run:
> ```bash
> pip install -r .txt
> ```

### Running Gun Detection on a Video

```bash
python video.py
```

By default, this will run inference on `your_video.mp4` and save the output to `out.mp4`.

To use a different video, edit the input path in `video.py`:

```python
# Inside video.py — change this line
source = "your_video.mp4"   # Replace with your video path
```

### Running General Object Detection

```bash
python video_object_detection.py
```

---

## 🤖 Models

| Model File | Description |
|---|---|
| `gun_detection.pt` | Custom-trained YOLOv8 model for firearm detection |
| `gun_dtct_best.pt` | Best checkpoint from training (highest mAP) |
| `yolov8n.pt` | YOLOv8 Nano — lightweight base model |

The custom models were fine-tuned on a gun/firearm dataset on top of YOLOv8's architecture for improved accuracy in security surveillance scenarios.

---

## Tech Stack

| Technology | Purpose |
|---|---|
| [YOLOv8 (Ultralytics)](https://github.com/ultralytics/ultralytics) | Object detection framework |
| OpenCV | Video I/O and frame processing |
| Python | Core scripting language |
| PyTorch | Deep learning backend |

---

## Output

The processed video (`out.mp4`) contains:
- **Bounding boxes** drawn around detected firearms
- **Class labels** (e.g., `gun`) with confidence scores
- Frame-by-frame real-time annotations

---

## Disclaimer

This project is developed strictly for **academic and public safety research purposes** as part of Smart India Hackathon 2025. It is not intended for any unlawful use. All model training data was sourced from publicly available datasets.

---

## Author

**billywithaw1lly**
Built for Smart India Hackathon 2025 🇮🇳

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).
