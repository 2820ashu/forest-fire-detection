# Forest Fire & Smoke Detection using YOLOv8

An object detection model trained to identify **fire** and **smoke** in images, built with [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) and trained on Google Colab.

## Overview

This project fine-tunes a YOLOv8n (nano) model to detect early signs of forest fires — flames and smoke — from image data. The goal is a lightweight detector that could support early-warning systems for wildfire monitoring.

## Dataset

- **Source:** [Fire and Smoke Detection](https://universe.roboflow.com/amrsamy/fire-and-smoke-detection-ainbr) dataset via [Roboflow](https://roboflow.com/), version 3
- **Classes (2):** `fire`, `smoke`
- **Split:**
  | Split | Images | Instances |
  |---|---|---|
  | Train | 1,494 | – |
  | Validation | 421 | 979 (468 fire, 511 smoke) |
- **Format:** YOLOv8 (auto-converted by Roboflow)

## Model & Training

| Setting | Value |
|---|---|
| Base model | `yolov8n.pt` (pretrained, fine-tuned to 2 classes) |
| Framework | Ultralytics 8.3.148 |
| Epochs | 100 |
| Image size | 640×640 |
| Hardware | Tesla T4 GPU (Google Colab) |
| Training time | ~0.81 hours |
| Optimizer | AdamW (auto-selected), lr0 ≈ 0.00167 |

## Results

Final validation metrics (best weights):

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| **All** | 0.511 | 0.488 | 0.478 | 0.221 |
| Fire | 0.497 | 0.583 | 0.516 | 0.245 |
| Smoke | 0.524 | 0.393 | 0.441 | 0.197 |

> mAP50 is more competitive than mAP50-95, and recall on smoke is comparatively lower — likely candidates for improvement are more training epochs, data augmentation, or a larger backbone (e.g. `yolov8s`/`yolov8m`).

## Project Structure

```
forest-fire-detection/
├── forest_fire_detection_model.ipynb   # Main Colab notebook (data prep, training, validation)
├── requirements.txt                    # Python dependencies
├── .gitignore
└── README.md
```

## Setup & Usage

### 1. Clone the repo
```bash
git clone https://github.com/<your-username>/forest-fire-detection.git
cd forest-fire-detection
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Get a Roboflow API key
The dataset is pulled from Roboflow at runtime. Get a free API key from [roboflow.com](https://roboflow.com/), then either:
- Set it as an environment variable: `export ROBOFLOW_API_KEY=your_key_here`, or
- Paste it into the notebook where indicated (`YOUR_ROBOFLOW_API_KEY`)

**Never commit your API key to GitHub.**

### 4. Run the notebook
Open `forest_fire_detection_model.ipynb` in Jupyter or Google Colab and run the cells in order:
1. Install dependencies (`ultralytics`, `roboflow`)
2. Download the dataset from Roboflow
3. Train YOLOv8n for 100 epochs
4. Validate and review metrics

### 5. Run inference on your own images/video
```python
from ultralytics import YOLO

model = YOLO("path/to/best.pt")
results = model("path/to/image_or_video.mp4")
results[0].show()
```

## Future Improvements
- Train for more epochs / try `yolov8s` or `yolov8m` for higher accuracy
- Add more diverse training data (different lighting, terrain, distances)
- Deploy as a real-time video/CCTV monitoring pipeline
- Export to ONNX/TensorRT for edge deployment

## Acknowledgements
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [Roboflow](https://roboflow.com/) — dataset hosting & preprocessing
- Dataset by [amrsamy](https://universe.roboflow.com/amrsamy) on Roboflow Universe

## License
This project is released under the [MIT License](LICENSE).
