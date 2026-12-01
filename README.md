# Real-Time Deepfake Video Detection Using Temporal Inconsistencies

A deep learning and computer vision project for detecting manipulated images and real-time deepfake video frames using a fine-tuned **EfficientNet-B0** Convolutional Neural Network (CNN), face detection with **MTCNN** (with full-frame fallback), probability calibration, threshold optimization, and a **Flask** web/webcam interface.

## Overview
Deepfake videos often introduce subtle visual artifacts, unnatural motion transitions, and frame-to-frame temporal inconsistencies. This system extracts facial regions across frames, evaluates predictions with temporal smoothing and calibrated probabilities, and classifies inputs as **Real** or **Fake** with confidence scores.

## Datasets & Storage Note

Raw datasets and large trained weight files are excluded from this repository due to GitHub file size limits and dataset licensing terms. Both benchmark datasets can be obtained directly from their official repositories:

* **FaceForensics++** — [Official Repository & Access Instructions](https://github.com/ondyari/faceforensics)  
  *Access:* Submit the dataset request form linked in the official repository to receive the download script and terms of use.
* **Celeb-DF (v2)** — [Official Repository & Access Instructions](https://github.com/yuezunli/celeb-deepfakeforensics)  
  *Access:* Complete the request form on the official repository page to receive the dataset download link.

### Local Directory Setup
Once downloaded, place the raw videos locally and run the preprocessing pipeline (`00-video_to_image.py`, `01-crop_faces.py`, and `02-fake_real_dataset.py`) to extract and balance facial frames. All training, calibration, evaluation code, training curves (`training_curves.png`), sample detection outputs (`outputs/`), and the full project report (`cp1.pdf`) are included in this repository.

## Results & Evaluation
Evaluated across validation testing (including a 1,600-image batch validation set) with probability calibration and threshold tuning (optimal threshold around `0.0201`):
- **Validation Accuracy:** ~84.69%
- **AUC-ROC Score:** ~0.9471
- **Best F1-Score:** ~0.8549

![Training Curves](training_curves.png)

## Key Pipeline Files
- `00-video_to_image.py` & `01-crop_faces.py`: Frame extraction and face cropping
- `02-fake_real_dataset.py`: Dataset preparation
- `03-train_model.py` & `fine_tune_balanced_v2.py`: CNN training and fine-tuning
- `calibrate_probs.py` & `find_and_write_best_threshold.py`: Probability calibration and threshold optimization
- `evaluate_model.py`: Model evaluation
- `detect_image.py`, `detect_video.py`, `detect_realtime.py`: Image, video, and webcam inference
- `app.py`: Flask web application
- `cp1.pdf`: Full VTU Major Project report (architecture, test cases, and error analysis)
```[cite: 1, 2, 3, 4, 5, 10, 22, 31, 32, 33]
