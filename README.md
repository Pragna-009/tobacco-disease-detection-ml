# Tobacco Leaf Disease Detection System

A machine learning-based system for detecting tobacco leaf diseases using deep learning and traditional ML models, with real-time predictions served through a Streamlit web application.

---

## Overview

This project automates plant disease detection through image classification. It implements and compares four models EfficientNetB0, MobileNetV2, a custom CNN, and a traditional ML ensemble covering the full ML pipeline from data preprocessing and training to evaluation and inference.

---

## Key Highlights

- **99.18% accuracy** achieved using EfficientNetB0 (transfer learning)
- Built and benchmarked **4 ML/DL models**
- Real-time prediction web app built with **Streamlit**
- End-to-end ML pipeline: preprocessing training evaluation inference
- Integrated **disease information system** with symptoms and severity details

---

## Model Comparison

| Model | Accuracy | Type |
|----------------|----------|---------------------|
| EfficientNetB0 | 99.18% | Transfer Learning |
| MobileNetV2 | 98.36% | Transfer Learning |
| Traditional ML | 96.72% | RF + SVM Ensemble |
| Custom CNN | 95.08% | Deep Learning |

![Model Comparison](assets/model_comparison.png)

---

## Application Preview

![App UI](assets/app_ui.png)

---

## Dataset

- **Source:** Kaggle
- **Classes:**
- Frog Eye Leaf Spot
- Healthy Leaf
- Powdery Mildew
- Tobacco Mosaic Virus

---

## Demo

### Full Demo (Includes Model Comparison)

> GitHub does not support inline video playback for `.mp4` files directly in markdown.
> Click the link below to download and watch the full demo:

[Watch Full Demo](https://github.com/Pragna-009/tobacco-disease-detection-ml/blob/main/assets/full_demo.mp4)

---

## Project Structure

```
tobacco-disease-detection-ml/
│
├── app/                            # Streamlit application
│   ├── streamlit_app.py            # Main UI
│   └── inference.py                # Prediction logic
│
├── training/                       # Model training scripts
│   ├── train_efficientnet.py
│   ├── train_mobilenet.py
│   ├── train_cnn.py
│   └── train_traditional_ml.py
│
├── models/                         # Saved trained models (not pushed if large)
│   ├── efficientnet/
│   ├── mobilenet/
│   ├── cnn/
│   └── traditional_ml/
│
├── evaluation/                     # Model evaluation results
│   ├── confusion_matrices/
│   └── metrics/
│
├── assets/                         # Images and videos for README
│   ├── app_ui.png
│   ├── model_comparison.png
│   ├── demo.mp4
│   └── full_demo.mp4
│
├── data/                           # Dataset (not uploaded to GitHub)
│
├── notebooks/                      # Optional experiments
│   └── experiments.ipynb
│
├── requirements.txt                # Dependencies
├── retrain_all_models.py           # Train all models
├── setup_and_train.py              # Setup and guided training
├── .gitignore
└── README.md
```

---

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/tobacco-disease-detection.git
cd tobacco-disease-detection
```

### 2. Create a Virtual Environment

```bash
py -3.10 -m venv venv
venv\Scripts\activate # Windows
# source venv/bin/activate # macOS/Linux
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Run the Application

```bash
streamlit run app/streamlit_app.py
```

Then open your browser at: [http://localhost:8501](http://localhost:8501)

---

## Usage

1. Select a model from the dropdown
2. Upload a tobacco leaf image
3. View the predicted class and confidence score
4. Read detailed disease information (symptoms, severity)

---

## Challenges & Solutions

| Challenge | Solution |
|---|---|
| Limited dataset (~800 images) | Data augmentation (rotation, flipping, zoom) |
| Overfitting in deep learning models | Dropout and batch normalization |
| Model generalization | Transfer learning with pre-trained weights |
| Training time | Model comparison to select the best architecture early |

---

## Key Learnings

- Transfer learning with EfficientNet and MobileNet
- CNN architecture design and training from scratch
- Model evaluation, comparison, and selection
- Handling small datasets effectively
- Building end-to-end ML systems with a user-facing interface

---

## Model Insights

Despite achieving high accuracy, the model shows signs of overfitting due to the limited dataset size (~800 images). Transfer learning with EfficientNetB0 significantly improved generalization, but robust real-world performance will require larger, more diverse datasets and cross-domain validation across different environments and camera conditions.

---

## Future Improvements

### General
- Cloud deployment (AWS / GCP)
- Mobile application integration
- Larger, more diverse dataset for better generalization
- Real-time field usage integration

### Engineering Roadmap
| Priority | Task | Details |
|----------|------|---------|
| High | REST API | Expose model predictions via a FastAPI/Flask endpoint |
| High | Docker | Containerize app and model for reproducible deployment |
| Medium | Mobile Optimization | Quantize and export model for on-device inference (TFLite / ONNX) |
| Low | Dataset Expansion | Collect diverse field images to improve cross-domain generalization |

---

## My Contribution

- Designed and implemented all ML models (EfficientNetB0, MobileNetV2, CNN, RF+SVM Ensemble)
- Handled data preprocessing and augmentation pipeline
- Built and deployed the Streamlit web application
- Performed model evaluation, comparison, and documentation

---

## Author

Developed as part of a team project. Independently responsible for model development, training, and system integration.
