# Tobacco Leaf Disease Detection System

A machine learning-based system for detecting tobacco leaf diseases using deep learning and traditional machine learning models. The system provides real-time predictions through a Streamlit web application.

## Overview

This project focuses on automated plant disease detection using image classification. It implements and compares multiple models including EfficientNetB0, MobileNetV2, a custom CNN, and a traditional machine learning ensemble.

The application allows users to upload an image of a tobacco leaf and receive predictions with confidence scores, along with disease-related information such as symptoms and severity.

## Key Highlights

- Achieved 99.18% accuracy using EfficientNetB0 (transfer learning)
- Built and compared 4 different ML/DL models
- Developed a real-time prediction web application using Streamlit
- Designed a complete ML pipeline: data preprocessing, training, evaluation, and inference
- Implemented disease information system for practical usability

## Model Comparison

![Model Comparison](assets/model_comparison.png)

| Model            | Accuracy | Type                 |
|------------------|----------|----------------------|
| EfficientNetB    | 99.18%   | Transfer Learning    |
| MobileNetV2      | 98.36%   | Transfer Learning    |
| Traditional ML   | 96.72%   | RF + SVM Ensemble    |
| CNN              | 95.08%   | Deep Learning        |

## Application Preview

![App UI](assets/app_ui.png)

## Dataset

- Source: Kaggle
- Classes:
  - Frog Eye Leaf Spot
  - Healthy Leaf
  - Powdery Mildew
  - Tobacco Mosaic Virus

## Challenges Faced

- Limited dataset size (~800 images)
- Overfitting in deep learning models
- Model generalization issues
- Training time optimization

## Solutions Implemented

- Data augmentation (rotation, flipping, zoom)
- Transfer learning using pre-trained models
- Regularization techniques (dropout, batch normalization)
- Model comparison to select best-performing architecture

## Project Structure

tobacco-disease-detection/
├── app/
├── training/
├── models/
├── evaluation/
├── data/
├── requirements.txt
├── retrain_all_models.py
├── setup_and_train.py

## Installation

Clone the repository:

git clone https://github.com/your-username/tobacco-disease-detection.git  
cd tobacco-disease-detection  

Create virtual environment:

py -3.10 -m venv venv  
venv\Scripts\activate  

Install dependencies:

pip install --upgrade pip  
pip install -r requirements.txt  

## Run the Application

streamlit run app/streamlit_app.py  

Open in browser:

http://localhost:8501  

## Usage

- Select model  
- Upload tobacco leaf image  
- View prediction and confidence  
- Read disease information  

## Key Learnings

- Transfer learning using EfficientNet and MobileNet  
- CNN architecture design and training  
- Model evaluation and comparison  
- Handling small datasets in ML projects  
- Building end-to-end ML systems  

## Future Improvements

- Cloud deployment (AWS / GCP)  
- Mobile application integration  
- Larger dataset for better generalization  
- Real-time field usage integration  

## Author

Developed as part of a team project. Independently handled model development, training, and system integration.