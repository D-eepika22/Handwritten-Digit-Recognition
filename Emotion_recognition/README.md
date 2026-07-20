## Speech Emotion Recognition using Deep Learning ##

## Introduction
Speech Emotion Recognition (SER) is a Deep Learning application that automatically identifies a person's emotional state from their voice. Human speech carries not only words but also emotional information through tone, pitch, energy, rhythm, and frequency.
In this project, speech audio is converted into numerical features using Librosa, and a Deep Learning model is trained to classify the emotion into one of eight categories.

## Project Objective
The main objective of this project is to build a Deep Learning model capable of recognizing emotions from speech recordings.

The model can identify the following emotions:

 😊 Happy
 😢 Sad
 😠 Angry
 😨 Fear
 😐 Neutral
 😌 Calm
 🤢 Disgust
 😲 Surprise

Speech Emotion Recognition has applications in:
 Virtual Assistants
 Call Center Analytics
 Human Computer Interaction
 Healthcare
 Mental Health Monitoring
 Customer Feedback Analysis

## Dataset
### Dataset Used
**RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song)**
The dataset contains speech recordings spoken by different actors with different emotions.

Dataset Information
Total Audio Files : 4320
Total Features Extracted : 211
Total Emotion Classes : 8
Each audio file is processed to extract meaningful speech features before training the model.

## Feature Extraction
Raw audio cannot be directly understood by Deep Learning models. Therefore, important audio features are extracted using the **Librosa** library.
The following features are extracted:
## 1. MFCC (Mel Frequency Cepstral Coefficients)
MFCC represents the frequency characteristics of human speech and is the most widely used feature in speech recognition.
Features Extracted: **40**

## 2. Delta MFCC
Represents the rate of change of MFCC features over time.
Features Extracted: **40**

## 3. Delta-Delta MFCC
Represents the acceleration (second-order changes) in speech features.
Features Extracted: **40**

## 4. Chroma Features
Capture the distribution of energy among different pitch classes.
Features Extracted: **12**

## 5. Mel Spectrogram
Represents the sound frequencies according to human hearing perception.
Features Extracted: **64**

## 6. Spectral Contrast
Measures the difference between peaks and valleys in the frequency spectrum.
Features Extracted: **7**

## 7. Tonnetz
Captures harmonic and tonal relationships in speech.
Features Extracted: **6**

## 8. Zero Crossing Rate (ZCR)
Measures how frequently the audio signal changes from positive to negative.
Features Extracted: **1**

## 9. Root Mean Square (RMS)
Measures the loudness or energy of the speech signal.
Features Extracted: **1**

### Total Features Extracted
**211 Features**

## Deep Learning Model
The extracted features are normalized using StandardScaler and then passed into a Multi-Layer Perceptron (MLP) Neural Network.
Model Architecture

Input Layer (211 Features)
Dense Layer (256 Neurons)
Batch Normalization
Dropout Layer
Dense Layer (128 Neurons)
Batch Normalization
Dropout Layer
Dense Layer (64 Neurons)
Output Layer (8 Emotion Classes)
Output Activation Function
Softmax
Optimizer
Adam Optimizer
Loss Function
Sparse Categorical Crossentropy
Evaluation Metric
Accuracy

## Libraries Used

## Pandas
Used for reading and managing the dataset.
Responsibilities:
Reading CSV files
Managing dataset rows and columns

## NumPy
Used for numerical computations.
Responsibilities:
Array manipulation
Mathematical calculations
Reshaping data

## Librosa
Used for audio signal processing.
Responsibilities:
Loading audio files
Feature extraction
MFCC calculation
Chroma extraction
Mel Spectrogram
Tonnetz
Spectral Contrast
RMS Energy
Zero Crossing Rate

## TensorFlow / Keras
Used to build the Deep Learning model.

Responsibilities:
Creating neural network
Model training
Prediction
Saving trained model

## Scikit-Learn
Used for preprocessing.
Responsibilities:

Label Encoding
Feature Scaling
Train-Test Split

## Joblib
Used to save preprocessing objects.
Saved Files:
scaler.pkl
label_encoder.pkl
These files are later used during prediction.

## Matplotlib
Used to visualize training performance.
Generated Graphs:
Training Accuracy
Validation Accuracy
Training Loss
Validation Loss


## Project Workflow

### Step 1
Collect speech dataset.

### Step 2
Extract audio features using Librosa.

### Step 3
Store extracted features into CSV dataset.

### Step 4
Normalize features using StandardScaler.

### Step 5
Train Deep Learning Model.

### Step 6
Save trained model.

### Step 7
Load saved model.

### Step 8
Predict emotion from new speech audio.

## Model Performance
Test Accuracy
**52.43%**
The model successfully predicts emotions from unseen speech recordings.
Training and Validation graphs are included in this repository.

## How to Run
## Step 1
Install dependencies
```bash
pip install -r requirements.txt
```
## Step 2
Extract Features
```bash
python feature_extraction.py
```
## Step 3
Train Model
```bash
python train.py
```
## Step 4
Predict Emotion
```bash
python predict.py
``

## Output
Example Prediction
Predicted Emotion : Happy

## Developed By
Deepika
Machine Learning Intern
CodeAlpha Internship Project

