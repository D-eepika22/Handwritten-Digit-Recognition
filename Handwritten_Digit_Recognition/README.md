# Handwritten Digit Recognition using CNN
## Project Overview
This project is a **Handwritten Digit Recognition System** developed using **Python, TensorFlow, and OpenCV**. It uses a **Convolutional Neural Network (CNN)** to recognize handwritten digits from **0 to 9**.
The model is trained on the **MNIST dataset**, which contains thousands of handwritten digit images. After training, the model can predict the digit from a custom handwritten image provided by the user.

## Objective
The main objective of this project is to build a deep learning model that can accurately identify handwritten digits. This project demonstrates the practical use of **Computer Vision** and **Deep Learning** for image classification.

## Technologies Used
Python
TensorFlow / Keras
OpenCV
NumPy

## Dataset
This project uses the **MNIST Handwritten Digit Dataset**.
### Dataset Details
Training Images: **60,000**
Testing Images: **10,000**
Image Size: **28 × 28 pixels**
Number of Classes: **10 (Digits 0–9)**
The images are grayscale and each image contains a single handwritten digit.

## Model Architecture
The CNN model consists of the following layers:
Conv2D (32 Filters, ReLU)
MaxPooling2D
Conv2D (64 Filters, ReLU)
MaxPooling2D
Flatten Layer
Dense Layer (128 Neurons, ReLU)
Dropout Layer (0.5)
Output Layer (10 Neurons, Softmax)
This architecture helps the model learn important features of handwritten digits and classify them accurately.

## Model Performance

Test Accuracy: **99%**
The trained model performs very well on unseen handwritten digit images from the MNIST test dataset.

## How to Run the Project
### Step 1: Install Required Libraries
```bash
pip install tensorflow opencv-python numpy matplotlib
```
### Step 2: Train the Model
```bash
py -3.11 train.py
```
After training, the model is automatically saved inside the **Models** folder.
### Step 3: Predict a Handwritten Digit
Place a handwritten digit image named **sample.png** inside the project folder.
Run:
```bash
py -3.11 predict_digit.py
```
Example Output:
```
Predicted Digit : 5
Confidence : 99.82%
```
## Conclusion
This project successfully recognizes handwritten digits using a Convolutional Neural Network (CNN). The model achieved approximately **99% test accuracy** on the MNIST dataset, demonstrating the effectiveness of deep learning for handwritten digit classification.

## Author
Deepika