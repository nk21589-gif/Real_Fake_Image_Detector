# REAL OR AI-GENERATED?
### AI-Powered Image Authenticity Detection

**An intelligent image classification prototype that helps users assess whether an image is real or AI-generated.**

## Project Overview

REAL OR AI-GENERATED? is a deep-learning-based image classification application designed to distinguish between authentic photographs and AI-generated images.

With the rapid development of generative AI, synthetic images are becoming increasingly realistic. Identifying whether an image is genuine or artificially generated is becoming a growing challenge.

Our project explores how deep learning and computer vision can help address this challenge through automated image classification.

Users can upload an image and receive a prediction with a corresponding model confidence score.

## Problem Statement

AI-generated images are increasingly difficult to distinguish from real photographs.

This creates challenges involving:

- Digital misinformation and misleading visual content.
- Verification of images shared on social media.
- Trust and authenticity of online information.
- Manual identification of synthetic images.

Our objective is to develop an accessible AI-powered application that provides an initial assessment of image authenticity.

## Our Solution

We developed a binary image classification application using a custom Convolutional Neural Network (CNN).

The application:

1. Accepts JPG, JPEG, and PNG images.
2. Converts uploaded images into RGB format.
3. Resizes images to 32 × 32 pixels.
4. Normalizes pixel values.
5. Processes images through a trained CNN.
6. Predicts REAL or AI-GENERATED.
7. Displays the prediction and confidence percentage.

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python |
| Deep Learning | PyTorch |
| Model | CNN |
| Image Processing | Pillow |
| Numerical Processing | NumPy |
| Frontend | Streamlit |
| Optimizer | Adam |
| Model Artifact | model.pth |

## Dataset

The project uses a dataset reported to contain approximately 120,000 images, organized into two classification categories:

- FAKE: AI-generated images.
- REAL: Authentic photographs.

The dataset is organized into separate training and testing directories.

### Dataset Structure

    data/
    ├── train/
    │   ├── FAKE/
    │   └── REAL/
    │
    └── test/
        ├── FAKE/
        └── REAL/

Dataset details:

| Attribute | Information |
|---|---|
| Reported dataset size | 120,000 images |
| Classification type | Binary |
| Class 1 | FAKE |
| Class 2 | REAL |
| Training split | data/train |
| Testing split | data/test |
| Dataset source | Not yet documented |

Note: Exact class distribution, actual loaded image count, dataset provenance, and licensing details have not yet been independently verified.

## Deep Learning Model

We implemented a custom Convolutional Neural Network using PyTorch.

The model is trained from scratch.

### Architecture

**Feature extraction layers**

- Conv2D: 3 → 32 channels
- Batch Normalization
- ReLU activation
- Max Pooling

- Conv2D: 32 → 64 channels
- Batch Normalization
- ReLU activation
- Max Pooling

- Conv2D: 64 → 128 channels
- Batch Normalization
- ReLU activation
- Max Pooling

**Classification layers**

- Flatten
- Fully Connected: 2048 → 128
- ReLU activation
- Dropout: 0.5
- Output: 128 → 1

The final output is a single logit converted into a probability using sigmoid.

## Training Configuration

| Parameter | Value |
|---|---|
| Epochs | 10 |
| Batch Size | 256 |
| Learning Rate | 0.002 |
| Optimizer | Adam |
| Loss Function | BCEWithLogitsLoss |
| Activation | ReLU |
| Regularization | Dropout 0.5 |
| Data Augmentation | Random Horizontal Flip |
| Input Resolution | 32 × 32 |

The model is evaluated using test accuracy after each training epoch.

**Current evaluation status:** Test accuracy has not yet been verified or documented.

## Image Preprocessing

Each image passes through the following pipeline:

1. Convert image to RGB.
2. Resize to 32 × 32.
3. Convert image into a NumPy array.
4. Convert array into a PyTorch tensor.
5. Rearrange dimensions from HWC to CHW.
6. Normalize pixel values to the range [-1, 1].

Normalization:

    x_normalized = (x / 255.0 - 0.5) / 0.5

## Project Structure

    project/
    │
    ├── app.py
    ├── train.py
    ├── requirements.txt
    ├── model.pth
    │
    ├── data/
    │   ├── train/
    │   │   ├── FAKE/
    │   │   └── REAL/
    │   │
    │   └── test/
    │       ├── FAKE/
    │       └── REAL/
    │
    ├── README.md

## Installation and Execution

### Prerequisites

- Python 3.10 or later.
- pip package manager.
- Required dataset.
- Sufficient RAM and disk space.

### Step 1: Clone the Repository

    git clone https://github.com/nk21589-gif/Real_Fake_Image_Detector.git

    cd real_fake_image_detector

### Step 2: Create Virtual Environment

    py -3.12 -m venv .venv

Activate on Windows:

    .\.venv\Scripts\Activate.ps1

### Step 3: Install Dependencies

    pip install -r requirements.txt

### Step 4: Prepare Dataset

Ensure the dataset follows this directory structure:

    data/train/FAKE
    data/train/REAL
    data/test/FAKE
    data/test/REAL

### Step 5: Train the Model

    python train.py

Training logs display epoch number, loss, test accuracy, and execution time.

After successful training, the model is saved as:

    model.pth

### Step 6: Run the Application

    streamlit run app.py

Open the local URL displayed in the terminal.

Default URL:

    http://localhost:8501
https://realfakeimagedetector-hhvddmu9xkbpfcednpxba7.streamlit.app/
### Step 7: Upload an Image

Upload a JPG, JPEG, or PNG image.

The application displays:

- Uploaded image preview.
- Predicted category.
- Confidence percentage.

## Model Artifact

The trained model is stored as:

    model.pth

The file contains the trained PyTorch model parameters.

The model architecture is defined in train.py.

Both the architecture and model weights are required for inference.

## Limitations

- Images are resized to 32 × 32 pixels, which limits visual detail.
- Performance depends on training data quality and diversity.
- Unseen image generators may produce different visual patterns.
- Image compression and editing may affect predictions.
- Confidence scores are not guarantees of authenticity.
- The current model is an experimental prototype, not a forensic verification system.

## Future Enhancements

- Increase image input resolution.
- Expand and diversify training datasets.
- Experiment with pretrained ResNet and EfficientNet architectures.
- Evaluate precision, recall, F1-score, and confusion matrix.
- Add explainable AI using Grad-CAM.
- Investigate image metadata and forensic signals.
- Improve robustness against compression and image transformations.

## Impact

Our objective is to make preliminary image authenticity assessment more accessible.

Potential beneficiaries include social media users, journalists, content verification teams, educational institutions, and digital media organizations.

**REAL OR AI-GENERATED? — Helping people question what they see in an AI-generated world.**
