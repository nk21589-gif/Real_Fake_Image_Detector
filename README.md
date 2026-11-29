Real vs. AI-Generated Image Detector
A lightweight PyTorch Convolutional Neural Network (CNN) and interactive Streamlit web application built to classify images as REAL or AI-GENERATED (FAKE).
Features
Custom 3-Layer CNN (`train.py`): Trained on `32x32` RGB images with Batch Normalization, ReLU activations, MaxPooling, Dropout regularization, and vectorized random Gaussian blur augmentation to improve robustness against smoothed or blurry AI images.
Interactive Scanner UI (`app.py`):
Animated Scan Sweep: Visual scanner animation across uploaded images (with a Fast Scan toggle to skip animations for instant results).
Decision Threshold Slider: Dynamically adjust the `P(REAL)` classification cutoff between `0.10` and `0.90`.
Blur Detection & Safeguard: Estimates image sharpness using Laplacian variance, applies a light unsharp mask to blurry uploads, and flags borderline blurry predictions.
Resolution & Compression Warnings: Detects low-resolution images, extreme aspect ratios, and lossy JPEG/WEBP compression artifacts that can impact `32x32` classification.
Multi-Crop / Patch Consistency Check: Evaluates the full image alongside center and corner crops in a single batched forward pass to verify spatial prediction consistency.
---
Project Structure
```text
├── data/
│   ├── train/
│   │   ├── FAKE/       # Training AI-generated images
│   │   └── REAL/       # Training real images
│   └── test/
│       ├── FAKE/       # Validation/test AI-generated images
│       └── REAL/       # Validation/test real images
├── train.py            # CNN architecture definition and training script
├── app.py              # Streamlit web application for image scanning
├── model.pth           # Saved model weights (generated after running train.py)
└── README.md
```
---
Installation
Clone or download the project directory.
Create and activate a virtual environment (recommended):
```bash
   python -m venv venv
   source venv/bin/activate        # On Linux/macOS
   venv\Scripts\activate           # On Windows
   ```
Install required dependencies:
```bash
   pip install torch numpy pillow streamlit
   ```
---
Usage
1. Prepare the Dataset
Place your training and testing images into the `data/train/FAKE`, `data/train/REAL`, `data/test/FAKE`, and `data/test/REAL` directories.
2. Train the Model
Run `train.py` to train the CNN and save the weights to `model.pth`:
```bash
python train.py
```
Default Hyperparameters (`train.py`):
Input Size: `32 x 32` RGB (normalized to `[-1, 1]`)
Epochs: `10`
Batch Size: `256`
Learning Rate: `0.002` (Adam optimizer with `BCEWithLogitsLoss`)
Augmentations: Random horizontal flip (`p = 0.5`) and vectorized Gaussian blur (`p = 0.35`)
3. Launch the Web App
Once `model.pth` is generated, start the Streamlit interface:
```bash
streamlit run app.py
```
Open the local URL displayed in your terminal (typically `http://localhost:8501`), upload an image (`JPG`, `JPEG`, `PNG`, `GIF`, or `WEBP`), and click Scan Image.
---
Limitations
32x32 Downsampling: Because inputs are resized to `32x32` pixels before inference, high-frequency generative artifacts present only in high-resolution images may be lost.
Animated GIFs: Only the first frame of an uploaded GIF is analyzed.
