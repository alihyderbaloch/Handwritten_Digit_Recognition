
# Handwritten Digit Recognition Using CNN

A Deep Learning project that recognizes handwritten digits (0–9) using a Convolutional Neural Network (CNN).

## Project Overview

This project uses TensorFlow and Keras to train a CNN on the MNIST dataset. Users can upload handwritten digit images through a Streamlit web application and receive a predicted digit with its confidence score.

## Dataset

- Dataset: MNIST
- Training images: 60,000
- Testing images: 10,000
- Image dimensions: 28 × 28 pixels
- Image type: Grayscale
- Classes: Digits 0–9

## CNN Architecture

| Layer | Configuration | Output Shape |
|---|---|---|
| Input | 28 × 28 × 1 | 28 × 28 × 1 |
| Conv2D | 32 filters, 3 × 3, ReLU | 28 × 28 × 32 |
| MaxPooling | 2 × 2 | 14 × 14 × 32 |
| Conv2D | 64 filters, 3 × 3, ReLU | 14 × 14 × 64 |
| MaxPooling | 2 × 2 | 7 × 7 × 64 |
| Flatten | - | 3136 |
| Dense | 128 neurons, ReLU | 128 |
| Dropout | 0.3 | 128 |
| Output | 10 neurons, Softmax | 10 |

Total trainable parameters: 421,642.

## Training Configuration

- Optimizer: Adam
- Loss function: Sparse Categorical Crossentropy
- Epochs: 5
- Batch size: 128
- Validation split: 10%

## Model Performance

Test results on 10,000 unseen MNIST images:

| Metric | Result |
|---|---:|
| Test Accuracy | 98.96% |
| Test Loss | 0.0280 |
| Macro Precision | 0.99 |
| Macro Recall | 0.99 |
| Macro F1-score | 0.99 |

## Application Features

- Upload handwritten digit images.
- Preview original and processed images.
- Automatic grayscale conversion.
- Contrast enhancement and thresholding.
- Notebook line removal attempt.
- Digit cropping and centering.
- Predict digits from 0 to 9.
- Display prediction confidence.

## Technologies Used

- Python 3.11
- TensorFlow / Keras
- NumPy
- Matplotlib
- Scikit-learn
- OpenCV
- Streamlit
- Pillow

## Installation

Clone the repository:

```bash
git clone https://github.com/alihyderbaloch/Handwritten_Digit_Recognition.git
```

Move into the project directory:

```bash
cd Handwritten_Digit_Recognition
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Project

Train the CNN:

```bash
python train.py
```

Evaluate the model:

```bash
python evaluate.py
```

Launch the web application:

```bash
streamlit run app.py
```

## Project Structure

```text
Handwritten_Digit_Recognition/
│
├── app.py
├── model.py
├── train.py
├── evaluate.py
├── digit_model.keras
├── requirements.txt
├── README.md
└── .gitignore
```

## Real-World Applications

- Bank cheque digit recognition.
- Postal code recognition.
- Form digitization.
- Automated data entry.
- Document processing.

## Limitations

The model is trained on MNIST, so real-world images may differ in handwriting style, lighting, background, and image quality. The preprocessing pipeline attempts to reduce these differences, but recognition is not guaranteed for every uploaded image.

## Author

Ali Hyder

GitHub: https://github.com/alihyderbaloch
