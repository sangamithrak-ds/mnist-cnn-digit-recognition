# MNIST CNN Digit Recognition

**Live Demo:** [Try the Handwritten Digit Recognition App](https://mnist-cnn-digit-recognition-cpdwmurhvfqkphapprxofme.streamlit.app/)

A Convolutional Neural Network (CNN) application that recognizes handwritten digits from 0 to 9 using TensorFlow and Streamlit.

## Project Overview

This project uses a Convolutional Neural Network (CNN) to recognize handwritten digits from 0 to 9 using the MNIST dataset.

The model is built using TensorFlow and Keras and deployed through a Streamlit web application that allows users to upload handwritten digit images and receive predictions.

## Objectives

- Build a CNN model for handwritten digit classification.
- Preprocess and normalize image data.
- Train and evaluate the deep learning model.
- Deploy the trained model using Streamlit.
- Predict handwritten digits from uploaded images.

## Dataset

The project uses the MNIST dataset.

- Training images: 60,000
- Testing images: 10,000
- Image dimensions: 28 × 28 pixels
- Image type: Grayscale
- Classes: Digits 0–9

## Model Architecture

The CNN model consists of:

1. Convolutional Layer (32 filters, 3 × 3 kernel)
2. Max Pooling Layer (2 × 2)
3. Flatten Layer
4. Dense Layer (128 neurons)
5. Output Layer (10 neurons with Softmax activation)

## Model Performance

| Metric | Result |
|---|---:|
| Training Accuracy | 99.30% |
| Validation Accuracy | 98.52% |
| Test Accuracy | 98.50% |
| Test Loss | 0.0514 |

## Technologies Used

- Python
- TensorFlow
- Keras
- NumPy
- Matplotlib
- Pandas
- Streamlit
- Pillow
- Google Colab

## Project Structure

```text
mnist_cnn_project/
│
├── app.py
├── mnist_cnn_model.keras
├── MNIST_CNN.ipynb
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/sangamithrak-ds/mnist-cnn-digit-recognition.git
```

### 2. Navigate to the project folder

```bash
cd mnist-cnn-digit-recognition
```

### 3. Create a virtual environment

```bash
python3.12 -m venv venv
```

### 4. Activate the environment

```bash
source venv/bin/activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Streamlit application

```bash
streamlit run app.py
```

## Application Features

- Upload handwritten digit images.
- Predict digits from 0 to 9.
- Display prediction confidence.
- Visualize prediction probabilities for all ten digits.
- View model information.

## Future Improvements

- Improve image preprocessing.
- Add a handwritten digit drawing canvas.
- Add more image preprocessing techniques.
- Improve prediction performance on different handwriting styles.

## Author

**Sangamithra K**

Integrated MSc Data Science Student

GitHub: [sangamithrak-ds](https://github.com/sangamithrak-ds)
