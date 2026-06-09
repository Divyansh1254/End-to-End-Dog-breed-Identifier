# 🐶 End-to-End Dog Breed Identification

A deep learning project that identifies dog breeds from images using TensorFlow 2.x and Transfer Learning with MobileNetV2 via TensorFlow Hub. Built and trained on Google Colab with GPU acceleration.

---

## 📌 Problem Statement

Given an image of a dog, classify it into one of **120 dog breeds**. This is a multi-class image classification problem based on the [Kaggle Dog Breed Identification dataset](https://www.kaggle.com/c/dog-breed-identification).

---

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| TensorFlow 2.x | Deep learning framework |
| TensorFlow Hub | Pre-trained MobileNetV2 model |
| Keras | Model building & training API |
| Google Colab | Cloud GPU training environment |
| Google Drive | Dataset storage & model saving |
| Pandas / NumPy | Data handling |
| Matplotlib | Visualization |
| Scikit-learn | Train/validation split |

---

## 📂 Project Structure

```
end-to-end-dog-breed-identification/
│
├── end-to-end-dog-breed-Identification.ipynb   # Main notebook
├── README.md
│
└── Data/ (on Google Drive)
    ├── labels.csv          # Image IDs and breed labels
    ├── train/              # Training images (.jpg)
    ├── test/               # Test images (.jpg)
    ├── dogs/               # Custom images for prediction
    ├── models/             # Saved model files (.h5)
    └── logs/               # TensorBoard training logs
```

---

## 🔄 Workflow

### 1. Data Preparation
- Loaded labels from `labels.csv` containing image IDs and corresponding breed names
- Constructed full image file paths from IDs
- One-hot encoded the 120 breed labels into boolean arrays

### 2. Data Pipeline
- Defined a preprocessing function to read, decode, normalize, and resize images to **224×224** (MobileNetV2 input size)
- Built a `tf.data.Dataset` pipeline with batching (batch size = 32) and shuffling for training

### 3. Model Architecture
- Used **Transfer Learning** with `MobileNetV2` (pretrained on ImageNet) from TensorFlow Hub as the feature extractor
- Added a `Dense(120, activation='softmax')` output layer for 120-class classification
- Compiled with `CategoricalCrossentropy` loss and the `Adam` optimizer

### 4. Training
- Trained first on a **1,000-image subset** for rapid experimentation
- Retrained on the **full dataset (~10,000+ images)** for the final model
- Used `EarlyStopping` (patience=3) and `TensorBoard` callbacks
- Monitored training with TensorBoard

### 5. Evaluation & Prediction
- Evaluated model accuracy on a validation split
- Visualized predictions with color-coded titles (green = correct, red = incorrect)
- Plotted top-10 prediction confidence bar charts per sample
- Generated predictions on the Kaggle test set and exported a submission CSV

### 6. Custom Image Prediction
- Ran inference on custom dog photos from Google Drive to test real-world performance

---

## 📊 Results

- Model trained on full dataset using MobileNetV2 + Adam optimizer
- Predictions exported as `full_submission_1_mobilienetV2_adam.csv` for Kaggle submission
- Model saved as `.h5` files for reuse and deployment

---

## 🚀 Getting Started

### Prerequisites
- Python 3.x
- TensorFlow 2.x
- TensorFlow Hub
- Google Colab (recommended for GPU)

### Run the Notebook

1. Clone this repository
2. Upload the notebook to Google Colab
3. Mount your Google Drive and set up the dataset directory structure as shown above
4. Download the dataset from [Kaggle](https://www.kaggle.com/c/dog-breed-identification) and place it in `drive/My Drive/Data/`
5. Run all cells in order

```bash
pip install tensorflow tensorflow-hub
```

---

## 📸 Sample Predictions

The model outputs:
- **Predicted breed label** with confidence percentage
- **Color-coded title**: 🟢 green for correct, 🔴 red for incorrect
- **Top-10 confidence bar chart** for each prediction

---

## 📚 Dataset

- **Source**: [Kaggle - Dog Breed Identification](https://www.kaggle.com/c/dog-breed-identification)
- **Training images**: ~10,000+
- **Breeds**: 120 unique dog breeds
- **Format**: JPEG images + CSV labels

---

## 🙏 Acknowledgements

- [TensorFlow Hub](https://tfhub.dev/) for the MobileNetV2 model
- [Kaggle](https://www.kaggle.com/) for the dataset
- Inspired by the Zero to Mastery TensorFlow course
