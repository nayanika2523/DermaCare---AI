# DermaCare AI - Detailed Documentation

## 1) Project Overview

This project is an end-to-end skin image analysis system that combines:

- **Classical computer vision workflow** for skin disease image classification (TensorFlow/Keras)
- **Multiple deep learning model experiments** (Baseline CNN, VGG19, ResNet50, ConvNeXt Tiny, ViT)
- **Two user-facing apps**:
  - `streamlit_app.py` for straightforward local inference
  - `flask_app/app.py` for a richer web UI with optional OpenAI-powered personalized skincare guidance
- **EDA utilities** for dataset inspection and class distribution analysis

The project is designed primarily for **research/educational experimentation**, not medical diagnosis.

---

## 2) Core Objectives

1. Train and compare multiple image classification models on a skin-image dataset.
2. Save trained checkpoints and evaluation artifacts for reproducibility.
3. Provide an easy interface where users can upload an image and get:
   - predicted class
   - confidence score
   - full class probabilities
4. Extend outputs with non-clinical skincare suggestions using a multimodal LLM (OpenAI) plus profile metadata (age, gender).

---

## 3) Project Structure

Key files and folders:

- `train_models.py`  
  Full training and evaluation pipeline for five models.

- `streamlit_app.py`  
  Lightweight interactive app for ResNet50 inference.

- `flask_app/app.py`  
  Flask app with:
  - local ResNet50 classification
  - optional OpenAI image + profile analysis
  - HTML templates for landing and prediction UI

- `flask_app/templates/`  
  Frontend templates (`landing.html`, `app.html`, `base.html`).

- `eda_script.py`  
  Exploratory data analysis script.

- `eda/`  
  EDA outputs (`class_counts.csv`, plots).

- `results/`  
  Evaluation artifacts and reports:
  - `*_classification_report.txt`
  - confusion matrices
  - training history plots
  - model comparison plot
  - checkpoints under `results/checkpoints/`

- `requirements.txt`  
  Python dependencies.

- `dataset/IMG_CLASSES/` (expected, not committed in listed files)  
  Dataset root. Each class should be a subfolder.

---

## 4) Data Assumptions and Input Format

The training and inference code assumes:

- Dataset directory: `dataset/IMG_CLASSES`
- Folder-per-class layout:
  - `dataset/IMG_CLASSES/class_1/...images...`
  - `dataset/IMG_CLASSES/class_2/...images...`
  - etc.
- Supported image extensions: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.gif`
- Images are resized to **224x224** for model input.

Class names are inferred from subfolder names and sorted alphabetically.

---

## 5) EDA Pipeline (`eda_script.py`)

The EDA script performs:

1. Reads class folders from `dataset/IMG_CLASSES`.
2. Collects image paths for each class.
3. Computes class counts and saves:
   - `eda/class_counts.csv`
4. Generates visualizations:
   - `eda/class_distribution_all.png`
   - `eda/image_size_distribution.png`
   - `eda/sample_images_per_class.png`

Purpose:

- identify imbalance
- understand image dimension variability
- inspect qualitative sample quality per class

---

## 6) Model Training and Evaluation (`train_models.py`)

### 6.1 Dataset Loading

- Uses `tf.keras.preprocessing.image_dataset_from_directory`.
- Configuration:
  - `BATCH_SIZE = 32`
  - `IMG_SIZE = (224, 224)`
  - `validation_split = 0.2`
  - `seed = 42`
- Datasets are cached and prefetched for faster training.

### 6.2 Class Weighting

Class weights are computed from per-class counts:

- weight for class `i` is roughly inverse to class frequency
- used to mitigate imbalance during model training

### 6.3 Models Included

1. **Baseline CNN**
   - from-scratch convolution stack
   - serves as benchmark

2. **VGG19 transfer model**
   - ImageNet weights
   - frozen backbone

3. **ResNet50 transfer model**
   - ImageNet weights
   - frozen backbone
   - this model is later used in apps by default

4. **ConvNeXt Tiny transfer model**
   - ImageNet weights
   - frozen backbone

5. **Vision Transformer (ViT-like custom implementation)**
   - patch extraction + patch encoding
   - multi-head attention blocks

### 6.4 Data Augmentation

Applied during training:

- horizontal flip
- small random rotation
- small random zoom

### 6.5 Training Callbacks

- `ModelCheckpoint` (save best model by `val_accuracy`)
- `EarlyStopping` (patience=3, restore best weights)

### 6.6 Saved Outputs

For each model:

- checkpoint: `results/checkpoints/<model_name>.keras`
- history plot: `results/<model_name>_history.png`
- confusion matrix: `results/<model_name>_confusion_matrix.png`
- classification report: `results/<model_name>_classification_report.txt`

Global comparison:

- `results/model_comparison_accuracy.png`

---

## 7) Streamlit Inference App (`streamlit_app.py`)

### Features

- Upload image and run prediction with trained ResNet50.
- Displays:
  - top predicted class
  - confidence percentage
  - full class-probability table

### Internal Flow

1. Load checkpoint from `results/checkpoints/resnet50.keras`.
2. Infer class names from dataset folders.
3. Preprocess uploaded image (`RGB -> resize 224x224 -> ResNet preprocess_input`).
4. Run model prediction and sort probabilities descending.

### Behavior on Missing Model

Shows an error if checkpoint is absent and stops execution.

---

## 8) Flask Web App (`flask_app/app.py`)

### Routes

- `/` -> landing page (`landing.html`)
- `/app` -> upload + prediction page (`app.html`)

### User Inputs

- face image file
- age (1-120 validation)
- gender (`female`, `male`, `non-binary`, `prefer_not_to_say`)

### Local ML Inference

- Uses same ResNet50 checkpoint and preprocessing strategy as Streamlit app.
- Returns:
  - top class + confidence
  - all classes with probabilities
  - base64 preview image

### OpenAI-Enhanced Skin Profile

After local prediction, the app sends to OpenAI:

- uploaded image
- age
- gender
- local predicted class

Expected structured JSON response fields:

- `skin_type`
- `confidence`
- `analysis_summary`
- `routine`
- `product_focus`
- `cautions`

The UI renders this as personalized skincare guidance with caution notes.

### Important Runtime Setting

- Flask app runs on port **3000** (not 5000), matching local port preference constraints.

---

## 9) Frontend UX Notes (Flask Templates)

The Flask UI includes:

- modern landing page describing hybrid pipeline
- upload form with data-entry validation cues
- result cards for:
  - prediction summary
  - class probability table
  - OpenAI-generated profile and routine
- explicit warning that the tool is not for clinical diagnosis

---

## 10) Dependencies (`requirements.txt`)

- `tensorflow==2.20.0`
- `numpy==1.26.4`
- `matplotlib==3.8.4`
- `seaborn==0.13.2`
- `Pillow==10.3.0`
- `scikit-learn==1.4.2`
- `streamlit`
- `flask`
- `openai`

---

## 11) Typical Workflow

1. Prepare dataset under `dataset/IMG_CLASSES`.
2. (Optional) Run EDA:
   - `python eda_script.py`
3. Train and evaluate models:
   - `python train_models.py`
4. Start an app for inference:
   - Streamlit: `streamlit run streamlit_app.py`
   - Flask: `python flask_app/app.py` (port 3000)

---

## 12) Current Strengths

- End-to-end ML lifecycle included (EDA -> training -> evaluation -> deployment).
- Multiple architecture comparisons for model benchmarking.
- Practical web interfaces for demo and user interaction.
- Hybrid AI design: deterministic local classifier + generative personalized recommendations.

---

## 13) Limitations and Risks

1. **Not a medical diagnostic tool**  
   Outputs are experimental and should not be used for treatment decisions.

2. **Dataset dependence**  
   Performance depends heavily on dataset quality, balance, and labeling.

3. **Generalization risk**  
   Real-world images may differ from training distribution (lighting, skin tones, camera quality, occlusions).

4. **OpenAI reliability/format risk**  
   LLM output parsing can fail if response format deviates from strict JSON.

5. **Security concern**  
   API credentials should not be hardcoded in source files; use environment variables or a secret manager.

---

## 14) Recommended Next Improvements

1. Replace hardcoded OpenAI key with `OPENAI_API_KEY` from environment variables.
2. Add automated tests for:
   - image preprocessing
   - inference pipeline
   - JSON parsing/error handling
3. Add model metrics summary table (precision/recall/F1 by class) in one consolidated report.
4. Add confidence thresholding to show "uncertain" predictions explicitly.
5. Add optional Grad-CAM/attention visualization for interpretability.
6. Add Docker setup for reproducible deployment.

---

## 15) Disclaimer

This project is for educational and research usage in AI/computer vision workflows.  
It is not a substitute for professional dermatological assessment.
