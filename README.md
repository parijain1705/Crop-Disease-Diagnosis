# 🌿 Crop Disease Prediction — Multi-Class CNN Classifier

> **Deep learning model for automated crop disease detection using EfficientNetB3 transfer learning.**  
> Trained on the [20k+ Multi-Class Crop Disease Images](https://www.kaggle.com/datasets/jawadali1045/20k-multi-class-crop-disease-images) dataset from Kaggle.

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Dataset](#-dataset)
- [Model Architecture](#-model-architecture)
- [Training Strategy](#-training-strategy)
- [Results](#-results)
- [Notebook Structure](#-notebook-structure)
- [How to Run on Kaggle](#-how-to-run-on-kaggle)
- [Output Files](#-output-files)
- [Dependencies](#-dependencies)
- [Future Improvements](#-future-improvements)

---

## 🔍 Overview

Crop diseases cause significant agricultural losses worldwide. Early and accurate detection is critical for timely intervention. This project builds a **multi-class image classification model** that identifies the type of crop disease from a leaf photograph.

**Key highlights:**

- Transfer learning with **EfficientNetB3** pretrained on ImageNet
- Two-phase training: frozen backbone → fine-tuned top layers
- Class imbalance handled via **class weighting**
- Rich evaluation: confusion matrix, per-class accuracy, top-3 accuracy
- Visual prediction test with confidence scores

---

## 📦 Dataset

| Property     | Details                                                                                                   |
| ------------ | --------------------------------------------------------------------------------------------------------- |
| Source       | [Kaggle — jawadali1045](https://www.kaggle.com/datasets/jawadali1045/20k-multi-class-crop-disease-images) |
| Total Images | 20,000+                                                                                                   |
| Task         | Multi-class image classification                                                                          |
| Format       | JPEG / PNG, folder-per-class structure                                                                    |
| Split        | Train / Validation (auto-detected or 85/15 split)                                                         |

The dataset contains leaf images across multiple crop types and disease categories. Each subfolder name represents a disease class label.

---

## 🧠 Model Architecture

```
Input (224 × 224 × 3)
       │
       ▼
EfficientNetB3 Backbone
  (ImageNet pretrained, ~10M params)
       │
       ▼
GlobalAveragePooling2D
       │
       ▼
BatchNormalization
       │
       ▼
Dense(512, ReLU) → Dropout(0.4)
       │
       ▼
Dense(256, ReLU) → Dropout(0.3)
       │
       ▼
Dense(N_classes, Softmax)
```

**Why EfficientNetB3?**

- Excellent accuracy-to-parameter ratio
- Strong feature extraction for plant/leaf textures
- Scales well to 224×224 input without excessive compute

---

## 🏋️ Training Strategy

### Phase 1 — Head Training (backbone frozen)

| Parameter     | Value                 |
| ------------- | --------------------- |
| Epochs        | 10 (+ early stopping) |
| Learning Rate | `1e-3`                |
| Optimizer     | Adam                  |
| Backbone      | Frozen                |

### Phase 2 — Fine-Tuning (top 50 backbone layers unfrozen)

| Parameter     | Value                   |
| ------------- | ----------------------- |
| Epochs        | 20 (+ early stopping)   |
| Learning Rate | `1e-5`                  |
| Optimizer     | Adam                    |
| Backbone      | Top 50 layers trainable |

### Data Augmentation

| Technique            | Value      |
| -------------------- | ---------- |
| Rotation             | ±30°       |
| Width / Height Shift | 20%        |
| Zoom                 | 20%        |
| Shear                | 15%        |
| Horizontal Flip      | ✅         |
| Brightness           | 0.8 – 1.2× |

### Callbacks

- `EarlyStopping` — monitors `val_accuracy`, patience = 7
- `ReduceLROnPlateau` — reduces LR by 0.3× on plateau, patience = 3
- `ModelCheckpoint` — saves best weights automatically

---

## 📊 Results

| Metric               | Expected Range |
| -------------------- | -------------- |
| Validation Accuracy  | **90 – 96%**   |
| Top-3 Accuracy       | **97 – 99%**   |
| Sample Test Accuracy | **88 – 95%**   |

> Actual values depend on hardware, random seed, and exact dataset split. Results are printed at the end of every run.

**Visualisations generated:**

| File                     | Description                                            |
| ------------------------ | ------------------------------------------------------ |
| `training_curves.png`    | Accuracy, loss, and top-3 accuracy over all epochs     |
| `confusion_matrix.png`   | Normalised per-class confusion matrix                  |
| `per_class_accuracy.png` | Horizontal bar chart of per-class recall               |
| `prediction_test.png`    | Visual grid — true vs predicted labels with confidence |

---

## 📁 Notebook Structure

| Cell | Section                          | What it does                                               |
| ---- | -------------------------------- | ---------------------------------------------------------- |
| 1    | **Setup & Imports**              | Libraries, seeds, constants                                |
| 2    | **Dataset Exploration**          | Class counts, distribution chart, sample images            |
| 3    | **Preprocessing & Augmentation** | ImageDataGenerator setup, augmented sample grid            |
| 4    | **Model Building**               | EfficientNetB3 + custom head definition                    |
| 5    | **Training**                     | Phase 1 (head) + Phase 2 (fine-tune), loss/accuracy curves |
| 6    | **Evaluation**                   | Accuracy, top-3, confusion matrix, per-class chart         |
| 7    | **Prediction Test**              | Sample images with true/predicted labels & confidence      |
| 8    | **Summary**                      | Final metrics card + saved file list                       |

---

## 🚀 How to Run on Kaggle

1. Go to [Kaggle Notebooks](https://www.kaggle.com/code) → **New Notebook**
2. Click **File → Import Notebook** → upload `crop_disease_prediction.ipynb`
3. Add the dataset:  
   **Add Data → Search** → `20k-multi-class-crop-disease-images` → Add
4. Enable GPU:  
   **Settings (right panel) → Accelerator → GPU T4 x2**
5. Click **Run All** ▶️

> ⚠️ Without a GPU, training will be significantly slower. A T4 GPU completes both phases in approximately 30–60 minutes depending on the number of classes.

---

## 💾 Output Files

All outputs are saved to `/kaggle/working/`:

```
/kaggle/working/
├── best_phase1.keras            ← Best weights after Phase 1
├── best_model_final.keras       ← Best weights after Phase 2
├── crop_disease_model.keras     ← Final saved model
├── training_curves.png
├── confusion_matrix.png
├── per_class_accuracy.png
├── prediction_test.png
└── prediction_results.csv       ← Top-3 predictions per test image
    classification_report.txt    ← Full sklearn report
```

---

## 📚 Dependencies

All pre-installed in Kaggle notebooks:

```
tensorflow >= 2.12
numpy
pandas
matplotlib
seaborn
scikit-learn
pathlib (stdlib)
```

---

## 🔮 Future Improvements

- [ ] Test with **EfficientNetV2** or **ViT** for higher accuracy
- [ ] Add **Grad-CAM** visualisation to show which leaf region triggered the prediction
- [ ] Export model to **TensorFlow Lite** for edge/mobile deployment
- [ ] Ensemble multiple CNN backbones for robustness
- [ ] Integrate a simple **Gradio / Streamlit** demo app

---

## 📄 License

This notebook is released for educational and research use.  
Dataset is provided by [jawadali1045 on Kaggle](https://www.kaggle.com/datasets/jawadali1045/20k-multi-class-crop-disease-images) — refer to the dataset page for its specific license terms.

---

_Built with TensorFlow · EfficientNetB3 · Kaggle_
