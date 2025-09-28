# Billboard Hot 100 Spectrograms Project  

## Overview  
This project explores the use of deep learning to predict the **release period of music** from spectrogram representations of audio tracks. Specifically, the model aims to:  
- **Classify** tracks into their decade of release (1960s–2010s).  
- **Regress** the exact release year as a continuous value.  

This is a **supervised learning problem** with a **multi-task setup** (classification + regression). While the implemented model pipeline runs end-to-end, the current results highlight the challenges of learning meaningful temporal features from spectrograms.  

---

## Dataset  
- **Source:** Billboard Hot 100 tracks converted into spectrogram images.  
- **Samples:** Thousands of spectrogram images across six decades (1960s–2010s).  
- **Features:**  
  - Input: Spectrogram images (grayscale expanded to 3 channels).  
  - Targets: Decade (categorical) and Year (continuous).  
- **Splits:** Train / Validation / Test.  
- **Preprocessing:**  
  - Resized to 224×224 pixels.  
  - Normalized pixel values (mean=0.5, std=0.5).  
  - Augmentations on training set: random crop, horizontal flip.  

---

## Model Architecture  
- **Backbone:** ResNet18 pretrained on ImageNet, used as a feature extractor.  
- **Heads:**  
  - **Decade head:** Fully connected layer with cross-entropy loss.  
  - **Year head:** Fully connected layer with mean squared error loss.  
- **Multi-task loss:** Weighted combination of classification and regression losses.  
- **Optimizer:** AdamW with weight decay.  
- **Training:** Mixed-precision (GradScaler), gradient clipping, early stopping.  

---

## Results  

**Classification (Decade):**  
- Test accuracy: **0.167** (near random chance).  
- Confusion matrix shows the model predicted only the 1980s for all inputs.  

**Regression (Year):**  
- Test RMSE: **1884.90 years**  
- Test MAE: **1884.82 years**  
- R²: **-12058.144** (model explains virtually none of the variance).  
- Scatter plot shows collapse: nearly all predictions fall near a constant value.  

**Interpretation:**  
- The model failed to learn useful features, collapsing to trivial outputs.  
- Loss imbalance and unscaled regression targets were major contributors.  

---

## Error Analysis  
- **Confusion Matrix:** All predictions collapsed into the 1980s.  
- **Residuals:** Extremely large errors, consistent across all decades.  
- **Per-decade MAE:** ~1880–1900 years for all classes.  

---

## Next Steps  
To improve model performance:  
1. **Normalize regression targets** (e.g., min–max scaling or z-score).  
2. **Re-balance loss weights** (increase classification weight, reduce regression weight).  
3. **Single-task baselines**: train classification-only and regression-only models before combining.  
4. **Model refinements:**  
   - Freeze ResNet backbone initially before fine-tuning.  
   - Lower learning rate, longer training schedule.  
5. **Data augmentation:** Apply spectrogram-specific methods (e.g., SpecAugment).  
6. **Class imbalance:** Re-sample or weight classes to avoid decade collapse.  

---

## Repository Structure  
