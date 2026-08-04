# Group 12: Pneumonia Detection from Chest X-Ray Images

![Pneumonia Detection](https://github.com/user-attachments/assets/f4e3fdef-557e-4ec9-9c0c-a6446e67760e)

## Project Overview

This project uses deep learning to classify chest X-ray images as **Normal** or **Pneumonia**. Two transfer-learning models, VGG16 and DenseNet121, were evaluated using five-fold stratified cross-validation and an independent test set.

VGG16 was selected as the final model because it achieved stronger overall performance, including:

- Cross-validation accuracy: **97.27%**
- Recall: **97.97%**
- Specificity: **95.25%**
- F1-score: **98.16%**
- ROC-AUC: **99.64%**
- Approximately **36.2% fewer pooled errors** than DenseNet121

The final model is connected to a PyQt5 desktop application that supports image upload, prediction, visual feedback, and audio announcements.

> This project is intended for academic demonstration only. It is not a substitute for professional medical diagnosis.

## Repository Structure

```text
Group12_Pneumonia_Detection-Image_classification/
│
├── README.md
└── Smart_Healthcare_Project_Group12/
    ├── App.py
    ├── ML_CODE_ROSHNI.ipynb
    ├── VGG16_DenseNet121_Comparison_GPU_Optimized_Roshni.ipynb
    └── chest_xray_VGG16_Model.h5
