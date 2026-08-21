# Pneumonia Detection - Deep Learning
## Chest_x_ray_Detection - [ML]Deep Learning (Image Recognition) with app

# Pneumonia Detection Using Deep Learning

This project classifies chest X-ray images as **NORMAL** or **PNEUMONIA** using transfer learning. VGG16 and DenseNet121 were evaluated with stratified five-fold cross-validation and a held-out 624-image test set. VGG16 was selected for deployment in a PyQt5 desktop application because it produced stronger cross-validation results and fewer clinically important false negatives on the test set.

> **Academic-use notice:** This application is a coursework prototype, not a medical device. It must not replace diagnosis or clinical review by a qualified healthcare professional.

## Project links

- [Watch the project demo video](https://github.com/RoshniRanaDS27/Group12_Pneumonia_Detection-Image_classification/blob/main/Demo%20final.mp4)
- [Download the Chest X-Ray Images (Pneumonia) dataset from Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)

## Repository files

| File | Purpose |
| --- | --- |
| `VGG16_DenseNet121_Comparison_GPU_Optimized_Roshni.ipynb` | Trains and compares VGG16 and DenseNet121, performs five-fold cross-validation, and evaluates both models on the test set. |
| `ML_CODE_ROSHNI.ipynb` | Trains the final VGG16 deployment model and saves it as `chest_xray_VGG16_Model.h5`. |
| `App.py` | PyQt5 desktop application for uploading a chest X-ray and displaying the prediction. |
| `chest_xray_VGG16_Model.h5` | Trained VGG16 model loaded by `App.py`. |
| `giphy-downsized-large.gif` | Animation displayed by the desktop application. |
| `Demo final.mp4` | Project demonstration video. |
| `Datasets_Chest_xrays/` | Local dataset directory. The images should be downloaded from Kaggle rather than committed to GitHub. |

## Dataset

The project uses Paul Mooney's [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) dataset.

| Dataset section | Images |
| --- | ---: |
| Training folder | 5,216 |
| Original validation folder | 16 |
| Combined five-fold CV pool | 5,232 |
| Held-out test folder | 624 |
| Full dataset | 5,856 |

The cross-validation pool contains **3,883 PNEUMONIA** images and **1,349 NORMAL** images. The test set contains **390 PNEUMONIA** and **234 NORMAL** images.

Download and extract the dataset, rename the extracted `chest_xray` folder to `Datasets_Chest_xrays`, and place it in the project root:

```text
Group12_Pneumonia_Detection-Image_classification/
|-- App.py
|-- README.md
|-- ML_CODE_ROSHNI.ipynb
|-- VGG16_DenseNet121_Comparison_GPU_Optimized_Roshni.ipynb
|-- chest_xray_VGG16_Model.h5
|-- giphy-downsized-large.gif
|-- Demo final.mp4
`-- Datasets_Chest_xrays/
    |-- train/
    |   |-- NORMAL/
    |   `-- PNEUMONIA/
    |-- val/
    |   |-- NORMAL/
    |   `-- PNEUMONIA/
    `-- test/
        |-- NORMAL/
        `-- PNEUMONIA/
```

## Model configuration

| Setting | Value |
| --- | --- |
| Random seed | 42 |
| Input size | 160 x 160 x 3 |
| Batch size | 32 |
| Maximum epochs | 15 |
| Cross-validation folds | 5 |
| Class mapping | NORMAL = 0, PNEUMONIA = 1 |
| Image scaling | Pixel values divided by 255 |
| Training augmentation | Shear 0.1, zoom 0.1, horizontal flip |
| Loss function | Categorical cross-entropy |
| Callbacks | Early stopping and learning-rate reduction |

Both models use frozen ImageNet-pretrained feature extractors. Mixed-precision training is enabled automatically on a supported NVIDIA GPU; otherwise, the notebooks run with `float32` on the CPU.

### VGG16

`VGG16 backbone -> Flatten -> Dense(2, softmax)`

- Total layers: 21
- Total parameters: 14,740,290
- Trainable parameters: 25,602
- Optimizer: Adam

### DenseNet121

`DenseNet121 backbone -> GlobalAveragePooling2D -> Dense(256, ReLU) -> Dropout(0.40) -> Dense(2, softmax)`

- Total parameters: 7,300,418
- Trainable parameters: 262,914
- Optimizer: Adam with a `1e-4` learning rate and gradient clipping

## Five-fold cross-validation results

The reported values below come directly from the saved outputs in `VGG16_DenseNet121_Comparison_GPU_Optimized_Roshni.ipynb`.

### Mean performance across five folds

| Metric | VGG16 | DenseNet121 | VGG16 difference |
| --- | ---: | ---: | ---: |
| Accuracy | **97.15%** | 95.47% | +1.68 pp |
| Precision | **98.63%** | 98.00% | +0.62 pp |
| Recall | **97.53%** | 95.85% | +1.67 pp |
| Specificity | **96.07%** | 94.36% | +1.71 pp |
| F1 score | **98.07%** | 96.91% | +1.16 pp |
| ROC-AUC | **99.64%** | 99.04% | +0.60 pp |

### False positives and false negatives by fold

| Fold | VGG16 FP | VGG16 FN | VGG16 errors | DenseNet121 FP | DenseNet121 FN | DenseNet121 errors |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 8 | 21 | 29 | 16 | 30 | 46 |
| 2 | 17 | 12 | 29 | 11 | 33 | 44 |
| 3 | 5 | 23 | 28 | 19 | 35 | 54 |
| 4 | 11 | 25 | 36 | 10 | 28 | 38 |
| 5 | 12 | 15 | 27 | 20 | 35 | 55 |
| **Pooled** | **53** | **96** | **149** | **76** | **161** | **237** |

### Complete five-fold confusion counts

| Model | Fold | TN | FP | FN | TP | Fold total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| VGG16 | 1 | 262 | 8 | 21 | 756 | 1,047 |
| VGG16 | 2 | 253 | 17 | 12 | 765 | 1,047 |
| VGG16 | 3 | 265 | 5 | 23 | 753 | 1,046 |
| VGG16 | 4 | 259 | 11 | 25 | 751 | 1,046 |
| VGG16 | 5 | 257 | 12 | 15 | 762 | 1,046 |
| **VGG16 pooled** | **All folds** | **1,296** | **53** | **96** | **3,787** | **5,232** |
| DenseNet121 | 1 | 254 | 16 | 30 | 747 | 1,047 |
| DenseNet121 | 2 | 259 | 11 | 33 | 744 | 1,047 |
| DenseNet121 | 3 | 251 | 19 | 35 | 741 | 1,046 |
| DenseNet121 | 4 | 260 | 10 | 28 | 748 | 1,046 |
| DenseNet121 | 5 | 249 | 20 | 35 | 742 | 1,046 |
| **DenseNet121 pooled** | **All folds** | **1,273** | **76** | **161** | **3,722** | **5,232** |

Across the pooled cross-validation predictions, VGG16 produced **149 total errors**, compared with **237** for DenseNet121. This is a reduction of approximately **37.1%**.

## Held-out test results

| Metric | VGG16 | DenseNet121 |
| --- | ---: | ---: |
| Accuracy | **88.62%** | 87.98% |
| Precision | 85.52% | **85.71%** |
| Recall | **98.46%** | 96.92% |
| Specificity | 72.22% | **73.08%** |
| F1 score | **91.54%** | 90.97% |
| ROC-AUC | **95.59%** | 95.16% |

| Model | TN | FP | FN | TP | Total errors |
| --- | ---: | ---: | ---: | ---: | ---: |
| **VGG16** | 169 | 65 | **6** | 384 | **71** |
| DenseNet121 | 171 | 63 | 12 | 378 | 75 |

VGG16 correctly identified **384 of 390 pneumonia cases** and missed only **6**. DenseNet121 correctly identified 378 and missed 12. VGG16 therefore reduced test false negatives by **50%**, while also achieving higher accuracy, recall, F1 score, and ROC-AUC.

## Final model decision

**VGG16 was selected as the final deployment model.** The decision prioritizes fewer false negatives because missing pneumonia is more serious in a screening workflow than flagging an image for additional review.

The selection is supported by three results:

1. VGG16 achieved higher mean performance across every cross-validation metric.
2. It produced 37.1% fewer pooled cross-validation errors than DenseNet121.
3. On the test set, it missed 6 pneumonia cases compared with 12 for DenseNet121 and achieved higher accuracy: 88.62% versus 87.98%.

## Installation

Python 3.10 is recommended.

The demo video is larger than GitHub's standard file limit and is stored using Git LFS. Install Git LFS before cloning or run the following inside an existing clone:

```bash
git lfs install
git lfs pull
```

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Activate it on macOS or Linux:

```bash
source .venv/bin/activate
```

Install the required packages:

```bash
python -m pip install --upgrade pip
pip install tensorflow pandas numpy scikit-learn matplotlib seaborn pillow jupyter pyqt5
```

Windows users can also install `pywin32` to enable spoken predictions:

```bash
pip install pywin32
```

## Running the notebooks

Start Jupyter from the project root:

```bash
jupyter notebook
```

### Compare both models

Open `VGG16_DenseNet121_Comparison_GPU_Optimized_Roshni.ipynb`, restart the kernel, and select **Run All**. The notebook:

- validates the dataset paths;
- trains VGG16 and DenseNet121;
- performs stratified five-fold cross-validation;
- calculates accuracy, precision, recall, specificity, F1, ROC-AUC, TN, FP, FN, and TP;
- evaluates the held-out test set; and
- creates learning curves, confusion matrices, ROC curves, and comparison charts.

### Create the deployment model

Open `ML_CODE_ROSHNI.ipynb`, restart the kernel, and select **Run All**. It trains VGG16, evaluates the model, and saves:

```text
chest_xray_VGG16_Model.h5
```

## Running the desktop application

Keep these files together:

```text
App.py
chest_xray_VGG16_Model.h5
giphy-downsized-large.gif
```

`patient.png` is optional and is used only as the window icon.

Run the application:

```bash
python App.py
```

Then select **Upload Image**, choose a chest X-ray, and select **Prediction**. The application resizes the image to 160 x 160 pixels, scales pixel values to `[0, 1]`, and displays either `Result is Normal` or `Affected By PNEUMONIA`.

## Limitations

* **Resource limitations influenced the project scope.** The comparison required ten full training runs five folds for each model plus a separate deployment model run. Because the work was completed on a local consumer GPU with limited memory, runtime, and storage capacity, we used 160 × 160 images, early stopping, mixed precision, and a 15-epoch limit. More expensive steps such as nested cross-validation and duplicate-grouped retraining were identified but were not feasible within the available computing capacity and submission timeline.

* **The model comparison still followed a controlled process.** Both models used the same 5,232 image cross-validation pool, stratified folds, random seed, image size, batch size, augmentation, scaling, and evaluation metrics. The shared `1/255` scaling was selected to maintain one consistent pipeline across model comparison and deployment. I acknowledge that architecture-specific preprocessing could improve performance and should be included in a future version.

* **The retained notebook outputs resulted from long and interrupted training sessions.** Some folds required substantial runtime, and restarting every experiment would have exceeded the available GPU time. The reported results were generated from saved predictions and confusion matrices, not manually entered values. we are prepared to provide a cleaned notebook, demonstrate the execution flow, and run selected evaluation cells live to verify the calculations.

* **The evaluation limitations do not remove the value of the completed analysis.** The test set was never used to update model weights, although it was later used for the final model comparison. Similarly, early stopping used each fold’s validation loss without a separate inner fold. These choices may make the results somewhat optimistic, but they were reasonable coursework-level compromises rather than claims of a production-grade clinical evaluation.

* **The final decision was supported by measurable results and a working deployment.** VGG16 achieved 97.15% mean cross-validation accuracy and produced 149 pooled errors, compared with 95.47% and 237 errors for DenseNet121. On the 624-image test set, VGG16 missed 6 pneumonia cases compared with 12 for DenseNet121. These results support the coursework level model choice but are not presented as a production-grade clinical benchmark.


## Team

**Group 08 - Smart Healthcare Project**

