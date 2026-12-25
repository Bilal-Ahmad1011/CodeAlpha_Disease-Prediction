# Disease Prediction from Medical Data
 A web-based machine learning application that predicts heart disease, diabetes, and breast cancer using publicly available medical datasets and trained machine learning models.

## Main Features

- Interactive prediction forms for three disease modules.
- Saved Logistic Regression pipelines with fitted preprocessing.
- Model results with a clear educational-use disclaimer.

## Datasets Used

- Cleveland Heart Disease — UCI Machine Learning Repository, ID 45.
- Pima Indians Diabetes — OpenML, ID 37.
- Wisconsin Diagnostic Breast Cancer — Scikit-learn dataset; 0 = malignant,
  1 = benign.

## Machine Learning Models

Selected Logistic Regression models; held-out test accuracy:

| Prediction module | Accuracy |
|---|---:|
| Heart Disease | 88.5% |
| Diabetes | 70.8% |
| Breast Cancer | 98.2% |

## Project Screenshots

**Home page — available disease prediction modules**

![Home page](screenshots/Homepage.png)

**Heart Disease Prediction**

| Disease present | No disease detected |
|---|---|
| ![Heart disease present](screenshots/heart_disease_present.png) | ![No heart disease](screenshots/no_heart_disease.png) |

**Diabetes Prediction**

| Diabetes indicated | No diabetes indicated |
|---|---|
| ![Diabetes indicated](<screenshots/Diabetes indicated.png>) | ![No diabetes indicated](<screenshots/No diabetes indicated.png>) |

**Breast Cancer Prediction**

| Malignant prediction | Benign prediction |
|---|---|
| ![Malignant breast cancer prediction](screenshots/BreastCancer_cancerous.png) | ![Benign breast cancer prediction](screenshots/BreastCancer_non-cancerous.png) |

## Installation and Setup

From the project directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## How to Run

```powershell
python -m streamlit run app.py
```

## Medical Disclaimer

Predictions are experimental and for educational use only. They are not a
medical diagnosis or treatment recommendation. Consult a qualified healthcare
professional about health concerns.
