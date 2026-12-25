# Disease Prediction from Medical Data

CodeAlpha Machine Learning Internship — Task 4.

An educational Streamlit project that predicts heart disease, diabetes, and
breast cancer from three public medical datasets using saved machine learning
pipelines.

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

### Home Page

![Home page showing the three prediction modules](screenshots/Homepage.png)

### Heart Disease Prediction

![Heart disease prediction form and result](screenshots/heart_disease_present.png)

### Diabetes Prediction

![Diabetes prediction form and result](<screenshots/Diabetes indicated.png>)

### Breast Cancer Prediction

![Breast cancer prediction form and malignant result](screenshots/BreastCancer_cancerous.png)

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
