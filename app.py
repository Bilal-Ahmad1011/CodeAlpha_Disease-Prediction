"""Streamlit interface for the saved disease prediction pipelines."""

from collections.abc import Mapping
from typing import Any

import streamlit as st

from src.predict import load_prediction_model, predict_disease


st.set_page_config(
    page_title="Disease Prediction from Medical Data",
    page_icon="🩺",
    layout="wide",
)

DATASET_TITLES = {
    "heart_disease": "Heart Disease",
    "diabetes": "Diabetes",
    "breast_cancer": "Breast Cancer",
}

DISCLAIMER = (
    "Educational use only. These experimental model predictions are not a "
    "medical diagnosis and must not guide treatment decisions. Consult a "
    "qualified healthcare professional about health concerns."
)


@st.cache_resource
def get_model(dataset_name: str):
    """Cache the selected saved pipeline for the active Streamlit process."""
    return load_prediction_model(dataset_name)


def apply_styles() -> None:
    """Apply a small consistent theme to cards, page spacing, and buttons."""
    st.markdown(
        """
        <style>
        .block-container {max-width: 1180px; padding-top: 2rem; padding-bottom: 3rem;}
        .hero-card, .feature-card {
            border: 1px solid rgba(120, 140, 165, .22);
            border-radius: 16px;
            padding: 1.15rem 1.3rem;
            background: linear-gradient(135deg, rgba(30, 95, 120, .10), rgba(80, 110, 150, .06));
            margin-bottom: 1rem;
        }
        .muted {color: #718096;}
        div.stButton > button, div.stFormSubmitButton > button {
            border-radius: 10px; font-weight: 600; min-height: 2.8rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_disclaimer() -> None:
    st.warning(f"**Medical disclaimer:** {DISCLAIMER}")


def render_home() -> None:
    """Show project overview and three available prediction workflows."""
    st.title("Disease Prediction from Medical Data")
    st.markdown(
        """
        <div class="hero-card">
          <h3>Explore machine learning predictions</h3>
          <p>Use saved classification pipelines to explore three public medical datasets.
          Choose a prediction from the sidebar to enter sample measurements.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    columns = st.columns(3)
    cards = (
        ("❤️", "Heart Disease", "13 clinical features"),
        ("🩸", "Diabetes", "8 clinical measurements"),
        ("🔬", "Breast Cancer", "30 diagnostic features"),
    )
    for column, (icon, title, description) in zip(columns, cards):
        with column:
            st.markdown(
                f"""
                <div class="feature-card">
                  <h2>{icon}</h2><h4>{title}</h4>
                  <p class="muted">{description}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
    st.info(
        "This is an educational machine learning project using trained models; "
        "it is not a clinical decision-support system."
    )
    render_disclaimer()


def render_model_error(dataset_name: str) -> Any | None:
    """Load and report a missing or invalid model without crashing the app."""
    try:
        return get_model(dataset_name)
    except FileNotFoundError as error:
        st.error(str(error))
    except Exception as error:
        st.error(f"Could not load the saved {DATASET_TITLES[dataset_name]} model: {error}")
    return None


def show_prediction(
    dataset_name: str,
    values: Mapping[str, Any],
) -> None:
    """Run a validated prediction and display an accessible result."""
    try:
        model = get_model(dataset_name)
        result = predict_disease(model, values)
    except FileNotFoundError as error:
        st.error(str(error))
        return
    except (TypeError, ValueError) as error:
        st.error(f"Please check the entered values: {error}")
        return
    except Exception as error:
        st.error(f"Prediction could not be completed: {error}")
        return

    result_key = f"result_{dataset_name}"
    st.session_state[result_key] = result
    render_result(dataset_name, st.session_state[result_key])


def render_result(dataset_name: str, result: Mapping[str, Any]) -> None:
    """Render the stored class result and optional class probabilities."""
    label = result["label"]
    if dataset_name == "heart_disease":
        display = "Heart disease present" if label == 1 else "No heart disease detected"
        (st.error if label == 1 else st.success)(f"### {display}")
    elif dataset_name == "diabetes":
        display = "Diabetes indicated" if label == "tested_positive" else "No diabetes indicated"
        (st.error if label == "tested_positive" else st.success)(f"### {display}")
    else:
        display = "Malignant" if label == 0 else "Benign"
        (st.error if label == 0 else st.success)(f"### Prediction: {display}")

    probabilities = result.get("probabilities", {})
    if probabilities:
        with st.expander("Model probability estimates (not diagnostic confidence)"):
            for class_label, probability in probabilities.items():
                class_display = class_label
                if dataset_name == "breast_cancer":
                    class_display = "Malignant" if int(class_label) == 0 else "Benign"
                elif dataset_name == "heart_disease":
                    class_display = (
                        "Heart disease present"
                        if int(class_label) == 1
                        else "No heart disease"
                    )
                elif dataset_name == "diabetes":
                    class_display = (
                        "Diabetes"
                        if class_label == "tested_positive"
                        else "No diabetes"
                    )
                st.metric(class_display, f"{probability:.1%}")


def _submit_button() -> bool:
    return st.form_submit_button("Run prediction", type="primary", use_container_width=True)


def render_heart_page() -> None:
    st.title("❤️ Heart Disease Prediction")
    st.write("Enter the clinical features used by the trained Cleveland dataset model.")
    model = render_model_error("heart_disease")
    if model is None:
        return

    encoder = (
        model.named_steps["preprocessor"]
        .named_transformers_["categorical"]
        .named_steps["encoder"]
    )
    categories = {
        feature: [int(value) for value in options]
        for feature, options in zip(
            model.named_steps["preprocessor"].transformers_[1][2],
            encoder.categories_,
        )
    }
    values: dict[str, Any] = {}
    with st.form("heart_prediction_form"):
        columns = st.columns(3)
        with columns[0]:
            values["age"] = st.number_input("age (years)", 18, 110, 50, key="heart_age")
            values["sex"] = st.selectbox(
                "Sex",
                categories["sex"],
                format_func=lambda value: {0: "Female (0)", 1: "Male (1)"}[value],
                key="heart_sex",
            )
            values["cp"] = st.selectbox("cp (chest pain type)", categories["cp"], key="heart_cp")
            values["trestbps"] = st.number_input(
                "trestbps (resting blood pressure)", 40, 300, 130, key="heart_trestbps"
            )
            values["chol"] = st.number_input(
                "chol (serum cholesterol)", 50, 700, 200, key="heart_chol"
            )
        with columns[1]:
            values["fbs"] = st.selectbox(
                "fbs (fasting blood sugar > 120 mg/dL)", categories["fbs"], key="heart_fbs"
            )
            values["restecg"] = st.selectbox(
                "restecg (resting ECG)", categories["restecg"], key="heart_restecg"
            )
            values["thalach"] = st.number_input(
                "thalach (maximum heart rate)", 40, 250, 150, key="heart_thalach"
            )
            values["exang"] = st.selectbox(
                "exang (exercise-induced angina)", categories["exang"], key="heart_exang"
            )
            values["oldpeak"] = st.number_input(
                "oldpeak (ST depression)", 0.0, 10.0, 1.0, 0.1, key="heart_oldpeak"
            )
        with columns[2]:
            values["slope"] = st.selectbox(
                "slope (peak exercise ST slope)", categories["slope"], key="heart_slope"
            )
            values["ca"] = st.selectbox(
                "ca (major vessels)", categories["ca"], key="heart_ca"
            )
            values["thal"] = st.selectbox(
                "thal (thalassemia category)", categories["thal"], key="heart_thal"
            )
            st.caption("Categories are limited to values represented in model training.")
        submitted = _submit_button()

    if submitted:
        show_prediction("heart_disease", values)
    elif "result_heart_disease" in st.session_state:
        render_result("heart_disease", st.session_state["result_heart_disease"])
    render_disclaimer()


DIABETES_FIELDS = (
    ("preg", "Pregnancies", 0.0, 30.0, 1.0, 1.0),
    ("plas", "Glucose", 0.0, 400.0, 120.0, 1.0),
    ("pres", "Blood pressure", 0.0, 200.0, 70.0, 1.0),
    ("skin", "Skin thickness", 0.0, 100.0, 25.0, 1.0),
    ("insu", "Insulin", 0.0, 1000.0, 80.0, 1.0),
    ("mass", "BMI", 0.0, 100.0, 30.0, 0.1),
    ("pedi", "Diabetes pedigree function", 0.0, 3.0, 0.5, 0.01),
    ("age", "Age", 1.0, 120.0, 30.0, 1.0),
)


def render_diabetes_page() -> None:
    st.title("🩸 Diabetes Prediction")
    st.write("Enter the Pima dataset features using their original column names.")
    model = render_model_error("diabetes")
    if model is None:
        return

    values: dict[str, Any] = {}
    with st.form("diabetes_prediction_form"):
        columns = st.columns(2)
        for index, (feature, label, minimum, maximum, default, step) in enumerate(
            DIABETES_FIELDS
        ):
            with columns[index % 2]:
                values[feature] = st.number_input(
                    f"{feature} — {label}",
                    min_value=minimum,
                    max_value=maximum,
                    value=default,
                    step=step,
                    key=f"diabetes_{feature}",
                )
        st.caption(
            "A zero in Glucose, Blood pressure, Skin thickness, Insulin, or BMI "
            "is handled as missing by the saved pipeline."
        )
        submitted = _submit_button()

    if submitted:
        show_prediction("diabetes", values)
    elif "result_diabetes" in st.session_state:
        render_result("diabetes", st.session_state["result_diabetes"])
    render_disclaimer()


BREAST_GROUPS = (
    ("Mean measurements", lambda name: name.startswith("mean ")),
    ("Measurement errors", lambda name: name.endswith("error")),
    ("Worst measurements", lambda name: name.startswith("worst ")),
)


def _breast_cancer_defaults(model: Any) -> dict[str, float]:
    imputer = (
        model.named_steps["preprocessor"]
        .named_transformers_["numerical"]
        .named_steps["imputer"]
    )
    return {
        feature: float(value)
        for feature, value in zip(model.feature_names_in_, imputer.statistics_)
    }


def render_breast_cancer_page() -> None:
    st.title("🔬 Breast Cancer Prediction")
    st.write("Enter the 30 Wisconsin Diagnostic feature values.")
    model = render_model_error("breast_cancer")
    if model is None:
        return

    if len(model.feature_names_in_) != 30:
        st.error(
            f"The saved breast cancer model expects {len(model.feature_names_in_)} "
            "features; the application requires 30."
        )
        return

    defaults = _breast_cancer_defaults(model)
    values: dict[str, Any] = {}
    with st.form("breast_cancer_prediction_form"):
        for group_title, matches in BREAST_GROUPS:
            group_features = [
                feature for feature in model.feature_names_in_ if matches(feature)
            ]
            with st.expander(group_title, expanded=True):
                group_columns = st.columns(2)
                for index, feature in enumerate(group_features):
                    default = defaults[feature]
                    step = max(abs(default) / 100, 0.0001)
                    with group_columns[index % 2]:
                        values[feature] = st.number_input(
                            feature,
                            min_value=0.0,
                            value=default,
                            step=step,
                            format="%.5f",
                            key=f"breast_{feature}",
                        )
        st.caption(
            "Defaults are training-set medians from the fitted pipeline. "
            "Replace them with measurements from a qualified diagnostic source."
        )
        submitted = _submit_button()

    if submitted:
        show_prediction("breast_cancer", values)
    elif "result_breast_cancer" in st.session_state:
        render_result("breast_cancer", st.session_state["result_breast_cancer"])
    render_disclaimer()


def main() -> None:
    apply_styles()
    st.sidebar.title("🩺 Disease Prediction")
    page = st.sidebar.radio(
        "Navigate",
        ("Home", "Heart Disease", "Diabetes", "Breast Cancer"),
        label_visibility="collapsed",
    )
    st.sidebar.markdown("---")
    st.sidebar.caption("CodeAlpha ML Internship · Task 4")
    st.sidebar.caption("For educational use only — not a medical diagnosis.")

    renderers = {
        "Home": render_home,
        "Heart Disease": render_heart_page,
        "Diabetes": render_diabetes_page,
        "Breast Cancer": render_breast_cancer_page,
    }
    renderers[page]()


if __name__ == "__main__":
    main()
