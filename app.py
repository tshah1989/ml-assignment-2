import streamlit as st
import pandas as pd
import pickle
import os
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

st.set_page_config(page_title="Bank Marketing Classifier", layout="wide")

st.title("📊 Bank Marketing Classification App")
st.write("Upload a CSV file to test different trained models.")

# =====================================
# Model Selection
# =====================================

model_files = {
    "Logistic Regression": "Logistic_Regression_tuned.pkl",
    "Decision Tree": "Decision_Tree_tuned.pkl",
    "KNN": "KNN_tuned.pkl",
    "Naive Bayes": "Naive_Bayes_tuned.pkl",
    "Random Forest": "Random_Forest_tuned.pkl",
    "XGBoost": "XGBoost_tuned.pkl"
}

selected_model_name = st.selectbox("Select Model", list(model_files.keys()))

uploaded_file = st.file_uploader("Upload Test Dataset (CSV)", type=["csv"])

# =====================================
# When file is uploaded
# =====================================

if uploaded_file is not None:

    data = pd.read_csv(uploaded_file, sep=";")

    st.subheader("Dataset Preview")
    st.dataframe(data.head())

    # Preprocessing same as training
    from sklearn.preprocessing import LabelEncoder

    le = LabelEncoder()
    for col in data.columns:
        if data[col].dtype == "object":
            data[col] = le.fit_transform(data[col])

    X = data.drop("y", axis=1)
    y = data["y"]

    model_path = os.path.join("model", "saved_models", model_files[selected_model_name])

    with open(model_path, "rb") as f:
        model = pickle.load(f)

    predictions = model.predict(X)

    # =====================================
    # Metrics Calculation
    # =====================================

    acc = accuracy_score(y, predictions)
    prec = precision_score(y, predictions)
    rec = recall_score(y, predictions)
    f1 = f1_score(y, predictions)
    mcc = matthews_corrcoef(y, predictions)

    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X)[:, 1]
        auc = roc_auc_score(y, y_prob)
    else:
        auc = roc_auc_score(y, predictions)

    st.subheader("📈 Evaluation Metrics")

    col1, col2, col3 = st.columns(3)
    col1.metric("Accuracy", round(acc, 4))
    col2.metric("AUC", round(auc, 4))
    col3.metric("Precision", round(prec, 4))

    col4, col5, col6 = st.columns(3)
    col4.metric("Recall", round(rec, 4))
    col5.metric("F1 Score", round(f1, 4))
    col6.metric("MCC", round(mcc, 4))

    # =====================================
    # Confusion Matrix
    # =====================================

    st.subheader("📊 Confusion Matrix")
    cm = confusion_matrix(y, predictions)
    st.write(cm)

    # =====================================
    # Classification Report
    # =====================================

    st.subheader("📄 Classification Report")
    st.text(classification_report(y, predictions))
