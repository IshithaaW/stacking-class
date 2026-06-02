import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    StackingClassifier
)

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# =====================================================
# Page Configuration
# =====================================================

st.set_page_config(
    page_title="Stacking Classification",
    layout="wide"
)

st.title(
    "Glass Classification using Stacking Classifier"
)

os.makedirs(
    "models",
    exist_ok=True
)

# =====================================================
# Load Dataset
# =====================================================

@st.cache_data
def load_data():

    df = pd.read_csv(
        "data/glass.csv"
    )

    df.dropna(inplace=True)

    return df


df = load_data()

st.subheader("Dataset Preview")

st.dataframe(df.head())

st.subheader("Dataset Shape")

st.write(df.shape)

# =====================================================
# Features & Target
# =====================================================

X = df.drop(
    "Type",
    axis=1
)

y = df["Type"]

# =====================================================
# Train-Test Split
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =====================================================
# Scaling
# =====================================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(
    X_train
)

X_test_scaled = scaler.transform(
    X_test
)

pickle.dump(
    scaler,
    open(
        "models/scaler.pkl",
        "wb"
    )
)

# =====================================================
# Base Models
# =====================================================

estimators = [

    (
        "knn",
        KNeighborsClassifier(
            n_neighbors=5
        )
    ),

    (
        "dt",
        DecisionTreeClassifier(
            max_depth=5,
            random_state=42
        )
    ),

    (
        "rf",
        RandomForestClassifier(
            n_estimators=100,
            random_state=42
        )
    )
]

# =====================================================
# Stacking Classifier
# =====================================================

stack_model = StackingClassifier(
    estimators=estimators,
    final_estimator=LogisticRegression(
        max_iter=1000
    )
)

with st.spinner(
    "Training Stacking Classifier..."
):

    stack_model.fit(
        X_train_scaled,
        y_train
    )

pickle.dump(
    stack_model,
    open(
        "models/stacking_classifier.pkl",
        "wb"
    )
)

# =====================================================
# Prediction
# =====================================================

y_pred = stack_model.predict(
    X_test_scaled
)

accuracy = accuracy_score(
    y_test,
    y_pred
)

# =====================================================
# Metrics
# =====================================================

st.subheader(
    "Model Accuracy"
)

st.write(
    f"{round(accuracy * 100, 2)} %"
)

# =====================================================
# Classification Report
# =====================================================

st.subheader(
    "Classification Report"
)

report = classification_report(
    y_test,
    y_pred,
    output_dict=True
)

st.dataframe(
    pd.DataFrame(report).transpose()
)

# =====================================================
# Confusion Matrix
# =====================================================

st.subheader(
    "Confusion Matrix"
)

cm = confusion_matrix(
    y_test,
    y_pred
)

fig, ax = plt.subplots(
    figsize=(6,5)
)

ax.imshow(cm)

for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):

        ax.text(
            j,
            i,
            str(cm[i,j]),
            ha="center",
            va="center"
        )

st.pyplot(fig)

# =====================================================
# User Prediction
# =====================================================

st.subheader(
    "Predict Glass Type"
)

input_data = []

for col in X.columns:

    value = st.number_input(
        f"Enter {col}",
        value=float(
            X[col].mean()
        )
    )

    input_data.append(value)

if st.button(
    "Predict"
):

    scaler = pickle.load(
        open(
            "models/scaler.pkl",
            "rb"
        )
    )

    model = pickle.load(
        open(
            "models/stacking_classifier.pkl",
            "rb"
        )
    )

    input_array = np.array(
        input_data
    ).reshape(1,-1)

    input_scaled = scaler.transform(
        input_array
    )

    prediction = model.predict(
        input_scaled
    )

    st.success(
        f"Predicted Glass Type: {prediction[0]}"
    )