import os
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
import gradio as gr
import pandas as pd
import numpy as np
import sklearn
import matplotlib.pyplot as plt
import joblib

print("All libraries imported successfully!")
print("Gradio version:", gr.__version__)
print("Setup completed successfully!")

import pandas as pd

url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"

columns = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
    "Outcome"
]

df = pd.read_csv(url, names=columns)

print("Dataset loaded successfully!")

df.head()

zero_columns = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

print("Invalid zero values:")
print((df[zero_columns] == 0).sum())

import numpy as np

df_clean = df.copy()

df_clean[zero_columns] = df_clean[zero_columns].replace(
    0, np.nan
)

print("Missing values after replacement:")
print(df_clean.isnull().sum())

X = df_clean.drop("Outcome", axis=1)

y = df_clean["Outcome"]

print("Input shape:", X.shape)
print("Output shape:", y.shape)

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

preprocessor = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

X_train_processed = preprocessor.fit_transform(X_train)

X_test_processed = preprocessor.transform(X_test)

print("Data preprocessing completed successfully!")

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

from sklearn.model_selection import cross_validate
from sklearn.base import clone
from sklearn.pipeline import Pipeline

import pandas as pd
import matplotlib.pyplot as plt
import joblib

print("Machine Learning libraries imported successfully!")

lr_model = Pipeline([
    ("preprocessing", clone(preprocessor)),
    ("classifier", LogisticRegression(max_iter=1000))
])

lr_model.fit(X_train, y_train)

print("Logistic Regression trained successfully!")

dt_model = Pipeline([
    ("preprocessing", clone(preprocessor)),
    ("classifier", DecisionTreeClassifier(
        max_depth=5,
        random_state=42
    ))
])

dt_model.fit(X_train, y_train)

print("Decision Tree trained successfully!")

rf_model = Pipeline([
    ("preprocessing", clone(preprocessor)),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

rf_model.fit(X_train, y_train)

print("Random Forest trained successfully!")

models = {
    "Logistic Regression": lr_model,
    "Decision Tree": dt_model,
    "Random Forest": rf_model
}

results = []

for name, model in models.items():

    scores = cross_validate(
        model,
        X_train,
        y_train,
        cv=5,
        scoring=[
            "accuracy",
            "precision",
            "recall",
            "f1"
        ]
    )

    results.append({
        "Model": name,
        "Accuracy": scores["test_accuracy"].mean(),
        "Precision": scores["test_precision"].mean(),
        "Recall": scores["test_recall"].mean(),
        "F1 Score": scores["test_f1"].mean()
    })

results_df = pd.DataFrame(results)

print(results_df.round(4))

best_model_name = results_df.loc[
    results_df["F1 Score"].idxmax(),
    "Model"
]

best_model = models[best_model_name]

best_model.fit(X_train, y_train)

print("Best Model:", best_model_name)

joblib.dump(
    best_model,
    "diabetes_model.pkl"
)

print("Model saved successfully!")
X_train.fillna(X_train.median()).sample(n=50,random_state=42).to_csv("background_data.csv",index=False)
