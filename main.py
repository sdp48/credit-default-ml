import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve
)

# 1) Load data
df = pd.read_csv("data/UCI_Credit_card.csv")

TARGET = "default.payment.next.month"
ID_COL = "ID"

# 2) Minimal cleaning (pandas/NumPy)
df = df.drop_duplicates().reset_index(drop=True)
df.replace("", np.nan, inplace=True)

# Ensure target is integer 0/1
df[TARGET] = df[TARGET].astype(int)

# Drop ID (it is just an identifier)
X = df.drop(columns=[TARGET, ID_COL])
y = df[TARGET]

# 3) Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4) Preprocessing
numeric_cols = X.columns.tolist()

numeric_preprocess = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_preprocess, numeric_cols)
    ]
)

# 5) Models
models = {
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1, class_weight="balanced", max_depth=12)
}

results = {}

for name, clf in models.items():
    model = Pipeline(steps=[
        ("prep", preprocessor),
        ("model", clf)
    ])

    # fit + predict (core ML)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # probabilities for ROC-AUC and ROC curve
    y_prob = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    auc = roc_auc_score(y_test, y_prob)

    results[name] = {
        "model": model,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "roc_auc": auc
    }

    print(f"\n--- {name} ---")
    print("Accuracy :", round(acc, 4))
    print("Precision:", round(prec, 4))
    print("Recall   :", round(rec, 4))
    print("F1       :", round(f1, 4))
    print("ROC AUC  :", round(auc, 4))

# 6) Select best model (by ROC-AUC)
best_name = max(results, key=lambda k: results[k]["roc_auc"])
best = results[best_name]
print(f"\nBest model by ROC AUC: {best_name}")

# 7) Confusion matrix (matplotlib)
cm = confusion_matrix(y_test, best["y_pred"])

plt.figure(figsize=(5, 4))
plt.imshow(cm)
plt.title(f"Confusion Matrix ({best_name})")
plt.colorbar()
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.xticks([0, 1])
plt.yticks([0, 1])

for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha="center", va="center")

plt.tight_layout()
plt.show()

# 8) ROC curve (matplotlib)
fpr, tpr, _ = roc_curve(y_test, best["y_prob"])

plt.figure(figsize=(6, 4))
plt.plot(fpr, tpr)
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title(f"ROC Curve ({best_name})")
plt.tight_layout()
plt.show()