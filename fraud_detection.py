
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Sample banking transaction dataset
data = {
    "Amount": [
        100, 250, 500, 1200, 50, 300, 5000, 80,
        700, 150, 9000, 200, 450, 12000, 1000,
        75, 8000, 350, 15000, 600, 90, 11000,
        400, 20000, 130, 650, 9500, 180, 14000, 550
    ],
    "Hour": [
        10, 12, 14, 16, 9, 11, 2, 13, 15, 10,
        1, 12, 14, 3, 17, 9, 2, 11, 1, 16,
        10, 2, 13, 3, 9, 15, 1, 12, 2, 14
    ],
    "International": [
        0, 0, 0, 0, 0, 0, 1, 0, 0, 0,
        1, 0, 0, 1, 0, 0, 1, 0, 1, 0,
        0, 1, 0, 1, 0, 0, 1, 0, 1, 0
    ],
    "Fraud": [
        0, 0, 0, 0, 0, 0, 1, 0, 0, 0,
        1, 0, 0, 1, 0, 0, 1, 0, 1, 0,
        0, 1, 0, 1, 0, 0, 1, 0, 1, 0
    ]
}

df = pd.DataFrame(data)

print("BANKING FRAUD DETECTION")
print("\nDataset:")
print(df)

print("\nFraud Distribution:")
print(df["Fraud"].value_counts())

# Features and target
X = df[["Amount", "Hour", "International"]]
y = df["Fraud"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# Train machine learning model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
print("\nModel Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Fraud Detection Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("confusion_matrix.png")
plt.show()

# Feature importance
importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

plt.figure(figsize=(7, 5))
sns.barplot(data=importance, x="Importance", y="Feature")
plt.title("Feature Importance")
plt.savefig("feature_importance.png")
plt.show()

# Fraud distribution graph
plt.figure(figsize=(6, 5))
sns.countplot(data=df, x="Fraud")
plt.title("Normal vs Fraudulent Transactions")
plt.xticks([0, 1], ["Normal", "Fraud"])
plt.savefig("fraud_distribution.png")
plt.show()

print("\nFRAUD DETECTION PROJECT COMPLETED!")
print("Note: This is a small synthetic dataset for demonstration.")
