import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import ConfusionMatrixDisplay

data = load_breast_cancer()

X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

tree = DecisionTreeClassifier(max_depth=4, random_state=42)
tree.fit(X_train, y_train)

importance = pd.Series(
    tree.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

features = importance.head(8).index.tolist()

print("\nTop 8 Features:")

for i, feature in enumerate(features, 1):
    print(i, ".", feature)

X_train = X_train[features]
X_test = X_test[features]

model = DecisionTreeClassifier(max_depth=4, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\nPerformance Metrics:")
print("Accuracy :", round(accuracy_score(y_test, y_pred), 3))
print("Precision:", round(precision_score(y_test, y_pred), 3))
print("Recall :", round(recall_score(y_test, y_pred), 3))
print("F1 Score :", round(f1_score(y_test, y_pred), 3))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    display_labels=["Malignant", "Benign"]
)

plt.title("Confusion Matrix")
plt.show()

plt.figure(figsize=(16, 8))

plot_tree(
    model,
    feature_names=features,
    class_names=["Malignant", "Benign"],
    filled=True
)

plt.show()

patient = X_test.iloc[[0]]

prediction = model.predict(patient)[0]
probability = model.predict_proba(patient).max()

print("\nNew Patient Diagnosis:")
print("Condition:", "Benign" if prediction == 1 else "Malignant")
print("Prediction Probability:", round(probability, 2))
```
