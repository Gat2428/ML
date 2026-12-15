import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay

df = pd.read_csv("ecommerce_transactions.csv")

X = df.drop("Is_Fraud", axis=1)
y = df["Is_Fraud"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    stratify=y,
    random_state=42
)

decision_tree = DecisionTreeClassifier(
    max_depth=5,
    random_state=42
)

decision_tree.fit(X_train, y_train)

dt_pred = decision_tree.predict(X_test)
dt_accuracy = accuracy_score(y_test, dt_pred)

random_forest = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

random_forest.fit(X_train, y_train)

rf_pred = random_forest.predict(X_test)
rf_accuracy = accuracy_score(y_test, rf_pred)

comparison = pd.DataFrame({
    "Model": ["Decision Tree", "Random Forest"],
    "Accuracy": [
        round(dt_accuracy, 4),
        round(rf_accuracy, 4)
    ]
})

print("\nModel Comparison\n")
print(comparison)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    dt_pred,
    cmap="Blues",
    colorbar=False,
    ax=axes[0]
)

axes[0].set_title("Decision Tree")

ConfusionMatrixDisplay.from_predictions(
    y_test,
    rf_pred,
    cmap="Blues",
    colorbar=False,
    ax=axes[1]
)

axes[1].set_title("Random Forest")

plt.tight_layout()
plt.show()

print("\nDecision Tree Accuracy :", round(dt_accuracy, 4))
print("Random Forest Accuracy :", round(rf_accuracy, 4))

if rf_accuracy > dt_accuracy:
    print("\nConclusion:")
    print("The Random Forest ensemble classifier outperformed the")
    print("standalone Decision Tree classifier.")
    print("Hence, ensemble learning is more effective for")
    print("detecting fraudulent e-commerce transactions.")

else:
    print("\nConclusion:")
    print("Both classifiers achieved similar performance.")
