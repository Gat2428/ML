import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

np.random.seed(42)
n = 500

df = pd.DataFrame({
    'Age': np.random.randint(21, 65, n),
    'Income': np.random.randint(20000, 100000, n),
    'Loan_Amount': np.random.randint(5000, 50000, n),
    'Credit_Score': np.random.randint(300, 850, n),
    'Existing_Loans': np.random.randint(0, 5, n),
    'Employment_Years': np.random.randint(0, 30, n),
    'Debt_to_Income': np.round(np.random.uniform(0.1, 0.8, n), 2),
    'Savings': np.random.randint(5000, 100000, n)
})

risk = (
    -0.004 * df['Credit_Score']
    + 0.8 * df['Debt_to_Income']
    + 0.15 * df['Existing_Loans']
    - 0.00001 * df['Savings']
    + 0.00001 * df['Loan_Amount']
)

probability = 1 / (1 + np.exp(-risk))
df['Default'] = np.random.binomial(1, probability)

print("Loan Applicant Dataset:")
print(df.head(10).to_string(index=False))

X = df.drop('Default', axis=1)
y = df['Default']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\nPerformance Metrics:")
print("Accuracy :", round(accuracy_score(y_test, y_pred), 3))
print("Precision:", round(precision_score(y_test, y_pred), 3))
print("Recall :", round(recall_score(y_test, y_pred), 3))
print("F1 Score :", round(f1_score(y_test, y_pred), 3))

cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=['No Default', 'Default']
)

disp.plot(cmap='Blues')
plt.title("Confusion Matrix")
plt.show()
