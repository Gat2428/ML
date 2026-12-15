import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

np.random.seed(1)
n = 500

df = pd.DataFrame({
    'Area': np.random.randint(500, 4000, n),
    'Bedrooms': np.random.randint(1, 6, n),
    'Floor': np.random.randint(0, 20, n),
    'Age': np.random.randint(0, 40, n),
    'Distance': np.random.uniform(0.5, 20, n)
})

df['Price'] = (
    df['Area'] * 0.05 +
    df['Bedrooms'] * 8 -
    df['Floor'] * 0.2 -
    df['Age'] * 1.1 -
    df['Distance'] * 1.5 +
    50 +
    np.random.normal(0, 10, n)
)

print(df.head(10))

sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title("Feature Correlation")
plt.show()

X = df.drop('Price', axis=1)
y = df['Price']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
print("R2 Score:", r2_score(y_test, y_pred))

print("\nFeature Contributions:")

for feature, coef in zip(X.columns, model.coef_):
    print(feature, ":", round(coef, 2))

plt.scatter(y_test, y_pred)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted House Price")
plt.show()
