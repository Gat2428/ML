import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv('manufacturing_sensor_dataset.csv')

X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values

mean = X.mean(axis=0)
std = X.std(axis=0)
std[std == 0] = 1
X = (X - mean) / std
print("Input Features:")
print(X)

def lwr(x, tau=0.3):
    w = np.exp(                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        -np.sum((X - x)**2, axis=1) / (2 * tau**2))
    A = np.c_[np.ones(len(X)), X]
    b = np.r_[1, x]
    theta = np.linalg.pinv(
        A.T @ (w[:, None] * A)
    ) @ (A.T @ (w * y))
    return b @ theta


pred = np.array([lwr(x) for x in X])
print("Predicted Values:")
print(pred)

plt.plot(y, label="Actual")
plt.plot(pred, label="LWR")
plt.xlabel("Sample")
plt.ylabel("Quality")
plt.title("Locally Weighted Regression")
plt.legend()
plt.show()

new = np.array([70, 5, 3, 50, 1000])
new = (new - mean) / std
print("Predicted Quality:", round(lwr(new), 2))
