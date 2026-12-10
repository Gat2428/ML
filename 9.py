from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report

iris = load_iris()
X, y = iris.data, iris.target
print(iris)

X_train, X_test, y_train, y_test = train_test_split(
 X, y, test_size=0.2, random_state=42
)
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print(classification_report(y_test, y_pred, target_names=iris.target_names))


for i, (actual, pred) in enumerate(zip(y_test, y_pred)):
 if actual == pred:
     print("Correct:", i, iris.target_names[actual])
 else:
     print("Misclassified:", i,
     "Actual =", iris.target_names[actual],
     "Predicted =", iris.target_names[pred]) 

