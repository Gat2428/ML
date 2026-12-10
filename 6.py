import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score,ConfusionMatrixDisplay

df = pd.read_csv("spam_email_dataset.csv")
print("First Five Records\n")
print(df.head())
vectorizer = CountVectorizer()
X=vectorizer.fit_transform(df["Email"])
y =df["Label"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y )
model = MultinomialNB()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("\nAccuracy :", round(accuracy_score(y_test, y_pred), 4))
ConfusionMatrixDisplay.from_predictions(y_test,y_pred,display_labels=["Ham", "Spam"],cmap="Blues",colorbar=False)
plt.title("Naïve Bayes Spam Classification")
plt.show()

new_emails = ["congratulations claim your free reward today","project review meeting has been rescheduled"]
new_features = vectorizer.transform(new_emails)
predictions = model.predict(new_features)
probabilities = model.predict_proba(new_features)
print("\nPredictions for New Emails")
for email, pred, prob in zip(new_emails, predictions, probabilities):
    label = "Spam" if pred == 1 else "Ham"
    print(f"\nEmail : {email}")
    print(f"Prediction : {label}")
    print(f"Probability of Spam : {prob[1]:.2f}")
