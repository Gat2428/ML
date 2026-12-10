import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture

data = pd.read_csv("telecom_customer_dataset.csv")

X = StandardScaler().fit_transform(data)
gmm = GaussianMixture(n_components=3, random_state=42)
data["Segment"] = gmm.fit_predict(X)
prob = gmm.predict_proba(X)
print("\nCustomer Segment Summary:")
print(data.groupby("Segment").mean(numeric_only=True).round(2))

data["Membership_Probability"] = prob.max(axis=1).round(2)
print("\nSample Customer Assignments:")
print(data.head(10)) 

print("\nSegment Interpretation:")
for s, row in data.groupby("Segment").mean(numeric_only=True).iterrows():
 print(f"\nSegment {s}:")
 print(row.round(2)) 
