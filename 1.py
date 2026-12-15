```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

np.random.seed(42)


n = 500

df = pd.DataFrame({
    'Category': np.random.choice(
        ['Electronics', 'Clothing', 'Grocery', 'Furniture'], n
    ),
    'Store': np.random.choice(
        ['Store_A', 'Store_B', 'Store_C'], n
    ),
    'Units_Sold': np.random.poisson(20, n),
    'Unit_Price': np.random.uniform(10, 500, n),
    'Discount': np.random.uniform(0, 40, n)
})

df['Revenue'] = (
    df['Units_Sold'] *
    df['Unit_Price'] *
    (1 - df['Discount'] / 100)
)

print(df.head())

print("\nSummary:")
print(df.describe())

num = ['Units_Sold', 'Unit_Price', 'Discount', 'Revenue']


df[num].hist(figsize=(10, 6))
plt.suptitle("Distribution of Numerical Features")
plt.show()


plt.figure(figsize=(10, 5))
sns.boxplot(data=df[num])
plt.title("Boxplots - Outlier Detection")
plt.show()


sns.scatterplot(
    data=df,
    x='Unit_Price',
    y='Revenue',
    hue='Category'
)
plt.title("Unit Price vs Revenue")
plt.show()


sns.heatmap(
    df[num].corr(),
    annot=True,
    cmap='coolwarm'
)
plt.title("Correlation Matrix")
plt.show()
