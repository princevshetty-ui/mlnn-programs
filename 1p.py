import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler

# Load dataset
df = pd.read_csv("diabetes.csv")

# Handle missing values
cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
df[cols] = df[cols].replace(0, np.nan)
df[cols] = df[cols].fillna(df[cols].median())

# Encode categorical variables
df = pd.get_dummies(df, drop_first=True)

# Summary statistics
print(df.describe())

# Normalize data
X = df.drop('Outcome', axis=1)
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

print("Normalized Data:")
print(X_scaled)

# Visualizations
df.hist(figsize=(10, 8))
plt.tight_layout()
plt.show()

df['Outcome'].value_counts().plot(kind='bar')
plt.title("Diabetes Outcome")
plt.show()