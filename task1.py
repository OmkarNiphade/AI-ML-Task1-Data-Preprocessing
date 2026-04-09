# Import libraries
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv("titanic.csv")

# 1. Explore data
print(df.info())
print(df.isnull().sum())

# 2. Handle Missing Values
df['Age'].fillna(df['Age'].median(), inplace=True)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)
df.drop(columns=['Cabin'], inplace=True)

# 3. Encode Categorical Data
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
df = pd.get_dummies(df, columns=['Embarked'], drop_first=True)

# 4. Feature Scaling
scaler = StandardScaler()
df[['Age', 'Fare']] = scaler.fit_transform(df[['Age', 'Fare']])

# 5. Outlier Detection (Boxplot)
sns.boxplot(df['Fare'])
plt.title("Outliers in Fare")
plt.show()

# Remove outliers
df = df[df['Fare'] < 3]

# Final cleaned dataset
print("Cleaned Data:")
print(df.head())

# Save cleaned data
df.to_csv("cleaned_titanic.csv", index=False)