import pandas as pd
import numpy as np
import matplotlib.pyplot as plt;
import seaborn as sns;
df=pd.read_csv('Titanic-Dataset.csv')
print(df.head())
print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns)


# Step 2.3: Check dataset information

print("\nDataset Information:")
df.info()

# Step 2.4: Find missing values

print("\nMissing Values:")
print(df.isnull().sum())


# Step 2.5: Statistical summary

print("\nStatistical Summary:")
print(df.describe())
