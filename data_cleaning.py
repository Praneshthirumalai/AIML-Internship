# STEP 1: IMPORT REQUIRED LIBRARIES
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# STEP 2: LOAD THE DATASET
df = pd.read_csv('Titanic-Dataset.csv')
print("\n========== FIRST FIVE ROWS ==========")
print(df.head())
# STEP 3: EXPLORATORY DATA ANALYSIS (EDA)
# 3.1 Check dataset shape
print("\n========== DATASET SHAPE ==========")
print(df.shape)
# 3.2 Display column names
print("\n========== COLUMN NAMES ==========")
print(df.columns)
# 3.3 Check dataset information
print("\n========== DATASET INFORMATION ==========")
df.info()
# 3.4 Check missing values
print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())
# 3.5 Statistical summary
print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe())
# STEP 3.6: MISSING VALUE PERCENTAGE

print("\n========== MISSING VALUE PERCENTAGE ==========")

missing_percentage = (df.isnull().sum() / len(df)) * 100

print(missing_percentage)

# STEP 3.7: HANDLE MISSING VALUES\

# Fill missing Age values using Median
df['Age'] = df['Age'].fillna(df['Age'].median())
# Remove Cabin column because it has many missing values
df = df.drop(columns=['Cabin'])
# Fill missing Embarked values using Mode
df['Embarked'] = df['Embarked'].fillna(
    df['Embarked'].mode()[0]
)

# STEP 3.8: VERIFY CLEANED DATA
print("\n========== MISSING VALUES AFTER CLEANING ==========")
print(df.isnull().sum())
print("\n========== UPDATED DATASET SHAPE ==========")
print(df.shape)
print("\n========== CLEANED DATASET INFORMATION ==========")
df.info()
# STEP 3.9: SAVE CLEANED DATASET
df.to_csv('titanic_missing_values_cleaned.csv', index=False)
print("\nMissing Value Handling Completed Successfully!")
print("Cleaned dataset saved successfully.")
