
# =====================================================
# TASK 1: DATA CLEANING AND PREPROCESSING
# Dataset: Titanic Dataset
# =====================================================

# STEP 0: IMPORT LIBRARIES

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import MinMaxScaler, StandardScaler


# =====================================================
# STEP 1: LOAD AND EXPLORE DATASET
# =====================================================

df = pd.read_csv('Titanic-Dataset.csv')

print("\n========== FIRST FIVE ROWS ==========")
print(df.head())

print("\n========== DATASET SHAPE ==========")
print(df.shape)

print("\n========== COLUMN NAMES ==========")
print(df.columns)

print("\n========== DATASET INFORMATION ==========")
df.info()

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe())

print("\n========== MISSING VALUE PERCENTAGE ==========")
missing_percentage = (df.isnull().sum() / len(df)) * 100
print(missing_percentage)


# =====================================================
# STEP 2: HANDLE MISSING VALUES
# =====================================================

# Fill missing Age values using median
df['Age'] = df['Age'].fillna(df['Age'].median())

# Drop Cabin because it contains many missing values
df = df.drop(columns=['Cabin'])

# Fill missing Embarked values using mode
df['Embarked'] = df['Embarked'].fillna(
    df['Embarked'].mode()[0]
)

print("\n========== MISSING VALUES AFTER CLEANING ==========")
print(df.isnull().sum())

print("\n========== UPDATED DATASET SHAPE ==========")
print(df.shape)

print("\n========== CLEANED DATASET INFORMATION ==========")
df.info()

df.to_csv('titanic_missing_values_cleaned.csv', index=False)

print("\nMissing Value Handling Completed Successfully!")


# =====================================================
# STEP 3: CATEGORICAL ENCODING
# =====================================================

print("\n========== CATEGORICAL COLUMNS BEFORE ENCODING ==========")
print(df[['Sex', 'Embarked']].head())

# Apply One-Hot Encoding
df = pd.get_dummies(
    df,
    columns=['Sex', 'Embarked'],
    drop_first=True,
    dtype=int
)

print("\n========== DATASET AFTER ENCODING ==========")
print(df.head())

print("\n========== UPDATED COLUMN NAMES ==========")
print(df.columns)

df.to_csv('titanic_encoded.csv', index=False)

print("\nCategorical Encoding Completed Successfully!")


# =====================================================
# STEP 4: NORMALIZATION AND STANDARDIZATION
# =====================================================

# Select numerical columns
numerical_columns = ['Age', 'Fare', 'SibSp', 'Parch']

# Normalization using MinMaxScaler
minmax_scaler = MinMaxScaler()

df_normalized = df.copy()

df_normalized[numerical_columns] = minmax_scaler.fit_transform(
    df_normalized[numerical_columns]
)

print("\n========== NORMALIZED DATA ==========")
print(df_normalized[numerical_columns].head())

df_normalized.to_csv('titanic_normalized.csv', index=False)


# Standardization using StandardScaler
standard_scaler = StandardScaler()

df_standardized = df.copy()

df_standardized[numerical_columns] = standard_scaler.fit_transform(
    df_standardized[numerical_columns]
)

print("\n========== STANDARDIZED DATA ==========")
print(df_standardized[numerical_columns].head())

df_standardized.to_csv('titanic_standardized.csv', index=False)

print("\nNormalization and Standardization Completed Successfully!")


# =====================================================
# STEP 5: OUTLIER VISUALIZATION USING BOXPLOTS
# =====================================================

outlier_columns = ['Age', 'Fare', 'SibSp', 'Parch']

plt.figure(figsize=(12, 8))

for i, column in enumerate(outlier_columns):
    plt.subplot(2, 2, i + 1)
    sns.boxplot(x=df[column])
    plt.title(f'Boxplot of {column}')

plt.tight_layout()
plt.show()


# =====================================================
# STEP 6: OUTLIER REMOVAL USING IQR METHOD
# =====================================================

df_outlier_removed = df.copy()

for column in outlier_columns:

    # Calculate Q1 and Q3
    Q1 = df_outlier_removed[column].quantile(0.25)
    Q3 = df_outlier_removed[column].quantile(0.75)

    # Calculate IQR
    IQR = Q3 - Q1

    # Calculate lower and upper limits
    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR

    # Remove rows containing outliers
    df_outlier_removed = df_outlier_removed[
        (df_outlier_removed[column] >= lower_limit) &
        (df_outlier_removed[column] <= upper_limit)
    ]


# Display dataset shapes
print("\n========== DATASET BEFORE OUTLIER REMOVAL ==========")
print(df.shape)

print("\n========== DATASET AFTER OUTLIER REMOVAL ==========")
print(df_outlier_removed.shape)

# Save final dataset
df_outlier_removed.to_csv(
    'titanic_outliers_removed.csv',
    index=False
)

print("\nOutlier Detection and Removal Completed Successfully!")
print("Final dataset saved successfully!")


# =====================================================
# PROJECT COMPLETED
# =====================================================
print("\n==========================================")
print("TASK 1 DATA CLEANING COMPLETED SUCCESSFULLY")
print("==========================================")
