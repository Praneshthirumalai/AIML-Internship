# AIML Internship – Task 1
## Data Cleaning and Preprocessing Using Python

### 1. Project Overview

This project focuses on performing data cleaning and preprocessing on the Titanic dataset using Python.

The main objective is to understand the dataset, handle missing values, convert categorical data into numerical format, scale numerical features, and identify and remove potential outliers.

### 2. Dataset Information

- **Dataset:** Titanic Dataset
- **Original Rows:** 891
- **Original Columns:** 12
- **File:** `Titanic-Dataset.csv`

### 3. Technologies and Libraries Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

### 4. Tasks Performed

#### Step 1: Data Loading and Exploration

- Imported the Titanic dataset using Pandas.
- Displayed the first five rows.
- Checked dataset dimensions and column names.
- Examined data types and statistical summaries.
- Identified missing values.

#### Step 2: Missing Value Handling

- Filled missing Age values using the median.
- Dropped the Cabin column because approximately 77.10% of its values were missing.
- Filled missing Embarked values using the mode.
- Verified that no missing values remained.

#### Step 3: Categorical Encoding

Applied One-Hot Encoding to categorical columns:

- Sex
- Embarked

Generated numerical columns:
- `Sex_male`
- `Embarked_Q`
- `Embarked_S`

#### Step 4: Normalization and Standardization

Applied two feature-scaling techniques:

**Normalization**
- Used MinMaxScaler.
- Scaled selected numerical features into the range 0 to 1.

**Standardization**
- Used StandardScaler.
- Transformed selected numerical features to have approximately zero mean and unit variance.

Selected features:
- Age
- Fare
- SibSp
- Parch

#### Step 5: Outlier Visualization

- Created boxplots using Seaborn.
- Visualized potential outliers in Age, Fare, SibSp, and Parch.

#### Step 6: Outlier Detection and Removal

- Used the Interquartile Range (IQR) method.
- Calculated Q1, Q3, and IQR.
- Identified potential outliers using the 1.5 × IQR rule.
- Removed rows outside the calculated limits.

### 5. Project Results

| Description | Result |
|---|---:|
| Original records | 891 |
| Records after outlier removal | 577 |
| Records removed | 314 |
| Original columns | 12 |

**Note:** IQR-based filtering removed potential outliers. These records may include valid passengers, so outlier removal should be evaluated carefully in real-world machine-learning projects.

### 6. Generated Files

| File Name | Description |
|---|---|
| `Titanic-Dataset.csv` | Original dataset |
| `data_cleaning.py` | Complete Python source code |
| `titanic_missing_values_cleaned.csv` | Dataset after missing-value handling |
| `titanic_encoded.csv` | Dataset after categorical encoding |
| `titanic_normalized.csv` | Normalized dataset |
| `titanic_standardized.csv` | Standardized dataset |
| `titanic_outliers_removed.csv` | Dataset after IQR filtering |

### 7. How to Run the Project
Install the required libraries:

pip install pandas numpy matplotlib seaborn scikit-learn

Run the Python program:

python data_cleaning.py

8. Conclusion

Successfully completed the data cleaning and preprocessing workflow using Python. The project provided practical experience in data exploration, missing-value handling, categorical encoding, feature scaling, data visualization, and outlier detection.

9. Author

Pranesh Thirumalai

GitHub: Praneshthirumalai
