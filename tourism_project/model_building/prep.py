
# ============================================================
# TOURISM PACKAGE PREDICTION - DATA PREPARATION
# ============================================================

import os
import pandas as pd

from sklearn.model_selection import train_test_split

# ------------------------------------------------------------
# 1. Define paths and configuration
# ------------------------------------------------------------

DATA_PATH = "tourism_project/data/tourism.csv"

TARGET = "ProdTaken"

TEST_SIZE = 0.20
RANDOM_STATE = 42

# ------------------------------------------------------------
# 2. Load the original dataset
# ------------------------------------------------------------

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}"
    )

df = pd.read_csv(DATA_PATH)

print("Original Dataset Shape:", df.shape)

# ------------------------------------------------------------
# 3. Remove unnecessary identifier columns
# ------------------------------------------------------------

# Unnamed: 0 is an unnecessary index column.
# CustomerID is a unique identifier and is not a
# meaningful predictive feature.

columns_to_drop = ["Unnamed: 0", "CustomerID"]

df.drop(
    columns=columns_to_drop,
    errors="ignore",
    inplace=True
)

print("\nShape after removing unnecessary columns:", df.shape)

# ------------------------------------------------------------
# 4. Standardize categorical values
# ------------------------------------------------------------

# Correct inconsistent gender entries.
df["Gender"] = df["Gender"].replace({
    "Fe Male": "Female"
})

# Standardize marital status categories.
df["MaritalStatus"] = df["MaritalStatus"].replace({
    "Unmarried": "Single"
})

# Standardize occupation entries.
df["Occupation"] = df["Occupation"].replace({
    "Free Lancer": "Freelancer"
})

print("\nCategorical values standardized successfully.")

# ------------------------------------------------------------
# 5. Remove post-interaction variables
# ------------------------------------------------------------

# The business objective is to identify potential buyers
# before contacting them.
#
# These variables are generated during or after customer
# interaction and could introduce data leakage.

post_interaction_columns = [
    "TypeofContact",
    "DurationOfPitch",
    "NumberOfFollowups",
    "ProductPitched",
    "PitchSatisfactionScore"
]

df.drop(
    columns=post_interaction_columns,
    errors="ignore",
    inplace=True
)

print("\nPost-interaction variables removed.")

# ------------------------------------------------------------
# 6. Validate the cleaned dataset
# ------------------------------------------------------------

if TARGET not in df.columns:
    raise ValueError(
        f"Target column {TARGET} is missing."
    )

if df[TARGET].isnull().any():
    raise ValueError("Target variable contains missing values.")

if df.isnull().any().any():
    raise ValueError(
        "Missing values detected. Review the dataset."
    )
# Analyse repeated customer profiles after feature selection
target_col = "ProdTaken"

feature_cols = [col for col in df.columns if col != target_col]

repeated_profiles = df.duplicated(subset=feature_cols).sum()
exact_cleaned_duplicates = df.duplicated().sum()

# Check whether identical feature profiles have different target labels
conflicting_profiles = (
    df.groupby(feature_cols, dropna=False)[target_col]
      .nunique()
      .gt(1)
      .sum()
)

print("\nDUPLICATE PROFILE ANALYSIS")
print("--------------------------------")
print("Repeated feature profiles:", repeated_profiles)
print("Exact duplicate rows after cleaning:", exact_cleaned_duplicates)
print("Profiles with conflicting target labels:", conflicting_profiles)

print("\nRepeated profiles will be retained because they may represent different customers.")

print("\nCleaned Dataset Shape:", df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:", df.duplicated().sum())

# ------------------------------------------------------------
# 7. Separate independent and dependent variables
# ------------------------------------------------------------

X = df.drop(columns=[TARGET])
y = df[TARGET]

print("\nFeature Matrix Shape:", X.shape)
print("Target Variable Shape:", y.shape)

# ------------------------------------------------------------
# 8. Split the data into training and testing sets
# ------------------------------------------------------------

# Stratification preserves the target class distribution
# in both training and testing datasets.

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

print("\nTraining and Testing Split Completed.")

print("Training Features:", X_train.shape)
print("Testing Features:", X_test.shape)

print("Training Target:", y_train.shape)
print("Testing Target:", y_test.shape)

# ------------------------------------------------------------
# 9. Display target distribution
# ------------------------------------------------------------

print("\nTraining Target Distribution (%):")

print(
    (y_train.value_counts(normalize=True) * 100).round(2)
)

print("\nTesting Target Distribution (%):")

print(
    (y_test.value_counts(normalize=True) * 100).round(2)
)

# ------------------------------------------------------------
# 10. Save the datasets locally
# ------------------------------------------------------------

X_train.to_csv("Xtrain.csv", index=False)

X_test.to_csv("Xtest.csv", index=False)

y_train.to_frame(name=TARGET).to_csv(
    "ytrain.csv", index=False
)

y_test.to_frame(name=TARGET).to_csv(
    "ytest.csv", index=False
)

print("\nAll four datasets saved successfully!")

print("\nSaved Files:")
print("- Xtrain.csv")
print("- Xtest.csv")
print("- ytrain.csv")
print("- ytest.csv")

print("\nDATA PREPARATION COMPLETED SUCCESSFULLY.")
