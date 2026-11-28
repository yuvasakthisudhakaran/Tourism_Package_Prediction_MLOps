
import os
import pandas as pd

# Define the dataset location
DATA_PATH = "tourism_project/data/tourism.csv"

# Define the expected business columns
EXPECTED_COLUMNS = [
    "CustomerID",
    "ProdTaken",
    "Age",
    "TypeofContact",
    "CityTier",
    "DurationOfPitch",
    "Occupation",
    "Gender",
    "NumberOfPersonVisiting",
    "NumberOfFollowups",
    "ProductPitched",
    "PreferredPropertyStar",
    "MaritalStatus",
    "NumberOfTrips",
    "Passport",
    "PitchSatisfactionScore",
    "OwnCar",
    "NumberOfChildrenVisiting",
    "Designation",
    "MonthlyIncome"
]

# Check whether the dataset exists
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"Dataset not found at {DATA_PATH}"
    )

# Load the dataset
df = pd.read_csv(DATA_PATH)

# Validate the expected columns
missing_columns = [
    col for col in EXPECTED_COLUMNS
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing expected columns: {missing_columns}"
    )

# Identify unexpected columns
unexpected_columns = [
    col for col in df.columns
    if col not in EXPECTED_COLUMNS
]

print("DATA REGISTRATION SUCCESSFUL")
print("-" * 50)

# Display dataset information
print("Dataset Shape:", df.shape)

print("\nExpected Columns Validation: PASSED")

if unexpected_columns:
    print("\nAdditional columns detected:", unexpected_columns)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nData Types:")
print(df.dtypes)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:", df.duplicated().sum())

# Display target variable distribution
print("\nTarget Variable Distribution:")
print(df["ProdTaken"].value_counts())

print("\nTarget Variable Percentage:")
print(
    df["ProdTaken"].value_counts(normalize=True) * 100
)

print("\nData registration and validation completed.")
