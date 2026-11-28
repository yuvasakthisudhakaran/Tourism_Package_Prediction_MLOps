
# ============================================================
# TOURISM PACKAGE PREDICTION
# MODEL TRAINING, HYPERPARAMETER TUNING AND MLFLOW TRACKING
# ============================================================

# ------------------------------------------------------------
# 1. Import required libraries
# ------------------------------------------------------------

import os
import warnings
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import numpy as np

from xgboost import XGBClassifier

# Data preprocessing utilities
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Classification algorithms
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# Model tuning and evaluation utilities
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

# Suppress unnecessary warning messages
warnings.filterwarnings("ignore")


# ------------------------------------------------------------
# 2. Define project paths and experiment configuration
# ------------------------------------------------------------

# Define the location of the model building and deployment folders
DATA_DIR = "tourism_project/model_building"
MODEL_DIR = "tourism_project/deployment"

# Define paths for the training and testing datasets
XTRAIN_PATH = "Xtrain.csv"
XTEST_PATH = "Xtest.csv"
YTRAIN_PATH = "ytrain.csv"
YTEST_PATH = "ytest.csv"

# Create the deployment directory if it does not exist
os.makedirs(MODEL_DIR, exist_ok=True)

# Configure MLflow experiment tracking
mlflow.set_tracking_uri("file:./mlruns")
mlflow.set_experiment("Tourism_Package_Prediction")

# Set a fixed random state to ensure reproducibility
RANDOM_STATE = 42


# ------------------------------------------------------------
# 3. Load training and testing datasets
# ------------------------------------------------------------

# Load the independent variables from the CSV files
X_train = pd.read_csv(XTRAIN_PATH)
X_test = pd.read_csv(XTEST_PATH)

# Load the target variables and convert them into Series
y_train = pd.read_csv(YTRAIN_PATH).squeeze("columns")
y_test = pd.read_csv(YTEST_PATH).squeeze("columns")

# Display the dimensions of the loaded datasets
print("TRAINING AND TESTING DATA")
print("-" * 45)
print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
print("y_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)

# Verify that feature and target dimensions are consistent
assert len(X_train) == len(y_train), "Training dimensions do not match."
assert len(X_test) == len(y_test), "Testing dimensions do not match."


# ------------------------------------------------------------
# 4. Identify numerical and categorical features
# ------------------------------------------------------------

# Identify numerical columns for numerical preprocessing
numerical_features = X_train.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

# Identify categorical columns for categorical preprocessing
categorical_features = X_train.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

# Display the identified feature groups
print("\nNumerical features:", numerical_features)
print("\nCategorical features:", categorical_features)


# ------------------------------------------------------------
# 5. Build preprocessing pipelines
# ------------------------------------------------------------

# Replace missing numerical values using median imputation
# Standardize numerical features using StandardScaler
numerical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Replace missing categorical values using the most frequent value
# Convert categorical variables into numerical representations
categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Apply numerical and categorical transformations separately
preprocessor = ColumnTransformer(transformers=[
    ("numerical", numerical_pipeline, numerical_features),
    ("categorical", categorical_pipeline, categorical_features)
])


# ------------------------------------------------------------
# 6. Define classification models and hyperparameter grids
# ------------------------------------------------------------

# Logistic Regression is used as the baseline classification model
logistic_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=RANDOM_STATE
    ))
])

# Random Forest captures non-linear relationships in the dataset
random_forest_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    ))
])

# XGBoost uses gradient boosting for classification
xgboost_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", XGBClassifier(
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=1
    ))
])

# Define the hyperparameter combinations for each algorithm
model_configurations = {

    "Logistic_Regression": {
        "pipeline": logistic_pipeline,
        "parameters": {
            "model__C": [0.1, 1, 10],
            "model__solver": ["liblinear", "lbfgs"]
        }
    },

    "Random_Forest": {
        "pipeline": random_forest_pipeline,
        "parameters": {
            "model__n_estimators": [100, 200],
            "model__max_depth": [None, 10],
            "model__min_samples_split": [2, 5]
        }
    },

    "XGBoost": {
        "pipeline": xgboost_pipeline,
        "parameters": {
            "model__n_estimators": [100, 200],
            "model__max_depth": [3, 5],
            "model__learning_rate": [0.05, 0.1]
        }
    }
}


# ------------------------------------------------------------
# 7. Configure cross-validation and experiment tracking
# ------------------------------------------------------------

# Use stratified cross-validation to preserve class proportions
cross_validation = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)

# Store evaluation results for all classification models
experiment_results = []

# Initialize variables to identify the best-performing model
best_overall_score = -1
best_overall_model = None
best_overall_name = None


# ------------------------------------------------------------
# 8. Train, tune and evaluate classification models
# ------------------------------------------------------------

# Iterate through each model configuration
for model_name, configuration in model_configurations.items():

    print("\n" + "=" * 60)
    print("MODEL:", model_name)
    print("=" * 60)

    # Start a separate MLflow experiment run for each model
    with mlflow.start_run(run_name=model_name):

        # Log model configuration and experiment details
        mlflow.log_param("model_name", model_name)
        mlflow.log_param("cross_validation_folds", 5)
        mlflow.log_param("selection_metric", "f1")

        # Configure GridSearchCV to identify optimal hyperparameters
        grid_search = GridSearchCV(
            estimator=configuration["pipeline"],
            param_grid=configuration["parameters"],
            scoring="f1",
            cv=cross_validation,
            n_jobs=-1,
            refit=True,
            verbose=1
        )

        # Train and tune the model using training data only
        grid_search.fit(X_train, y_train)

        # Retrieve the best estimator and selected hyperparameters
        best_model = grid_search.best_estimator_
        best_parameters = grid_search.best_params_
        best_cv_score = grid_search.best_score_

        # Generate predictions using the independent test dataset
        y_pred = best_model.predict(X_test)

        # Calculate predicted probabilities for ROC-AUC evaluation
        y_probability = best_model.predict_proba(X_test)[:, 1]

        # Calculate classification performance metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(
            y_test, y_pred, zero_division=0
        )
        recall = recall_score(
            y_test, y_pred, zero_division=0
        )
        f1 = f1_score(
            y_test, y_pred, zero_division=0
        )
        roc_auc = roc_auc_score(y_test, y_probability)

        # Log the selected hyperparameters in MLflow
        mlflow.log_params(best_parameters)

        # Log cross-validation and test evaluation metrics
        mlflow.log_metric("best_cv_f1", best_cv_score)
        mlflow.log_metric("test_accuracy", accuracy)
        mlflow.log_metric("test_precision", precision)
        mlflow.log_metric("test_recall", recall)
        mlflow.log_metric("test_f1", f1)
        mlflow.log_metric("test_roc_auc", roc_auc)

        # Generate training predictions for model signature inference
        training_predictions = best_model.predict(X_train)

        # Infer the model input and output signature
        signature = mlflow.models.infer_signature(
            X_train,
            training_predictions
        )

        # Select five training records as an example input
        input_example = X_train.head(5)

        # Log the trained model with its signature and input example
        mlflow.sklearn.log_model(
            sk_model=best_model,
            name="model",
            signature=signature,
            input_example=input_example
        )

        # Display the selected hyperparameters and evaluation results
        print("\nBest Parameters:", best_parameters)
        print("Best Cross-Validation F1:", round(best_cv_score, 4))
        print("Test Accuracy:", round(accuracy, 4))
        print("Test Precision:", round(precision, 4))
        print("Test Recall:", round(recall, 4))
        print("Test F1-Score:", round(f1, 4))
        print("Test ROC-AUC:", round(roc_auc, 4))

        # Display the detailed classification report
        print("\nClassification Report:")
        print(
            classification_report(
                y_test,
                y_pred,
                zero_division=0
            )
        )

        # Display the confusion matrix
        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, y_pred))

        # Store model performance metrics for comparison
        experiment_results.append({
            "Model": model_name,
            "Best_CV_F1": best_cv_score,
            "Test_Accuracy": accuracy,
            "Test_Precision": precision,
            "Test_Recall": recall,
            "Test_F1": f1,
            "Test_ROC_AUC": roc_auc
        })

        # Select the model with the highest cross-validation F1-score
        if best_cv_score > best_overall_score:
            best_overall_score = best_cv_score
            best_overall_model = best_model
            best_overall_name = model_name


# ------------------------------------------------------------
# 9. Compare the performance of all trained models
# ------------------------------------------------------------

# Convert the experiment results into a comparison DataFrame
results_df = pd.DataFrame(experiment_results)

# Sort models based on their cross-validation F1-score
results_df = results_df.sort_values(
    by="Best_CV_F1",
    ascending=False
).reset_index(drop=True)

# Display the final model performance comparison
print("\nMODEL PERFORMANCE COMPARISON")
print("-" * 60)
print(results_df.to_string(index=False))


# ------------------------------------------------------------
# 10. Save the best-performing model for deployment
# ------------------------------------------------------------

# Define the output path for the selected model
best_model_path = os.path.join(
    MODEL_DIR,
    "best_tourism_model.pkl"
)

# Save the complete preprocessing and classification pipeline
joblib.dump(best_overall_model, best_model_path)

# Define the output path for the model comparison results
results_path = os.path.join(
    MODEL_DIR,
    "model_comparison.csv"
)

# Save the performance comparison as a CSV file
results_df.to_csv(results_path, index=False)


# ------------------------------------------------------------
# 11. Display final training summary
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("MODEL TRAINING COMPLETED")
print("=" * 60)

# Display the selected model and its cross-validation score
print("Selected Model:", best_overall_name)
print("Best Cross-Validation F1:", round(best_overall_score, 4))

# Display the saved model and comparison file paths
print("Saved Model:", best_model_path)
print("Saved Comparison:", results_path)

# Display MLflow experiment tracking information
print("\nMLflow experiment:", "Tourism_Package_Prediction")
print("MLflow tracking directory: ./mlruns")
