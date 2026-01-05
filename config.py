"""
Configuration file for Titanic Survival Prediction Project
Contains all constants and configuration parameters
"""

import os
from pathlib import Path

# Project Paths
BASE_DIR = Path(__file__).parent
RAW_DATA_DIR = BASE_DIR / "raw"
PROCESSED_DATA_DIR = BASE_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Create directories if they don't exist
for directory in [PROCESSED_DATA_DIR, MODELS_DIR, REPORTS_DIR, FIGURES_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Data Files
TRAIN_FILE = RAW_DATA_DIR / "train.csv"
TEST_FILE = RAW_DATA_DIR / "test.csv"
SUBMISSION_FILE = RAW_DATA_DIR / "gender_submission.csv"

# Processed Data Files
TRAIN_PROCESSED = PROCESSED_DATA_DIR / "train_processed.csv"
TEST_PROCESSED = PROCESSED_DATA_DIR / "test_processed.csv"

# Model Files
BEST_MODEL_FILE = MODELS_DIR / "best_model.pkl"
SCALER_FILE = MODELS_DIR / "scaler.pkl"
FEATURE_NAMES_FILE = MODELS_DIR / "feature_names.pkl"

# Feature Engineering Parameters
AGE_BINS = [0, 12, 18, 35, 60, 100]
AGE_LABELS = ['Child', 'Teen', 'Adult', 'Middle_Aged', 'Senior']

FARE_BINS = [0, 7.91, 14.454, 31, 513]
FARE_LABELS = ['Low', 'Medium', 'High', 'Very_High']

# Model Parameters
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

# Model Hyperparameters for Grid Search
MODEL_PARAMS = {
    'logistic_regression': {
        'C': [0.01, 0.1, 1, 10, 100],
        'penalty': ['l2'],
        'solver': ['lbfgs'],
        'max_iter': [1000]
    },
    'random_forest': {
        'n_estimators': [100, 200, 300],
        'max_depth': [None, 10, 20, 30],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    },
    'gradient_boosting': {
        'n_estimators': [100, 200],
        'learning_rate': [0.01, 0.1, 0.2],
        'max_depth': [3, 5, 7],
        'subsample': [0.8, 1.0]
    },
    'svm': {
        'C': [0.1, 1, 10],
        'kernel': ['rbf', 'linear'],
        'gamma': ['scale', 'auto']
    }
}

# Feature columns
NUMERIC_FEATURES = ['Age', 'Fare', 'SibSp', 'Parch', 'FamilySize']
CATEGORICAL_FEATURES = ['Pclass', 'Sex', 'Embarked', 'Title']

# Plotly Theme
PLOTLY_THEME = 'plotly_white'
COLOR_PALETTE = ['#636EFA', '#EF553B', '#00CC96', '#AB63FA', '#FFA15A']
