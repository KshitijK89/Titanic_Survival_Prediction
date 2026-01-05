# 🚢 Titanic Survival Prediction - Industry Standard ML Project

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.29-red)](https://streamlit.io/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3-orange)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

A comprehensive, production-ready machine learning project that predicts passenger survival on the Titanic using industry-standard practices, featuring data preprocessing, multiple ML models, explainability, and an interactive web interface.

## 📋 Table of Contents

- [Project Overview](#project-overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Dataset](#dataset)
- [Model Performance](#model-performance)
- [Technologies Used](#technologies-used)
- [Project Workflow](#project-workflow)
- [Contributing](#contributing)

## 🎯 Project Overview

The RMS Titanic sank on April 15, 1912, resulting in the tragic loss of 1502 out of 2224 passengers and crew. This project uses machine learning to predict whether a passenger would have survived based on features like age, gender, class, fare, and other information.

### Key Objectives

1. **Data Cleaning & Preprocessing**: Handle missing values and prepare data for analysis
2. **Feature Engineering**: Create meaningful features to improve model performance
3. **Exploratory Data Analysis**: Visualize patterns and insights using interactive plots
4. **Model Building**: Train and evaluate multiple ML algorithms
5. **Model Explainability**: Understand predictions using SHAP and LIME
6. **Interactive UI**: Web application for predictions with filtering and sorting

## ✨ Features

### Core Features

- ✅ **Comprehensive Data Preprocessing**
  - Intelligent missing value imputation
  - Feature engineering (family size, titles, age groups)
  - Categorical encoding and feature scaling

- ✅ **Multiple ML Models**
  - Logistic Regression
  - Random Forest Classifier
  - Gradient Boosting Classifier
  - Support Vector Machine (SVM)

- ✅ **Model Optimization**
  - Hyperparameter tuning with GridSearchCV
  - Cross-validation for robust evaluation
  - Model comparison and selection

- ✅ **Model Explainability**
  - SHAP (SHapley Additive exPlanations) values
  - LIME (Local Interpretable Model-agnostic Explanations)
  - Feature importance analysis

- ✅ **Interactive Web Interface**
  - Single passenger prediction
  - Batch predictions with filtering
  - Custom sorting options
  - Interactive visualizations
  - Export results

- ✅ **Professional Visualizations**
  - Plotly-based interactive charts
  - EDA dashboards
  - Model performance comparisons
  - ROC curves and confusion matrices

## 📁 Project Structure

```
titanic-survival-prediction/
│
├── raw/                          # Raw dataset files
│   ├── train.csv
│   ├── test.csv
│   └── gender_submission.csv
│
├── processed/                    # Processed data files
│   ├── X_train.csv
│   ├── X_test.csv
│   ├── y_train.csv
│   └── predictions.csv
│
├── models/                       # Saved models
│   ├── best_model.pkl
│   ├── scaler.pkl
│   └── feature_names.pkl
│
├── reports/                      # Generated reports and visualizations
│   ├── figures/
│   ├── model_comparison.html
│   ├── confusion_matrices.html
│   ├── roc_curves.html
│   ├── shap_summary.html
│   └── feature_importance_comparison.html
│
├── config.py                     # Configuration and constants
├── preprocessing.py              # Data preprocessing module
├── train_models.py              # Model training and evaluation
├── explainability.py            # Model explainability module
├── app.py                       # Streamlit web application
│
├── Titanic_Analysis.ipynb       # Jupyter notebook for analysis
├── requirements.txt             # Python dependencies
├── README.md                    # This file
└── .gitignore                   # Git ignore file
```

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Step-by-Step Installation

1. **Clone the repository** (or download the project)

```bash
cd "d:\KTJ budhhi data science"
```

2. **Create a virtual environment** (recommended)

```bash
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate

# On macOS/Linux:
source venv/bin/activate
```

3. **Install required packages**

```bash
pip install -r requirements.txt
```

4. **Verify installation**

```bash
python -c "import pandas; import sklearn; import streamlit; print('Installation successful!')"
```

## 💻 Usage

### Option 1: Complete Pipeline (Recommended for First Run)

Run the complete pipeline to preprocess data, train models, and generate explanations:

```bash
# Step 1: Preprocess the data
python preprocessing.py

# Step 2: Train models
python train_models.py

# Step 3: Generate model explanations
python explainability.py

# Step 4: Launch web application
streamlit run app.py
```

### Option 2: Quick Start (After First Run)

If you've already run the pipeline once:

```bash
streamlit run app.py
```

### Option 3: Jupyter Notebook Analysis

For interactive analysis:

```bash
jupyter notebook Titanic_Analysis.ipynb
```

### Using the Web Application

1. **Home Page**: Overview and quick statistics
2. **Single Prediction**: Enter passenger details for individual predictions
3. **Batch Predictions**: 
   - Generate predictions for test dataset
   - Filter by class, gender, age, survival status
   - Sort by any column
   - Export filtered results
4. **Data Exploration**: Interactive EDA visualizations
5. **About**: Project documentation

## 📊 Dataset

### Source

Kaggle Titanic Dataset: [Machine Learning from Disaster](https://www.kaggle.com/c/titanic)

### Features

| Feature | Description | Type |
|---------|-------------|------|
| PassengerId | Unique identifier | Integer |
| Pclass | Passenger class (1st, 2nd, 3rd) | Integer |
| Name | Passenger name | String |
| Sex | Gender (male/female) | String |
| Age | Age in years | Float |
| SibSp | Number of siblings/spouses aboard | Integer |
| Parch | Number of parents/children aboard | Integer |
| Ticket | Ticket number | String |
| Fare | Passenger fare | Float |
| Cabin | Cabin number | String |
| Embarked | Port of embarkation (C/Q/S) | String |
| Survived | Survival status (0/1) | Integer |

### Engineered Features

- **FamilySize**: SibSp + Parch + 1
- **IsAlone**: Whether passenger traveled alone
- **Title**: Extracted from name (Mr., Mrs., Miss, Master, etc.)
- **AgeGroup**: Binned age categories
- **FareGroup**: Binned fare categories
- **Age_Class**: Interaction between age and class
- **Fare_Per_Person**: Fare divided by family size

## 📈 Model Performance

### Model Comparison

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| Logistic Regression | ~0.80 | ~0.78 | ~0.75 | ~0.76 |
| Random Forest | ~0.82 | ~0.81 | ~0.78 | ~0.79 |
| Gradient Boosting | ~0.83 | ~0.82 | ~0.79 | ~0.80 |
| SVM | ~0.81 | ~0.79 | ~0.77 | ~0.78 |

*Note: Actual performance may vary based on random state and hyperparameters*

### Key Insights

- **Gender** is the most important predictor (females had higher survival rates)
- **Passenger Class** significantly affects survival (1st class > 2nd class > 3rd class)
- **Age** matters (children had higher survival rates)
- **Family Size** shows non-linear relationship with survival
- **Fare** correlates with survival (indirect proxy for class)

## 🛠️ Technologies Used

### Core Libraries

- **Data Manipulation**: pandas, numpy
- **Machine Learning**: scikit-learn
- **Visualization**: plotly, matplotlib, seaborn
- **Explainability**: SHAP, LIME
- **Web Framework**: Streamlit
- **Model Persistence**: joblib

### Development Tools

- **Jupyter Notebook**: Interactive analysis
- **Git**: Version control
- **Python 3.8+**: Programming language

## 🔄 Project Workflow

### 1. Data Preprocessing (`preprocessing.py`)

```python
from preprocessing import load_and_preprocess_data

X_train, y_train, X_test, test_ids, processor, train_df, test_df = load_and_preprocess_data()
```

**Tasks:**
- Load raw data
- Handle missing values
- Engineer features
- Encode categorical variables
- Scale numerical features
- Save processed data

### 2. Model Training (`train_models.py`)

```python
from train_models import train_and_evaluate_models

trainer = train_and_evaluate_models()
```

**Tasks:**
- Train multiple models
- Hyperparameter tuning
- Cross-validation
- Model evaluation
- Save best model
- Generate comparison plots

### 3. Model Explainability (`explainability.py`)

```python
from explainability import explain_model

explainer = explain_model()
```

**Tasks:**
- Initialize SHAP explainer
- Calculate SHAP values
- Generate feature importance plots
- Create LIME explanations
- Save explanation reports

### 4. Web Application (`app.py`)

```bash
streamlit run app.py
```

**Features:**
- Interactive prediction interface
- Batch prediction with filtering
- Real-time visualizations
- Export functionality

## 📊 Visualizations

The project generates various interactive visualizations:

### Exploratory Data Analysis
- Survival rates by class, gender, age
- Feature distributions
- Correlation heatmaps
- Missing value analysis

### Model Evaluation
- Confusion matrices
- ROC curves
- Precision-recall curves
- Model comparison charts

### Explainability
- SHAP summary plots
- SHAP waterfall plots
- Feature importance comparisons
- LIME local explanations

## 🔍 Advanced Features

### Custom Filtering

Filter predictions by:
- Passenger class (1st, 2nd, 3rd)
- Gender (male, female)
- Age range (custom slider)
- Survival prediction (survived, not survived)

### Sorting Options

Sort results by:
- Passenger ID
- Class
- Age
- Fare
- Survival probability

### Export Functionality

- Download filtered results as CSV
- Save visualizations as HTML
- Export model predictions

## 🎓 Learning Outcomes

This project demonstrates:

1. **Data Science Workflow**: End-to-end ML project structure
2. **Best Practices**: Code organization, documentation, version control
3. **Multiple Algorithms**: Comparison and selection
4. **Model Interpretation**: Understanding black-box models
5. **User Interface Design**: Making ML accessible
6. **Production Readiness**: Scalable and maintainable code

## 🤝 Contributing

Contributions are welcome! Here's how you can help:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

### Areas for Contribution

- Additional ML models (XGBoost, LightGBM, Neural Networks)
- Enhanced feature engineering
- More visualizations
- Performance optimizations
- Documentation improvements
- Bug fixes

## 📝 Future Enhancements

- [ ] Add more ensemble methods
- [ ] Implement AutoML for model selection
- [ ] Add data validation with Great Expectations
- [ ] Create API endpoint with FastAPI
- [ ] Add unit tests
- [ ] Implement CI/CD pipeline
- [ ] Add data drift monitoring
- [ ] Create Docker container

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 👏 Acknowledgments

- Kaggle for providing the Titanic dataset
- Scikit-learn community for excellent documentation
- Streamlit team for the amazing framework
- SHAP and LIME authors for explainability tools

## 📧 Contact

For questions, suggestions, or feedback, please open an issue on GitHub.

---

**Note**: This is a demonstration project for educational purposes. The models and predictions are based on historical data and should not be used for actual safety predictions.

## 🎯 Quick Reference

### Common Commands

```bash
# Install dependencies
pip install -r requirements.txt

# Run preprocessing
python preprocessing.py

# Train models
python train_models.py

# Generate explanations
python explainability.py

# Launch web app
streamlit run app.py

# Start Jupyter notebook
jupyter notebook Titanic_Analysis.ipynb
```

### File Descriptions

- `config.py`: Central configuration file
- `preprocessing.py`: Data cleaning and feature engineering
- `train_models.py`: Model training and evaluation
- `explainability.py`: SHAP and LIME explanations
- `app.py`: Streamlit web application
- `requirements.txt`: Python package dependencies

---

**Built with ❤️ for Data Science | Industry-Standard ML Project**
