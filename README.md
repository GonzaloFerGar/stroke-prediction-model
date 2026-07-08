# 🏥 Stroke Prediction Model

> A modular, production-ready Machine Learning pipeline built with **Python**, **Scikit-Learn**, and **Imbalanced-Learn** to predict the likelihood of stroke based on patient demographics and clinical telemetry.

---

## Overview

This project implements an end-to-end classification pipeline to identify patient stroke risk using medical demographics and history. 

Due to the highly imbalanced nature of stroke occurrences (~4.8% positive instances), the system is architected around robust data leakage prevention, custom imputation models, and minority oversampling (SMOTE). All preprocessing steps and oversampling procedures are strictly isolated to the training partition to yield highly generalized, realistic performance estimates.

---

## Features

- 🧹 Automated data loading, cleaning, and outlier filtering.
- 🔀 Stratified and standard train/validation/test dataset splitting.
- 🛠️ Leak-free custom Scikit-Learn preprocessing pipeline (`StrokeDataPreprocessor`).
- 🤖 Automated feature imputation:
  - **BMI**: Imputed via Stochastic Gradient Descent (`SGDRegressor`) fit on numerical features.
  - **Smoking Status**: Imputed via Gaussian Naive Bayes (`GaussianNB`) classifier fit on patient demographics.
- 📊 Custom clinical discretization rules for Age, BMI, and Glucose.
- ⚖️ Minority oversampling using SMOTE strictly within training boundaries.
- 🔍 Hyperparameter Grid Search (`GridSearchCV`) across multiple classification algorithms:
  - Decision Trees (C4.5 and CART criteria)
  - Logistic Regression
  - Multi-Layer Perceptrons (MLPs)
  - Support Vector Machines (SVMs)
- 📈 Non-blocking visualization generation saving diagnostic plots to disk.

---

# Pipeline Architecture

```mermaid
graph TD
    A["healthcare-dataset-stroke-data.csv"] --> B["data.py: load_data"]
    B --> C["data.py: clean_data (Outliers & missing parsing)"]
    C --> D["data.py: split_data"]
    
    D --> E["70% Train"]
    D --> F["10% Val"]
    D --> G["20% Test"]
    
    E --> H["preprocessing.py: fit (Fits custom transformers)"]
    H --> I["preprocessing.py: transform (Transforms Train, Val, Test splits)"]
    F --> I
    G --> I
    
    I --> J["Without SMOTE"]
    I --> K["With SMOTE (Oversamples Train)"]
    
    J --> L["models.py: GridSearch CV=5"]
    K --> M["models.py: GridSearch CV=5"]
    
    L --> N["Val Evaluation"]
    M --> O["Val Evaluation"]
    
    N --> P["Best Model Selection (CART)"]
    O --> P
    
    P --> Q["main.py: Evaluation (On Test Split)"]
```

---

# Software Stack

- **Python 3.10+**
- **Scikit-Learn** (Preprocessing, Imputation, Classification, Metrics, Grid Search)
- **Imbalanced-Learn** (SMOTE Oversampling)
- **Category Encoders** (Ordinal Encodings)
- **Pandas** & **NumPy** (Data manipulation)
- **Matplotlib** (Data visualization)
- **SciPy** (Statistical utilities)
- **Pytest** (Unit testing framework)

---

# System Design

The application is structured into modular components:

## 1. Data Layer (`src/data.py`)
Handles loading dataset files, parsing missing value representations (`Unknown` and `N/A`), and separating features from the target. It also filters outliers (e.g. discarding rows where gender is `'Other'`) and handles stratified or random train/val/test splitting.

## 2. Preprocessing Layer (`src/preprocessing.py`)
Encapsulated inside a scikit-learn compatible `StrokeDataPreprocessor` (extending `BaseEstimator` and `TransformerMixin`):
- **Encoding**: Mapped categorical identifiers to numeric indices (`ever_married`, `gender`, `Residence_type`, `work_type`).
- **BMI Imputation**: Missing values are imputed using an `SGDRegressor` fitted on scaled demographic features of patients with non-null BMI values.
- **Smoking Status Imputation**: Patients under 10 years old have their smoking status forced to `'never smoked'`. The remaining missing values are imputed using a `GaussianNB` classifier.
- **Discretization**: Converted age, average glucose levels, and BMI into clinical range buckets.
- **Final Scaling**: Applied a `StandardScaler` fitted strictly on the training partition.

## 3. Modeling & Tuning Layer (`src/models.py`)
Defines the parameter space grids for each classifier. It supports fitting models under two regimes: standard training and SMOTE-oversampled training.

## 4. Visualization & Utilities (`src/utils.py`)
Configures standard logging across all package modules and handles automated plotting (distributions, boxplots, and correlation matrices), outputting files to the workspace without blocking process loops.

---

# Installation

## Requirements
* Python 3.10+
* Virtual Environment utility (`venv`)

## Clone the repository
```bash
git clone https://github.com/gonzalofergar/stroke-prediction-model.git
cd stroke_prediction_model
```

## Setup Virtual Environment
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

# Usage

Run the entire pipeline (EDA, preprocessing, tuning, validation, and final test set reporting):
```bash
python main.py
```

### Command Line Interface Options
```bash
python main.py --train-ratio 0.7 --val-ratio 0.1 --test-ratio 0.2 --random-seed 0 --stratify
```
*   `--data-path`: Specify a custom path to the dataset CSV file.
*   `--train-ratio` / `--val-ratio` / `--test-ratio`: Change split proportions (must sum to 1.0).
*   `--random-seed`: Set a seed for reproducibility.
*   `--stratify`: Enable stratified splitting to maintain class proportions across splits.
*   `--skip-plots`: Skip saving exploratory data plots.

Exploratory and diagnostic plots are saved to the `outputs/` directory.

---

# Verification & Testing

Execute unit tests to verify the correctness of preprocessing transforms:
```bash
pytest
```

---

# Future Improvements

- Migrate the custom preprocessor into a native scikit-learn `Pipeline` or `ColumnTransformer` object.
- Integrate alternative oversampling algorithms like ADASYN or SMOTE-Tomek links.
- Incorporate ensemble methods (XGBoost, LightGBM, Random Forests) into the model grid search configurations.
- Package the code as an installable Python library (`pyproject.toml`).
- Deploy a REST API endpoint serving predictions from the best model.

---

# Project Status

**Current status:** Complete

The pipeline is fully operational, validated against test data, and tested against local unit specifications.

---

# Learning Outcomes

This project demonstrates software and machine learning engineering concepts:
- **Preventing Data Leakage**: Designing train-transform bounds for preprocessing.
- **Handling Class Imbalance**: Managing highly skewed data through oversampling (SMOTE) and selecting robust classification metrics (Recall, Precision, F1-Score).
- **Object-Oriented ML**: Packaging preprocessing routines in custom scikit-learn transformers.
- **Production Restructuring**: Transitioning ad-hoc scripts to modular design packages.

---

# Author

**Gonzalo Fernández García**

Software Engineer
