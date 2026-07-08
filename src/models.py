import logging
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
from sklearn.exceptions import ConvergenceWarning
from imblearn.over_sampling import SMOTE

# Suppress ConvergenceWarning from MLPClassifier training
warnings.filterwarnings("ignore", category=ConvergenceWarning)

logger = logging.getLogger(__name__)

def get_model_configs(random_state: int = 0):
    """
    Returns the standard models and parameter grids as defined in the practice.
    """
    return {
        "Decision Tree C4.5": {
            "model": DecisionTreeClassifier(criterion='entropy', random_state=random_state),
            "param_grid": {
                'max_depth': [5, 10, None],
                'min_samples_split': [2, 10, 20]
            }
        },
        "Decision Tree CART": {
            "model": DecisionTreeClassifier(criterion='gini', random_state=random_state),
            "param_grid": {
                'max_depth': [5, 10, None],
                'min_samples_split': [2, 10, 20]
            }
        },
        "Logistic Regression": {
            "model": LogisticRegression(random_state=random_state),
            "param_grid": {
                'C': [0.001, 0.01, 0.1, 1]
            }
        },
        "Neural Network MLP": {
            "model": MLPClassifier(random_state=random_state),
            "param_grid": {
                'hidden_layer_sizes': [10, 25, 50, 100],
                'alpha': [0.0001, 0.001, 0.01, 0.1]
            }
        },
        "SVM": {
            "model": SVC(gamma="auto", random_state=random_state),
            "param_grid": {
                'decision_function_shape': ['ovo', 'ovr']
            }
        }
    }

def apply_smote(X_train, y_train, random_state: int = 0):
    """
    Applies SMOTE to the training set only.
    """
    logger.info("Applying SMOTE to training data")
    smote = SMOTE(random_state=random_state)
    
    # Use .values.ravel() to be compatible with Pandas Series/Numpy arrays
    y_train_arr = y_train.values.ravel() if hasattr(y_train, 'values') else y_train.ravel()
    
    X_res, y_res = smote.fit_resample(X_train, y_train_arr)
    logger.info(f"Oversampled training set shape: {X_res.shape}, Class distribution: {np.bincount(y_res)}")
    return X_res, y_res

def train_and_evaluate(
    X_train, y_train, X_val, y_val, use_smote: bool = False, random_state: int = 0
) -> dict:
    """
    Runs Grid Search for all models, trains them, and evaluates them on validation data.
    """
    if use_smote:
        X_train_fit, y_train_fit = apply_smote(X_train, y_train, random_state=random_state)
    else:
        X_train_fit, y_train_fit = X_train, y_train
        
    configs = get_model_configs(random_state=random_state)
    results = {}
    
    for name, config in configs.items():
        logger.info(f"Running GridSearchCV for {name}")
        grid = GridSearchCV(config["model"], config["param_grid"], scoring='accuracy', cv=5, n_jobs=-1)
        grid.fit(X_train_fit, y_train_fit)
        
        best_model = grid.best_estimator_
        
        # Predict on train and validation
        y_train_pred = best_model.predict(X_train_fit)
        y_val_pred = best_model.predict(X_val)
        
        train_acc = accuracy_score(y_train_fit, y_train_pred)
        val_acc = accuracy_score(y_val, y_val_pred)
        
        precision, recall, f1, _ = precision_recall_fscore_support(y_val, y_val_pred, average='binary', zero_division=0)
        cm = confusion_matrix(y_val, y_val_pred)
        report = classification_report(y_val, y_val_pred, zero_division=0)
        
        results[name] = {
            "best_params": grid.best_params_,
            "best_model": best_model,
            "train_acc": train_acc,
            "val_acc": val_acc,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "confusion_matrix": cm,
            "classification_report": report
        }
        
        logger.info(f"{name} best params: {grid.best_params_} | Val Acc: {val_acc:.4f} | Recall: {recall:.4f}")
        
    return results
