import argparse
import os
import logging
import numpy as np
import pandas as pd

from src.data import load_data, clean_data, split_data
from src.preprocessing import StrokeDataPreprocessor
from src.models import train_and_evaluate
from sklearn.metrics import confusion_matrix, classification_report
from src.utils import (
    setup_logging,
    plot_histograms,
    plot_correlation_matrix,
    plot_boxplot,
    plot_single_distribution,
    print_results_table
)

logger = logging.getLogger("main")

def parse_args():
    parser = argparse.ArgumentParser(description="Stroke Prediction Model Pipeline")
    parser.add_argument(
        "--data-path",
        type=str,
        default="healthcare-dataset-stroke-data.csv",
        help="Path to the stroke dataset CSV file"
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.7,
        help="Proportion of the dataset to include in the train split"
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.1,
        help="Proportion of the dataset to include in the validation split"
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.2,
        help="Proportion of the dataset to include in the test split"
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=0,
        help="Random seed for splits and model training"
    )
    parser.add_argument(
        "--stratify",
        action="store_true",
        help="Use stratified splits to maintain class distributions"
    )
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="Skip generating and saving plots to outputs/"
    )
    return parser.parse_args()

def main():
    # 1. Setup logging
    setup_logging()
    args = parse_args()
    
    logger.info("Starting Stroke Prediction ML Pipeline")
    
    # 2. Load and Clean Data
    if not os.path.exists(args.data_path):
        logger.error(f"Dataset file not found: {args.data_path}")
        return
        
    df_raw = load_data(args.data_path)
    X, y = clean_data(df_raw)
    
    # 3. Exploratory Data Analysis (EDA) Plots
    if not args.skip_plots:
        logger.info("Generating EDA Plots in outputs/ directory")
        
        # Plot target class distribution
        plot_single_distribution(y, "Stroke Class Distribution", "stroke_distribution.png")
        
        # Plot age distribution for patients with missing smoking status (Unknown / NaN)
        # Note: missing smoking status is NaN in X after load_data
        missing_smoking_age = X.loc[X['smoking_status'].isnull(), 'age']
        if not missing_smoking_age.empty:
            plot_single_distribution(
                missing_smoking_age, 
                "Age Distribution for Patients with Unknown Smoking Status", 
                "age_distribution_unknown_smoking.png"
            )
            
        # Temporarily fill NaNs for clean feature distribution plots
        X_visualize = X.copy()
        X_visualize['bmi'] = X_visualize['bmi'].fillna(-20)
        X_visualize['smoking_status'] = X_visualize['smoking_status'].fillna("NaN")
        
        # Plot histograms of features
        plot_histograms(X_visualize, "feature_distributions_raw.png")
        
        # Plot boxplots for outliers detection
        plot_boxplot(X['bmi'], "BMI Distribution (Outliers Detection)", "bmi_boxplot.png")
        plot_boxplot(X['avg_glucose_level'], "Glucose Level Distribution (Outliers Detection)", "glucose_boxplot.png")
        plot_boxplot(X['age'], "Age Distribution (Outliers Detection)", "age_boxplot.png")
    
    # 4. Split Data
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(
        X, y, 
        train_ratio=args.train_ratio, 
        val_ratio=args.val_ratio, 
        test_ratio=args.test_ratio, 
        random_state=args.random_seed,
        stratify=args.stratify
    )
    
    # 5. Preprocess Data (fit on Train, transform all splits)
    preprocessor = StrokeDataPreprocessor(random_state=args.random_seed)
    
    logger.info("Fitting and transforming train features...")
    X_train_pre = preprocessor.fit_transform(X_train)
    
    logger.info("Transforming validation and test features...")
    X_val_pre = preprocessor.transform(X_val)
    X_test_pre = preprocessor.transform(X_test)
    
    # Optional: Save correlation matrix after preprocessing
    if not args.skip_plots:
        # Reconstruct DataFrame to compute correlations
        preprocessed_cols = X_train.columns
        df_preprocessed = pd.DataFrame(X_train_pre, columns=preprocessed_cols)
        plot_correlation_matrix(df_preprocessed, "correlation_matrix_preprocessed.png")
        
    # Print class counts
    logger.info(f"Training Class Distribution before SMOTE: {np.bincount(y_train)}")
    
    # 6. Model Preselection & Training (Without SMOTE)
    print("\n" + "=" * 40)
    print(" SECTION 1: EVALUATION WITHOUT SMOTE ")
    print("=" * 40)
    results_no_smote = train_and_evaluate(
        X_train_pre, y_train, X_val_pre, y_val, use_smote=False, random_state=args.random_seed
    )
    print_results_table(results_no_smote)
    
    for name, result in results_no_smote.items():
        print(f"\nClassification Report for {name} (No SMOTE) on Validation Set:")
        print(result["classification_report"])
        print(f"Confusion Matrix:\n{result['confusion_matrix']}")
        print("-" * 50)
        
    # 7. Model Preselection & Training (With SMOTE)
    print("\n" + "=" * 40)
    print(" SECTION 2: EVALUATION WITH SMOTE (TRAIN ONLY) ")
    print("=" * 40)
    results_smote = train_and_evaluate(
        X_train_pre, y_train, X_val_pre, y_val, use_smote=True, random_state=args.random_seed
    )
    print_results_table(results_smote)
    
    for name, result in results_smote.items():
        print(f"\nClassification Report for {name} (With SMOTE) on Validation Set:")
        print(result["classification_report"])
        print(f"Confusion Matrix:\n{result['confusion_matrix']}")
        print("-" * 50)

    # 8. Final Test Evaluation (using the selected best model: Decision Tree CART)
    # The original paper selected the Decision Tree CART model trained with SMOTE as the final model
    selected_model_name = "Decision Tree CART"
    logger.info(f"Evaluating the selected best model '{selected_model_name}' on the Test set...")
    
    best_cart_model = results_smote[selected_model_name]["best_model"]
    y_test_pred = best_cart_model.predict(X_test_pre)
    
    test_acc = best_cart_model.score(X_test_pre, y_test)
    test_cm = confusion_matrix(y_test, y_test_pred)
    test_report = classification_report(y_test, y_test_pred, zero_division=0)
    
    print("\n" + "=" * 40)
    print(" SECTION 3: FINAL TEST EVALUATION (SMOTE CART) ")
    print("=" * 40)
    print(f"Model: {selected_model_name}")
    print(f"Best Params: {results_smote[selected_model_name]['best_params']}")
    print(f"Test Accuracy: {test_acc * 100:.2f}%")
    print(f"\nTest Classification Report:")
    print(test_report)
    print(f"Test Confusion Matrix:\n{test_cm}")
    print("=" * 40 + "\n")
    
    logger.info("Pipeline complete! Plots are saved in the outputs/ directory.")

if __name__ == "__main__":
    main()
