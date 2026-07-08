import pandas as pd
import logging
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)

def load_data(file_path: str) -> pd.DataFrame:
    """
    Loads the healthcare dataset from a CSV file.
    Treats 'Unknown' and 'N/A' as missing values.
    """
    logger.info(f"Loading data from {file_path}")
    # Specify na_values for 'Unknown' and 'N/A' as in the original code
    df = pd.read_csv(file_path, na_values=['Unknown', 'N/A'])
    logger.info(f"Loaded dataset with shape {df.shape}")
    return df

def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Cleans the dataset by:
    - Dropping the 'id' column.
    - Dropping outliers (gender == 'Other').
    - Splitting features (X) and target (y).
    """
    logger.info("Cleaning data and separating features and target")
    
    # Drop rows where gender is 'Other'
    other_gender_count = (df['gender'] == 'Other').sum()
    if other_gender_count > 0:
        logger.info(f"Removing {other_gender_count} outlier rows where gender == 'Other'")
        df = df[df['gender'] != 'Other'].copy()
    
    # Separate features and target
    X = df.drop(columns=['id', 'stroke'], errors='ignore').copy()
    y = df['stroke'].copy()
    
    return X, y

def split_data(
    X: pd.DataFrame, 
    y: pd.Series, 
    train_ratio: float = 0.7, 
    val_ratio: float = 0.1, 
    test_ratio: float = 0.2, 
    random_state: int = 0,
    stratify: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """
    Splits the features and target into train, validation, and test sets.
    Ratios must sum to 1.0.
    """
    assert abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-9, "Split ratios must sum to 1.0"
    
    logger.info(f"Splitting data with ratios: train={train_ratio}, val={val_ratio}, test={test_ratio}")
    
    stratify_y = y if stratify else None
    
    # First split: train and temporary test
    test_size = 1.0 - train_ratio
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify_y
    )
    
    stratify_temp = y_temp if stratify else None
    
    # Second split: validation and test from temporary split
    val_size_relative = val_ratio / (val_ratio + test_ratio)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=1.0 - val_size_relative, random_state=random_state, stratify=stratify_temp
    )

    
    logger.info(f"Splits generated - Train: {X_train.shape[0]}, Val: {X_val.shape[0]}, Test: {X_test.shape[0]}")
    return X_train, X_val, X_test, y_train, y_val, y_test
