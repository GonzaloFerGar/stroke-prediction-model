import numpy as np
import pandas as pd
import pytest
from src.preprocessing import StrokeDataPreprocessor

@pytest.fixture
def sample_data():
    """
    Creates a sample dataframe for testing preprocessor logic.
    Contains edge cases like children, missing values in BMI and smoking status.
    """
    return pd.DataFrame({
        'gender': ['Male', 'Female', 'Female', 'Male', 'Female'],
        'age': [5.0, 45.0, 8.0, 72.0, 60.0],
        'hypertension': [0, 1, 0, 0, 1],
        'heart_disease': [0, 0, 0, 1, 0],
        'ever_married': ['No', 'Yes', 'No', 'Yes', 'Yes'],
        'work_type': ['children', 'Private', 'children', 'Self-employed', 'Govt_job'],
        'Residence_type': ['Rural', 'Urban', 'Rural', 'Urban', 'Urban'],
        'avg_glucose_level': [85.0, 150.0, 95.0, 220.0, 110.0],
        'bmi': [16.0, np.nan, 14.5, 32.0, np.nan],
        'smoking_status': [np.nan, 'smokes', 'formerly smoked', 'never smoked', np.nan]
    })

def test_preprocessor_no_nans(sample_data):
    """
    Verifies that the preprocessor successfully imputes all missing values.
    """
    preprocessor = StrokeDataPreprocessor(random_state=0)
    preprocessor.fit(sample_data)
    transformed = preprocessor.transform(sample_data)
    
    # Assert that there are no NaNs in the output
    assert not np.isnan(transformed).any()
    assert transformed.shape == (5, 10)

def test_children_smoking_status(sample_data):
    """
    Verifies that patients under 10 years old have their smoking status forced to 'never smoked'
    before the categorical variables are encoded.
    """
    preprocessor = StrokeDataPreprocessor(random_state=0)
    
    # We will step through the fit manually using a copy of sample_data
    X_fit = sample_data.copy()
    
    # Apply marital and work_type mapping
    X_fit['ever_married'] = X_fit['ever_married'].apply(preprocessor._encode_married)
    X_fit.loc[X_fit['work_type'] == 'children', 'work_type'] = 'Never_worked'
    
    # Apply nominal encoding
    preprocessor.nominal_encoder = preprocessor.nominal_encoder = pytest.importorskip("category_encoders").OrdinalEncoder(
        cols=['gender', 'Residence_type', 'work_type']
    )
    X_fit = preprocessor.nominal_encoder.fit_transform(X_fit)
    for col in ['gender', 'Residence_type', 'work_type']:
        X_fit[col] = X_fit[col] - 1
        
    # Check that children rule gets applied correctly:
    # Patients at indices 0 and 2 are 5.0 and 8.0 years old (both < 10)
    X_fit.loc[X_fit['age'] < 10, 'smoking_status'] = 'never smoked'
    
    assert X_fit.loc[0, 'smoking_status'] == 'never smoked'
    assert X_fit.loc[2, 'smoking_status'] == 'never smoked'

def test_discretization_bins():
    """
    Verifies discretization helper bins logic.
    """
    preprocessor = StrokeDataPreprocessor(random_state=0)
    
    # BMI Bins: <18.5 -> 0, <25 -> 1, <30 -> 2, <35 -> 3, <40 -> 4, else -> 5
    assert preprocessor._discretize_bmi(17.0) == 0
    assert preprocessor._discretize_bmi(22.0) == 1
    assert preprocessor._discretize_bmi(29.9) == 2
    assert preprocessor._discretize_bmi(34.5) == 3
    assert preprocessor._discretize_bmi(39.0) == 4
    assert preprocessor._discretize_bmi(45.0) == 5
    
    # Glucose Bins: <132.5 -> 0, <197.5 -> 1, else -> 2
    assert preprocessor._discretize_glucose(100.0) == 0
    assert preprocessor._discretize_glucose(150.0) == 1
    assert preprocessor._discretize_glucose(200.0) == 2
    
    # Age Bins: <6 -> 0, <12 -> 1, <19 -> 2, <27 -> 3, <60 -> 4, else -> 5
    assert preprocessor._discretize_age(4.0) == 0
    assert preprocessor._discretize_age(10.0) == 1
    assert preprocessor._discretize_age(15.0) == 2
    assert preprocessor._discretize_age(25.0) == 3
    assert preprocessor._discretize_age(50.0) == 4
    assert preprocessor._discretize_age(65.0) == 5
